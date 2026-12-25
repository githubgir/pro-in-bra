"""What do the latent blocks encode, and which risk driver dominates?

True simulator states are used here only to *grade* the representation, never to train it.
"""
from __future__ import annotations

import numpy as np
import torch

from .classical import har_inputs, ridge, ridge_cv, to_blocks
from .features import ENC_BLOCKS, HORIZON
from .jepa import SLICES
from .simulate import BLOCKS, FACTOR_BLOCK, K, N_BLOCKS, REGIME_CORR

PROBE_TARGETS = ["market vol", "macro vol", "style vol", "residual vol", "mkt-rates corr"]
HORIZONS = (1, 5, 10, 20, 40, 60)


def r2(pred, y, ref):
    """Out-of-sample R^2 against the training mean `ref`."""
    return 1 - ((pred - y) ** 2).sum(0) / ((y - ref) ** 2).sum(0)


def probe_matrix(z, zt, mkt, train_days, test_days):
    """R^2 of a linear probe from each latent block (row) to each true state (column)."""
    def state(d):
        return np.column_stack([mkt.logvol[0, d], REGIME_CORR[mkt.regime[0, d], 0, 1]])
    Y, Yt = state(train_days), state(test_days)
    return np.stack([r2(ridge(z[:, SLICES[b]], Y, 1e-2)(zt[:, SLICES[b]]), Yt, Y.mean(0)) for b in ENC_BLOCKS])


def spillover_matrix(model, zt, y_true, seed=0, n_perm=5):
    """Loss of R^2 for block vol forecasts (columns) when one *context* latent block (row)
    is shuffled across days before the predictor. Off-diagonals are cross-block channels."""
    rng = np.random.default_rng(seed)
    ref = y_true.mean(0)

    def score(z):
        with torch.no_grad():
            return r2(to_blocks(model.predict_from_latent(model.net.pred(z))[1]), y_true, ref)
    base = score(zt)
    out = np.zeros((len(ENC_BLOCKS), N_BLOCKS))
    for i, b in enumerate(ENC_BLOCKS):
        for _ in range(n_perm):
            zp = zt.clone()
            zp[:, SLICES[b]] = zt[torch.from_numpy(rng.permutation(len(zt)))][:, SLICES[b]]
            out[i] += (base - score(zp)) / n_perm
    return out


def lead_response(model, zt, scale=2.0):
    """Predicted log-vol change by block when each named latent block moves along the
    direction that raises its own forecast vol, by `scale` latent standard deviations."""
    out = np.zeros((N_BLOCKS, N_BLOCKS))
    f = lambda z: to_blocks(model.predict_from_latent(model.net.pred(z))[1])
    for i, b in enumerate(BLOCKS):
        z = zt.clone().requires_grad_(True)
        lv = model.dec.logvol((model.net.pred(z) - model.dec.mu) / model.dec.sd)
        own = lv[:, :K][:, torch.from_numpy(FACTOR_BLOCK == i)].sum() if i < 3 else lv[:, K].sum()
        g = torch.autograd.grad(own, z)[0][:, SLICES[b]].mean(0)
        zz = zt.clone()
        step = g * zt[:, SLICES[b]].var(0)
        proj = (zt[:, SLICES[b]] @ (g / g.norm())).std()
        zz[:, SLICES[b]] += scale * proj * step / step.norm()
        out[i] = (f(zz) - f(zt)).mean(0)
    return out


def risk_shares(b, F, resid_var):
    """Euler share of portfolio variance by block. b: portfolio factor exposure (K,)."""
    c = b * (F @ b)
    parts = np.column_stack([c[:, FACTOR_BLOCK == k].sum(1) for k in range(3)] + [resid_var])
    return parts / parts.sum(1, keepdims=True)


def driver_state(lv, ref):
    """0 = calm, else 1 + block with the largest abnormal log vol versus its own history.
    `ref` holds that forecaster's training-period block forecasts."""
    abn = lv - np.median(ref, 0)
    thr = 0.325        # half a regime jump of 0.65, i.e. vol about 40% above its norm
    return np.where(abn.max(1) < thr, 0, 1 + abn.argmax(1)), abn


def horizon_predictability(z, zt, x, e, mkt, train_days, val_days, zv, test_days):
    """R^2 for each block's future log vol by horizon: latent probe vs HAR features.

    Probes are fitted to realised vol (observable) and scored on true future vol.
    """
    v = np.column_stack([x**2, (e**2).mean(1)])
    H = har_inputs(x, e)
    scale = v[:3500].mean(0)
    rows = []
    for h in HORIZONS:
        real = lambda days: to_blocks(np.stack([0.5 * np.log(v[t + 1:t + h + 1].mean(0) / scale + 1e-2)
                                                for t in days]))
        td = train_days[train_days + h < 3500]
        vd = val_days[val_days + h < 4250]
        sd = test_days[test_days + h < mkt.cfg.n_days]
        Y, Yv = real(td), real(vd)
        truth, truth_tr = mkt.future_logvol(sd, h), mkt.future_logvol(td, h)
        for name, A, Av, At in (("JEPA latent", z[:len(td)], zv[:len(vd)], zt[:len(sd)]),
                                ("HAR features", H[td], H[vd], H[sd])):
            pred = ridge_cv(A, Y, Av, Yv)(At)
            # log chi2 noise shifts the level by a constant: remove it using training means
            pred = pred - Y.mean(0) + truth_tr.mean(0)
            for b, val in enumerate(r2(pred, truth, truth_tr.mean(0))):
                rows.append(dict(horizon=h, features=name, block=BLOCKS[b], r2=val))
    return rows
