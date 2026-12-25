"""One (world, seed) experiment, and the forced regime-change event study."""
from __future__ import annotations

import time

import numpy as np
import torch

from . import classical as C
from . import evaluate as E
from . import features as FT
from . import interpret as I
from .jepa import LatentCovModel
from .simulate import (BLOCKS, FACTOR_BLOCK, K, REGIME_CORR, WORLDS, oracle_forecast, replace, simulate,
                       with_days)

TRAIN_END, VAL_END, STEP = 3500, 4250, 5
H = FT.HORIZON


class Suite:
    """All forecasters fitted on one simulated history."""

    def __init__(self, mkt, seed, train_len=TRAIN_END, modes=("jepa", "direct", "random")):
        self.mkt, self.R, self.f = mkt, mkt.returns[0], mkt.factors[0]
        start = TRAIN_END - train_len
        R, f = self.R, self.f
        # targets end before the next split begins, so no window straddles a boundary
        self.train = np.arange(start + FT.FIRST_DAY, TRAIN_END - H)
        self.val = np.arange(TRAIN_END, VAL_END - H)
        self.test = np.arange(VAL_END, mkt.cfg.n_days - H, STEP)
        self.rm = rm = FT.RiskModel.fit(R[start:TRAIN_END], f[start:TRAIN_END])
        self.x, self.e = FT.standardise(R, f, rm)
        self.feats = FT.patch_features(self.x, self.e)
        FT.fit_scaler(rm, [p[start:] for p in self.feats], train_len)
        vs = self.val[::10]
        self.window = C.tune(C.sample_cov, C.WINDOWS, R, vs)
        self.lw_window = C.tune(C.lw_cov, C.WINDOWS, R, vs)
        self.lam = C.tune(C.ewma_cov, C.LAMBDAS, R, vs)
        self.fewma = C.FactorEWMA().fit(rm, self.x, self.e, R, self.train, vs)
        self.har = C.FactorHAR().fit(rm, self.x, self.e, R, self.train, self.val)
        anc = self.fewma.anchor(rm, self.x, self.e)
        self.har_a = C.FactorHAR().fit(rm, self.x, self.e, R, self.train, self.val, anc)
        ctx, tgt = FT.context(rm, self.feats, self.train), FT.target(rm, self.feats, self.train)
        ctx_v = FT.context(rm, self.feats, self.val[::3])
        S, Sv = C.future_scatter(R, self.train), C.future_scatter(R, self.val[::3])
        dims = [c.shape[2] for c in ctx]
        self.nets = {m: LatentCovModel(m, rm, dims, seed).fit(
            ctx, tgt, S, ctx_v, Sv, anc[self.train], anc[self.val[::3]]) for m in modes}

    def history_free(self, R, days):
        """The three estimators that use asset returns only."""
        return {
            "Sample": np.stack([C.sample_cov(R, t, self.window) for t in days]),
            "Ledoit-Wolf": np.stack([C.lw_cov(R, t, self.lw_window) for t in days]),
            "EWMA": np.stack([C.ewma_cov(R, t, self.lam) for t in days]),
        }

    def structured(self, x, e, ctx, days):
        out = {"Factor-EWMA": self.fewma.predict(self.rm, x, e, days)[0],
               "Factor-HAR": self.har.predict(self.rm, x, e, days)[0]}
        anc = self.fewma.anchor(self.rm, x, e)
        out["Factor-HAR + anchor"] = self.har_a.predict(self.rm, x, e, days, anc)[0]
        label = {"jepa": "JEPA", "direct": "Direct NN", "random": "Random encoder"}
        for m, net in self.nets.items():
            out[label[m]] = net.predict(ctx)[0]
            if m != "direct":
                out[label[m] + " + anchor"] = net.predict(ctx, anchor=anc[days])[0]
        return out

    def forecasts(self, days):
        ctx = FT.context(self.rm, self.feats, days)
        return {**self.history_free(self.R, days), **self.structured(self.x, self.e, ctx, days)}

    def rolling_beta_forecasts(self, days):
        """Same trained models, but loadings re-estimated on trailing 250 days."""
        B = FT.rolling_betas(self.R, self.f, TRAIN_END - 200)
        x, e = FT.standardise(self.R, self.f, self.rm, np.where(
            np.arange(len(B))[:, None, None] < TRAIN_END - 200, self.rm.B, B))
        ctx = FT.context(self.rm, FT.patch_features(x, e), days)
        # B[t+1] uses returns up to and including day t
        return {"JEPA (rolling betas)": self.nets["jepa"].predict(ctx, B[days + 1])[0]}


def run_one(args):
    world, seed, train_len, full = args
    torch.set_num_threads(1)
    t0 = time.time()
    mkt = simulate(WORLDS[world], seed)
    s = Suite(mkt, seed, train_len)
    W = E.make_portfolios(s.rm)
    true = np.stack([mkt.future_sigma(t, H) for t in s.test])
    fc = s.forecasts(s.test)
    oracle_sig, oracle_lv = oracle_forecast(mkt, s.test, H, seed=seed)
    fc["Oracle"] = oracle_sig
    if world == "beta_break":
        fc.update(s.rolling_beta_forecasts(s.test))
    segs = {"all": np.ones(len(s.test), bool)}
    if world == "beta_break":
        brk = mkt.cfg.beta_break_at
        segs = {"pre-break": s.test < brk - H, "post-break": s.test >= brk}
    rows = [dict(world=world, seed=seed, train_len=train_len, segment=seg, method=m,
                 **E.score(sig[k], true[k], s.R, s.test[k], W))
            for seg, k in segs.items() for m, sig in fc.items()]
    out = dict(metrics=rows, tuned=dict(world=world, seed=seed, sample=s.window, lw=s.lw_window, ewma=s.lam,
                                        factor_ewma=s.fewma.lam))
    out["jepa_history"] = np.array(s.nets["jepa"].net.history)
    if full and world in ("structured", "clustering"):   # clustering: placebo, no true spillover
        out["interpret"] = interpretability(s, oracle_lv, W["EW"])
    if full and world == "structured":
        out["events"] = event_study(s, seed, W)
    out["seconds"] = time.time() - t0
    return out


def interpretability(s, oracle_lv, w):
    net, rm, mkt = s.nets["jepa"], s.rm, s.mkt
    ctx = {k: FT.context(rm, s.feats, d) for k, d in (("tr", s.train), ("va", s.val), ("te", s.test))}
    z = {k: net.net.encode(c) for k, c in ctx.items()}
    zn = {k: v.double().numpy() for k, v in z.items()}
    y, y_tr = mkt.future_logvol(s.test, H), mkt.future_logvol(s.train, H)

    # block log-vol forecasts at H=20, scored on true future log vol
    fc_tr = {"JEPA": net.predict(ctx["tr"])[1], "Factor-HAR": s.har.predict(rm, s.x, s.e, s.train)[1],
             "Factor-EWMA": s.fewma.predict(rm, s.x, s.e, s.train)[1],
             "Direct NN": s.nets["direct"].predict(ctx["tr"])[1]}
    sig, lv, F = net.predict(ctx["te"])
    fc_te = {"JEPA": lv, "Factor-HAR": s.har.predict(rm, s.x, s.e, s.test)[1],
             "Factor-EWMA": s.fewma.predict(rm, s.x, s.e, s.test)[1],
             "Direct NN": s.nets["direct"].predict(ctx["te"])[1]}
    pred, state = {}, {}
    regime = mkt.regime[0, s.test]
    for m in fc_te:
        a, b = C.to_blocks(fc_tr[m]), C.to_blocks(fc_te[m])
        # models measure log vol relative to training rms, truth relative to calm: align on training
        pred[m] = I.r2(b - a.mean(0) + y_tr.mean(0), y, y_tr.mean(0))
        state[m] = I.driver_state(b, a)[0]
    pred["Oracle"] = I.r2(oracle_lv, y, y_tr.mean(0))
    # upper bound for the labelling rule: apply it to the true current block log vols
    state["True vols"] = I.driver_state(mkt.logvol[0, s.test], mkt.logvol[0, s.train])[0]

    # Euler risk attribution of the equal-weight portfolio, forecast vs truth
    b_hat, b_true = rm.B.T @ w, mkt.B.T @ w
    share = I.risk_shares(b_hat, F, np.exp(2 * lv[:, K]) * (w**2 @ rm.d))
    F_true = np.stack([mkt.F[0, t + 1:t + H + 1].mean(0) for t in s.test])
    dv = np.array([np.exp(2 * mkt.logvol[0, t + 1:t + H + 1, 3]).mean() for t in s.test])
    share_true = I.risk_shares(b_true, F_true, dv * (w**2 @ mkt.idio**2))
    F0 = rm.corr * np.outer(rm.fstd, rm.fstd)
    share_static = I.risk_shares(b_hat, np.repeat(F0[None], len(dv), 0), np.full(len(dv), w**2 @ rm.d))

    corr = F[:, 0, 1] / np.sqrt(F[:, 0, 0] * F[:, 1, 1])
    corr_true = REGIME_CORR[regime, 0, 1]
    return dict(
        probe=I.probe_matrix(zn["tr"], zn["te"], mkt, s.train, s.test),
        spillover=I.spillover_matrix(net, z["te"], y),
        response=I.lead_response(net, z["te"]),
        horizon=I.horizon_predictability(zn["tr"], zn["te"], s.x, s.e, mkt, s.train, s.val, zn["va"], s.test),
        block_r2=pred, state=state, regime=regime, days=s.test,
        share=share, share_true=share_true, share_static=share_static,
        logvol=C.to_blocks(lv) - C.to_blocks(fc_tr["JEPA"]).mean(0) + y_tr.mean(0), logvol_true=y,
        corr=corr, corr_true=corr_true,
    )


# ---- regime-change event study ----
T0, EVENT_LEN = 1050, 80
SCENARIOS = {
    "market stress": [(1, 80)], "macro shock": [(2, 80)], "style unwind": [(3, 80)],
    "residual dispersion": [(4, 80)], "macro then market": [(2, 40), (1, 40)],
    "market stress, 2x severity": [(1, 80)],
}


def event_study(s, seed, W, n_paths=20):
    """Force a switch at a known day after 150 calm days; no model is refitted."""
    base = with_days(s.mkt.cfg, T0 + 170)
    rel = np.arange(-20, 121, 5)
    rows, days = [], T0 - 1 + rel         # rel=0: last close before the switch
    Wm = np.array(list(W.values()))
    for i, (name, legs) in enumerate(SCENARIOS.items()):
        forced = np.full(base.n_days, -1)
        forced[T0 - 150:] = 0
        t = T0
        for reg, length in legs:
            forced[t:t + length] = reg
            t += length
        cfg = base
        if "2x" in name:                  # severity never seen in training; history kept calm
            cfg, forced[:T0 - 150] = replace(base, regime_jump=2 * base.regime_jump), 0
        ev = simulate(cfg, 10_000 + 100 * seed + i, n_paths, (s.mkt.B, s.mkt.B2, s.mkt.idio), forced)
        for p in range(n_paths):
            R, f = ev.returns[p], ev.factors[p]
            x, e = FT.standardise(R, f, s.rm)
            ctx = FT.context(s.rm, FT.patch_features(x, e), days)
            fc = {**s.history_free(R, days), **s.structured(x, e, ctx, days)}
            true = np.stack([ev.future_sigma(t, H, p) for t in days])
            tv = E.port_vol(true, Wm)
            for m, sig in fc.items():
                lr = np.log(E.port_vol(sig, Wm) / tv)
                rows.append(np.column_stack([np.full(len(rel), list(fc).index(m)), rel,
                                             np.abs(lr).mean(1), lr[:, 0], E.stein_loss(sig, true)]))
        if i == 0:
            methods = list(fc)
    arr = np.stack(rows).reshape(len(SCENARIOS), n_paths, len(methods), len(rel), 5)
    return dict(scenarios=list(SCENARIOS), methods=methods, rel=rel,
                abs_err=arr[..., 2].mean(1), ew_bias=arr[..., 3].mean(1), stein=arr[..., 4].mean(1))
