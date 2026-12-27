"""Price impact of index demand: cross-sectional regressions of CAR on net demand."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import Config
from .eventstudy import cluster_boot, windows
from .panel import EventPanel


def cluster_ols(y: np.ndarray, X: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS with CR3 (leave-one-cluster-out) standard errors.

    Ordinary clustered errors are too small when a few large dates carry most of the
    information, which is the normal case for annual reconstitutions.
    """
    c, u = pd.factorize(np.asarray(groups))
    G = len(u)
    XX = np.stack([X[c == g].T @ X[c == g] for g in range(G)])
    Xy = np.stack([X[c == g].T @ y[c == g] for g in range(G)])
    b = np.linalg.solve(XX.sum(0), Xy.sum(0))
    if G < 3:
        return b, np.full(len(b), np.nan)
    d = np.stack([np.linalg.pinv(XX.sum(0) - XX[g]) @ (Xy.sum(0) - Xy[g]) for g in range(G)]) - b
    return b, np.sqrt((G - 1) / G * (d ** 2).sum(0))


def _slope(x, y):
    return float((x * y).sum() / (x * x).sum())


def _wx(p: EventPanel, y: np.ndarray, x: np.ndarray):
    """GLS weighting by idiosyncratic risk: high-vol names carry little information."""
    s = p.ev.sigma.to_numpy()
    ok = np.isfinite(y) & np.isfinite(x)
    return ok, np.where(ok, x, 0) / s, np.where(ok, y, 0) / s


def fit(p: EventPanel, cfg: Config, regressor: str = "x", fe: bool = True,
        controls: bool = False, sign_term: bool = False) -> pd.DataFrame:
    """CAR = k * x (+ options), weighted by 1/sigma^2, SEs clustered by event date.

    With x = sign(Q) * sigma * sqrt(|Q|/ADV), k is the dimensionless square-root
    impact coefficient. With x = Q/mcap, k is the inverse demand elasticity.

    fe         event-date fixed effects; needs many names per date to be informative
    controls   momentum and log size. A robustness check only: they nearly identify
               additions vs deletions, so in small samples they absorb the effect itself
    sign_term  adds sign(Q), so k tests whether the *size* of demand matters beyond
               the fact of being added or deleted (column `inclusion` = that fixed effect)
    """
    rows = []
    ev = p.ev
    cl = pd.factorize(ev.cluster)[0]
    x = ev[regressor].to_numpy()
    extra = []
    if sign_term:
        extra.append(np.sign(ev.Q.to_numpy()))
    if controls:
        extra += [np.nan_to_num(ev.mom), np.log(ev.mcap)] + ([] if fe else [np.ones(len(ev))])
    sig = ev.sigma.to_numpy()

    def reg(y):
        ok = np.isfinite(y) & np.isfinite(x)
        sg, c = sig[ok], cl[ok]
        A = np.column_stack([v[ok] for v in [y, x, *extra]])
        wgt = 1 / sg ** 2                      # weighted within-date demeaning = fixed effects
        sw = np.bincount(c, wgt)
        for j in range(A.shape[1] if fe else 0):
            A[:, j] -= (np.bincount(c, wgt * A[:, j]) / np.where(sw == 0, 1, sw))[c]
        A /= sg[:, None]
        b, se = cluster_ols(A[:, 0], A[:, 1:], c)
        return b, se, ok, c

    for w, (s, e) in windows(cfg).items():
        y = p.car(s, e)
        bb, ss, ok, c = reg(y)
        b, se = bb[0], ss[0]
        G = len(set(c))
        rows.append(dict(window=w, k=b, se=se, t=b / se, p=2 * stats.t.sf(abs(b / se), G - 1),
                         n=int(ok.sum()), dates=G))
        if sign_term:
            rows[-1].update(inclusion=bb[1], inclusion_t=bb[1] / ss[1])
        if p.truth is not None:                # identical specification on the injected impact
            rows[-1]["true"] = reg(np.where(ok, p.car(s, e, "truth"), np.nan))[0][0]
    return pd.DataFrame(rows)


def temporary_share(p: EventPanel, cfg: Config) -> dict:
    """Share of the run-up that reverses within `reversal_days`, bootstrapped by date."""
    W = windows(cfg)
    x = p.ev.x.to_numpy()
    up, rv = p.car(*W["run_up"]), p.car(*W["reversal"])
    ok = np.isfinite(up) & np.isfinite(rv)
    q = p.subset(ok)
    _, xw, u = _wx(q, up[ok], x[ok]); _, _, r = _wx(q, rv[ok], x[ok])
    f = lambda i: -_slope(xw[i], r[i]) / _slope(xw[i], u[i])
    b = cluster_boot(f, q.ev.cluster.to_numpy(), cfg.n_boot, cfg.seed)
    out = dict(share=f(np.arange(len(xw))), lo=np.nanpercentile(b, 2.5), hi=np.nanpercentile(b, 97.5))
    if p.truth is not None:
        out["true"] = -np.nansum(p.car(*W["reversal"], "truth") * x) / np.nansum(p.car(*W["run_up"], "truth") * x)
    return out


def exponent_profile(p: EventPanel, cfg: Config, grid=np.arange(0, 1.51, 0.05)) -> dict:
    """Best-fitting gamma in CAR = k * sign(Q) * sigma * (|Q|/ADV)^gamma."""
    y = p.car(*windows(cfg)["run_up"]) / p.ev.sigma.to_numpy()
    ok = np.isfinite(y) & (p.ev.dtt > 0).to_numpy()
    y, sgn, d = y[ok], np.sign(p.ev.Q.to_numpy()[ok]), p.ev.dtt.to_numpy()[ok]
    B = sgn[:, None] * d[:, None] ** grid[None, :]
    codes, u = pd.factorize(p.ev.cluster.to_numpy()[ok])
    # per-date sufficient statistics make the bootstrap instant
    xy = np.stack([np.bincount(codes, B[:, j] * y) for j in range(len(grid))], 1)
    xx = np.stack([np.bincount(codes, B[:, j] ** 2) for j in range(len(grid))], 1)
    best = lambda cnt: grid[np.argmax((cnt @ xy) ** 2 / (cnt @ xx))]
    rng = np.random.default_rng(cfg.seed)
    cnt = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=cfg.n_boot).astype(float)
    b = np.array([best(c) for c in cnt])
    return dict(gamma=float(best(np.ones(len(u)))), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)))
