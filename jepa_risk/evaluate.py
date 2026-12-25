"""Out-of-sample scoring against the known true covariance and realised returns."""
from __future__ import annotations

import numpy as np
from scipy.stats import t as student

from .features import HORIZON


def make_portfolios(rm, n_random=20, seed=123):
    """Fixed weights (P, N): equal weight, value and momentum long/short, random dollar-neutral.
    Tilts use loadings estimated on training data."""
    n = len(rm.d)
    rng = np.random.default_rng(seed)
    W = {"EW": np.ones(n) / n}
    for name, k in (("Value L/S", 3), ("Momentum L/S", 4)):
        w = rm.B[:, k] - rm.B[:, k].mean()
        W[name] = w / np.abs(w).sum()
    for i in range(n_random):
        w = rng.standard_normal(n)
        w -= w.mean()
        W[f"rand{i}"] = w / np.abs(w).sum()
    return W


def port_vol(sig, W):
    """(n_days, P) daily vol."""
    return np.sqrt(np.einsum("pi,tij,pj->tp", W, sig, W))


def stein_loss(sig, true):
    """KL divergence between N(0,true) and N(0,sig); zero iff equal."""
    M = np.linalg.solve(sig, true)
    return 0.5 * (np.trace(M, axis1=1, axis2=2) - np.linalg.slogdet(M)[1] - sig.shape[1])


def min_var(sig):
    w = np.linalg.solve(sig, np.ones(sig.shape[:2])[..., None])[..., 0]
    return w / w.sum(1, keepdims=True)


def score(sig, true, R, days, W, df=8.0):
    names, Wm = list(W), np.array(list(W.values()))
    pv, tv = port_vol(sig, Wm), port_vol(true, Wm)
    err = np.log(pv / tv)
    rnd = np.array([n.startswith("rand") for n in names])
    out = {
        "stein": stein_loss(sig, true).mean(),
        "frobenius": np.mean(np.linalg.norm(sig - true, axis=(1, 2)) / np.linalg.norm(true, axis=(1, 2))),
        "vol_rmse_all": np.sqrt((err**2).mean()),
        "vol_rmse_rand": np.sqrt((err[:, rnd] ** 2).mean()),
        "vol_bias_all": err.mean(),
    }
    for i, n in enumerate(names):
        if not rnd[i]:
            out[f"vol_rmse_{n}"] = np.sqrt((err[:, i] ** 2).mean())
    # minimum variance: true vol of the portfolio each forecast would have chosen
    w, w0 = min_var(sig), min_var(true)
    tvw = lambda a: np.sqrt(np.einsum("ti,tij,tj->t", a, true, a))
    out["minvar_excess_vol"] = np.mean(tvw(w) / tvw(w0) - 1)
    pw = np.sqrt(np.einsum("ti,tij,tj->t", w, sig, w))
    out["minvar_vol_bias"] = np.mean(np.log(pw / tvw(w)))
    # daily VaR breaches over the holding window, pooled over portfolios (Student-t quantiles)
    fut = np.stack([R[t + 1:t + HORIZON + 1] @ Wm.T for t in days])      # (n, H, P)
    z = fut / pv[:, None, :]
    for a in (0.95, 0.99):
        q = student.ppf(a, df) * np.sqrt((df - 2) / df)
        out[f"var{int(a * 100)}_breach"] = np.mean(z < -q)
    return out
