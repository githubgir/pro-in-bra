"""Point-in-time inputs shared by every factor-based method.

Factor proxies and residuals are scaled with training statistics only. `phi[t]`
summarises the 5-day patch ending on day t, so a context window for a forecast at t is
phi[t-5(n-1)], ..., phi[t-5], phi[t] and never touches t+1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .simulate import K, FACTOR_BLOCK

PATCH, CTX_PATCHES, HORIZON = 5, 24, 20
TGT_PATCHES = HORIZON // PATCH
ENC_BLOCKS = ["market", "macro", "style", "residual", "free"]
PAIRS = np.triu_indices(K, 1)


def _roll_mean(x, w):
    c = np.cumsum(np.concatenate([np.zeros((1,) + x.shape[1:]), x]), axis=0)
    out = np.full(x.shape, np.nan)
    out[w - 1:] = (c[w:] - c[:-w]) / w
    return out


@dataclass
class RiskModel:
    """Factor risk model estimated on the training sample."""
    B: np.ndarray            # (N, K) OLS loadings on observed proxies
    d: np.ndarray            # (N,) residual variance
    fstd: np.ndarray         # (K,) factor std
    corr: np.ndarray         # (K, K) factor correlation
    mu: list | None = None   # per-block feature means
    sd: list | None = None

    @classmethod
    def fit(cls, R, f):
        B = np.linalg.lstsq(f, R, rcond=None)[0].T
        fstd = np.sqrt((f**2).mean(0))
        x = f / fstd
        return cls(B, ((R - f @ B.T) ** 2).mean(0), fstd, x.T @ x / len(x))


def rolling_betas(R, f, start, window=250, step=5):
    """(T, N, K) loadings; day t uses data up to at most t-1 (no look-ahead in residuals)."""
    out = np.zeros((len(R), R.shape[1], f.shape[1]))
    for t in range(start, len(R)):
        if (t - start) % step == 0:
            lo = max(0, t - window)
            cur = np.linalg.lstsq(f[lo:t], R[lo:t], rcond=None)[0].T
        out[t] = cur
    return out


def standardise(R, f, rm: RiskModel, B_t=None):
    x = f / rm.fstd
    fitted = f @ rm.B.T if B_t is None else np.einsum("tk,tnk->tn", f, B_t)
    return x, (R - fitted) / np.sqrt(rm.d)


def patch_features(x, e):
    """List of (T, F_b) arrays, one per encoder block.

    Named blocks see only their own magnitudes and signed moves. The free block sees
    volatility-normalised co-movement and signs of all factors, i.e. what the named
    blocks cannot express, but no volatility levels.
    """
    ms = _roll_mean(x**2, PATCH) + 1e-3
    mean = _roll_mean(x, PATCH) / np.sqrt(ms)
    ab = np.log(_roll_mean(np.abs(x), PATCH) + 1e-2)
    lv = 0.5 * np.log(ms)
    blocks = [np.column_stack([lv[:, FACTOR_BLOCK == b], ab[:, FACTOR_BLOCK == b], mean[:, FACTOR_BLOCK == b]])
              for b in range(3)]
    me = _roll_mean((e**2).mean(1, keepdims=True), PATCH)
    mae = _roll_mean(np.abs(e).mean(1, keepdims=True), PATCH)
    blocks.append(np.column_stack([0.5 * np.log(me), np.log(mae)]))
    cross = _roll_mean(x[:, PAIRS[0]] * x[:, PAIRS[1]], PATCH) / np.sqrt(ms[:, PAIRS[0]] * ms[:, PAIRS[1]])
    blocks.append(np.column_stack([cross, mean]))
    return blocks


def fit_scaler(rm: RiskModel, feats, train_end):
    rm.mu = [np.nanmean(p[:train_end], 0) for p in feats]
    rm.sd = [np.nanstd(p[:train_end], 0) + 1e-8 for p in feats]


def windows(rm: RiskModel, feats, days, n_patches, offset):
    """Per-block (len(days), n_patches, F_b); last patch ends on days+offset."""
    idx = np.asarray(days)[:, None] + offset - PATCH * np.arange(n_patches)[::-1]
    return [((p - m) / s)[idx].astype(np.float32) for p, m, s in zip(feats, rm.mu, rm.sd)]


def context(rm, feats, days):
    return windows(rm, feats, days, CTX_PATCHES, 0)


def target(rm, feats, days):
    return windows(rm, feats, days, TGT_PATCHES, HORIZON)


FIRST_DAY = PATCH * CTX_PATCHES + PATCH   # first day with a full context
