"""Covariance forecasts that do not use a neural network.

Every tuning parameter is chosen by Gaussian likelihood on the validation period.
"""
from __future__ import annotations

import numpy as np
from sklearn.covariance import ledoit_wolf

from .features import FIRST_DAY, HORIZON
from .simulate import FACTOR_BLOCK, K

WINDOWS = (60, 120, 250, 1000)
LAMBDAS = (0.94, 0.97, 0.985, 0.995)


def sample_cov(R, t, window):
    X = R[t - window + 1:t + 1]
    return X.T @ X / len(X)


def lw_cov(R, t, window):
    return ledoit_wolf(R[t - window + 1:t + 1], assume_centered=True)[0]


def ewma_cov(R, t, lam, max_len=1000):
    X = R[max(0, t - max_len + 1):t + 1]
    w = lam ** np.arange(len(X))[::-1]
    return (X * (w / w.sum())[:, None]).T @ X


def nll(sig, S):
    """Mean Gaussian loss log|Sigma| + tr(Sigma^-1 S) (QLIKE for matrices)."""
    return np.mean(np.linalg.slogdet(sig)[1] + np.trace(np.linalg.solve(sig, S), axis1=1, axis2=2))


def future_scatter(R, days):
    return np.stack([R[t + 1:t + HORIZON + 1].T @ R[t + 1:t + HORIZON + 1] / HORIZON for t in days])


def tune(fn, grid, R, val_days):
    S = future_scatter(R, val_days)
    return min(grid, key=lambda p: nll(np.stack([fn(R, t, p) for t in val_days]), S))


def compose(B, fcov, dvar):
    """Asset covariance from factor covariance and residual variances (batched)."""
    return B @ fcov @ np.swapaxes(B, -1, -2) + np.einsum("...i,ij->...ij", dvar, np.eye(dvar.shape[-1]))


# ---- factor-structured controls: same risk model as JEPA, no latent state ----

def ewma_path(x, lam):
    out, cur = np.empty_like(x), x[:60].mean(0)
    for t in range(len(x)):
        cur = lam * cur + (1 - lam) * x[t]
        out[t] = cur
    return out


class FactorEWMA:
    """EWMA of factor covariance and of common residual variance, static loadings."""
    name = "Factor-EWMA"

    def fit(self, rm, x, e, R, train_days, val_days):
        S = future_scatter(R, val_days)
        self.lam = min(LAMBDAS, key=lambda l: nll(self._run(rm, x, e, val_days, l)[0], S))
        return self

    @staticmethod
    def _run(rm, x, e, days, lam):
        F = ewma_path(np.einsum("ti,tj->tij", x, x), lam)[days]
        g = ewma_path((e**2).mean(1), lam)[days]
        fcov = F * np.outer(rm.fstd, rm.fstd)
        dv = np.column_stack([np.diagonal(F, axis1=1, axis2=2), g])
        return compose(rm.B, fcov, g[:, None] * rm.d), 0.5 * np.log(dv)

    def predict(self, rm, x, e, days):
        return self._run(rm, x, e, days, self.lam)

    def anchor(self, rm, x, e):
        """(T, 6) current log vol of each factor and of the residual."""
        return self._run(rm, x, e, np.arange(len(x)), self.lam)[1]


def har_inputs(x, e):
    """Trailing 5/20/60-day log realised vol of 5 factors + residual, plus signed MKT moves."""
    v = np.column_stack([x**2, (e**2).mean(1)])
    cols = []
    for w in (5, 20, 60):
        c = np.cumsum(np.vstack([np.zeros(v.shape[1]), v]), 0)
        r = np.full(v.shape, np.nan)
        r[w - 1:] = (c[w:] - c[:-w]) / w
        cols.append(0.5 * np.log(r + 1e-3))
    neg = ewma_path(np.minimum(x[:, 0], 0), 0.9)
    return np.column_stack(cols + [neg])


def realised_logvol(x, e, days, h=HORIZON):
    v = np.column_stack([x**2, (e**2).mean(1)])
    return np.stack([0.5 * np.log(v[t + 1:t + h + 1].mean(0) + 1e-3) for t in days])


def ridge(X, Y, alpha):
    mu, sd, my = X.mean(0), X.std(0) + 1e-8, Y.mean(0)
    Z = (X - mu) / sd
    W = np.linalg.solve(Z.T @ Z + alpha * len(Z) * np.eye(Z.shape[1]), Z.T @ (Y - my))
    return lambda Q: (Q - mu) / sd @ W + my


def ridge_cv(X, Y, Xv, Yv, alphas=(1e-3, 1e-2, 1e-1, 1.0)):
    fits = [ridge(X, Y, a) for a in alphas]
    return min(fits, key=lambda f: np.mean((f(Xv) - Yv) ** 2))


class FactorHAR:
    """Linear cross-block HAR forecast of log vols. The key non-neural control:
    same information set and factor structure as JEPA, regression instead of a latent.

    With an anchor (current EWMA log vol) it forecasts the change from today's level."""
    name = "Factor-HAR"

    def fit(self, rm, x, e, R, train_days, val_days, anchor=None):
        X, a = har_inputs(x, e), np.zeros((len(x), K + 1)) if anchor is None else anchor
        Y, Yv = (realised_logvol(x, e, d) - a[d] for d in (train_days, val_days))
        self.f = ridge_cv(X[train_days], Y, X[val_days], Yv)
        # convert log forecasts to variance forecasts (Jensen) using training data
        self.adj = 0.5 * np.log(np.mean(np.exp(2 * (Y - self.f(X[train_days]))), 0))
        return self

    def predict(self, rm, x, e, days, anchor=None):
        lv = self.f(har_inputs(x, e)[days]) + self.adj + (0 if anchor is None else anchor[days])
        C = ewma_path(np.einsum("ti,tj->tij", x, x), 0.97)[days]
        sd = np.sqrt(np.diagonal(C, axis1=1, axis2=2))
        C = 0.5 * C / (sd[:, :, None] * sd[:, None, :]) + 0.5 * rm.corr / np.sqrt(
            np.outer(np.diag(rm.corr), np.diag(rm.corr)))
        v = np.exp(lv[:, :K]) * rm.fstd
        return compose(rm.B, C * v[:, :, None] * v[:, None, :], np.exp(2 * lv[:, K:]) * rm.d), lv


def to_blocks(lv6):
    """(n, 6) factor+residual log vols -> (n, 4) block log vols."""
    return np.column_stack([lv6[:, :K][:, FACTOR_BLOCK == b].mean(1) for b in range(3)] + [lv6[:, K]])


assert FIRST_DAY >= 60
