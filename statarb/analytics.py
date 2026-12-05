"""Performance analytics and Lo-MacKinlay (1990) contrarian profit decomposition.

Lo-MacKinlay contrarian portfolio at lag k:
    w_it = -(1/N) (R_{i,t-k} - R_{m,t-k}),   R_m = equal-weight market return.
Its expected profit decomposes exactly into
    E[pi(k)] = C_k - O_k - sigma^2(mu)
with
    C_k = (1/N^2) [1' Gamma_k 1 - tr(Gamma_k)]   cross-serial (lead-lag) term
    O_k = ((N-1)/N^2) tr(Gamma_k)                own-autocovariance term
    sigma^2(mu) = (1/N) sum_i (mu_i - mu_m)^2    dispersion of mean returns
where Gamma_k = E[(R_{t-k} - mu)(R_t - mu)'] is the lag-k autocovariance matrix.
Reversal (negative own-autocovariance) makes -O_k positive. Positive
cross-autocorrelation (lead-lag) makes C_k positive. Dispersion in mean
returns always works against a contrarian.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def perf_stats(r: pd.Series, periods: int = TRADING_DAYS) -> dict:
    r = r.dropna()
    if len(r) == 0:
        return {}
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    ann_ret = r.mean() * periods
    ann_vol = r.std() * np.sqrt(periods)
    downside = r[r < 0].std() * np.sqrt(periods)
    return {
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": ann_ret / ann_vol if ann_vol > 0 else np.nan,
        "sortino": ann_ret / downside if downside > 0 else np.nan,
        "max_drawdown": dd.min(),
        "calmar": ann_ret / -dd.min() if dd.min() < 0 else np.nan,
        "hit_rate": (r > 0).mean(),
        "skew": r.skew(),
        "kurtosis": r.kurt(),
        "worst_day": r.min(),
        "n_days": len(r),
    }


def stats_table(returns: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({c: perf_stats(returns[c]) for c in returns.columns})


def yearly_returns(r: pd.Series) -> pd.Series:
    return r.groupby(r.index.year).apply(lambda x: (1 + x).prod() - 1)


def lo_mackinlay(returns: pd.DataFrame, lag: int = 1) -> dict:
    """Decompose expected contrarian profit; also report the realised average."""
    R = returns.dropna(axis=1, how="any").to_numpy()
    T, N = R.shape
    mu = R.mean(0)
    Rc = R - mu
    gamma = Rc[:-lag].T @ Rc[lag:] / (T - lag)          # Gamma_k[i, j] = cov(R_i,t-k, R_j,t)
    one = np.ones(N)
    C = (one @ gamma @ one - np.trace(gamma)) / N ** 2
    O = (N - 1) / N ** 2 * np.trace(gamma)
    disp = ((mu - mu.mean()) ** 2).mean()
    expected = C - O - disp

    Rm = R.mean(1)
    w = -(R[:-lag] - Rm[:-lag, None]) / N
    realised = (w * R[lag:]).sum(1).mean()
    return {"lag": lag, "N": N, "cross_serial_C": C, "own_autocov_minus_O": -O,
            "mean_dispersion_minus": -disp, "expected_profit": expected,
            "realised_mean_profit": realised}


def leg_attribution(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """Annualised gross P&L of the long and short legs of the executed book."""
    R = returns.reindex_like(weights).shift(-1).fillna(0)
    pnl = weights * R
    long_leg = pnl.where(weights > 0, 0).sum(1)
    short_leg = pnl.where(weights < 0, 0).sum(1)
    return pd.Series({"long_leg_ann": long_leg.mean() * TRADING_DAYS,
                      "short_leg_ann": short_leg.mean() * TRADING_DAYS})
