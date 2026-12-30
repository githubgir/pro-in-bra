"""Portfolio construction and performance analytics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import nw_mean, ols_hac


def quantile_weights(signal: pd.DataFrame, q: float = 0.2, weight: pd.DataFrame | None = None,
                     min_names: int = 10) -> pd.DataFrame:
    """Dollar-neutral long top-q / short bottom-q weights per row (each leg sums to 1)."""
    ranks = signal.rank(axis=1, pct=True, method="first")
    base = weight.reindex_like(signal) if weight is not None else signal.notna().astype(float)
    base = base.where(signal.notna())
    long, short = base.where(ranks > 1 - q), base.where(ranks <= q)
    out = (long.div(long.sum(axis=1), axis=0).fillna(0.0)
           - short.div(short.sum(axis=1), axis=0).fillna(0.0))
    return out.where(signal.notna().sum(axis=1) >= min_names, axis=0)


def backtest(weights: pd.DataFrame, fwd_returns: pd.DataFrame, cost_bps: float = 0.0) -> pd.DataFrame:
    """P&L of ``weights`` held over the period whose return sits on the same row.

    Costs are charged on one-way traded notional measured against drifted prior weights.
    """
    weights = weights.dropna(how="all")
    rets = fwd_returns.reindex(index=weights.index, columns=weights.columns).fillna(0.0)
    w = weights.fillna(0.0)
    drifted = (w * (1 + rets)).shift(1).fillna(0.0)
    turnover = (w - drifted).abs().sum(axis=1)
    gross = (w * rets).sum(axis=1)
    return pd.DataFrame({"gross": gross, "turnover": turnover,
                         "net": gross - turnover * cost_bps / 1e4})


def vol_target(returns: pd.Series, exposure: pd.Series, target: float, periods: int,
               halflife: int, cap: float = 2.0) -> pd.Series:
    """Scale an ex-ante exposure to a volatility target using only past realised returns."""
    vol = returns.ewm(halflife=halflife, min_periods=halflife).std().shift(1) * np.sqrt(periods)
    return (exposure * target / vol).clip(-cap, cap)


def drawdown(returns: pd.Series) -> pd.Series:
    wealth = (1 + returns.fillna(0)).cumprod()
    return wealth / wealth.cummax().clip(lower=1.0) - 1


def performance(returns: pd.Series, periods: int) -> pd.Series:
    r = returns.dropna()
    vol = r.std() * np.sqrt(periods)
    return pd.Series({
        "ann_return": r.mean() * periods,
        "ann_vol": vol,
        "sharpe": r.mean() * periods / vol if vol > 0 else np.nan,
        "t_stat_nw": nw_mean(r)[1],
        "max_drawdown": drawdown(r).min(),
        "hit_rate": (r > 0).mean(),
        "skew": r.skew(),
        "n_periods": float(len(r)),
    })


def factor_alpha(returns: pd.Series, factors: pd.DataFrame, periods: int) -> pd.Series:
    """Annualised alpha, its t-stat and factor loadings."""
    reg = ols_hac(returns, factors.reindex(returns.index))
    return pd.concat([pd.Series({"alpha_ann": reg.params["const"] * periods,
                                 "alpha_t": reg.tstats["const"], "r2": reg.r2}),
                      reg.params.drop("const").add_prefix("beta_")])
