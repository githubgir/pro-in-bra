"""Return decomposition, signed residual measures and the ASRES signal.

Equation numbers follow Baldi-Lanfranchi, Collin-Dufresne and Daniel, "Asymmetric Reversals".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qcore.stats import wls_beta

LAGS = 252
COMPONENTS = ("res_pos", "res_neg", "sys")


# --- characteristics ------------------------------------------------------------------------------

def rank_standardise(x: pd.DataFrame) -> pd.DataFrame:
    """Centred ranks, missing set to zero, scaled to unit average absolute value (eqs. 1-2)."""
    ranks = x.rank(axis=1)
    ranks = ranks.div(x.notna().sum(axis=1) + 1, axis=0) - 0.5
    ranks = ranks.fillna(0.0)
    return ranks.div(ranks.abs().mean(axis=1).replace(0, np.nan), axis=0).fillna(0.0)


def characteristics(adj: pd.DataFrame, close: pd.DataFrame, volume: pd.DataFrame, market: pd.Series
                    ) -> dict[str, pd.DataFrame]:
    """Price and volume characteristics known at each month-end (no accounting data)."""
    ret = adj.pct_change(fill_method=None)
    dollar = (close * volume).replace(0, np.nan)
    mkt_var = market.rolling(252).var()
    log_adj = np.log(adj)
    daily = {
        "beta": ret.rolling(252, min_periods=200).cov(market).div(mkt_var, axis=0),
        "vol_1m": ret.rolling(21, min_periods=15).std(),
        "vol_12m": ret.rolling(252, min_periods=200).std(),
        "size_proxy": np.log(dollar.rolling(63, min_periods=40).median()),
        "price": np.log(close),
        "mom_12_2": log_adj.shift(21) - log_adj.shift(252),
        "mom_6_2": log_adj.shift(21) - log_adj.shift(126),
        "mom_12_7": log_adj.shift(126) - log_adj.shift(252),
        "reversal_1m": log_adj - log_adj.shift(21),
        "reversal_36_13": log_adj.shift(252) - log_adj.shift(756),
        "high_52w": log_adj - np.log(adj.rolling(252, min_periods=200).max()),
        "max_1m": ret.rolling(21, min_periods=15).max(),
        "illiquidity": (ret.abs() / dollar).rolling(63, min_periods=40).mean(),
        "volume_trend": np.log(dollar.rolling(21, min_periods=15).mean() / dollar.rolling(252, min_periods=200).mean()),
        "same_month_last_year": log_adj.shift(231) - log_adj.shift(252),
        "skew_3m": ret.rolling(63, min_periods=40).skew(),
    }
    month_ends = last_days(adj.index)
    return {name: frame.loc[month_ends].replace([np.inf, -np.inf], np.nan) for name, frame in daily.items()}


def last_days(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each complete month."""
    s = pd.Series(calendar, calendar)
    ends = pd.DatetimeIndex(s.groupby(calendar.to_period("M")).last())
    whole = ends[-1] == (ends[-1] + pd.offsets.BMonthEnd(0))
    return ends if whole else ends[:-1]


def industry_dummies(members: pd.DataFrame, min_firms: int = 8) -> pd.DataFrame:
    """Sub-industries with enough firms get a dummy; the rest share their sector's."""
    size = members.groupby("industry")["ticker"].transform("size")
    group = members["industry"].where(size >= min_firms, members["sector"] + " (other)")
    return pd.get_dummies(group.set_axis(members["ticker"]), dtype=float)


# --- decomposition --------------------------------------------------------------------------------

@dataclass
class Decomposition:
    residual: pd.DataFrame       # raw epsilon (eq. 3)
    shock: pd.DataFrame          # epsilon with earnings windows set to zero (eq. 5)
    systematic: pd.DataFrame     # r - shock (eq. 6)
    r2: pd.Series                # weighted cross-sectional R2 each day


def decompose(ret: pd.DataFrame, chars: dict[str, pd.DataFrame], industries: pd.DataFrame, cap: pd.DataFrame,
              earnings: pd.DataFrame) -> Decomposition:
    """Daily WLS of returns on industries and characteristics from the previous month-end."""
    ends = next(iter(chars.values())).index
    x = np.stack([rank_standardise(c).to_numpy() for c in chars.values()], axis=2)
    dummies = industries.loc[ret.columns].to_numpy()
    values = ret.to_numpy()
    eps = np.full(values.shape, np.nan)
    r2 = np.full(len(ret), np.nan)
    month = ends.searchsorted(ret.index, side="left") - 1       # month-end strictly before the day
    weight = cap.loc[ends].to_numpy()
    for t in np.flatnonzero(month >= 0):
        w = weight[month[t]]
        ok = np.isfinite(values[t]) & (w > 0)
        if ok.sum() < 100:
            continue
        z = np.column_stack([dummies[ok], x[month[t]][ok]])
        y, wt = values[t, ok], np.minimum(w[ok], np.quantile(w[ok], 0.8))
        fit = z @ wls_beta(y, z, wt)
        eps[t, ok] = y - fit
        mean = np.average(y, weights=wt)
        r2[t] = 1 - (wt * (y - fit) ** 2).sum() / (wt * (y - mean) ** 2).sum()
    residual = pd.DataFrame(eps, ret.index, ret.columns)
    window = earnings.rolling(3, center=True, min_periods=1).max().astype(bool)
    shock = residual.mask(window & residual.notna(), 0.0)
    return Decomposition(residual, shock, ret - shock, pd.Series(r2, ret.index))


# --- monthly measures -----------------------------------------------------------------------------

def monthly_measures(d: Decomposition, ret: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """RES, SYS, RES+/-, IVOL and concentration per month, leaving out its last trading day (eqs. 10-18)."""
    ends = last_days(ret.index)
    keep = (ret.index <= ends[-1]) & ~ret.index.isin(ends)
    key = ret.index[keep].to_period("M")

    def add(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame[keep].groupby(key).sum(min_count=10)
        out.index = ends[pd.PeriodIndex(ends, freq="M").searchsorted(out.index)]
        return out

    pos, neg = d.shock.clip(lower=0), d.shock.clip(upper=0)
    out = {"RES": add(d.shock), "SYS": add(d.systematic), "RET": add(ret), "RES+": add(pos), "RES-": add(neg)}
    ivol = d.residual[keep].groupby(key).std()
    ivol.index = out["RES"].index
    out["IVOL"] = ivol.where(out["RES"].notna())
    out["CONC+"] = (np.sqrt(add(pos ** 2)) / out["RES+"].replace(0, np.nan)).fillna(0.0).where(out["RES"].notna())
    out["CONC-"] = (np.sqrt(add(neg ** 2)) / out["RES-"].replace(0, np.nan)).fillna(0.0).where(out["RES"].notna())
    return out


# --- daily impulse responses ----------------------------------------------------------------------

def spline_basis(lags: int = LAGS) -> np.ndarray:
    """``lags`` x 27 tent functions: knots daily for a week, weekly for a quarter, then about monthly."""
    knots = np.r_[1:6, np.arange(10, 66, 5), np.linspace(65, lags, 11)[1:]]
    tau = np.arange(1, lags + 1)
    return np.column_stack([np.interp(tau, knots, row) for row in np.eye(len(knots))])


def project(d: Decomposition, t: int, basis: np.ndarray, arrays: tuple[np.ndarray, ...]) -> np.ndarray:
    """N x 81 spline-projected lags known before day ``t`` (eq. 23). Lag 1 is row t-1."""
    return np.column_stack([(basis.T @ a[t - LAGS:t][::-1]).T for a in arrays])


def lag_arrays(d: Decomposition) -> tuple[np.ndarray, ...]:
    shock, systematic = d.shock.fillna(0.0).to_numpy(), d.systematic.fillna(0.0).to_numpy()
    return np.maximum(shock, 0), np.minimum(shock, 0), systematic


def spline_regressions(d: Decomposition, target: pd.DataFrame, cap: pd.DataFrame, basis: np.ndarray,
                       step: int = 1) -> pd.DataFrame:
    """Daily cross-sectional regressions of ``target`` (dated at its first day) on projected lags (eq. 24)."""
    arrays, y_all = lag_arrays(d), target.to_numpy()
    seen = d.shock.notna().rolling(LAGS).sum().shift(1).to_numpy() >= 0.9 * LAGS
    weight = cap.shift(1).to_numpy()
    rows = {}
    for t in range(LAGS, len(target), step):
        ok = seen[t] & np.isfinite(y_all[t]) & (weight[t] > 0)
        if ok.sum() < 200:
            continue
        g = project(d, t, basis, arrays)[ok]
        w = np.minimum(weight[t, ok], np.quantile(weight[t, ok], 0.8))
        rows[target.index[t]] = wls_beta(y_all[t, ok], np.column_stack([np.ones(ok.sum()), g]), w)[1:]
    names = pd.MultiIndex.from_product([COMPONENTS, range(basis.shape[1])])
    return pd.DataFrame(rows, index=names).T


def impulse_response(gamma: pd.DataFrame, basis: np.ndarray, component: str, horizon: int = LAGS) -> pd.DataFrame:
    """Compounded path after a 1% signed shock (eq. 20), averaged over start dates, with 95% bands."""
    sign = -1.0 if component == "res_neg" else 1.0
    lam = gamma[component].to_numpy() @ basis.T                 # dates x lags
    starts = len(lam) - horizon
    paths = np.empty((starts, horizon))
    for s in range(starts):
        lag = np.arange(horizon)
        # The start day is row s-1, so its lag-h return is on row s+h-1.
        paths[s] = (1 + sign * 0.01) * np.cumprod(1 + sign * 0.01 * lam[s + lag, lag]) - 1
    mean = paths.mean(axis=0)
    dev, lags = paths - mean, horizon
    var = (dev ** 2).mean(axis=0)
    for k in range(1, lags + 1):                                # overlapping paths: Newey-West to the horizon
        var += 2 * (1 - k / (lags + 1)) * (dev[k:] * dev[:-k]).sum(axis=0) / starts
    half = 1.96 * np.sqrt(np.maximum(var, 0) / starts)
    return pd.DataFrame({"mean": mean, "low": mean - half, "high": mean + half}, index=np.arange(1, horizon + 1))


def asres(d: Decomposition, ret: pd.DataFrame, cap: pd.DataFrame, long_lag_weights: tuple[float, ...] = (0.40, 0.0),
          hold: int = 21, burn_in: int = 504, step: int = 1) -> dict[float, pd.DataFrame]:
    """Out-of-sample residual-return forecast at each month-end (eqs. 25-28); higher means buy.

    One score per weight on lags beyond the first 21 admissible ones: 0.40 is the paper's, 0 is reversal only.

    A holding period starts the day after the month-end. Lag 1 (the month-end itself) is skipped, both when
    fitting and when scoring, and a fitted slope is used only once its 21-day return is fully observed.
    """
    basis = spline_basis()
    basis[0] = 0.0                                              # drop lag 1
    forward = np.log1p(ret).rolling(hold).sum().shift(-(hold - 1))
    gamma = spline_regressions(d, np.expm1(forward), cap, basis, step)
    expanding = gamma.expanding().mean()
    calendar, arrays = ret.index, lag_arrays(d)
    first = gamma.index[0]
    short = basis.copy()
    short[22:] = 0.0                                            # lags 2 to 22
    seen = d.shock.notna().rolling(LAGS).sum().to_numpy() >= 0.9 * LAGS
    out = {weight: {} for weight in long_lag_weights}
    for end in last_days(calendar):
        t = calendar.get_loc(end) + 1                           # first holding day
        last_fit = t - hold - 1                                 # its return window closes before the month-end
        if last_fit < 0 or (calendar[last_fit] - first).days < burn_in * 365 / 252:
            continue
        coef = expanding.loc[: calendar[last_fit]].iloc[-1]
        near = full = np.zeros(ret.shape[1])
        for name, a in zip(COMPONENTS[:2], arrays):
            lagged = a[t - LAGS:t][::-1]
            c = coef[name].to_numpy()
            near, full = near + lagged.T @ (short @ c), full + lagged.T @ (basis @ c)
        for weight in long_lag_weights:
            out[weight][end] = np.where(seen[t - 1], near + weight * (full - near), np.nan)
    return {weight: pd.DataFrame(scores, index=ret.columns).T for weight, scores in out.items()}
