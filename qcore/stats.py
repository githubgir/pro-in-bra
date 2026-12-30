"""Inference used across the sessions: HAC, Driscoll-Kraay, Fama-MacBeth, out-of-sample R2."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps


def _hac_meat(scores: np.ndarray, lags: int) -> np.ndarray:
    """Bartlett-kernel long-run covariance (sum form) of a T x K score matrix."""
    meat = scores.T @ scores
    for lag in range(1, min(lags, len(scores) - 1) + 1):
        gamma = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / (lags + 1)) * (gamma + gamma.T)
    return meat


def default_lags(n_obs: int) -> int:
    return int(np.floor(4 * (n_obs / 100) ** (2 / 9)))


@dataclass
class Regression:
    params: pd.Series
    se: pd.Series
    r2: float
    nobs: int

    @property
    def tstats(self) -> pd.Series:
        return self.params / self.se

    @property
    def pvalues(self) -> pd.Series:
        return pd.Series(2 * sps.norm.sf(self.tstats.abs()), index=self.params.index)


def _design(x: pd.DataFrame | pd.Series, const: bool) -> pd.DataFrame:
    x = x.to_frame() if isinstance(x, pd.Series) else x.copy()
    if const:
        x.insert(0, "const", 1.0)
    return x.astype(float)


def _fit(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    bread = np.linalg.pinv(x.T @ x)
    beta = bread @ x.T @ y
    resid = y - x @ beta
    r2 = 1 - resid @ resid / ((y - y.mean()) ** 2).sum()
    return beta, resid, bread, float(r2)


def ols_hac(y: pd.Series, x: pd.DataFrame | pd.Series, lags: int | None = None,
            const: bool = True) -> Regression:
    """Time-series OLS with Newey-West standard errors. Rows must be in time order."""
    x = _design(x, const)
    data = pd.concat([y.rename("__y").astype(float), x], axis=1).dropna()
    yv, xv = data["__y"].to_numpy(), data[x.columns].to_numpy()
    beta, resid, bread, r2 = _fit(yv, xv)
    lags = default_lags(len(yv)) if lags is None else lags
    cov = bread @ _hac_meat(xv * resid[:, None], lags) @ bread
    return Regression(pd.Series(beta, x.columns), pd.Series(np.sqrt(np.diag(cov)), x.columns),
                      r2, len(yv))


def ols_driscoll_kraay(y: pd.Series, x: pd.DataFrame | pd.Series, time: pd.Series,
                       lags: int | None = None, const: bool = True) -> Regression:
    """Pooled panel OLS with Driscoll-Kraay (1998) errors: robust to cross-sectional dependence.

    All inputs share one row index; ``time`` labels the period of each row.
    """
    x = _design(x, const)
    data = pd.concat([y.rename("__y").astype(float), x, time.rename("__t")], axis=1).dropna()
    data = data.sort_values("__t", kind="stable")
    yv, xv = data["__y"].to_numpy(), data[x.columns].to_numpy()
    beta, resid, bread, r2 = _fit(yv, xv)
    by_time = pd.DataFrame(xv * resid[:, None]).groupby(data["__t"].to_numpy()).sum().to_numpy()
    lags = default_lags(len(by_time)) if lags is None else lags
    cov = bread @ _hac_meat(by_time, lags) @ bread
    return Regression(pd.Series(beta, x.columns), pd.Series(np.sqrt(np.diag(cov)), x.columns),
                      r2, len(yv))


def nw_mean(series: pd.Series, lags: int | None = None) -> tuple[float, float]:
    """Mean and Newey-West t-statistic of a time series."""
    values = pd.Series(series).dropna()
    if len(values) < 3:
        return float("nan"), float("nan")
    reg = ols_hac(values, pd.DataFrame(index=values.index), lags)
    return float(reg.params["const"]), float(reg.tstats["const"])


def wls_beta(y: np.ndarray, x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Minimum-norm weighted least squares, safe when dummies make ``x`` rank deficient."""
    root = np.sqrt(w)[:, None]
    return np.linalg.lstsq(x * root, y * root[:, 0], rcond=None)[0]


def fama_macbeth(panel: pd.DataFrame, y: str, xs: list[str], weight: str | None = None,
                 lags: int | None = None, min_obs: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cross-sectional regressions by the first index level (time).

    Returns (summary with mean slope and Newey-West t, the per-period slopes).
    """
    cols = [y, *xs] + ([weight] if weight else [])
    slopes = {}
    for period, frame in panel[cols].dropna().groupby(level=0):
        if len(frame) < max(min_obs, len(xs) + 2):
            continue
        design = np.column_stack([np.ones(len(frame)), frame[xs].to_numpy(float)])
        w = frame[weight].to_numpy(float) if weight else np.ones(len(frame))
        slopes[period] = wls_beta(frame[y].to_numpy(float), design, w)
    table = pd.DataFrame(slopes, index=["const", *xs]).T
    rows = {col: nw_mean(table[col], lags) for col in table}
    return pd.DataFrame(rows, index=["coef", "tstat"]).T, table


def oos_r2(actual: pd.Series, model: pd.Series, benchmark: pd.Series) -> float:
    """Welch-Goyal / Campbell-Thompson out-of-sample R2 against ``benchmark`` forecasts."""
    data = pd.concat([actual, model, benchmark], axis=1).dropna().to_numpy(float)
    return float(1 - ((data[:, 0] - data[:, 1]) ** 2).sum() / ((data[:, 0] - data[:, 2]) ** 2).sum())


def clark_west(actual: pd.Series, model: pd.Series, benchmark: pd.Series,
               lags: int | None = None) -> float:
    """Clark-West (2007) t-statistic for nested forecasts; one-sided 5% critical value 1.645."""
    d = pd.concat([actual, model, benchmark], axis=1).dropna()
    a, m, b = (d.iloc[:, i] for i in range(3))
    return nw_mean((a - b) ** 2 - ((a - m) ** 2 - (b - m) ** 2), lags)[1]
