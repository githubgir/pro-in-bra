"""The SeenIt operator: forecast from what followed the most similar past states.

Equation numbers refer to the 28 October 2025 draft.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Config:
    window: int = 36        # length of the trailing history a theme is standardised against
    skip: int = 12          # most recent months left out of that history
    active_share: float = 25 / 162  # share of themes kept each month (25 of 162 in the paper)
    peers: int = 25         # similar months averaged
    min_gap: int = 60       # peers must be at least this many months old
    min_history: int = 120  # candidate months required before a forecast is made


def abnormal(x: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Z-score of each column against itself plus its trailing window, skipping recent months."""
    past = x.shift(cfg.skip + 1)
    n = cfg.window + 1
    total = past.rolling(cfg.window).sum() + x
    square = (past ** 2).rolling(cfg.window).sum() + x ** 2
    var = (square / n - (total / n) ** 2).clip(lower=0) * n / (n - 1)
    return (x - total / n) / np.sqrt(var).where(var > 1e-18)


def state_vectors(themes: pd.DataFrame, tone: pd.DataFrame | None, cfg: Config) -> pd.DataFrame:
    """Sparse signed state: top abnormal themes, alone and interacted with abnormal tone (Section 2.2)."""
    z = abnormal(themes, cfg)
    z = z[z.notna().sum(axis=1) > 0.5 * z.shape[1]]
    z = z.sub(z.mean(axis=1), axis=0).div(z.std(axis=1), axis=0).fillna(-np.inf)
    keep = max(1, round(cfg.active_share * z.shape[1]))
    active = z.where(z.rank(axis=1, ascending=False, method="first") <= keep, 0.0).replace(-np.inf, 0.0)
    blocks = {"level": active}
    if tone is not None:
        tone_z = abnormal(tone, cfg).reindex(active.index)
        for name in tone_z:
            blocks[name] = active.mul(tone_z[name], axis=0)
    return pd.concat(blocks, axis=1).dropna()


def similarity(states: pd.DataFrame) -> pd.DataFrame:
    """Cosine similarity between every pair of months (eq. 2)."""
    v = states.to_numpy(float)
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    unit = v / np.where(norm > 0, norm, 1)
    return pd.DataFrame(unit @ unit.T, states.index, states.index)


def seen_it(sim: pd.DataFrame, outcome: pd.Series, cfg: Config, placebo_shift: int = 0) -> pd.DataFrame:
    """Mean, dispersion and familiarity of the outcome in the month after each peer state (eq. 3).

    ``outcome`` is dated by the month it is realised. ``placebo_shift`` moves each peer back in time,
    which keeps its distance but destroys its similarity (Section 3.1).
    """
    dates = sim.index
    after = outcome.shift(-1).reindex(dates)       # outcome in the month after each candidate state
    if placebo_shift:
        after = outcome.shift(placebo_shift - 1).reindex(dates)
    values, matrix = after.to_numpy(float), sim.to_numpy()
    rows = np.full((len(dates), 4), np.nan)
    for t in range(cfg.min_gap, len(dates)):
        last = t - cfg.min_gap + 1                 # candidates are rows 0..t - min_gap
        usable = np.flatnonzero(np.isfinite(values[:last]))
        if len(usable) < cfg.min_history:
            continue
        order = usable[np.argsort(-matrix[t, usable], kind="stable")[: cfg.peers]]
        rows[t] = (values[order].mean(), values[order].std(ddof=1), matrix[t, order].mean(),
                   (t - order).mean())
    return pd.DataFrame(rows, dates, ["mean", "risk", "familiarity", "elapsed"])


def smooth(series: pd.Series, months: int = 12) -> pd.Series:
    """Trailing average, reflecting slow price adjustment (eq. 4)."""
    return series.rolling(months).mean()


def expanding_forecast(target: pd.Series, predictor: pd.Series, start: str, min_train: int = 120
                       ) -> pd.DataFrame:
    """Welch-Goyal recursive forecasts of ``target`` (month t+1, indexed at t) and its past mean."""
    data = pd.concat([target.rename("y"), predictor.rename("x")], axis=1).dropna()
    y, x = data["y"].to_numpy(), data["x"].to_numpy()
    n = np.arange(1, len(data) + 1)
    sx, sy, sxx, sxy = x.cumsum(), y.cumsum(), (x * x).cumsum(), (x * y).cumsum()
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (n * sxy - sx * sy) / (n * sxx - sx ** 2)
    icept = (sy - slope * sx) / n
    # At month t the newest known target is y[t-1], realised in month t.
    model = pd.Series(np.r_[np.nan, icept[:-1]] + np.r_[np.nan, slope[:-1]] * x, data.index)
    bench = pd.Series(np.r_[np.nan, (sy / n)[:-1]], data.index)
    out = pd.DataFrame({"actual": y, "model": model, "mean": bench}, index=data.index).iloc[min_train:]
    return out[out.index >= start]


def theme_importance(themes: pd.DataFrame, tone: pd.DataFrame | None, returns: pd.Series, cfg: Config,
                     smooth_months: int = 12) -> pd.Series:
    """Fall in predictive R2 when each theme is left out of the state space (Section 3.4)."""
    target = returns.shift(-1)

    def r2(columns) -> float:
        signal = seen_it(similarity(state_vectors(themes[columns], tone, cfg)), returns, cfg)["mean"]
        signal = smooth(signal, smooth_months)
        return pd.concat([signal, target], axis=1).dropna().corr().iloc[0, 1] ** 2

    full = r2(list(themes))
    return pd.Series({c: full - r2([k for k in themes if k != c]) for c in themes}).sort_values(ascending=False)
