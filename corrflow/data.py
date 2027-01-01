"""Rolling correlation matrices labelled with a market regime and performance score."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

STRESSED, NORMAL, RALLY = 0, 1, 2
REGIMES = {STRESSED: "stressed", NORMAL: "normal", RALLY: "rally"}


@dataclass
class CorrelationDataset:
    corr: np.ndarray  # (n, p, p)
    regime: np.ndarray  # (n,) int, see REGIMES
    score: np.ndarray  # (n,) Sharpe ratio of the equal-weight portfolio in the window
    start: pd.DatetimeIndex  # first return date of each window
    end: pd.DatetimeIndex  # last return date of each window

    def __len__(self) -> int:
        return len(self.corr)

    def __getitem__(self, mask) -> CorrelationDataset:
        return CorrelationDataset(
            self.corr[mask], self.regime[mask], self.score[mask], self.start[mask], self.end[mask]
        )

    def between(self, first=None, last=None) -> CorrelationDataset:
        """Windows lying entirely inside [first, last], so splits never share returns."""
        keep = np.ones(len(self), dtype=bool)
        if first is not None:
            keep &= self.start >= pd.Timestamp(first)
        if last is not None:
            keep &= self.end <= pd.Timestamp(last)
        return self[keep]


def rolling_correlations(
    returns: pd.DataFrame,
    window: int = 252,
    stride: int = 5,
    n_assets: int | None = None,
    subsets_per_window: int = 1,
    thresholds: tuple[float, float] = (-0.5, 2.0),
    periods_per_year: int = 252,
    seed: int = 0,
) -> CorrelationDataset:
    """Correlation matrices of rolling windows of `returns` (dates x assets).

    The score is the annualised Sharpe ratio (zero risk-free rate) of the
    equal-weight portfolio of the same assets over the same window. Windows below
    thresholds[0] are stressed, above thresholds[1] rally, otherwise normal.

    With `n_assets`, each window yields `subsets_per_window` random asset subsets.
    Assets with a missing or constant return history in a window are not eligible.
    """
    size = n_assets or returns.shape[1]
    if not 2 <= size <= returns.shape[1]:
        raise ValueError(f"cannot take {size} assets from {returns.shape[1]} columns")
    if window <= size:
        raise ValueError("window must exceed the number of assets for full-rank matrices")
    rng = np.random.default_rng(seed)
    values = returns.to_numpy(dtype=float)
    corr, score, start, end = [], [], [], []
    for stop in range(window, len(values) + 1, stride):
        w = values[stop - window : stop]
        eligible = np.flatnonzero(np.isfinite(w).all(0) & (np.ptp(w, axis=0) > 0))
        if len(eligible) < size:
            continue
        for _ in range(subsets_per_window if n_assets else 1):
            cols = np.sort(rng.choice(eligible, size, replace=False))
            r = w[:, cols]
            port = r.mean(1)
            corr.append(np.corrcoef(r, rowvar=False))
            score.append(port.mean() / port.std(ddof=1) * periods_per_year**0.5)
            start.append(returns.index[stop - window])
            end.append(returns.index[stop - 1])
    if not corr:
        raise ValueError("no window has enough assets with complete returns")
    score = np.array(score)
    return CorrelationDataset(
        corr=np.stack(corr),
        regime=np.digitize(score, thresholds),
        score=score,
        start=pd.DatetimeIndex(start),
        end=pd.DatetimeIndex(end),
    )


def simulate_returns(
    n_days: int = 2520, n_assets: int = 20, n_sectors: int = 4, seed: int = 0
) -> pd.DataFrame:
    """Market + sector factor returns with a persistent calm/crisis volatility state.

    A crisis raises market volatility and lowers drift, so correlations rise when
    performance is poor. For tests and offline demos.
    """
    rng = np.random.default_rng(seed)
    beta = rng.uniform(0.6, 1.4, n_assets)
    sector = np.arange(n_assets) % n_sectors
    crisis = np.zeros(n_days, dtype=bool)
    for t in range(1, n_days):
        crisis[t] = rng.random() < (0.995 if crisis[t - 1] else 0.003)
    market = np.where(crisis, -0.0010, 0.0008) + np.where(crisis, 0.02, 0.007) * rng.standard_normal(
        n_days
    )
    sectors = 0.006 * rng.standard_normal((n_days, n_sectors))
    noise = 0.012 * rng.standard_normal((n_days, n_assets))
    return pd.DataFrame(
        market[:, None] * beta + sectors[:, sector] + noise,
        index=pd.bdate_range("2010-01-01", periods=n_days),
        columns=[f"A{i:02d}" for i in range(n_assets)],
    )
