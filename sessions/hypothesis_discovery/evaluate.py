"""The fixed test every candidate goes through, and the multiple-testing filters applied afterwards."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps

from qcore.stats import default_lags, fama_macbeth, ols_hac


def standardise(signal: pd.DataFrame) -> np.ndarray:
    """Cross-sectional ranks scaled to [-1, 1]; missing firms get 0."""
    ranks = signal.rank(axis=1)
    n = signal.notna().sum(axis=1)
    out = (ranks.sub((n + 1) / 2, axis=0)).div((n - 1).clip(lower=1) / 2, axis=0)
    return out.fillna(0.0).to_numpy()


def nw_t(series: np.ndarray, lags: int | None = None) -> float:
    """Newey-West t-statistic of a mean, without the regression machinery."""
    x = series[np.isfinite(series)]
    n = len(x)
    if n < 12:
        return float("nan")
    lags = default_lags(n) if lags is None else lags
    e = x - x.mean()
    var = e @ e + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) for k in range(1, lags + 1))
    return float(x.mean() / np.sqrt(var) * n) if var > 0 else float("nan")


@dataclass
class Laboratory:
    """Returns aligned with the accounting year that was public at the time.

    Year t is used from July t+1 to June t+2, so every number is at least six months old.
    """
    returns: np.ndarray           # months x firms, demeaned, 0 where missing
    has_return: np.ndarray
    year_row: np.ndarray          # row of the accounting table used in each month
    months: pd.PeriodIndex

    @classmethod
    def build(cls, returns: pd.DataFrame, years: pd.Index, first: str, last: str) -> "Laboratory":
        r = returns.loc[first:last]
        year = np.where(r.index.month >= 7, r.index.year - 1, r.index.year - 2)
        row = years.get_indexer(year)
        if (row < 0).any():
            raise ValueError("returns extend beyond the accounting years")
        values = r.sub(r.mean(axis=1), axis=0)
        return cls(values.fillna(0.0).to_numpy(), r.notna().to_numpy(), row, r.index)

    def shuffled(self, rng: np.random.Generator) -> "Laboratory":
        """Reassign return histories across firms, which breaks any link between signals and returns."""
        order = rng.permutation(self.returns.shape[1])
        return Laboratory(self.returns[:, order], self.has_return[:, order], self.year_row, self.months)

    def slopes(self, scores: np.ndarray) -> np.ndarray:
        """Monthly slope of returns on the standardised signal: a zero-cost portfolio return."""
        s = scores[self.year_row] * self.has_return
        count = np.maximum((s != 0).sum(axis=1, keepdims=True), 1)
        s = np.where(s != 0, s - s.sum(axis=1, keepdims=True) / count, 0.0)
        square = (s ** 2).sum(axis=1)
        out = np.full(len(s), np.nan)
        ok = square > 0
        out[ok] = (s * self.returns).sum(axis=1)[ok] / square[ok]
        return out

    def t_stat(self, scores: np.ndarray) -> float:
        return nw_t(self.slopes(scores))


# --- multiple testing -----------------------------------------------------------------------------

def adjust(t: pd.Series, prior_odds: float = 4.0) -> pd.DataFrame:
    """p-values after Bonferroni, Holm and Benjamini-Hochberg-Yekutieli, and a Bayesianised p-value.

    The last uses Harvey's minimum Bayes factor exp(-t^2 / 2) with ``prior_odds`` to one against the signal.
    """
    p = pd.Series(2 * sps.norm.sf(t.abs()), t.index)
    n = len(p)
    order = p.sort_values().index
    ranked = p[order].to_numpy()
    k = np.arange(1, n + 1)
    holm = np.minimum(np.maximum.accumulate((n - k + 1) * ranked), 1)
    c = (1 / k).sum()
    bhy = np.minimum(np.minimum.accumulate((ranked * n * c / k)[::-1])[::-1], 1)
    bayes = np.exp(-t ** 2 / 2) * prior_odds
    return pd.DataFrame({"p": p, "Bonferroni": np.minimum(p * n, 1), "Holm": pd.Series(holm, order),
                         "BHY": pd.Series(bhy, order), "Bayes": bayes / (1 + bayes)}).loc[t.index]


def distinct(scores: dict[str, np.ndarray], t: pd.Series, limit: float = 0.7) -> list[str]:
    """Greedy pick by |t|, skipping signals whose correlation with a chosen one exceeds ``limit``."""
    chosen: list[str] = []
    for name in t.abs().sort_values(ascending=False).index:
        if all(abs(correlation(scores[name], scores[other])) <= limit for other in chosen):
            chosen.append(name)
    return chosen


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Pooled correlation of two standardised signals over firm-years where both exist."""
    both = (a != 0) & (b != 0)
    if both.sum() < 100:
        return 0.0
    return float(np.corrcoef(a[both], b[both])[0, 1])


def horse_race(lab: Laboratory, scores: np.ndarray, known: dict[str, np.ndarray]) -> float:
    """Slope t-statistic of a signal next to known characteristics."""
    frames = {"signal": scores, **known}
    index = pd.MultiIndex.from_product([lab.months, range(scores.shape[1])])
    panel = pd.DataFrame({k: v[lab.year_row].ravel() for k, v in frames.items()}, index)
    panel["ret"] = np.where(lab.has_return, lab.returns, np.nan).ravel()
    joint, _ = fama_macbeth(panel, "ret", ["signal", *known])
    return float(joint.loc["signal", "tstat"])


def spanning_alpha(lab: Laboratory, scores: np.ndarray, factors: pd.DataFrame) -> tuple[float, float]:
    """Monthly alpha (%) of the signal's zero-cost portfolio against ``factors``, and its t-statistic."""
    port = pd.Series(lab.slopes(scores), lab.months)
    reg = ols_hac(port, factors.reindex(lab.months))
    return 100 * reg.params["const"], reg.tstats["const"]
