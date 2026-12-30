"""Offline text predictors: a word list and walk-forward ridge regressions on transcript terms."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import Ridge

from .data import VECTORISER

# Written for this project; not the Loughran-McDonald dictionary.
POSITIVE = """strong stronger strength record exceeded exceed outperformed outperform growth accelerate accelerated
accelerating momentum robust improved improvement improving raise raised raising upside favorable pleased great
excellent expand expanded expansion gains profitable efficient confident opportunity opportunities win wins""".split()
NEGATIVE = """weak weaker weakness decline declined declining decrease decreased lower lowered below shortfall miss missed
headwind headwinds challenging challenge challenges difficult pressure pressured pressures soft softer softness slow
slower slowdown delay delayed delays loss losses impairment restructuring uncertainty uncertain disruption adverse
unfavorable disappointed disappointing inflation cautious""".split()


def _columns(words: list[str]) -> np.ndarray:
    return HashingVectorizer(**{**VECTORISER, "ngram_range": (1, 1)}).transform(words).tocoo().col


def lexicon_tone(counts: sparse.csr_matrix) -> np.ndarray:
    """(positive - negative) / (positive + negative) words."""
    pos = np.asarray(counts[:, _columns(POSITIVE)].sum(axis=1)).ravel()
    neg = np.asarray(counts[:, _columns(NEGATIVE)].sum(axis=1)).ravel()
    return (pos - neg) / np.maximum(pos + neg, 1)


def previous_call(frame: pd.DataFrame, max_days: int = 200) -> np.ndarray:
    """Row position of the same firm's previous call, or -1."""
    pos = pd.Series(np.arange(len(frame)), frame.index)
    last = pos.groupby(frame["ticker"]).shift(1)
    gap = frame["day"] - frame.groupby("ticker")["day"].shift(1)
    return last.where(gap <= pd.Timedelta(days=max_days), -1).fillna(-1).astype(int).to_numpy()


def change_since_last_call(x: sparse.csr_matrix, previous: np.ndarray) -> sparse.csr_matrix:
    """What is new relative to the firm's previous call; zero when there is none."""
    has = previous >= 0
    keep = sparse.diags(has.astype(np.float32))
    return (keep @ (x - x[np.where(has, previous, 0)])).tocsr()


def walk_forward(counts: sparse.csr_matrix, frame: pd.DataFrame, target: pd.Series, first_year: int,
                 use_change: bool, alpha: float = 10.0, min_share: float = 0.02) -> pd.Series:
    """Predict each year with a ridge trained on all earlier years. ``frame`` must be in time order."""
    years = frame["day"].dt.year.to_numpy()
    previous = previous_call(frame)
    y = target.to_numpy(float)
    out = pd.Series(np.nan, frame.index)
    for year in np.unique(years[years >= first_year]):
        train, test = np.flatnonzero((years < year) & np.isfinite(y)), np.flatnonzero(years == year)
        # Vocabulary, weights and slopes all come from the training years.
        share = np.asarray((counts[train] > 0).sum(axis=0)).ravel() / len(train)
        vocab = np.flatnonzero((share >= min_share) & (share <= 0.9))
        tfidf = TfidfTransformer(sublinear_tf=True).fit(counts[train][:, vocab])
        # Time order means every training or test row, and its previous call, is among the first rows.
        x = tfidf.transform(counts[: test[-1] + 1][:, vocab]).tocsr()
        if use_change:
            x = sparse.hstack([x, change_since_last_call(x, previous[: x.shape[0]])], format="csr")
        fit = Ridge(alpha=alpha, solver="sparse_cg", tol=1e-3).fit(x[train], y[train])
        out.iloc[test] = fit.predict(x[test])
    return out
