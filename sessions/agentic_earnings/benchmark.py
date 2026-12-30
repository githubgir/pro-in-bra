"""The benchmark: how much of the announcement return does a prediction explain? (paper Section 2)"""
from __future__ import annotations

import numpy as np
import pandas as pd


def r_squared(y: np.ndarray, x: np.ndarray) -> float:
    design = np.column_stack([np.ones(len(y)), x])
    fit = design @ np.linalg.lstsq(design, y, rcond=None)[0]
    return float(1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def _batched_r2(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """R2 per row for ``y`` (B x N) and ``x`` (B x N x K), through correlations."""
    y = y - y.mean(axis=1, keepdims=True)
    x = x - x.mean(axis=1, keepdims=True)
    xy = np.einsum("bnk,bn->bk", x, y)
    beta = np.einsum("bjk,bk->bj", np.linalg.pinv(np.einsum("bnj,bnk->bjk", x, x), hermitian=True), xy)
    return (beta * xy).sum(axis=1) / (y ** 2).sum(axis=1)


def evaluate(frame: pd.DataFrame, target: str, control: str, predictions: list[str], draws: int = 1000,
             level: float = 0.99, seed: int = 0) -> pd.DataFrame:
    """R2 alone and with the control (eq. 3), the gain over the control, and bootstrap intervals.

    Every row uses the same events and the same bootstrap draws, so gains are paired comparisons.
    """
    data = frame[[target, control, *predictions]].dropna().to_numpy(float)
    y, s, preds = data[:, 0], data[:, 1:2], data[:, 2:]
    rng = np.random.default_rng(seed)
    picks = [rng.integers(0, len(y), (min(100, draws - i), len(y))) for i in range(0, draws, 100)]
    tail = [100 * (1 - level) / 2, 100 * (1 + level) / 2]
    base_boot = np.concatenate([_batched_r2(y[p], s[p]) for p in picks])
    base = r_squared(y, s)
    low, high = np.percentile(base_boot, tail)
    rows = {control: {"alone": base, "with control": base, "low": low, "high": high, "gain": 0.0,
                      "gain low": 0.0, "gain high": 0.0, "events": len(y)}}
    for j, name in enumerate(predictions):
        both = np.column_stack([s, preds[:, j]])
        boot = np.concatenate([_batched_r2(y[p], both[p]) for p in picks])
        total = r_squared(y, both)
        low, high = np.percentile(boot, tail)
        gain_low, gain_high = np.percentile(boot - base_boot, tail)
        rows[name] = {"alone": r_squared(y, preds[:, [j]]), "with control": total, "low": low, "high": high,
                      "gain": total - base, "gain low": gain_low, "gain high": gain_high, "events": len(y)}
    return pd.DataFrame(rows).T


def early_late(frame: pd.DataFrame) -> pd.Series:
    """'early' up to the median announcement day of each quarter, then 'late' (Section 3.3.3)."""
    middle = frame.groupby("quarter")["day"].transform(lambda d: d.sort_values().iloc[(len(d) - 1) // 2])
    return pd.Series(np.where(frame["day"] <= middle, "early", "late"), frame.index)


def residual_target(train: pd.DataFrame, target: str, control: str) -> pd.Series:
    """First stage of the prompt search: what the surprise leaves unexplained in training data (eq. 9)."""
    design = np.column_stack([np.ones(len(train)), train[control]])
    beta = np.linalg.lstsq(design, train[target].to_numpy(float), rcond=None)[0]
    return train[target] - design @ beta
