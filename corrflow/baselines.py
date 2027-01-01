"""Reference generators conditioned on regime."""

from __future__ import annotations

import numpy as np
import torch

from .data import CorrelationDataset
from .gft import gft, inverse_gft, to_hollow, vecl


def historical_replay(train: CorrelationDataset, regime: np.ndarray, seed: int = 0) -> np.ndarray:
    """Resample stored training matrices from each requested regime."""
    rng = np.random.default_rng(seed)
    return train.corr[[rng.choice(np.flatnonzero(train.regime == r)) for r in regime]]


def gaussian_gft(train: CorrelationDataset, regime: np.ndarray, seed: int = 0) -> np.ndarray:
    """Gaussian with the training mean and covariance of each regime in GFT coordinates.

    Always valid, like CorrFlow, but asset-specific and not learned: it separates what
    the coordinates give for free from what the flow adds.
    """
    rng = np.random.default_rng(seed)
    z = vecl(gft(torch.as_tensor(train.corr))).numpy()
    out = np.empty((len(regime), z.shape[1]))
    for r in np.unique(regime):
        zr, rows = z[train.regime == r], np.flatnonzero(regime == r)
        w = rng.standard_normal((len(rows), len(zr))) / max(len(zr) - 1, 1) ** 0.5
        out[rows] = zr.mean(0) + w @ (zr - zr.mean(0))
    return inverse_gft(to_hollow(torch.as_tensor(out))).numpy()
