"""Configuration for the Esakia & Goltz (2025) replication.

"What Drives the Performance of Machine Learning Factor Strategies?"
Mikheil Esakia and Felix Goltz, Scientific Beta, November 2025.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("MLFACTOR_DATA", ROOT.parent / "data"))
CACHE_DIR = Path(os.environ.get("MLFACTOR_CACHE", ROOT / "cache"))
RESULTS_DIR = ROOT / "results"

# Gu, Kelly & Xiu (2020) characteristics file (converted to parquet by scripts/01_build_panel.py)
GKX_CSV = DATA_DIR / "datashare.csv"
GKX_PARQUET = DATA_DIR / "gkx_chars.parquet"
GKX_URL = "https://dachxiu.chicagobooth.edu/download/datashare.zip"


@dataclass
class NNConfig:
    """Table A1 of the paper (neural network parameters)."""

    hidden: tuple[int, ...] = (32, 16, 8)
    max_epochs: int = 100
    patience: int = 5
    batch_size: int = 10_000
    batch_norm: bool = True
    n_init: int = 10                  # ensemble size for the final model
    lr_grid: tuple[float, ...] = (1e-3, 1e-2)
    l1_range: tuple[float, float] = (1e-5, 1e-3)
    n_trials: int = 20                # random-search trials for tuning
    tuning_inits: int = 3             # initialisations per tuning trial
    retune_every: int = 1             # re-run hyper-parameter search every k annual refits
    threads: int = 1

    @classmethod
    def fast(cls) -> "NNConfig":
        """Cheaper setting for CPU-only runs (documented deviation from Table A1)."""
        return cls(n_init=5, n_trials=4, tuning_inits=1, retune_every=3)


@dataclass
class Config:
    sample_start: int = 196306        # first target month used for training (YYYYMM)
    oos_start_year: int = 1993        # first June refit -> predictions from July 1993
    oos_end: int = 202111             # last month with an observable return in the GKX file
    val_years: int = 12               # validation block = last 12 years
    refit_month: int = 6              # models re-estimated every June
    max_missing_nonsparse: float = 2 / 3
    max_missing_sparse: float = 1 / 3
    max_hist_missing: float = 2 / 3   # drop characteristic from training if > 2/3 missing historically
    n_investable: int = 3000          # microcaps = stocks outside the largest 3000
    quantile: float = 0.10            # decile portfolios / 10% selection
    ridge_alphas: tuple[float, ...] = tuple(10.0 ** k for k in range(-1, 8))
    # Trading-cost proxy: half-spread = cost_scale * GKX `baspread` (a daily high-low range measure).
    # Replace with Chung-Zhang (2014) closing quoted spreads from CRSP daily when available
    # (see mlfactor.costs.chung_zhang_spread).
    cost_scale: float = 0.10
    knn_neighbours: int = 20
    aum_usd_2021: float = 1e9         # notional for days-to-trade
    adv_participation: float = 0.10
    nw_lags: int = 4
    nn: NNConfig = field(default_factory=NNConfig)
    seed: int = 42
