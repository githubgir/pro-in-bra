"""Data: Yahoo Finance loader with on-disk cache, plus a synthetic generator.

The synthetic generator plants a known structure (K market/sector factors plus
idiosyncratic OU log-price residuals) so the pipeline can be tested end to end
and the estimators checked against true parameters.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Large-cap US names across sectors with long histories. A fixed, current list
# carries survivorship bias; see the README.
DEFAULT_UNIVERSE = [
    # Tech / comms
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "ORCL", "CSCO", "INTC", "IBM", "ADBE", "CRM",
    "QCOM", "TXN", "AMD", "AVGO", "VZ", "T", "CMCSA", "DIS",
    # Financials
    "JPM", "BAC", "WFC", "C", "GS", "MS", "AXP", "BLK", "SCHW", "USB", "PNC", "MET", "PRU", "AIG", "CB",
    # Health care
    "JNJ", "PFE", "MRK", "ABT", "LLY", "BMY", "AMGN", "GILD", "UNH", "CVS", "MDT", "TMO", "DHR",
    # Consumer
    "PG", "KO", "PEP", "WMT", "COST", "HD", "LOW", "MCD", "NKE", "SBUX", "TGT", "CL", "MO", "PM", "MDLZ",
    # Industrials
    "GE", "HON", "MMM", "CAT", "DE", "BA", "LMT", "RTX", "UPS", "FDX", "UNP", "CSX", "NSC", "EMR",
    # Energy / materials / utilities
    "XOM", "CVX", "COP", "SLB", "EOG", "OXY", "LIN", "APD", "DD", "NEM", "FCX",
    "NEE", "DUK", "SO", "D", "AEP", "EXC",
]


def load_yahoo(tickers: list[str] | None = None, start: str = "2010-01-01", end: str | None = None,
               cache_dir: str | Path = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (adjusted close, volume), cached as parquet/CSV under cache_dir."""
    tickers = tickers or DEFAULT_UNIVERSE
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    tag = f"{start}_{end or 'latest'}_{len(tickers)}"
    px_f, vol_f = cache / f"px_{tag}.csv", cache / f"vol_{tag}.csv"
    if px_f.exists() and vol_f.exists():
        return (pd.read_csv(px_f, index_col=0, parse_dates=True),
                pd.read_csv(vol_f, index_col=0, parse_dates=True))
    import yfinance as yf

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, threads=True)
    px = raw["Close"].dropna(how="all", axis=1)
    vol = raw["Volume"].reindex(columns=px.columns)
    px.to_csv(px_f)
    vol.to_csv(vol_f)
    return px, vol


def synthetic_market(n_days: int = 1000, n_assets: int = 60, n_factors: int = 3,
                     kappa: float = 25.0, resid_vol: float = 0.015, seed: int = 0):
    """Prices driven by K factors plus an OU idiosyncratic log-price component.

    log P_i,t = sum_j beta_ij f_j,t + X_i,t,  dX = -kappa X dt + sigma dW (daily step).
    Returns (prices, volume, truth dict).
    """
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    f_vol = np.r_[0.012, np.full(n_factors - 1, 0.006)]
    F = rng.normal(0, f_vol, size=(n_days, n_factors)).cumsum(0)
    beta = np.column_stack([rng.normal(1.0, 0.2, n_assets),
                            rng.normal(0, 1.0, (n_assets, n_factors - 1))])
    b = np.exp(-kappa * dt)
    eps_sd = resid_vol * np.sqrt(1 - b ** 2)   # stationary sd of X = resid_vol
    X = np.zeros((n_days, n_assets))
    for t in range(1, n_days):
        X[t] = b * X[t - 1] + rng.normal(0, eps_sd, n_assets)
    logp = F @ beta.T + X + np.log(50)
    idx = pd.bdate_range("2015-01-01", periods=n_days)
    cols = [f"S{i:03d}" for i in range(n_assets)]
    prices = pd.DataFrame(np.exp(logp), index=idx, columns=cols)
    volume = pd.DataFrame(1e6, index=idx, columns=cols)
    return prices, volume, {"beta": beta, "kappa": kappa, "b": b, "X": X}
