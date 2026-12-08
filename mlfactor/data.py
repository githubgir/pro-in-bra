"""Build the stock-month panel from the Gu-Kelly-Xiu (2020) characteristics file.

The public GKX file contains 94 lagged characteristics but no returns. The monthly
return of stock i in month t is recovered from the one-month momentum characteristic
(`mom1m`), which in the GKX file is the stock's return over the previous month:
    RET(i, t) = mom1m(i, t + 1)  (only when the stock is observed in t + 1).
Delisting returns are therefore not included (a documented deviation from CRSP).

Row convention (GKX readme): the characteristics on row DATE = t are known at the end
of month t - 1 and are used to predict RET(t).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .characteristics import ALL_CHARS
from .config import Config, GKX_PARQUET

RAW_KEEP = ["mvel1", "baspread", "dolvol", "idiovol"]


def load_raw(path=GKX_PARQUET) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["ym"] = (df["DATE"] // 100).astype(np.int32)
    df["mi"] = ((df["ym"] // 100) * 12 + df["ym"] % 100 - 1).astype(np.int32)
    return df.drop(columns=["DATE"]).sort_values(["permno", "mi"], ignore_index=True)


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("permno", sort=False)
    nxt_mi = g["mi"].shift(-1)
    nxt_r = g["mom1m"].shift(-1)
    df["ret"] = np.where(nxt_mi == df["mi"] + 1, nxt_r, np.nan).astype(np.float32)
    return df


def rank_scale(df: pd.DataFrame, cols: list[str], by: str = "mi") -> pd.DataFrame:
    """Cross-sectional rank each month, mapped to [-1, 1]; missing stays NaN (imputed as 0 = median).

    Done column by column to keep memory bounded on the 4m-row panel.
    """
    keys = df[by]
    out = {}
    for c in cols:
        g = df[c].groupby(keys, sort=False)
        r = g.rank(method="average").to_numpy(np.float64)
        n = g.transform("count").to_numpy(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            v = np.where(n > 1, 2.0 * (r - 1.0) / (n - 1.0) - 1.0, 0.0)
        v[np.isnan(r)] = np.nan
        out[c] = v.astype(np.float32)
    return pd.DataFrame(out, index=df.index)


def build_panel(cfg: Config, path=GKX_PARQUET) -> pd.DataFrame:
    from .costs import build_costs

    df = add_returns(load_raw(path))
    df = df[df["ym"] >= 195701].copy()
    # dependent variable: return relative to the cross-sectional average (eq. 1)
    df["target"] = (df["ret"] - df.groupby("mi")["ret"].transform("mean")).astype(np.float32)
    # investable universe: largest n_investable stocks by (lagged) market cap
    size_rank = df.groupby("mi")["mvel1"].rank(ascending=False, method="first")
    df["investable"] = (size_rank <= cfg.n_investable).to_numpy()
    raw = df[RAW_KEEP].rename(columns=lambda c: f"raw_{c}")
    base = df[["permno", "ym", "mi", "ret", "target", "investable", "sic2"]]
    ranked = rank_scale(df, ALL_CHARS)
    del df
    panel = pd.concat([base, raw, ranked], axis=1)
    panel["cost"] = build_costs(panel, cfg)
    # average daily dollar trading volume (GKX dolvol = log monthly dollar volume, CRSP volume units of 100 shares)
    panel["addtv"] = (np.exp(panel["raw_dolvol"].astype(np.float64)) * 100.0 / 21.0).astype(np.float32)
    return panel.reset_index(drop=True)
