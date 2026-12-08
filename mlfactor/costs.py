"""Stock-level transaction costs (Section 2.6 of the paper).

* `chung_zhang_spread` implements eq. (3): the monthly average of daily closing quoted
  half-spreads (ask - bid) / (ask + bid), dropping days with spread > 50% and requiring
  at least 5 valid days. It needs CRSP daily bid/ask, which is not public.
* `knn_impute` implements eq. (4): a missing spread is replaced by the average spread of
  the 20 stocks closest in (size, idiosyncratic volatility, dollar volume) rank space;
  if any of the three is missing, by the median spread of the stock's market-cap decile.
* `build_costs` builds the default proxy used when CRSP quotes are unavailable:
  half-spread = cost_scale * GKX `baspread` (a daily high-low range, which overstates the
  quoted spread; `cost_scale` is a calibration constant applied in the back-test - see README).
  The stored panel column `cost` is the *unscaled* kNN-imputed `baspread`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree


def chung_zhang_spread(daily: pd.DataFrame) -> pd.Series:
    """daily: columns permno, date (datetime), ask, bid. Returns half-spread by (permno, month)."""
    d = daily.dropna(subset=["ask", "bid"])
    d = d[(d["ask"] > 0) & (d["bid"] > 0) & (d["ask"] >= d["bid"])]
    hs = (d["ask"] - d["bid"]) / (d["ask"] + d["bid"])
    d = d.assign(hs=hs)[hs * 2 <= 0.5]                      # full spread <= 50 %
    d["ym"] = d["date"].dt.year * 100 + d["date"].dt.month
    g = d.groupby(["permno", "ym"])["hs"]
    out = g.mean()
    return out[g.count() >= 5].rename("half_spread")


def knn_impute(spread: np.ndarray, feats: np.ndarray, size: np.ndarray, k: int = 20) -> np.ndarray:
    """Impute missing spreads within one cross-section.

    feats: (n, 3) raw size, idio vol, dollar volume (ranked to [0, 1] internally).
    """
    spread = spread.astype(np.float64).copy()
    n = len(spread)
    ranks = np.full_like(feats, np.nan, dtype=np.float64)
    for j in range(feats.shape[1]):
        s = pd.Series(feats[:, j])
        ranks[:, j] = (s.rank(method="average") - 1) / max(s.count() - 1, 1)
    have = ~np.isnan(spread)
    need = ~have
    if not need.any() or have.sum() == 0:
        return spread
    full = ~np.isnan(ranks).any(axis=1)
    donors = have & full
    tgt = need & full
    if donors.sum() >= 1 and tgt.any():
        kk = min(k, int(donors.sum()))
        tree = KDTree(ranks[donors])
        _, idx = tree.query(ranks[tgt], k=kk)
        spread[tgt] = spread[donors][idx].mean(axis=1)
    rest = np.isnan(spread)
    if rest.any():  # fall back to market-cap decile median
        dec = pd.qcut(pd.Series(size).rank(method="first"), 10, labels=False) if n >= 10 else pd.Series(np.zeros(n))
        med = pd.Series(spread).groupby(dec.to_numpy()).transform("median").to_numpy()
        spread[rest] = med[rest]
        spread[np.isnan(spread)] = np.nanmedian(spread)
    return spread


def build_costs(panel: pd.DataFrame, cfg) -> pd.Series:
    raw = panel["raw_baspread"].astype(np.float64)
    hs = raw.where(raw > 0)  # unscaled; cfg.cost_scale is applied at back-test time
    out = np.empty(len(panel))
    feats_all = panel[["raw_mvel1", "raw_idiovol", "raw_dolvol"]].to_numpy(np.float64)
    for _, idx in panel.groupby("mi", sort=False).indices.items():
        out[idx] = knn_impute(hs.to_numpy()[idx], feats_all[idx], feats_all[idx, 0], cfg.knn_neighbours)
    return pd.Series(out.astype(np.float32), index=panel.index, name="cost")
