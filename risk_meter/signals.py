"""The four risk-meter signals. Each returns a boolean Series (True = risk flag on, +1 point).

The source post gives qualitative rules only; every threshold/lookback below is an explicit,
documented choice collected in `Params` so it can be varied and stress-tested.
All signals use information available at the close of day t only (rolling windows, no centering).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Params:
    # 1) Rising volatility: VIX and VIX3M above "normal" and climbing
    vol_normal_window: int = 252      # "normal" = rolling 1y median
    vol_trend_window: int = 10        # "climbing" = above its 10d moving average
    # 2) Breadth weakening: fewer stocks in uptrends, or participation dropping fast
    breadth_ma: int = 200             # uptrend = price above 200d SMA
    breadth_level: float = 0.50       # flag if < 50% of members in uptrends ...
    breadth_fast_ma: int = 50         # ... or % above 50d SMA ...
    breadth_drop: float = 0.20        # ... fell by > 20pp ...
    breadth_drop_window: int = 10     # ... in 10 trading days
    # 3) Market (single-stock) volatility: stocks swinging much more than usual
    stock_vol_window: int = 21        # 1-month realised vol per stock
    stock_vol_normal: int = 252       # vs its rolling 1y median
    stock_vol_ratio: float = 1.25     # flag if median stock vol > 1.25x normal
    # 4) Credit stress: junk yields rising faster than Treasury yields
    credit_window: int = 42           # HYG under-performs duration-matched IEF over ~2 months
    credit_threshold: float = 0.0     # relative log return below this -> spreads widening
    # Decision rule
    cash_threshold: int = 3           # score >= 3 -> cash

    def to_dict(self):
        return asdict(self)


def rising_volatility(vix: pd.Series, vix3m: pd.Series, p: Params) -> pd.Series:
    def hot(s):
        normal = s.rolling(p.vol_normal_window, min_periods=p.vol_normal_window // 2).median()
        climbing = s > s.rolling(p.vol_trend_window).mean()
        return (s > normal) & climbing
    return hot(vix) & hot(vix3m)


def breadth_stats(px: pd.DataFrame, p: Params) -> pd.DataFrame:
    valid_slow = px.notna() & px.rolling(p.breadth_ma).mean().notna()
    valid_fast = px.notna() & px.rolling(p.breadth_fast_ma).mean().notna()
    above_slow = (px > px.rolling(p.breadth_ma).mean()) & valid_slow
    above_fast = (px > px.rolling(p.breadth_fast_ma).mean()) & valid_fast
    pct_slow = above_slow.sum(1) / valid_slow.sum(1).replace(0, np.nan)
    pct_fast = above_fast.sum(1) / valid_fast.sum(1).replace(0, np.nan)
    return pd.DataFrame({"pct_above_200d": pct_slow, "pct_above_50d": pct_fast})


def breadth_weakening(b: pd.DataFrame, p: Params) -> pd.Series:
    low = b["pct_above_200d"] < p.breadth_level
    drop = b["pct_above_50d"].diff(p.breadth_drop_window) < -p.breadth_drop
    return low | drop


def stock_vol_stats(px: pd.DataFrame, p: Params) -> pd.DataFrame:
    r = np.log(px).diff()
    vol = r.rolling(p.stock_vol_window, min_periods=p.stock_vol_window - 2).std() * np.sqrt(252)
    med = vol.median(axis=1)
    normal = med.rolling(p.stock_vol_normal, min_periods=p.stock_vol_normal // 2).median()
    return pd.DataFrame({"median_stock_vol": med, "normal_stock_vol": normal, "ratio": med / normal})


def market_volatility(sv: pd.DataFrame, p: Params) -> pd.Series:
    return sv["ratio"] > p.stock_vol_ratio


def credit_rel(hyg: pd.Series, ief: pd.Series, p: Params) -> pd.Series:
    """HY vs Treasury relative log return; negative == junk yields rising faster than Treasuries."""
    return np.log(hyg / ief).diff(p.credit_window)


def credit_stress(rel: pd.Series, p: Params) -> pd.Series:
    return rel < p.credit_threshold


def compute(market: pd.DataFrame, members: pd.DataFrame, p: Params = Params()) -> pd.DataFrame:
    # Trading calendar = days the index ETF traded (drops stray holiday prints, e.g. VIX-only days)
    market = market[market["SPY"].notna()].ffill(limit=3)
    idx = market.index
    members = members.reindex(idx)
    b = breadth_stats(members, p)
    sv = stock_vol_stats(members, p)
    rel = credit_rel(market["HYG"], market["IEF"], p)
    out = pd.DataFrame(index=idx)
    out["s1_volatility"] = rising_volatility(market["VIX"], market["VIX3M"], p)
    out["s2_breadth"] = breadth_weakening(b, p)
    out["s3_stock_vol"] = market_volatility(sv, p)
    out["s4_credit"] = credit_stress(rel, p)
    flags = ["s1_volatility", "s2_breadth", "s3_stock_vol", "s4_credit"]
    out["score"] = out[flags].astype(int).sum(1)
    out["risk_off"] = out["score"] >= p.cash_threshold
    # diagnostics for the dashboard
    out["VIX"], out["VIX3M"] = market["VIX"], market["VIX3M"]
    for c in ("VIX", "VIX3M"):
        out[f"{c}_normal"] = market[c].rolling(p.vol_normal_window, min_periods=p.vol_normal_window // 2).median()
        out[f"{c}_trend"] = market[c].rolling(p.vol_trend_window).mean()
    out = out.join(b).join(sv[["median_stock_vol", "normal_stock_vol"]])
    out["stock_vol_ratio"] = sv["ratio"]
    out["credit_rel"] = rel
    # warm-up: only valid once every input has enough history
    ready = market[["VIX", "VIX3M", "HYG", "IEF"]].notna().all(1) & b["pct_above_200d"].notna() \
        & sv["ratio"].notna() & rel.notna()
    ready &= market["VIX3M"].rolling(p.vol_normal_window).count() >= p.vol_normal_window // 2
    return out[ready]
