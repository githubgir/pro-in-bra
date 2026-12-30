"""Prediction-market signals, informed-trader classification and cross-market spillovers.

Follows Goldstein, Li and Wang, "Learning from Prediction Markets". Probabilities are in [0, 1].
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from qcore.stats import ols_driscoll_kraay

HORIZON_HOURS = (24, 30, 36, 42, 48)


# --- prices ---------------------------------------------------------------------------------------

def yes_price(trades: pd.DataFrame) -> pd.Series:
    """Price of the YES token after each trade; a NO trade at p implies YES at 1 - p."""
    price = trades["price"].where(trades["outcome"].astype(str) == "Yes", 1 - trades["price"])
    return pd.Series(price.to_numpy(), pd.DatetimeIndex(trades["time"]))


def price_at(price: pd.Series, times: pd.DatetimeIndex) -> np.ndarray:
    """Last traded price strictly before each time; NaN before the first trade."""
    pos = price.index.searchsorted(times, side="left") - 1
    return np.where(pos >= 0, price.to_numpy()[np.maximum(pos, 0)], np.nan)


def daily_change(price: pd.Series, days: pd.DatetimeIndex, cutoff_hour: int = 24,
                 accumulate: bool = False) -> pd.Series:
    """Probability change known before the open that follows each trading day.

    The window for day t closes at ``cutoff_hour`` New York time, counted from midnight at the start of t
    (24 is the midnight that ends t; 33 is 09:00 next morning). It spans 24 hours, or everything since the
    previous trading day's window if ``accumulate``.
    """
    # Go through wall-clock time so daylight saving changes do not shift the cutoff.
    def stamps(d):
        return (d + pd.Timedelta(hours=cutoff_hour)).tz_localize(price.index.tz)

    level = pd.Series(price_at(price, stamps(days)), days)
    if accumulate:
        return level.diff()
    return level - price_at(price, stamps(days - pd.Timedelta(days=1)))


# --- lead-lag regressions -------------------------------------------------------------------------

def spillover(returns: pd.DataFrame, signals: pd.DataFrame | pd.Series, horizons=(1, 2, 3, "1-3"),
              lags: int = 5) -> pd.DataFrame:
    """Pooled regressions of signed log returns on lagged signals (eqs. 1, 6, 7), Driscoll-Kraay errors."""
    signals = signals.to_frame() if isinstance(signals, pd.Series) else signals
    log_ret = np.log1p(returns)
    rows = {}
    for h in horizons:
        ahead = (sum(log_ret.shift(-k) for k in (1, 2, 3)) if h == "1-3" else log_ret.shift(-h))
        long = ahead.stack().rename("y").rename_axis(["date", "asset"]).reset_index()
        long = long.join(signals, on="date").dropna()
        reg = ols_driscoll_kraay(long["y"], long[list(signals)], long["date"], lags=lags)
        for name in signals:
            rows[(name, f"t+{h}" if h != "1-3" else "t+1 to t+3")] = {
                "slope": reg.params[name], "se": reg.se[name], "t": reg.tstats[name], "R2": reg.r2,
                "days": long["date"].nunique()}
    return pd.DataFrame(rows).T


# --- trading strategy -----------------------------------------------------------------------------

def rank_signal(change: pd.Series, span: int = 5, window: int = 60) -> pd.Series:
    """Five-day EMA of probability changes, as a 60-day percentile rank mapped to [-1, 1] (Section 3.2)."""
    rank = change.ewm(span=span, adjust=False).mean().rolling(window).rank(pct=True)
    # rank/window runs 1/n..1; recentre so the lowest value maps to -1 and the highest to +1.
    return ((rank * window - 1) / (window - 1)) * 2 - 1


# --- informed traders -----------------------------------------------------------------------------

def post_trade_return(orders: pd.DataFrame, price: pd.Series) -> pd.Series:
    """Signed return averaged over 24 to 48 hours after each YES order.

    A horizon beyond the last trade in ``price`` is left out, so orders without a full record are NaN.
    """
    times = pd.DatetimeIndex(orders["time"])
    entry = orders["price"].to_numpy()
    sign = np.where(orders["side"].astype(str) == "BUY", 1.0, -1.0)
    total = np.zeros(len(orders))
    for h in HORIZON_HOURS:
        later = times + pd.Timedelta(hours=h)
        total += np.where(later <= price.index[-1], price_at(price, later) / entry - 1, np.nan)
    return pd.Series(sign * total / len(HORIZON_HOURS), orders.index)


def classify(orders: pd.DataFrame, outcome: pd.Series, min_orders: int = 20, edge: float = 0.02,
             volume_quantile: float = 0.5) -> dict[str, pd.Index]:
    """Informed wallets per side: active, above-median volume, and beating the side average by 200bp."""
    informed = {}
    for side in ("BUY", "SELL"):
        mask = (orders["side"].astype(str) == side).to_numpy() & outcome.notna().to_numpy()
        part = orders[mask]
        weight = part["size"] * part["price"]
        frame = pd.DataFrame({"w": weight, "wr": weight * outcome[mask]})
        wallets = frame.groupby(part["wallet"], observed=True).agg(n=("w", "size"), w=("w", "sum"), wr=("wr", "sum"))
        score = wallets["wr"] / wallets["w"]
        benchmark = wallets["wr"].sum() / wallets["w"].sum()
        keep = ((wallets["n"] >= min_orders) & (wallets["w"] > wallets["w"].quantile(volume_quantile))
                & (score >= benchmark + edge))
        informed[side] = pd.Index(wallets.index[keep].astype(str))
    return informed


def label(orders: pd.DataFrame, informed: dict[str, pd.Index]) -> pd.Series:
    """True where the order's wallet is informed on that side of the market."""
    side, wallet = orders["side"].astype(str), orders["wallet"]
    out = pd.Series(False, orders.index)
    for name, wallets in informed.items():
        out |= (side == name) & wallet.isin(wallets)
    return out


def realtime_label(orders: pd.DataFrame, outcome: pd.Series, first: str = "2024-04-01", **kwargs) -> pd.Series:
    """Labels usable in live trading: each week uses only orders whose 48-hour outcome was already known."""
    out = pd.Series(False, orders.index)
    times = orders["time"]
    starts = pd.date_range(first, times.iloc[-1].tz_localize(None), freq="W-MON").tz_localize(times.dt.tz)
    known = times + pd.Timedelta(hours=max(HORIZON_HOURS))
    for start, stop in zip(starts, [*starts[1:], times.iloc[-1] + pd.Timedelta(days=1)]):
        past = (known < start).to_numpy()
        now = ((times >= start) & (times < stop)).to_numpy()
        out[now] = label(orders[now], classify(orders[past], outcome[past], **kwargs))
    return out


def signed_size(orders: pd.DataFrame) -> pd.Series:
    return orders["size"].where(orders["side"].astype(str) == "BUY", -orders["size"])


def net_flow(orders: pd.DataFrame, informed: pd.Series) -> pd.DataFrame:
    """Daily buys minus sells in millions of contracts, by trader type (New York days)."""
    day = orders["time"].dt.tz_localize(None).dt.normalize()
    flow = signed_size(orders).groupby([day, informed]).sum().unstack(fill_value=0) / 1e6
    flow = flow.reindex(columns=[True, False], fill_value=0.0).set_axis(["informed", "uninformed"], axis=1)
    return flow.reindex(pd.date_range(flow.index[0], flow.index[-1]), fill_value=0.0)


def attributed_change(orders: pd.DataFrame, informed: pd.Series, price: pd.Series, freq: str = "10min"
                      ) -> tuple[pd.DataFrame, pd.Series]:
    """Daily price change by trader type (Section 4.2), and how the 10-minute moves were classified.

    An interval's move goes to a type only if that type alone traded, on net, in the move's direction.
    """
    tz = orders["time"].dt.tz
    bucket = orders["time"].dt.tz_convert("UTC").dt.floor(freq)
    flow = signed_size(orders).groupby([bucket, informed]).sum().unstack(fill_value=0)
    flow = flow.reindex(columns=[True, False], fill_value=0.0)
    ends = flow.index + pd.Timedelta(freq)
    move = pd.Series(price_at(price, ends) - price_at(price, flow.index), flow.index)
    agrees = np.sign(flow).mul(np.sign(move), axis=0) > 0
    only_informed = agrees[True] & ~agrees[False]
    only_uninformed = agrees[False] & ~agrees[True]
    moved = move.fillna(0) != 0
    shares = pd.Series({"informed only": (only_informed & moved).sum(), "uninformed only": (only_uninformed & moved).sum(),
                        "both": (agrees.all(axis=1) & moved).sum(),
                        "neither": (~agrees.any(axis=1) & moved).sum()}) / max(moved.sum(), 1)
    day = move.index.tz_convert(tz).tz_localize(None).normalize()
    daily = pd.DataFrame({"informed": move.where(only_informed, 0.0), "uninformed": move.where(only_uninformed, 0.0)}
                         ).fillna(0.0).groupby(day).sum()
    return daily.reindex(pd.date_range(daily.index[0], daily.index[-1]), fill_value=0.0), shares
