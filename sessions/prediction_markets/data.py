"""Polymarket trade history for the 2024 Trump contract and the paper's list of Trump trades."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from qcore.data import CACHE, fetch, yahoo_panel

CONDITION = "0xdd22472e552920b8438158ea7238bfadfa4f736aa4cee91a6b86c39ead110917"
TRADES_URL = "https://data-api.polymarket.com/v2/trades"
TZ = "America/New_York"

# Internet Appendix Table A.1: (Yahoo ticker, direction, category).
ASSETS = pd.DataFrame(
    [(t, 1, "Equity ETF") for t in "SPY QQQ IWM MAGS DIA XLF KRE XLI XLE XAR".split()]
    + [(t, -1, "Bond ETF") for t in "SHY IEI IEF TLH TLT GOVT TIP".split()]
    + [(t, 1, "Bank") for t in "GS MS JPM C BAC WFC".split()]
    + [("UUP", 1, "Currency & commodity"), ("EURUSD=X", -1, "Currency & commodity"),
       ("GBPUSD=X", -1, "Currency & commodity"), ("JPY=X", 1, "Currency & commodity"),
       ("CNH=X", 1, "Currency & commodity"), ("MXN=X", 1, "Currency & commodity"),
       ("GC=F", 1, "Currency & commodity"), ("BTC-USD", 1, "Currency & commodity"),
       ("ETH-USD", 1, "Currency & commodity")]
    + [(t, 1, "Connected") for t in ("DJT", "PHUN", "TSLA")],
    columns=["ticker", "direction", "category"]).set_index("ticker")
PLACEBO = ["XLU", "XLP", "VNQ", "MUB", "USMV"]


def _download(side: str) -> pd.DataFrame:
    """Every trade on one side, newest first. Pages are cached, so an interrupted run resumes."""
    params, rows = {"condition": CONDITION, "limit": 1000, "side": side}, []
    while True:
        page = json.loads(fetch(TRADES_URL, params))
        rows += [(t["timestamp"], t["proxy_wallet"], t["side"], t["outcome"], t["size"], t["price"])
                 for t in page["data"]]
        if not page["pagination"]["has_more"]:
            return pd.DataFrame(rows, columns=["timestamp", "wallet", "side", "outcome", "size", "price"])
        params = {"condition": CONDITION, "side": side, "cursor": page["pagination"]["next_cursor"]}


def trades() -> pd.DataFrame:
    """2.4 million market orders on both tokens, 5 January to 6 November 2024, in time order.

    The first call takes roughly 20 minutes. Prices are in dollars per token; ``size`` is in contracts.
    """
    path = CACHE / "polymarket" / "trump_2024_trades.parquet"
    if not path.exists():
        with ThreadPoolExecutor(2) as pool:
            frame = pd.concat(pool.map(_download, ("BUY", "SELL")), ignore_index=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.sort_values("timestamp", kind="stable").reset_index(drop=True).to_parquet(path)
    frame = pd.read_parquet(path, columns=["timestamp", "wallet", "side", "outcome", "size", "price"])
    frame["wallet"] = frame["wallet"].astype("category")
    frame["time"] = pd.to_datetime(frame.pop("timestamp"), unit="s", utc=True).dt.tz_convert(TZ)
    return frame


def asset_returns() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simple daily returns on NYSE trading days for the Trump trades (unsigned) and placebo ETFs.

    FX and crypto closes from Yahoo are struck later than 16:00 New York time.
    """
    adj = yahoo_panel([*ASSETS.index, *PLACEBO], "2023-06-01", "2025-06-01")["adj"]
    adj = adj.reindex(adj["SPY"].dropna().index).ffill(limit=3)
    returns = adj.pct_change(fill_method=None)
    held = [t for t in ASSETS.index if t in returns]
    return returns[held], returns[PLACEBO]
