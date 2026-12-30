"""Daily S&P 500 panel, industries and earnings-release days from SEC filings."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from qcore.data import fetch, sp500_constituents, yahoo_panel

START, END = "2004-01-01", "2026-12-01"
SUBMISSIONS = "https://data.sec.gov/submissions/"


def _earnings_filings(cik: int) -> pd.DatetimeIndex:
    """Acceptance times (New York) of 8-Ks with Item 2.02, 'Results of Operations'."""
    main = json.loads(fetch(f"{SUBMISSIONS}CIK{cik:010d}.json"))
    blocks = [main["filings"]["recent"]]
    for part in main["filings"]["files"]:
        if part["filingTo"] >= START:
            time.sleep(0.2)                                  # the SEC allows ten requests a second
            blocks.append(json.loads(fetch(SUBMISSIONS + part["name"])))
    stamps = [stamp for b in blocks for form, items, stamp in zip(b["form"], b["items"], b["acceptanceDateTime"])
              if form == "8-K" and "2.02" in items.split(",")]
    return pd.DatetimeIndex(pd.to_datetime(stamps, utc=True)).tz_convert("America/New_York")


def reaction_days(stamps: pd.DatetimeIndex, calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """First trading day that can react: the same day if filed before 16:00, otherwise the next."""
    day = stamps.tz_localize(None).normalize()
    late = stamps.hour >= 16
    pos = np.where(late, calendar.searchsorted(day, side="right"), calendar.searchsorted(day, side="left"))
    return calendar[np.unique(pos[(pos < len(calendar)) & (day >= calendar[0])])]


def earnings_flags(members: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """True on each firm's earnings reaction days."""
    with ThreadPoolExecutor(3) as pool:
        filings = dict(zip(members["cik"].unique(), pool.map(_earnings_filings, members["cik"].unique())))
    flags = pd.DataFrame(False, calendar, members["ticker"])
    for ticker, cik in zip(members["ticker"], members["cik"]):
        flags.loc[reaction_days(filings[cik], calendar), ticker] = True
    return flags


def load() -> dict:
    """{'members', 'adj', 'close', 'volume', 'earnings'} on NYSE trading days."""
    members = sp500_constituents()
    panel = yahoo_panel([*members["ticker"], "SPY"], START, END)
    calendar = panel["close"]["SPY"].dropna().index
    members = members[members["ticker"].isin(panel["close"].columns)].reset_index(drop=True)
    out = {k: v.reindex(calendar)[members["ticker"]] for k, v in panel.items()}
    return out | {"members": members, "earnings": earnings_flags(members, calendar)}
