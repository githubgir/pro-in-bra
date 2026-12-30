"""Cached access to free public data. Set DSF_CACHE to move the cache directory."""
from __future__ import annotations

import hashlib
import io
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

CACHE = Path(os.environ.get("DSF_CACHE", ".cache"))
# The SEC asks automated clients to identify themselves; export DSF_USER_AGENT with your contact.
HEADERS = {"User-Agent": os.environ.get("DSF_USER_AGENT", "research-client/1.0")}


def fetch(url: str, params: dict | None = None, retries: int = 5, missing_ok: bool = False) -> bytes | None:
    """GET with an on-disk cache and exponential backoff. A 404 returns None if ``missing_ok``."""
    key = hashlib.sha256(requests.Request("GET", url, params=params).prepare().url.encode()).hexdigest()
    path = CACHE / "http" / key[:2] / key
    if path.exists():
        return path.read_bytes() or None
    error: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=120)
            if resp.status_code == 404 and missing_ok:
                content = b""
            elif resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"{resp.status_code} for {url}")
            else:
                resp.raise_for_status()
                content = resp.content
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.{time.monotonic_ns()}")
            tmp.write_bytes(content)
            tmp.replace(path)
            return content or None
        except requests.HTTPError as exc:
            error = exc
            if exc.response is not None:  # a permanent 4xx, not one of the retryable codes
                raise
        except requests.RequestException as exc:
            error = exc
        time.sleep(min(60, 5 * 2 ** attempt))
    raise RuntimeError(f"giving up on {url}") from error


def yahoo_history(ticker: str, start: str, end: str) -> pd.DataFrame | None:
    """Daily close, dividend/split-adjusted close and volume; None when Yahoo has no data."""
    import json

    raw = fetch(f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}",
                {"period1": int(pd.Timestamp(start, tz="UTC").timestamp()),
                 "period2": int(pd.Timestamp(end, tz="UTC").timestamp()),
                 "interval": "1d", "events": "div,splits"}, missing_ok=True)
    result = json.loads(raw)["chart"]["result"] if raw else None
    if not result or "timestamp" not in result[0]:
        return None
    node = result[0]
    tz = node["meta"]["exchangeTimezoneName"]
    index = (pd.to_datetime(node["timestamp"], unit="s", utc=True)
             .tz_convert(tz).normalize().tz_localize(None))
    quote = node["indicators"]["quote"][0]
    frame = pd.DataFrame({"close": quote["close"], "volume": quote["volume"],
                          "adj": node["indicators"]["adjclose"][0]["adjclose"]}, index=index, dtype=float)
    return frame[~frame.index.duplicated(keep="last")]


def yahoo_panel(tickers: list[str], start: str, end: str, workers: int = 2) -> dict[str, pd.DataFrame]:
    """{'close','adj','volume'} -> dates x tickers.

    Tickers Yahoo has no history for are left out. A failed download raises instead, so a rate
    limit cannot quietly shrink the universe; rerun to resume from the cache.
    """
    with ThreadPoolExecutor(workers) as pool:
        histories = pool.map(lambda t: yahoo_history(t, start, end), tickers)
        frames = {t: f for t, f in zip(tickers, histories) if f is not None}
    return {field: pd.DataFrame({t: f[field] for t, f in frames.items()}).sort_index()
            for field in ("close", "adj", "volume")}


def sp500_constituents() -> pd.DataFrame:
    """Current S&P 500 members (survivorship-biased when used historically)."""
    raw = fetch("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
    table = pd.read_html(io.BytesIO(raw), attrs={"id": "constituents"})[0]
    table["ticker"] = table["Symbol"].str.replace(".", "-", regex=False)
    return table.rename(columns={"GICS Sector": "sector", "GICS Sub-Industry": "industry",
                                 "CIK": "cik"})[["ticker", "sector", "industry", "cik"]]


def ken_french(name: str, percent: bool = True) -> pd.DataFrame:
    """First table of a Ken French CSV zip, e.g. 'F-F_Research_Data_5_Factors_2x3_daily'."""
    raw = fetch(f"https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        lines = archive.read(archive.namelist()[0]).decode("latin1").splitlines()
    head = next(i for i, line in enumerate(lines) if line.startswith(",") and line.count(",") >= 1)
    rows = []
    for line in lines[head + 1:]:
        cells = [c.strip() for c in line.split(",")]
        if not cells[0].isdigit():
            break
        rows.append(cells)
    frame = pd.DataFrame(rows, columns=["date", *[c.strip() for c in lines[head].split(",")[1:]]])
    fmt = "%Y%m%d" if len(rows[0][0]) == 8 else "%Y%m"
    frame.index = pd.to_datetime(frame.pop("date"), format=fmt)
    frame = frame.astype(float).replace([-99.99, -999.0], np.nan)
    return frame / 100 if percent else frame
