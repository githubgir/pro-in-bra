"""Earnings events: call transcripts, analyst surprises and one-day abnormal returns."""
from __future__ import annotations

import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer

from qcore.data import CACHE, HEADERS, sp500_constituents, yahoo_panel

HUB = "https://huggingface.co/datasets"
TRANSCRIPTS = (f"{HUB}/kurry/sp500_earnings_transcripts/resolve/f3ded372da8d18dc6ad98955c4558e34b5fe6d45/parquet_files/part-0.parquet", "sp500_transcripts.parquet")
SURPRISES = (f"{HUB}/sovai/earnings_surprise/resolve/15d40bd943d249f4b94d866d92986addb53d37cc/earnings_surprise.parquet", "earnings_surprise.parquet")
START, END = "2004-01-01", "2026-12-01"
MIN_CHARS = 5000                     # shorter transcripts are stubs


def _download(source: tuple[str, str]) -> Path:
    """Stream a large file into the cache once."""
    url, name = source
    path = CACHE / "huggingface" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with requests.get(url, headers=HEADERS, stream=True, timeout=120) as resp, part.open("wb") as handle:
            resp.raise_for_status()
            for chunk in resp.iter_content(1 << 20):
                handle.write(chunk)
        part.replace(path)
    return path


def event_day(stamps: pd.Series, calendar: pd.DatetimeIndex) -> np.ndarray:
    """Position in ``calendar`` of the day that prices the news (paper eq. 5); -1 if outside it."""
    day = stamps.dt.normalize()
    late = stamps - day > pd.Timedelta(hours=16)
    pos = np.where(late, calendar.searchsorted(day, side="right"), calendar.searchsorted(day, side="left"))
    return np.where((pos > 0) & (pos < len(calendar)) & (day >= calendar[0]), pos, -1)


def prank(values: pd.Series, period: pd.Series) -> pd.Series:
    """Percentile rank within each period (paper eq. 8)."""
    return values.groupby(period).rank(pct=True)


def surprises() -> pd.DataFrame:
    """One row per ticker and announcement date: actual minus consensus EPS."""
    frame = pd.read_parquet(_download(SURPRISES), columns=["ticker", "date_pub", "eps_surprise"])
    frame["date_pub"] = pd.to_datetime(frame["date_pub"]).astype("datetime64[ns]")
    # The file repeats each quarter weekly; keep one row per announcement.
    return frame.dropna().drop_duplicates(["ticker", "date_pub"], keep="last").sort_values("date_pub")


def events() -> pd.DataFrame:
    """Every call by a current S&P 500 member with its return, surprise, later drift and transcript row."""
    meta = pq.read_table(_download(TRANSCRIPTS), columns=["symbol", "date"]).to_pandas()
    meta["row"] = np.arange(len(meta))
    meta["time"] = pd.to_datetime(meta.pop("date"))
    meta["ticker"] = meta.pop("symbol").str.replace(".", "-", regex=False)
    members = sp500_constituents()
    panel = yahoo_panel([*members["ticker"], "SPY", "VTI"], START, END)
    calendar = panel["close"]["SPY"].dropna().index
    adj, close = panel["adj"].reindex(calendar), panel["close"].reindex(calendar)
    meta = meta[meta["ticker"].isin(adj.columns)].reset_index(drop=True)

    pos = event_day(meta["time"], calendar)
    meta = meta[pos > 0].copy()
    pos = pos[pos > 0]
    col = adj.columns.get_indexer(meta["ticker"])
    px, raw, mkt = adj.to_numpy(), close.to_numpy(), adj["VTI"].to_numpy()
    meta["day"] = calendar[pos]
    meta["abnormal"] = (px[pos, col] / px[pos - 1, col] - 1) - (mkt[pos] / mkt[pos - 1] - 1)
    meta["prior_close"] = raw[pos - 1, col]
    # Drift: the 20 trading days after waiting one more close.
    a, b = np.minimum(pos + 1, len(calendar) - 1), np.minimum(pos + 21, len(calendar) - 1)
    drift = (px[b, col] / px[a, col] - 1) - (mkt[b] / mkt[a] - 1)
    meta["drift"] = np.where(pos + 21 < len(calendar), drift, np.nan)
    meta = meta.dropna(subset=["abnormal"]).sort_values("day")

    eps = surprises()
    meta["call_date"] = meta["time"].dt.normalize().astype("datetime64[ns]")
    meta = pd.merge_asof(meta.sort_values("call_date"), eps, left_on="call_date", right_on="date_pub", by="ticker",
                         tolerance=pd.Timedelta(days=4), direction="nearest")
    # Yahoo's close is split-adjusted while historical EPS may not be, so ranks near splits carry some noise.
    meta["surprise"] = meta["eps_surprise"] / meta["prior_close"]
    meta["quarter"] = meta["day"].dt.to_period("Q")
    meta = meta.drop_duplicates(["ticker", "day"], keep="last").sort_values(["day", "ticker"]).reset_index(drop=True)
    return meta[["row", "ticker", "time", "day", "quarter", "abnormal", "surprise", "drift"]]


def _transcript_batches(rows: np.ndarray, size: int = 250):
    """Yield (positions in ``rows``, texts) in file order, so the full file is never held in memory."""
    order = np.argsort(rows, kind="stable")
    wanted, start = np.asarray(rows)[order], 0
    for batch in pq.ParquetFile(_download(TRANSCRIPTS)).iter_batches(size, columns=["content"]):
        lo, hi = np.searchsorted(wanted, [start, start + len(batch)])
        if hi > lo:
            yield order[lo:hi], [t or "" for t in batch.column(0).take(pa.array(wanted[lo:hi] - start)).to_pylist()]
        start += len(batch)


def transcripts(rows: np.ndarray) -> list[str]:
    """Transcript text for the given file rows, in the order asked."""
    out = [""] * len(rows)
    for where, texts in _transcript_batches(np.asarray(rows)):
        for i, text in zip(where, texts):
            out[i] = text
    return out


VECTORISER = dict(n_features=2 ** 18, ngram_range=(1, 2), alternate_sign=False, norm=None, lowercase=True,
                  token_pattern=r"[a-zA-Z]{2,}", dtype=np.float32)


def _vectorise(texts: list[str]) -> sparse.csr_matrix:
    return HashingVectorizer(**VECTORISER).transform(texts)


def term_counts(frame: pd.DataFrame, workers: int | None = None) -> sparse.csr_matrix:
    """Hashed counts of words and word pairs per event, cached because it takes a few minutes."""
    path = CACHE / "huggingface" / f"terms_{len(frame)}_{int(pd.util.hash_array(frame['row'].to_numpy()).sum() % 10**9)}.npz"
    if path.exists():
        return sparse.load_npz(path)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    order, parts, waiting = [], [], deque()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for where, texts in _transcript_batches(frame["row"].to_numpy()):
            order.append(where)
            waiting.append(pool.submit(_vectorise, texts))
            if len(waiting) > 2 * workers:              # keep only a few batches of text in flight
                parts.append(waiting.popleft().result())
        parts.extend(job.result() for job in waiting)
    out = sparse.vstack(parts, format="csr")[np.argsort(np.concatenate(order))]
    sparse.save_npz(path, out)
    return out
