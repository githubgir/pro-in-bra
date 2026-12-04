"""Free data loaders (Yahoo Finance via yfinance, FRED CSV, Wikipedia) with a local pickle cache."""
from __future__ import annotations

import io
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

CACHE = Path(__file__).resolve().parent.parent / "data" / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (risk-meter research script)"}

# Market-level series (all free on Yahoo Finance)
MARKET_TICKERS = {
    "SPY": "SPY",        # S&P 500 ETF (total return via adjusted close) - traded asset
    "GSPC": "^GSPC",     # S&P 500 price index
    "VIX": "^VIX",       # 30-day implied vol
    "VIX3M": "^VIX3M",   # 3-month implied vol
    "HYG": "HYG",        # iShares iBoxx USD High Yield Corporate Bond ETF
    "IEF": "IEF",        # iShares 7-10y Treasury ETF (duration-similar to HYG)
    "IRX": "^IRX",       # 13-week T-bill yield (cash return)
}

# FRED series (free CSV endpoint, no API key)
FRED_SERIES = {
    "HY_YIELD": "BAMLH0A0HYM2EY",  # ICE BofA US HY effective yield (FRED keeps ~3y history)
    "HY_OAS": "BAMLH0A0HYM2",      # ICE BofA US HY OAS
    "UST10Y": "DGS10",             # 10y Treasury constant maturity
    "UST5Y": "DGS5",
}


def _get(url: str, tries: int = 4, headers: dict | None = None):
    for attempt in range(tries):
        try:
            r = requests.get(url, headers=headers, timeout=30)
            r.raise_for_status()
            return r
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
    return None


def _cached(name: str, max_age_hours: float, fn):
    path = CACHE / f"{name}.pkl"
    if path.exists() and (time.time() - path.stat().st_mtime) < max_age_hours * 3600:
        return pd.read_pickle(path)
    obj = fn()
    pd.to_pickle(obj, path)
    return obj


def _yf_close(tickers: list[str], start: str) -> pd.DataFrame:
    df = yf.download(tickers, start=start, auto_adjust=True, progress=False, threads=True)
    close = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]]
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close


def load_market(start: str = "2005-01-01", refresh: bool = False) -> pd.DataFrame:
    def fetch():
        px = _yf_close(list(MARKET_TICKERS.values()), start)
        inv = {v: k for k, v in MARKET_TICKERS.items()}
        return px.rename(columns=inv)[list(MARKET_TICKERS)]
    return _cached("market", 0 if refresh else 12, fetch)


def load_fred(start: str = "2005-01-01", refresh: bool = False) -> pd.DataFrame:
    def fetch():
        out = {}
        for name, sid in FRED_SERIES.items():
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start}"
            r = _get(url)  # FRED stalls on some custom User-Agents; use the library default
            if r is None:  # FRED is optional context; the backtest does not depend on it
                continue
            s = pd.read_csv(io.StringIO(r.text), index_col=0, parse_dates=True, na_values=".").iloc[:, 0]
            out[name] = pd.to_numeric(s, errors="coerce")
        return pd.DataFrame(out)
    return _cached("fred", 0 if refresh else 12, fetch)


def sp500_constituents(refresh: bool = False) -> list[str]:
    """Current S&P 500 members from Wikipedia (note: survivorship bias for history)."""
    def fetch():
        r = _get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=UA)
        if r is None:
            raise RuntimeError("Could not download S&P 500 constituents from Wikipedia")
        tbl = pd.read_html(io.StringIO(r.text), attrs={"id": "constituents"})[0]
        return sorted(tbl["Symbol"].str.replace(".", "-", regex=False).tolist())
    return _cached("sp500_members", 0 if refresh else 24 * 7, fetch)


def load_constituent_prices(start: str = "2005-01-01", refresh: bool = False, chunk: int = 100) -> pd.DataFrame:
    def fetch():
        tickers = sp500_constituents(refresh)
        frames = []
        for i in range(0, len(tickers), chunk):
            for attempt in range(4):
                try:
                    frames.append(_yf_close(tickers[i:i + chunk], start))
                    break
                except Exception:  # noqa: BLE001 - network hiccups / rate limits
                    time.sleep(5 * (attempt + 1))
        px = pd.concat(frames, axis=1)
        return px.loc[:, ~px.columns.duplicated()].dropna(how="all", axis=1)
    return _cached("constituents", 0 if refresh else 12, fetch)
