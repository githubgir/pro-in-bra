"""Free-data study: S&P 500 changes (2019 on) and Nasdaq-100 annual reconstitutions.

Sources
  membership   github.com/fja05680/sp500 (MIT): dated changes with reason and S&P notice link
               Wikipedia "Nasdaq-100", one pinned revision (CC BY-SA)
  prices       Yahoo Finance daily bars, splits and share counts; ETFs as hedge factors

What free data cannot provide is approximated and listed in `Dataset.notes`: true index
weights, float, passive AUM, and prices of delisted companies.
"""
from __future__ import annotations

import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import Dataset

SP_URL = "https://raw.githubusercontent.com/fja05680/sp500/master/inputs/sp500_changes.csv"
NDX_URL = "https://en.wikipedia.org/w/index.php?title=Nasdaq-100&oldid=1340907033&action=raw"
YH = "https://query1.finance.yahoo.com"
START, END = "2017-01-01", "2026-12-26"

# Approximate, judgement-based inputs. Replace with your own AUM series.
PASSIVE_OWNERSHIP = {"SP500": 0.17, "NDX100": 0.022}   # passive AUM / index market cap
CAP_PER_POINT = {"SP500": 8.4e9, "NDX100": 1.25e9}     # index market cap / index level
LEVEL = {"SP500": "^GSPC", "NDX100": "^NDX"}

# Symbols that changed after the event (Yahoo files history under the newest symbol).
ALIAS = {"GPS": "GAP", "ADS": "BFH", "HFC": "DINO", "CDAY": "DAY"}
# Checked by hand: the data filed under the symbol is not the index member's.
BAD = {"DINO": "share count predates the HollyFrontier merger", "ECHO": "share count belongs to an earlier ECHO",
       "AMCR": "price history is the acquirer's, not Bemis"}
# Factor = long ETF minus short ETF. Tradable, so the abnormal return is a hedged P&L.
FACTORS = {"MKT": ("SPY", None), "SIZE": ("IWM", "SPY"), "VALUE": ("IWD", "IWF"), "MOM": ("MTUM", "SPY"),
           "QUALITY": ("QUAL", "SPY"), "LOWVOL": ("USMV", "SPY"), "TECH": ("XLK", "SPY")}


def _get(url: str, path: Path, tries: int = 3) -> bytes | None:
    """Cached GET. 404 is remembered as an empty file."""
    if path.exists():
        return path.read_bytes() or None
    path.parent.mkdir(parents=True, exist_ok=True)
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            b = urllib.request.urlopen(req, timeout=30).read()
            path.write_bytes(b)
            return b
        except urllib.error.HTTPError as e:
            if e.code == 404:
                path.write_bytes(b"")
                return None
            if i == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if i == tries - 1:
                raise
        time.sleep(2 * (i + 1))


def announce_from_url(u) -> pd.Timestamp:
    """S&P press-release links embed the announcement date."""
    m = re.search(r"announcements/(\d{8})-", str(u)) or re.search(r"press\.spglobal\.com/(\d{4}-\d\d-\d\d)", str(u))
    return pd.to_datetime(m.group(1)) if m else pd.NaT


def sp500_changes(cache: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(io.BytesIO(_get(SP_URL, cache / "sp500_changes.csv")), parse_dates=["date"])
    ren = raw[(raw.reason == "rename") & (raw.action == "remove")]
    renames = {(r.ticker, r.date): r.related for r in ren.itertuples()}
    d = raw[(raw.date >= "2019-01-01") & (raw.reason != "rename")].copy()
    d["announce"] = d.source.map(announce_from_url)
    d["index_id"] = "SP500"
    # an index fund's choice, not a corporate action, must drive the trade
    d["clean"] = np.where(d.action == "add", d.reason.isin(["market cap", "replacement"]), d.reason == "market cap")
    return d[["index_id", "date", "announce", "action", "ticker", "company", "reason", "clean"]], renames


def parse_ndx(txt: str) -> pd.DataFrame:
    """Annual reconstitution rows of the change table in the wikitext."""
    body = txt[txt.index('id="changes"'):]
    body = body[:body.index("\n|}")]
    rows, date = [], None
    clean = lambda c: re.sub(r"<ref.*?(</ref>|/>)", "", c).strip()
    for r in re.split(r"\n\|-[^\n]*", body)[1:]:
        cells = [clean(re.sub(r"^\s*rowspan[^|]*\|", "", c)) for c in re.split(r"\n\||\|\|", "\n" + r.strip("\n"))[1:]]
        if len(cells) < 5:
            continue
        d = pd.to_datetime(cells[0], errors="coerce")
        if pd.notna(d):
            date, cells = d, cells[1:]
        if "nnual index reconstitution" not in " ".join(cells) or date is None:
            continue
        nm = [re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", c) for c in cells]
        for act, t, c in (("add", nm[0], nm[1]), ("remove", nm[2], nm[3])):
            if re.fullmatch(r"[A-Z.]{1,5}", t):
                rows.append((date, act, t, c))
    return pd.DataFrame(rows, columns=["date", "action", "ticker", "company"])


def ndx_changes(cache: Path) -> pd.DataFrame:
    d = parse_ndx(_get(NDX_URL, cache / "ndx.wiki").decode())
    d = d[d.date >= "2018-06-01"].drop_duplicates(["date", "action", "ticker"]).copy()
    # announced on the second Friday of December, ten days before the effective Monday
    d["announce"] = d.date - pd.Timedelta(days=10)
    return d.assign(index_id="NDX100", reason="annual reconstitution", clean=True)


def _yahoo(sym: str, cache: Path) -> dict | None:
    p1, p2 = (int(pd.Timestamp(x).timestamp()) for x in (START, END))
    s = urllib.parse.quote(sym)
    b = _get(f"{YH}/v8/finance/chart/{s}?period1={p1}&period2={p2}&interval=1d&events=split", cache / f"px_{sym}.json")
    r = json.loads(b)["chart"]["result"][0] if b else {}
    if "timestamp" not in r:
        return None
    q = r["indicators"]["quote"][0]
    ix = pd.to_datetime(r["timestamp"], unit="s").normalize()
    df = pd.DataFrame(dict(close=q["close"], volume=q["volume"], adj=r["indicators"]["adjclose"][0]["adjclose"]),
                      index=ix, dtype=float)
    df = df[~df.index.duplicated(keep="last")]
    out = dict(px=df, name=r["meta"].get("longName") or "", shares=None)
    if sym.startswith("^"):
        return out
    b = _get(f"{YH}/ws/fundamentals-timeseries/v1/finance/timeseries/{s}?symbol={s}&type=shares_out"
             f"&period1={p1}&period2={p2}", cache / f"sh_{sym}.json")
    res = json.loads(b)["timeseries"]["result"][0] if b else {}
    if "shares_out" in res:
        sh = pd.Series(res["shares_out"], index=pd.to_datetime(res["timestamp"], unit="s").normalize(), dtype=float)
        sh = sh.groupby(level=0).last()
        # prices are split-adjusted but share counts are not
        for sp in (r.get("events") or {}).get("splits", {}).values():
            sh[sh.index < pd.Timestamp(sp["date"], unit="s").normalize()] *= sp["numerator"] / sp["denominator"]
        # a long median removes counts that Yahoo updated a few weeks late around splits
        out["shares"] = sh.reindex(df.index, method="ffill").bfill().rolling(120, min_periods=1, center=True).median()
    return out


def _similar(a: str, b: str) -> bool:
    w = lambda s: {x for x in re.sub(r"[^a-z0-9 ]", " ", s.lower().replace("'", "")).split()
                   if x not in {"inc", "the", "corp", "company", "co", "group", "holdings", "plc", "ltd", "class", "a"}}
    x, y = w(a), w(b)
    return bool(x & y) or "".join(sorted(x))[:4] == "".join(sorted(y))[:4]


def build(cache_dir: str | Path = "data/cache") -> tuple[Dataset, pd.DataFrame]:
    """Return the dataset and an audit table with the fate of every index change."""
    cache = Path(cache_dir)
    sp, renames = sp500_changes(cache)
    chg = pd.concat([sp, ndx_changes(cache)], ignore_index=True)

    def current(t, date):
        """Follow symbol changes that happened after the event."""
        for (old, d), new in sorted(renames.items(), key=lambda kv: kv[0][1]):
            if old == t and d >= date:
                t = new
        return ALIAS.get(t, t).replace(".", "-")

    chg["sym"] = [current(t, d) for t, d in zip(chg.ticker, chg.date)]
    etfs = sorted({e for p in FACTORS.values() for e in p if e})
    syms = sorted(set(chg.sym[chg.clean])) + etfs + list(LEVEL.values())
    with ThreadPoolExecutor(6) as ex:
        px = dict(zip(syms, ex.map(lambda s: _yahoo(s, cache), syms)))
    cal = px["SPY"]["px"].index
    get = lambda s, c: px[s]["px"][c].reindex(cal)

    # ---- screen every change and record why it was dropped
    status = []
    tdate, adate = [], []
    for r in chg.itertuples():
        i = cal.searchsorted(r.date)
        trade = cal[i - 1] if 0 < i else pd.NaT            # last close before effectiveness
        ann = cal[cal.searchsorted(r.announce, side="right") - 1] if pd.notna(r.announce) else pd.NaT
        tdate.append(trade); adate.append(ann)
        d = px.get(r.sym)
        if not r.clean:
            st = f"excluded: {r.reason}"
        elif r.sym in BAD:
            st = "bad match: " + BAD[r.sym]
        elif pd.isna(ann):
            st = "no documented announcement date"
        elif i >= len(cal) or not 2 <= cal.get_loc(trade) - cal.get_loc(ann) <= 30:
            st = "announcement gap outside 2-30 trading days"
        elif d is None:
            st = "no price history (delisted)"
        elif d["px"].close[:ann].notna().sum() < 90:
            st = "under 90 days of prior trading"
        elif d["px"].close.reindex([ann, trade]).isna().any():
            st = "not trading through the event"
        elif d["name"] and not _similar(d["name"], r.company) and r.sym == r.ticker.replace(".", "-"):
            st = "used (name differs: check)"
        else:
            st = "used"
        status.append(st)
    chg["announce_date"], chg["trade_date"], chg["status"] = adate, tdate, status
    chg["yahoo_name"] = [px[s]["name"] if px.get(s) else "" for s in chg.sym]
    use = chg[chg.status.str.startswith("used")].copy()

    cols = sorted(set(use.sym))
    frame = lambda c: pd.DataFrame({s: get(s, c) for s in cols}, index=cal)
    adj, close, vol = frame("adj"), frame("close"), frame("volume")
    shares = pd.DataFrame({s: px[s]["shares"].reindex(cal) if px[s]["shares"] is not None
                           else pd.Series(np.nan, cal) for s in cols})
    mcap = shares * close
    fac = {k: get(a, "adj").pct_change() - (get(b, "adj").pct_change() if b else 0) for k, (a, b) in FACTORS.items()}

    use["event_id"] = (use.index_id + "_" + use.trade_date.dt.strftime("%Y%m%d") + "_"
                       + use.announce_date.dt.strftime("%m%d"))
    icap = {ix: get(LEVEL[ix], "close") * CAP_PER_POINT[ix] for ix in LEVEL}
    wt = [mcap.at[r.trade_date, r.sym] / icap[r.index_id][r.trade_date] for r in use.itertuples()]
    use["w"] = wt
    nocap = ~(np.array([mcap.at[r.trade_date, r.sym] for r in use.itertuples()]) > 1e9)
    chg.loc[use.index[nocap], "status"] = "missing or implausible share count"
    use = use[~nocap]
    is_add = use.action == "add"
    weights = pd.DataFrame(dict(event_id=use.event_id, stock_id=use.sym, w_before=np.where(is_add, 0, use.w),
                                w_after=np.where(is_add, use.w, 0))).drop_duplicates(["event_id", "stock_id"])
    ev = use[["event_id", "index_id", "announce_date", "trade_date"]].drop_duplicates("event_id")
    aum = pd.concat([pd.DataFrame(dict(index_id=ix, date=cal, passive_aum=(icap[ix] * PASSIVE_OWNERSHIP[ix]).ffill().to_numpy()))
                     for ix in LEVEL], ignore_index=True).dropna()
    ds = Dataset(name="real", returns=adj.pct_change(fill_method=None), dollar_volume=close * vol, mcap=mcap,
                 events=ev.sort_values("trade_date").reset_index(drop=True), weights=weights.reset_index(drop=True),
                 aum=aum, factor_returns=pd.DataFrame(fac))
    ds.notes += ds.validate()
    ds.notes += [
        f"Passive AUM is assumed to be {PASSIVE_OWNERSHIP['SP500']:.0%} of S&P 500 and "
        f"{PASSIVE_OWNERSHIP['NDX100']:.1%} of Nasdaq-100 market cap (approximation, not a sourced series).",
        "Weights are full market cap over estimated index cap: no float adjustment and no Nasdaq-100 capping.",
        "Offsetting S&P MidCap 400 / SmallCap 600 flows are not observed, so net demand is overstated for migrating stocks.",
        "Companies that later delisted are mostly missing from Yahoo (survivorship).",
    ]
    return ds, chg
