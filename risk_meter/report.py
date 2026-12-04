"""Analytics + dashboard generation. Produces a JSON payload consumed by templates/dashboard.html."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as B
from .signals import Params

TEMPLATE = Path(__file__).resolve().parent / "templates" / "dashboard.html"
FLAGS = ["s1_volatility", "s2_breadth", "s3_stock_vol", "s4_credit"]
FLAG_NAMES = {"s1_volatility": "Rising volatility", "s2_breadth": "Breadth weakening",
              "s3_stock_vol": "Single-stock volatility", "s4_credit": "Credit stress"}


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, pd.Timestamp):
        return x.strftime("%Y-%m-%d")
    return x


def _series(s: pd.Series, nd: int = 4):
    return [None if pd.isna(v) else round(float(v), nd) for v in s]


def forward_returns_by_score(px: pd.Series, score: pd.Series, h: int = 21) -> pd.DataFrame:
    """Mean/vol/hit-rate of the index's next-h-day return, conditional on today's score.

    Overlapping windows: treat as descriptive, not as independent observations.
    """
    fwd = px.shift(-h) / px - 1
    daily = px.pct_change().shift(-1)
    df = pd.DataFrame({"score": score, "fwd": fwd.reindex(score.index), "d1": daily.reindex(score.index)}).dropna()
    g = df.groupby("score")
    return pd.DataFrame({
        "days": g.size(),
        "mean_fwd": g["fwd"].mean(),
        "hit_rate": g["fwd"].apply(lambda x: (x > 0).mean()),
        "ann_vol_next_day": g["d1"].std() * np.sqrt(252),
        "worst_fwd": g["fwd"].min(),
    })


def drawdown_episodes(r: pd.Series, n: int = 6, strat: pd.Series | None = None) -> list[dict]:
    dd = B.drawdown(r)
    eps, in_dd, start = [], False, None
    for t, v in dd.items():
        if v < 0 and not in_dd:
            in_dd, start = True, t
        elif v == 0 and in_dd:
            in_dd = False
            eps.append((start, t))
    if in_dd:
        eps.append((start, dd.index[-1]))
    rows = []
    for s, e in eps:
        seg = dd.loc[s:e]
        trough = seg.idxmin()
        row = {"start": s, "trough": trough, "end": e, "bench_dd": seg.min()}
        if strat is not None:
            sr = strat.loc[s:trough]
            row["strategy_ret"] = (1 + sr).prod() - 1
        rows.append(row)
    rows.sort(key=lambda d: d["bench_dd"])
    return rows[:n]


def sweep(spy, sig, irx, cost_bps):
    out = []
    for freq, fname in [("D", "Daily"), ("W", "Weekly"), ("M", "Monthly")]:
        for th in (2, 3, 4):
            bt = B.run(spy, B.sample((sig["score"] < th).astype(float), freq), irx, cost_bps)
            out.append({"Rule": f"Cash if score ≥ {th}", "Rebalance": fname,
                        **B.perf_stats(bt["strategy"], bt["cash"]), **B.trade_stats(bt)})
        bt = B.run(spy, B.sample(1 - sig["score"] / 4, freq), irx, cost_bps)
        out.append({"Rule": "Graded: 1 − score/4", "Rebalance": fname,
                    **B.perf_stats(bt["strategy"], bt["cash"]), **B.trade_stats(bt)})
    for f in FLAGS:
        bt = B.run(spy, (~sig[f]).astype(float), irx, cost_bps)
        out.append({"Rule": f"{FLAG_NAMES[f]} alone", "Rebalance": "Daily",
                    **B.perf_stats(bt["strategy"], bt["cash"]), **B.trade_stats(bt)})
    return out


def build_payload(market: pd.DataFrame, fred: pd.DataFrame, sig: pd.DataFrame, p: Params,
                  freq: str = "D", cost_bps: float = 5.0) -> dict:
    spy = market["SPY"].dropna()
    irx = market["IRX"]
    target = B.sample((~sig["risk_off"]).astype(float), freq)
    bt = B.run(spy, target, irx, cost_bps)
    sma = B.run(spy, B.ten_month_sma_signal(spy).reindex(sig.index), irx, cost_bps)
    idx = bt.index

    stats = {
        "Risk meter": {**B.perf_stats(bt["strategy"], bt["cash"]), **B.trade_stats(bt)},
        "Buy & hold SPY": B.perf_stats(bt["bench"], bt["cash"]),
        "10-month SMA": {**B.perf_stats(sma["strategy"].reindex(idx), bt["cash"]),
                         **B.trade_stats(sma.reindex(idx).dropna())},
        "T-bills": B.perf_stats(bt["cash"], bt["cash"]),
    }
    cal = pd.DataFrame({"Risk meter": B.calendar_returns(bt["strategy"]),
                        "Buy & hold SPY": B.calendar_returns(bt["bench"]),
                        "10-month SMA": B.calendar_returns(sma["strategy"].reindex(idx).fillna(0))})
    fwd = forward_returns_by_score(spy, sig["score"])

    last = sig.iloc[-1]
    regime = sig["risk_off"]
    changes = regime.ne(regime.shift())
    last_change = regime.index[changes][-1]

    # FRED HY yield minus 10y Treasury (only ~3y of free ICE BofA history on FRED) - context only
    hy = (fred["HY_YIELD"] - fred["UST10Y"]).dropna()
    hy_chg = hy.diff(p.credit_window)

    current = {
        "date": sig.index[-1], "score": int(last["score"]), "risk_off": bool(last["risk_off"]),
        "regime_since": last_change, "days_in_regime": int((sig.index >= last_change).sum()),
        "flags": {f: bool(last[f]) for f in FLAGS},
        "spy": spy.iloc[-1], "spy_1m": spy.iloc[-1] / spy.iloc[-22] - 1,
        "vix": last["VIX"], "vix_normal": last["VIX_normal"], "vix_trend": last["VIX_trend"],
        "vix3m": last["VIX3M"], "vix3m_normal": last["VIX3M_normal"], "vix3m_trend": last["VIX3M_trend"],
        "pct200": last["pct_above_200d"], "pct50": last["pct_above_50d"],
        "pct50_chg": sig["pct_above_50d"].diff(p.breadth_drop_window).iloc[-1],
        "stock_vol": last["median_stock_vol"], "stock_vol_normal": last["normal_stock_vol"],
        "stock_vol_ratio": last["stock_vol_ratio"], "credit_rel": last["credit_rel"],
        "hy_spread": hy.iloc[-1] if len(hy) else None,
        "hy_spread_chg": hy_chg.iloc[-1] if len(hy_chg.dropna()) else None,
        "hy_spread_date": hy.index[-1] if len(hy) else None,
        "score_5d_ago": int(sig["score"].iloc[-6]),
    }
    eq = lambda r: (1 + r).cumprod()  # noqa: E731
    series = {
        "dates": [d.strftime("%Y-%m-%d") for d in idx],
        "eq_strategy": _series(eq(bt["strategy"])), "eq_bench": _series(eq(bt["bench"])),
        "eq_sma": _series(eq(sma["strategy"].reindex(idx).fillna(0))),
        "dd_strategy": _series(B.drawdown(bt["strategy"])), "dd_bench": _series(B.drawdown(bt["bench"])),
        "weight": _series(bt["weight"], 2),
    }
    s2 = sig.reindex(idx)
    for c in ["score", "VIX", "VIX3M", "VIX_normal", "VIX3M_normal", "pct_above_200d", "pct_above_50d",
              "stock_vol_ratio", "credit_rel"] + FLAGS:
        series[c] = _series(s2[c].astype(float), 4)
    hy_df = {"dates": [d.strftime("%Y-%m-%d") for d in hy.index], "spread": _series(hy, 3)}

    payload = {
        "asof": sig.index[-1], "params": p.to_dict(), "freq": freq, "cost_bps": cost_bps,
        "n_members": int(sig.attrs.get("n_members", 0)),
        "start": idx[0], "current": current, "stats": stats,
        "calendar": {"years": [int(y) for y in cal.index], **{k: _series(v, 4) for k, v in cal.items()}},
        "fwd": {"score": [int(s) for s in fwd.index], **{k: _series(v, 4) for k, v in fwd.items()}},
        "episodes": drawdown_episodes(bt["bench"], 6, bt["strategy"]),
        "sweep": sweep(spy, sig, irx, cost_bps), "series": series, "hy": hy_df,
    }
    return _clean(payload), bt


def write_dashboard(payload: dict, out_dir: Path) -> tuple[Path, Path]:
    """Writes index.html + data.json (for hosting) and dashboard_standalone.html (data inline, opens from disk)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tpl = TEMPLATE.read_text()
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    (out_dir / "data.json").write_text(data)
    (out_dir / "index.html").write_text(tpl.replace("/*__INLINE_DATA__*/", ""))
    safe = data.replace("</", "<\\/")
    standalone = out_dir.parent / "dashboard_standalone.html"
    standalone.write_text(tpl.replace("/*__INLINE_DATA__*/", f"window.RM_DATA={safe};"))
    return out_dir / "index.html", standalone
