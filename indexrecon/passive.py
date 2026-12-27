"""Passive side: what index funds lose by trading at the reconstitution close.

The benchmark buys at the same distorted price, so none of this appears as tracking
difference. It has to be measured against a counterfactual price:
  run_up    announcement close -> trade close. Upper bound: part may be information.
  reversal  trade close -> E + reversal_days. The part that proves temporary, a clean
            wealth transfer from index holders to liquidity providers.
House transaction costs are *not* added to these: the closing price already contains the
impact of the passive flow, so adding modelled impact would count it twice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .eventstudy import windows
from .panel import EventPanel
from .schema import Dataset
from .tcost import CostModel, SqrtCost


def _index_rows(ds: Dataset, p: EventPanel) -> pd.DataFrame:
    """One row per index event and stock, linked to its row in the event panel."""
    w = ds.weights.merge(ds.events[["event_id", "index_id", "announce_date", "trade_date"]], on="event_id")
    key = ["announce_date", "trade_date", "stock_id"]
    link = p.ev[key].assign(row=np.arange(len(p.ev)))
    w = w.merge(link, on=key, how="left")
    a = pd.merge_asof(ds.events.sort_values("announce_date"), ds.aum.sort_values("date"),
                      left_on="announce_date", right_on="date", by="index_id")
    w = w.merge(a[["event_id", "passive_aum"]], on="event_id")
    w["dw"] = w.w_after - w.w_before
    w["q"] = w.dw * w.passive_aum
    return w


def index_cost(ds: Dataset, p: EventPanel, cfg: Config) -> pd.DataFrame:
    """Dollar and bps-of-AUM cost for each index reconstitution."""
    w = _index_rows(ds, p)
    ok = w.row.notna()
    r = w.row[ok].astype(int).to_numpy()
    W = windows(cfg)
    for src, suf in (("ar", ""),) + ((("truth", "_true"),) if p.truth is not None else ()):
        up, rv = p.car(*W["run_up"], src), p.car(*W["reversal"], src)
        w.loc[ok, "run_up" + suf] = w.q[ok] * (1 - 1 / (1 + up[r]))
        w.loc[ok, "reversal" + suf] = -w.q[ok] * rv[r]
    w["priced"] = w.q.abs().where(ok, 0)
    cols = [c for c in w if c.startswith(("run_up", "reversal"))]
    g = w.assign(turn=w.dw.abs()).groupby(["index_id", "event_id", "trade_date"])
    # min_count: an event without post-trade data is missing, not a zero cost
    out = pd.concat([g[cols].sum(min_count=1), g.passive_aum.first(), g.turn.sum() / 2,
                     (g.priced.sum() / g.q.apply(lambda s: s.abs().sum())).rename("coverage")], axis=1).reset_index()
    for c in cols:
        out[c + "_bps"] = out[c] / out.passive_aum * 1e4
    return out


def cost_summary(ic: pd.DataFrame) -> pd.DataFrame:
    """Annual cost by index: events are summed within calendar years, then averaged."""
    rows = []
    for ix, d in ic.groupby("index_id"):
        for c in ("run_up", "reversal"):
            v = d[d[c].notna()]
            y = v.groupby(v.trade_date.dt.year)[[k for k in (c, c + "_bps", c + "_true_bps") if k in v]].sum()
            n = len(y)
            row = dict(index_id=ix, measure=c, years=n, events=len(v), bps_per_year=y[c + "_bps"].mean(),
                       se=y[c + "_bps"].std() / np.sqrt(n) if n > 1 else np.nan, usd_per_year=y[c].mean())
            if c + "_true_bps" in y:
                row["true_bps"] = y[c + "_true_bps"].mean()
            rows.append(row)
    return pd.DataFrame(rows)


SCHEDULES = {
    "Trade-date close (benchmark)": lambda p: [(("E", 0), 1.0)],
    "First close after news": lambda p: [(("A", 1), 1.0)],
    "Spread: news to trade date": None,                       # handled below, gap varies
    "Half early, half at close": lambda p: [(("A", 1), .5), (("E", 0), .5)],
    "Spread: E-2 to E+2": lambda p: [(("E", k), .2) for k in range(-2, 3)],
    "Spread: E to E+9": lambda p: [(("E", k), .1) for k in range(10)],
    "Spread: E+1 to E+20": lambda p: [(("E", k), .05) for k in range(1, 21)],
}


def schedule_matrix(p: EventPanel, name: str) -> np.ndarray:
    """rows x days matrix of trade fractions (rows sum to one)."""
    m = np.zeros_like(p.ar)
    r = np.arange(len(p.ev))
    if SCHEDULES[name] is None:
        j = np.arange(m.shape[1])[None, :]
        on = (j >= p.col("A", 1)[:, None]) & (j <= p.col("E", 0)[:, None])
        return on / on.sum(1, keepdims=True)
    for (a, k), f in SCHEDULES[name](p):
        np.add.at(m, (r, np.maximum(p.col(a, k), p.pre + 1)), f)
    return m


def execution_frontier(ds: Dataset, p: EventPanel, cfg: Config, cost: CostModel | None = None) -> pd.DataFrame:
    """Expected saving vs tracking error of trading away from the benchmark close.

    For one fund of `cfg.fund_aum`, small enough not to move the event price path itself.
    Its own trades off the closing auction pay the full transaction-cost model.
    """
    cost = cost or SqrtCost(cfg.impact_coef)
    w = _index_rows(ds, p)
    w = w[w.row.notna()]
    ar = np.nan_to_num(p.ar)
    adv, sg, hs = (p.ev[c].to_numpy() for c in ("adv", "sigma", "half_spread"))
    base = schedule_matrix(p, "Trade-date close (benchmark)")
    e_col = p.col("E", 0)
    # events need complete post-trade data to compare late schedules fairly
    full = (p.ev.iE + 20 < len(ds.dates)).to_numpy()
    out = []
    for ix, wi in w.groupby("index_id"):
        r = wi.row.astype(int).to_numpy()
        keep = full[r]
        r, dw, yr, evn = r[keep], wi.dw.to_numpy()[keep], wi.trade_date.dt.year.to_numpy()[keep], wi.event_id.to_numpy()[keep]
        ny = len(np.unique(yr))
        for nm in SCHEDULES:
            f = schedule_matrix(p, nm)
            # active holding overnight into day j, per unit of target trade
            act = np.cumsum(f - base, axis=1)
            act = np.concatenate([np.zeros((len(act), 1)), act[:, :-1]], axis=1)
            day = dw[:, None] * act[r] * ar[r]
            daily = pd.DataFrame(day).groupby(evn).sum()
            save = daily.sum(axis=1)
            off = f.copy(); off[np.arange(len(f)), e_col] = 0
            n = np.abs(dw)[:, None] * cfg.fund_aum * off[r]
            tc = (n * cost.cost_frac(n, adv[r, None], sg[r, None], hs[r, None])).sum() / cfg.fund_aum
            yearly = save.groupby(pd.Series(yr, index=evn).groupby(level=0).first()).sum()
            out.append(dict(index_id=ix, schedule=nm, years=ny, gross_bps=1e4 * yearly.mean(),
                            se=1e4 * yearly.std() / np.sqrt(ny) if ny > 1 else np.nan,
                            tcost_bps=1e4 * tc / ny, net_bps=1e4 * (yearly.mean() - tc / ny),
                            te_bps=1e4 * np.sqrt((daily.to_numpy() ** 2).sum() / ny)))
    return pd.DataFrame(out)


def opportunity(ds: Dataset, p: EventPanel, cfg: Config) -> pd.DataFrame:
    """Dollar value of the price move on the *net* passive flow, by window, per year.

    This is the bridge between the two sides: what the flow pays is the ceiling on what
    others can earn. The run-in is mostly selection seen with hindsight, the
    announcement jump by those already positioned, the drift by anyone who reads the
    news, and the reversal by those providing liquidity at the close.
    """
    ny = p.ev.trade_date.dt.year.nunique()
    sgn = {"run_in": 1, "announce": 1, "drift": 1, "reversal": -1}
    rows = []
    for w, d in sgn.items():
        y = p.car(*windows(cfg)[w])
        v = pd.Series(d * p.ev.Q.to_numpy() * y).groupby(p.ev.trade_date.dt.year.to_numpy()).sum()
        rows.append(dict(window=w, usd_per_year=v.mean(), se=v.std() / np.sqrt(ny) if ny > 1 else np.nan,
                         bps_of_flow=1e4 * v.sum() / p.ev.Q.abs()[np.isfinite(y)].sum()))
    return pd.DataFrame(rows)
