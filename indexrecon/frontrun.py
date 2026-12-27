"""Hedge-fund side: forecast, size and backtest trades around index demand.

Three strategies, all on factor-hedged returns and traded at closing prices:
  anticipate  enter when the ranking snapshot is known, before the announcement
              (needs `Dataset.predictions`; wrong guesses are closed at A+1)
  announce    build from the first close after the news (A+1), sell to the index funds at E
  reversal    provide liquidity at E, i.e. take the other side, and hold for the reversal
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .config import Config
from .eventstudy import cluster_mean
from .panel import EventPanel, build_panel, net_demand
from .schema import Dataset
from .tcost import CostModel, SqrtCost


def strategy_rows(ds: Dataset, p: EventPanel, cfg: Config, name: str) -> tuple[EventPanel, np.ndarray, np.ndarray, int]:
    """Tradable rows with entry/exit columns (positions held over (entry, exit])."""
    if name != "anticipate":
        q = p.subset(p.ev.group != "reweight")
        if name == "announce":
            return q, q.col("A", 1), q.col("E", 0), 1
        return q, q.col("E", 0), q.col("E", cfg.reversal_days), -1
    if ds.predictions is None or "rank_date" not in ds.events:
        raise ValueError("the anticipate strategy needs predictions and rank_date")
    d = net_demand(ds, cfg, ds.predictions)
    act = p.ev[p.ev.group != "reweight"][["announce_date", "trade_date", "stock_id", "Q"]]
    d = d.merge(act.rename(columns={"Q": "Q_act"}), how="left", on=["announce_date", "trade_date", "stock_id"])
    d = d.merge(ds.events.groupby(["announce_date", "trade_date"], as_index=False).rank_date.max(),
                on=["announce_date", "trade_date"])
    q = build_panel(ds, cfg, "style", demand=d)
    pos = pd.Series(np.arange(len(ds.dates)), index=ds.dates)
    entry = q.pre + pos[q.ev.rank_date].to_numpy() - q.ev.iA.to_numpy()
    right = np.sign(q.ev.Q_act.fillna(0)) == np.sign(q.ev.Q)
    q.ev["correct"] = right
    return q, entry, np.where(right, q.col("E", 0), q.col("A", 1)), 1


def _position(q: EventPanel, entry, exit_, leg, ramp: str) -> np.ndarray:
    """Fraction of the full position held during each day. The non-auction leg is spread
    evenly over `leg` closes: ramp='in' builds up after entry, ramp='out' winds down."""
    j = np.arange(q.ar.shape[1])[None, :]
    en, ex, d = (np.asarray(v)[:, None] for v in (entry, exit_, leg))
    f = (j - en) / d if ramp == "in" else (ex - j + 1) / d
    return np.where((j > en) & (j <= ex), np.minimum(f, 1.0), 0.0)


def forecast(q: EventPanel, payoff: np.ndarray, i_entry: np.ndarray, i_exit: np.ndarray, min_clusters: int):
    """Walk-forward alpha = k * |x|, with k from events that had fully closed before entry.

    k is shrunk by max(0, 1 - 1/t^2), so weak historical evidence means small positions.
    """
    x, s = q.ev.x.abs().to_numpy(), q.ev.sigma.to_numpy()
    cl = q.ev.cluster.to_numpy()
    alpha, kh = np.zeros(len(x)), {}
    for c in np.unique(cl):
        j = cl == c
        tr = (i_exit < i_entry[j].min()) & np.isfinite(payoff)
        if len(np.unique(cl[tr])) < max(min_clusters, 2):   # one date has no standard error
            continue
        xx, yy = x[tr] / s[tr], payoff[tr] / s[tr]
        k = (xx * yy).sum() / (xx ** 2).sum()
        u = pd.Series(xx * (yy - k * xx)).groupby(cl[tr]).sum()
        G = len(u)
        t = k / (np.sqrt((u ** 2).sum() * G / (G - 1)) / (xx ** 2).sum())
        k *= max(0.0, 1 - 1 / t ** 2)
        kh[c] = k
        alpha[j] = max(k, 0.0) * x[j]
    return alpha, kh


def size_positions(alpha, q: EventPanel, days, leg, cfg: Config, cost: CostModel):
    """Maximise alpha'q - costs - (risk aversion / 2 NAV) * idio variance, name by name.

    Factor risk is hedged, so the problem separates. The optimum is found by golden
    section on a concave objective, so any convex house cost model works. Caps:
    participation in ADV, NAV per name, and gross exposure. One leg trades over `leg`
    normal days; the other meets the index funds at the trade-date close, where available
    liquidity is ADV plus the passive flow itself.
    """
    ev = q.ev
    adv, sg, hs = (ev[c].to_numpy() for c in ("adv", "sigma", "half_spread"))
    flow = q.ev.Q.abs().to_numpy()

    def tc(n, meets_flow=True):
        liq = adv + flow * meets_flow
        return n * (cost.cost_frac(n, adv, sg, hs, leg) + cost.cost_frac(n, liq, sg, hs, 1.0)
                    + 2 * cfg.hedge_cost_bps / 1e4)

    def obj(n):
        return alpha * n - tc(n) - 0.5 * cfg.risk_aversion / cfg.nav * sg ** 2 * days * n ** 2

    lo, hi = np.zeros(len(ev)), np.minimum(cfg.max_participation * adv * leg, cfg.max_name * cfg.nav)
    g = (np.sqrt(5) - 1) / 2
    for _ in range(60):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        up = obj(a) < obj(b)
        lo, hi = np.where(up, a, lo), np.where(up, hi, b)
    n = 0.5 * (lo + hi)
    n = np.where((obj(n) > 0) & (alpha > 0), n, 0.0)
    gross = pd.Series(n).groupby(ev.cluster.to_numpy()).transform("sum").to_numpy()
    n = n * np.minimum(1.0, cfg.max_gross * cfg.nav / np.maximum(gross, 1.0))
    # an incorrect prediction is unwound in ordinary volume, without the passive flow
    return n, tc(n, q.ev["correct"].to_numpy() if "correct" in q.ev else True)


def backtest(ds: Dataset, p: EventPanel, cfg: Config, name: str, cost: CostModel | None = None) -> dict:
    """Walk-forward backtest. Returns trades, daily P&L and summary statistics."""
    cost = cost or SqrtCost(cfg.impact_coef)
    q, en, ex, direction = strategy_rows(ds, p, cfg, name)
    offs = q.ev.iA.to_numpy() - q.pre
    # drop trades whose holding period runs past the end of the sample
    live = ex + offs < len(ds.dates)
    q, en, ex, offs = q.subset(live), np.asarray(en)[live], np.asarray(ex)[live], offs[live]
    side = direction * np.sign(q.ev.Q.to_numpy())
    planned = q.col("E", 0) - en if name != "reversal" else ex - en
    leg = np.clip(planned // 2, 1, cfg.leg_days)
    held = _position(q, en, ex, leg, "out" if name == "reversal" else "in")
    path = held * np.nan_to_num(q.ar) * side[:, None]
    payoff = path.sum(1)
    alpha, kh = forecast(q, payoff, en + offs, ex + offs, cfg.min_train_clusters)
    days = held.sum(1)
    n, tc = size_positions(alpha, q, planned, leg, cfg, cost)
    fee = np.where(side < 0, np.where(q.ev.Q > 0, cfg.borrow_bps_add, cfg.borrow_bps_del), 0) / 1e4 * days * 1.4 / 365
    borrow = n * fee
    pnl = pd.Series(0.0, index=ds.dates)
    arr = pnl.to_numpy().copy()
    for i in np.flatnonzero(n > 0):
        k = np.flatnonzero(held[i] > 0)
        arr[k + offs[i]] += n[i] * path[i, k]
        arr[en[i] + offs[i]] -= tc[i] / 2
        arr[ex[i] + offs[i]] -= tc[i] / 2 + borrow[i]
    pnl[:] = arr
    tr = q.ev.assign(side=side, notional=n, alpha=alpha, payoff=payoff, gross_pnl=n * payoff, tcost=tc,
                     borrow=borrow, net_pnl=n * payoff - tc - borrow, days=days)
    eligible = sorted(kh)
    if not eligible:
        return dict(trades=tr, pnl=pnl.iloc[:0], stats=dict(strategy=name, nav=cfg.nav, dates=0))
    # evaluation span starts at the first date the model was allowed to trade
    d = pnl.iloc[(en + offs)[(q.ev.cluster == eligible[0]).to_numpy()].min():]
    yrs = len(d) / 252
    t = tr[tr.notional > 0]
    by = t.groupby("cluster").net_pnl.sum()
    # equal-weighted, unsized benchmark of the raw signal over the same dates
    e = tr[tr.cluster.isin(eligible)]
    m, se, _ = cluster_mean(e.payoff.to_numpy(), e.cluster.to_numpy())
    cum = d.cumsum() / cfg.nav
    st = dict(strategy=name, nav=cfg.nav, dates=len(eligible), dates_traded=len(by), trades=len(t),
              signal_mean=m, signal_t=m / se,
              gross_traded=t.notional.sum(), gross_pnl=t.gross_pnl.sum(), costs=(t.tcost + t.borrow).sum(),
              net_pnl=t.net_pnl.sum(), net_bps_per_trade=1e4 * t.net_pnl.sum() / max(t.notional.sum(), 1),
              ann_return=d.sum() / cfg.nav / yrs, ann_vol=d.std() / cfg.nav * np.sqrt(252),
              sharpe=d.mean() / d.std() * np.sqrt(252) if d.std() > 0 else np.nan,
              hit_dates=(by > 0).mean() if len(by) else np.nan, max_drawdown=(cum - cum.cummax()).min())
    if "correct" in tr:
        st["precision"] = float(tr.correct.mean())
    return dict(trades=tr, pnl=d, stats=st)


def capacity(ds, p, cfg, name, navs=(50e6, 100e6, 250e6, 500e6, 1e9, 2.5e9, 5e9, 1e10), cost=None) -> pd.DataFrame:
    """Net P&L as capital grows. Own impact is charged; crowding by others is not modelled."""
    return pd.DataFrame([backtest(ds, p, replace(cfg, nav=v), name, cost)["stats"] for v in navs])


def cost_sensitivity(ds, p, cfg, name, mults=(0.5, 1.0, 1.5, 2.0)) -> pd.DataFrame:
    out = []
    for m in mults:
        c = replace(cfg, impact_coef=cfg.impact_coef * m)
        out.append(dict(impact_mult=m, **backtest(ds, p, c, name)["stats"]))
    return pd.DataFrame(out)
