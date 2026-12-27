"""Event panel: one row per (reconstitution date, stock) with net passive demand,
pre-event characteristics and daily abnormal returns around the event.

Timing convention: the announcement comes after the close of day A, so A+1 is the
first reaction day. Passive funds trade at the close of day E.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config
from .schema import Dataset
from .tcost import spread_proxy


SHRINK_DAYS = 60   # beta prior strength, chosen to minimise out-of-sample hedged volatility


@dataclass
class EventPanel:
    ev: pd.DataFrame        # characteristics; iA / iE are integer positions of A and E
    ar: np.ndarray          # rows x days abnormal returns; column 0 is A - pre_days
    pre: int
    post: int
    truth: np.ndarray | None = None

    def col(self, anchor: str, k: int) -> np.ndarray:
        """Column of day anchor+k for each row."""
        base = self.pre + (0 if anchor == "A" else (self.ev.iE - self.ev.iA).to_numpy())
        return np.broadcast_to(base + k, (len(self.ev),)).astype(int)

    def car(self, start: tuple[str, int], end: tuple[str, int], src: str = "ar") -> np.ndarray:
        """Cumulative abnormal return over [start, end], inclusive. NaN if data is thin."""
        m = getattr(self, src)
        a, b = self.col(*start), self.col(*end)
        j = np.arange(m.shape[1])[None, :]
        inside = (j >= a[:, None]) & (j <= b[:, None])
        ok = inside & ~np.isnan(m)
        n, need = ok.sum(1), inside.sum(1)
        out = np.where(ok, m, 0.0).sum(1)
        return np.where((need > 0) & (n >= 0.8 * need), out, np.nan)

    def subset(self, mask) -> "EventPanel":
        mask = np.asarray(mask)
        return EventPanel(self.ev[mask].reset_index(drop=True), self.ar[mask], self.pre, self.post,
                          None if self.truth is None else self.truth[mask])


# ------------------------------------------------------------------ net demand
def net_demand(ds: Dataset, cfg: Config, weights: pd.DataFrame | None = None) -> pd.DataFrame:
    """Dollar demand per stock, netted over all indices trading on the same date.

    Q = sum_index AUM_index * (w_after - w_before). Netting matters: a stock moving
    from a large-cap to a small-cap index is sold by one set of funds and bought by another.
    """
    w = (ds.weights if weights is None else weights).merge(ds.events, on="event_id")
    aum = ds.aum.sort_values("date").copy()
    follow = cfg.active_follow
    aum["trk"] = aum.passive_aum
    if follow and "universe_aum" in aum:
        aum["trk"] += follow * (aum.universe_aum - aum.passive_aum).clip(lower=0)
    # only AUM known at the announcement
    evs = ds.events.sort_values("announce_date")
    evs = pd.merge_asof(evs, aum[["index_id", "date", "trk"]], left_on="announce_date",
                        right_on="date", by="index_id")
    if evs.trk.isna().any():
        raise ValueError(f"no AUM on or before the announcement of {evs.event_id[evs.trk.isna()].tolist()}")
    w = w.merge(evs[["event_id", "trk"]], on="event_id")
    w["q"] = w.trk * (w.w_after - w.w_before)
    w["is_add"] = (w.w_before == 0) & (w.w_after > 0)
    w["is_del"] = (w.w_before > 0) & (w.w_after == 0)
    w["indices"] = w.index_id
    g = w.groupby(["announce_date", "trade_date", "stock_id"])
    out = g.agg(Q=("q", "sum"), gross=("q", lambda s: s.abs().sum()), adds=("is_add", "sum"),
                dels=("is_del", "sum"), indices=("indices", lambda s: "+".join(sorted(s)))).reset_index()
    side = np.where(out.Q >= 0, "buy", "sell")
    out["group"] = np.select(
        [(out.adds > 0) & (out.dels > 0), out.adds > 0, out.dels > 0],
        [np.char.add("migration_", side), "add", "delete"], "reweight")
    return out


# ------------------------------------------------------------ abnormal returns
def market_return(ds: Dataset) -> pd.Series:
    if ds.exposures is None and ds.factor_returns is not None:
        return ds.factor_returns.iloc[:, 0]
    w = ds.mcap.shift(1).where(ds.returns.notna())
    return (ds.returns * w).sum(axis=1) / w.sum(axis=1)


def xs_residuals(ds: Dataset, exclude: np.ndarray, demand: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    """Daily cross-sectional WLS of returns on start-of-day exposures.

    The benchmark must describe a world *without* the reconstitution, but ordinary index
    members are reweighted on the same dates and so move too. Two safeguards:
      * `demand` (T x N, the impact regressor x inside event windows) enters as an extra
        column, so demand effects are not absorbed by the size, sector or market return.
        It is not subtracted: the residual keeps the whole index effect.
      * `exclude` drops additions and deletions before the announcement, when their
        returns reflect how they were selected.
    """
    names = list(ds.exposures)
    X = np.stack([ds.exposures[f].to_numpy(np.float32) for f in names], axis=2)
    R = ds.returns.to_numpy()
    W = np.sqrt(ds.mcap.shift(1).to_numpy())
    out, F = np.full_like(R, np.nan), np.full((len(R), len(names)), np.nan)
    for t in range(1, len(R)):
        ok = ~np.isnan(R[t]) & ~np.isnan(W[t]) & ~np.isnan(X[t]).any(1)
        fit = ok & ~exclude[t]
        if fit.sum() < 5 * len(names):
            fit = ok
        if fit.sum() < 2 * len(names):
            continue
        Z = X[t, fit].astype(float)
        d = demand[t, fit]
        if d.any():
            Z = np.column_stack([Z, d / d.std()])
        Xw = Z * W[t, fit, None]
        G = Xw.T @ Xw
        G[np.diag_indices_from(G)] += 1e-8 * np.trace(G) / len(G)
        F[t] = np.linalg.solve(G, Xw.T @ (W[t, fit] * R[t, fit]))[:len(names)]
        out[t, ok] = R[t, ok] - X[t, ok] @ F[t]
    return out, pd.DataFrame(F, index=ds.dates, columns=names)


def _ts_residual(y, F, est, lo, hi):
    """Residual from betas estimated on `est`. No alpha: additions are past winners, so
    carrying their estimation-window alpha forward would bias event returns downward."""
    ye, Fe = y[est], F[est]
    ok = ~np.isnan(ye) & ~np.isnan(Fe).any(1)
    K = F.shape[1]
    beta = np.zeros(K); beta[0] = 1.0          # prior: market beta 1, other loadings 0
    if ok.sum() >= 60:
        Fd, yd = Fe[ok] - Fe[ok].mean(0), ye[ok] - ye[ok].mean()
        lam = SHRINK_DAYS * np.diag(Fd.var(0))   # shrink towards the prior
        beta = np.linalg.solve(Fd.T @ Fd + lam, Fd.T @ yd + lam @ beta)
    est_res = ye - Fe @ beta
    return y[lo:hi] - F[lo:hi] @ beta, float(np.nanstd(est_res)) if ok.sum() >= 60 else np.nan


def build_panel(ds: Dataset, cfg: Config, model: str = "style",
                weights: pd.DataFrame | None = None, demand: pd.DataFrame | None = None) -> EventPanel:
    """model: 'raw' | 'market' | 'style' (characteristics if exposures exist, else factor betas).

    Demand built from trade-date weights is restated at announcement prices: the share
    count is what is known in advance, whereas the trade-date dollar amount contains the
    very price move under study. A `demand` table passed in is taken as already ex ante.
    """
    ev = net_demand(ds, cfg, weights) if demand is None else demand.copy()
    pos = pd.Series(np.arange(len(ds.dates)), index=ds.dates)
    ev["iA"], ev["iE"] = pos[ev.announce_date].to_numpy(), pos[ev.trade_date].to_numpy()
    ev = ev[ev.iA > cfg.est_gap + 60].reset_index(drop=True)
    sid = ds.returns.columns.get_indexer(ev.stock_id)
    T = len(ds.dates)
    R = ds.returns.to_numpy()

    kind = model
    if model == "style":
        kind = "xs" if ds.exposures is not None else "ts"
    if kind == "raw":
        P = R
    elif kind == "market":
        P = R - market_return(ds).to_numpy()[:, None]
    elif kind == "xs":
        P = style_panel(ds, cfg)
    elif kind == "ts":
        F = ds.factor_returns.to_numpy()
    else:
        raise ValueError(model)

    span = int((ev.iE - ev.iA).max())
    L = cfg.pre_days + span + cfg.post_days + 1
    ar, tr = np.full((len(ev), L), np.nan), None
    if ds.truth is not None:
        tr, TT = np.zeros((len(ev), L)), ds.truth.to_numpy()
    V, M = ds.dollar_volume.to_numpy(), ds.mcap.to_numpy()
    HS = None if ds.half_spread_bps is None else ds.half_spread_bps.to_numpy()
    ch, grow = np.full((len(ev), 5), np.nan), np.ones(len(ev))
    for i, (a, s) in enumerate(zip(ev.iA.to_numpy(), sid)):
        lo, hi = max(a - cfg.pre_days, 0), min(a - cfg.pre_days + L, T)
        off = lo - (a - cfg.pre_days)
        est = slice(max(a - cfg.est_gap - cfg.est_days + 1, 0), a - cfg.est_gap + 1)
        if kind == "ts":
            seg, sg = _ts_residual(R[:, s], F, est, lo, hi)
        else:
            seg = P[lo:hi, s]
            sg = np.nanstd(P[est, s]) if np.isfinite(P[est, s]).sum() >= 60 else np.nan
        ar[i, off:off + len(seg)] = seg
        if tr is not None:
            tr[i, off:off + len(seg)] = TT[lo:hi, s]
        v = V[max(a - 60, 0):a - 20, s]            # ADV well before the event volume
        adv = np.nanmean(v) if np.isfinite(v).sum() >= 10 else np.nan
        mom = R[max(a - 252, 0):a - 20, s]
        if demand is None:
            grow[i] = np.prod(1 + np.nan_to_num(R[a + 1:ev.iE.iat[i] + 1, s]))
        ch[i] = [sg, adv, M[a, s], np.expm1(np.nansum(np.log1p(mom))) if np.isfinite(mom).sum() > 60 else np.nan,
                 np.nan if HS is None else np.nanmean(HS[max(a - 60, 0):a - 20, s]) / 1e4]
    ev[["sigma", "adv", "mcap", "mom", "half_spread"]] = ch
    ev["Q"] = ev.Q / grow
    ev["sigma"] = ev.sigma.clip(lower=0.003)
    ev["half_spread"] = ev.half_spread.fillna(pd.Series(spread_proxy(ev.adv), index=ev.index))
    ev["dtt"] = ev.Q.abs() / ev.adv                       # days of volume to trade
    ev["x"] = np.sign(ev.Q) * ev.sigma * np.sqrt(ev.dtt)  # impact regressor
    ev["q_mcap"] = ev.Q / ev.mcap
    ev["cluster"] = ev.trade_date
    keep = (ev[["sigma", "adv", "mcap"]].notna().all(axis=1) & (ev.adv > 0)).to_numpy()
    return EventPanel(ev, ar, cfg.pre_days, cfg.post_days, tr).subset(keep)


def style_panel(ds: Dataset, cfg: Config) -> np.ndarray:
    """Cross-sectional residuals for all stocks, cached on the dataset."""
    cached = getattr(ds, "_xs", None)
    if cached is None:
        excl = np.zeros(ds.returns.shape, bool)
        x = np.zeros(ds.returns.shape)
        R, V = ds.returns.to_numpy(), ds.dollar_volume.to_numpy()
        pos = pd.Series(np.arange(len(ds.dates)), index=ds.dates)
        for (ad, ed), d in net_demand(ds, cfg).groupby(["announce_date", "trade_date"]):
            a, e = pos[ad], pos[ed]
            j = ds.returns.columns.get_indexer(d.stock_id)
            sd = np.nanstd(R[max(a - 270, 0):a - 20][:, j], axis=0)
            adv = np.nanmean(V[max(a - 60, 0):a - 20][:, j], axis=0)
            lo = max(a - cfg.runin_days, 0)
            x[lo:e + cfg.reversal_days + 1, j] += np.nan_to_num(np.sign(d.Q.to_numpy()) * sd * np.sqrt(d.Q.abs().to_numpy() / adv))
            excl[lo:a + 1, j[(d.group != "reweight").to_numpy()]] = True
        cached = xs_residuals(ds, excl, x)
        ds._xs = cached
    return cached[0]
