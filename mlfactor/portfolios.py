"""Portfolio construction and back-testing (Sections 2.4, 2.7, 3.3 and 4).

Both strategy families hold N = 10% of the universe per leg, equally weighted.

* cost-ignorant: each month, the N stocks with the highest (long) / lowest (short)
  predicted return - i.e. the top and bottom decile.
* cost-aware: start from the drifted holdings and perform the pairwise swaps of eq. (5)-(8):
      gain(j -> i) = [ (s E_j - c_j) / N ]  -  [ s E_i / N + c_i (w_i - |1/N - w_i|) ]
  with s = +1 for the long leg and s = -1 for the short leg; incumbents are sorted by
  their score ascending, candidates by theirs descending, and the k-th pair is swapped
  while the gain is positive. Setting c = 0 in the selection step reproduces the
  cost-ignorant top/bottom-N portfolio exactly.

Trading costs are proportional: cost = sum_i c_i |w_new,i - w_drift,i| per leg, where c_i is
the half-spread. Long-short net return = r_L - r_S - cost_L - cost_S; long-only returns are
measured against the equally weighted universe ("market") portfolio.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class LegState:
    w: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))     # drifted weights (index permno)
    c: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))     # last known cost of holdings


def select_leg(month: pd.DataFrame, state: LegState, n: int, sign: int, cost_aware: bool) -> pd.Index:
    """Return the permnos held after rebalancing (month indexed by permno; columns pred, cost)."""
    E = month["pred"]
    c = month["cost"] if cost_aware else pd.Series(0.0, index=month.index)
    inc = state.w.index.intersection(month.index)
    if len(inc) == 0:                                           # (re)start: best n by net score
        js = (sign * E - c) / n
        return js.nlargest(n).index
    w = state.w.reindex(inc)
    iscore = sign * E.reindex(inc) / n + c.reindex(inc) * (w - (1.0 / n - w).abs())
    cand = month.index.difference(inc)
    jscore = (sign * E.reindex(cand) - c.reindex(cand)) / n
    iscore = iscore.sort_values()                               # list A: ascending
    jscore = jscore.sort_values(ascending=False)                # list B: descending
    if len(iscore) > n:                                         # universe shrank: drop weakest incumbents
        iscore = iscore.iloc[len(iscore) - n:]
    elif len(iscore) < n:                                       # fill free slots with best candidates
        k = n - len(iscore)
        fill = jscore.iloc[:k]
        jscore = jscore.iloc[k:]
        iscore = pd.concat([iscore, pd.Series(np.inf, index=fill.index)]).sort_values()
    m = min(len(iscore), len(jscore))
    gain = jscore.to_numpy()[:m] - iscore.to_numpy()[:m]
    k = int(np.argmin(gain > 0)) if (gain <= 0).any() else m    # gains are decreasing in k
    keep = iscore.index[k:]
    add = jscore.index[:k]
    return keep.append(add)


def _rebalance(month, state: LegState, held: pd.Index, n_held: int):
    """Trade from drifted weights to 1/N on `held`; return (turnover, cost, |dw| series, new state)."""
    w_new = pd.Series(1.0 / n_held, index=held)
    allp = state.w.index.union(held)
    dw = (w_new.reindex(allp, fill_value=0.0) - state.w.reindex(allp, fill_value=0.0)).abs()
    c = month["cost"].reindex(allp)
    c = c.fillna(state.c.reindex(allp)).fillna(month["cost"].median())
    cost = float((c * dw).sum()) if len(state.w) else 0.0       # no cost charged on the initial build
    turnover = 0.5 * float(dw.sum()) if len(state.w) else 0.0
    return turnover, cost, dw if len(state.w) else dw.iloc[:0], w_new


def _drift(w_new: pd.Series, month: pd.DataFrame) -> pd.Series:
    r = month["ret"].reindex(w_new.index).fillna(0.0)
    gross = w_new * (1.0 + r)
    return gross / gross.sum()


def backtest(df: pd.DataFrame, q: float = 0.10, cost_aware: bool = False, aum: pd.Series | None = None,
             participation: float = 0.10) -> pd.DataFrame:
    """Monthly long-short back-test.

    df: columns mi, permno, pred, ret (realised, may be NaN -> 0), cost (half-spread), addtv (optional),
        restricted to the strategy universe.
    Returns one row per month with gross/net legs, market (EW universe), turnover, costs, days-to-trade.
    """
    rows = []
    legs = {+1: LegState(), -1: LegState()}
    for mi, month in df.groupby("mi", sort=True):
        month = month.set_index("permno")
        month = month[month["pred"].notna()]
        n = max(int(round(q * len(month))), 1)
        r = month["ret"].fillna(0.0)
        out = {"mi": mi, "n_universe": len(month), "n_leg": n, "mkt": float(r.mean())}
        dtt = []
        for sign, name in ((+1, "long"), (-1, "short")):
            st = legs[sign]
            held = select_leg(month, st, n, sign, cost_aware)
            to, cost, dw, w_new = _rebalance(month, st, held, len(held))
            out[f"{name}_ret"] = float(r.reindex(held).mean())
            out[f"{name}_cost"] = cost
            out[f"{name}_turnover"] = to
            if aum is not None and "addtv" in month and len(dw):
                adv = month["addtv"].reindex(dw.index)
                traded = dw[dw > 1e-12]
                d = traded * float(aum.get(mi, np.nan)) / (participation * adv.reindex(traded.index))
                dtt.append(d.replace([np.inf, -np.inf], np.nan).dropna())
            legs[sign] = LegState(_drift(w_new, month), month["cost"].reindex(held))
        out["ls_gross"] = out["long_ret"] - out["short_ret"]
        out["ls_cost"] = out["long_cost"] + out["short_cost"]
        out["ls_net"] = out["ls_gross"] - out["ls_cost"]
        out["lo_gross"] = out["long_ret"] - out["mkt"]
        out["lo_net"] = out["lo_gross"] - out["long_cost"]
        out["turnover"] = 0.5 * (out["long_turnover"] + out["short_turnover"])
        if dtt:
            allv = pd.concat(dtt)
            out["dtt95"] = float(np.nanpercentile(allv, 95)) if len(allv) else np.nan
        rows.append(out)
    return pd.DataFrame(rows)


def decile_returns(df: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    """Equal-weighted decile portfolio returns by month (cost-ignorant, Table B1)."""
    d = df[df["pred"].notna()].copy()
    d["bin"] = d.groupby("mi")["pred"].transform(lambda x: pd.qcut(x.rank(method="first"), n_bins, labels=False))
    d["ret"] = d["ret"].fillna(0.0)
    return d.groupby(["mi", "bin"])["ret"].mean().unstack()


def aum_path(panel: pd.DataFrame, aum_end: float = 1e9) -> pd.Series:
    """Notional deflated by the cap-weighted market return so that it equals `aum_end` at the sample end."""
    d = panel[["mi", "ret", "raw_mvel1"]].dropna()
    vw = d.groupby("mi").apply(lambda g: np.average(g["ret"], weights=g["raw_mvel1"]), include_groups=False)
    growth = (1 + vw).iloc[::-1].cumprod().iloc[::-1]          # product of returns from t to the end
    return aum_end / growth
