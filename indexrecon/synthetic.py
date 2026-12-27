"""Synthetic market with *known* reconstitution impact.

Deliberately includes the features that make the real problem hard:
  * membership is chosen by market cap, so additions are past winners (selection bias);
  * momentum/size carry factor returns, so raw event returns are style-contaminated;
  * stocks migrate between indices, so gross flows overstate net demand;
  * some changes are anticipated, imperfectly, before the announcement;
  * impact is part permanent, part reversed.
The injected daily impact is returned in `Dataset.truth`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .schema import Dataset

STYLES = ["size", "value", "momentum", "volatility"]


@dataclass(frozen=True)
class SynthParams:
    n_stocks: int = 1400
    years: int = 12
    n_large: int = 300
    n_small: int = 700
    n_tech: int = 100
    k: float = 0.35              # peak impact = k * sigma * sqrt(|demand| / ADV)
    k_dispersion: float = 0.3    # stock-level heterogeneity
    permanent: float = 0.4       # share of peak impact that never reverts
    halflife: float = 5.0        # days, reversal of the temporary part
    share_anticipated: float = 0.20
    share_announce: float = 0.30
    share_drift: float = 0.35    # remainder lands on the trade date
    pred_noise: float = 0.04     # noise in the arbitrageur's market-cap ranking
    buffer: float = 0.10
    seed: int = 1


# passive ownership of each index, and announcement calendar (rank->announce->trade)
INDICES = {
    "LARGE": dict(own=0.12, rank_doy=105, lag_a=10, lag_e=15),
    "SMALL": dict(own=0.10, rank_doy=105, lag_a=10, lag_e=15),
    "TECH100": dict(own=0.03, rank_doy=225, lag_a=8, lag_e=6),
}


def _members(cap, prev, lo, hi, buffer, eligible=None):
    """Rank members [lo, hi) with incumbency buffers at both ends."""
    c = np.where(eligible, cap, -1.0) if eligible is not None else cap
    rank = np.empty(len(c), int)
    rank[np.argsort(-c)] = np.arange(len(c))
    if prev is None:
        return (rank >= lo) & (rank < hi)
    b_hi, b_lo = int(buffer * hi), int(buffer * lo)
    inside = (rank >= lo + b_lo) & (rank < hi - b_hi)
    keep = prev & (rank >= lo - b_lo) & (rank < hi + b_hi)
    out = inside | keep
    return out if eligible is None else out & eligible


def generate(p: SynthParams = SynthParams()) -> Dataset:
    rng = np.random.default_rng(p.seed)
    N, T = p.n_stocks, p.years * 252
    dates = pd.bdate_range("2012-01-02", periods=T)
    ids = pd.Index([f"S{i:04d}" for i in range(N)])

    lcap = np.log(3e9) + 1.3 * rng.standard_normal(N)
    cap = np.exp(lcap)
    sector = rng.integers(0, 10, N)
    sigma = np.clip(0.021 * np.exp(-0.12 * (lcap - lcap.mean()) + 0.25 * rng.standard_normal(N)), 0.008, 0.05)
    turnover = np.clip(0.006 * np.exp(0.4 * rng.standard_normal(N)), 0.0015, 0.02)
    value = rng.standard_normal(N)
    z = lambda v: np.clip((v - v.mean()) / v.std(), -3, 3)
    vol_z = z(np.log(sigma))

    fmu = np.array([0.0, 0.00005, 0.00015, 0.0])
    fsd = np.array([0.0035, 0.0035, 0.0045, 0.0045])
    ret, caps, dvol, imp = (np.zeros((T, N)) for _ in range(4))
    X = np.zeros((T, N, 4), dtype=np.float32)
    cum = np.zeros((T, N))                      # cumulative log returns, for momentum
    volmult = np.ones((T, N))

    events, weights, preds, aum = [], [], [], []
    member: dict[str, np.ndarray | None] = {k: None for k in INDICES}
    pending: dict[int, list] = {}
    tech = sector <= 3
    rule = {"LARGE": (0, p.n_large, None), "SMALL": (p.n_large, p.n_large + p.n_small, None),
            "TECH100": (0, p.n_tech, tech)}

    def assign(c, prev):
        out = {}
        for ix, (lo, hi, el) in rule.items():
            out[ix] = _members(c, prev[ix], lo, hi, p.buffer, el)
        # LARGE and SMALL are mutually exclusive, SMALL has no gap below LARGE
        r = np.empty(N, int); r[np.argsort(-c)] = np.arange(N)
        out["SMALL"] = (out["SMALL"] | (r < p.n_large + 1)) & ~out["LARGE"]
        return out

    def wts(c, m):
        return np.where(m, c, 0.0) / c[m].sum()

    def schedule(q_pred, q_act, adv, r, a, e):
        """Write the impact path of one reconstitution into `imp`."""
        kk = p.k * np.exp(p.k_dispersion * rng.standard_normal(N) - p.k_dispersion ** 2 / 2)
        peak = lambda q: np.sign(q) * kk * sigma * np.sqrt(np.abs(q) / adv)
        pk, pp = peak(q_act), peak(q_pred)
        front = p.share_anticipated * pp
        imp[r + 1:a + 1] += front / (a - r)
        imp[a + 1] += p.share_announce * pk + (p.share_anticipated * pk - front)  # surprise
        nd = e - a - 2
        imp[a + 2:e] += p.share_drift * pk / nd
        imp[e] += (1 - p.share_anticipated - p.share_announce - p.share_drift) * pk
        h = np.arange(0, 121)
        decay = 1 - 0.5 ** (h / p.halflife)
        step = np.diff(decay)
        n = min(len(step), T - e - 1)
        imp[e + 1:e + 1 + n] -= (1 - p.permanent) * step[:n, None] * pk
        volmult[e] += np.abs(q_act) / adv
        volmult[a + 1] += 0.15 * np.sqrt(np.abs(q_act) / adv)

    for t in range(T):
        if t % 21 == 0:
            size_z = z(np.log(cap))
            mom_z = z(cum[t - 22] - cum[t - 252]) if t > 252 else np.zeros(N)
            value = 0.97 * value + np.sqrt(1 - 0.97 ** 2) * rng.standard_normal(N)
            expo = np.column_stack([size_z, z(value), mom_z, vol_z])
        X[t] = expo                              # known at the open of day t
        mkt = 0.0003 + 0.0095 * rng.standard_normal()
        f = fmu + fsd * rng.standard_normal(4)
        sec = 0.004 * rng.standard_normal(10)
        eps = sigma * rng.standard_t(5, N) / np.sqrt(5 / 3)
        r = np.clip(mkt + expo @ f + sec[sector] + eps + imp[t], -0.6, 1.5)
        cap = cap * (1 + r)
        ret[t], caps[t] = r, cap
        cum[t] = (cum[t - 1] if t else 0) + np.log1p(r)
        dvol[t] = cap * turnover * np.exp(0.35 * rng.standard_normal(N) - 0.06) * volmult[t]

        yr, doy = divmod(t, 252)
        for cal in ({"LARGE", "SMALL"}, {"TECH100"}):
            c0 = INDICES[next(iter(cal))]
            if doy != c0["rank_doy"]:
                continue
            new = assign(cap, member)
            if yr == 0:                          # first year only seeds membership
                for ix in cal:
                    member[ix] = new[ix]
                continue
            pnew = assign(cap * np.exp(p.pred_noise * rng.standard_normal(N)), member)
            a, e = t + c0["lag_a"], t + c0["lag_a"] + c0["lag_e"]
            q_act, q_pred = np.zeros(N), np.zeros(N)
            for ix in sorted(cal):
                m0, A = member[ix], INDICES[ix]["own"] * (0.7 + 0.6 * yr / p.years) * cap[member[ix]].sum()
                eid = f"{ix}_{dates[t].year}"
                events.append((eid, ix, dates[a], dates[e], dates[t]))
                aum += [(ix, dates[a], A, A * 2.3)]
                q_act += A * (wts(cap, new[ix]) - wts(cap, m0))
                q_pred += A * (wts(cap, pnew[ix]) - wts(cap, m0))
                pw0, pw1 = wts(cap, m0), wts(cap, pnew[ix])
                j = np.flatnonzero(m0 != pnew[ix])
                preds.append(pd.DataFrame(dict(event_id=eid, stock_id=ids[j], w_before=pw0[j], w_after=pw1[j])))
                pending.setdefault(e, []).append((eid, m0, new[ix]))
                member[ix] = new[ix]
            schedule(q_pred, q_act, cap * turnover, t, a, e)
        for eid, m0, m1 in pending.pop(t, []):   # trade-date close: actual vs target weights
            j = np.flatnonzero(m0 | m1)
            weights.append(pd.DataFrame(dict(event_id=eid, stock_id=ids[j],
                                             w_before=wts(cap, m0)[j], w_after=wts(cap, m1)[j])))

    fr = lambda a: pd.DataFrame(a, index=dates, columns=ids)
    exposures = {s: fr(X[:, :, i]) for i, s in enumerate(STYLES)}
    for s in range(10):
        exposures[f"sec{s}"] = fr(np.broadcast_to((sector == s).astype(np.float32), (T, N)).copy())
    ds = Dataset(
        name="synthetic", returns=fr(ret), dollar_volume=fr(dvol), mcap=fr(caps),
        events=pd.DataFrame(events, columns=["event_id", "index_id", "announce_date", "trade_date", "rank_date"]),
        weights=pd.concat(weights, ignore_index=True),
        aum=pd.DataFrame(aum, columns=["index_id", "date", "passive_aum", "universe_aum"]),
        exposures=exposures, predictions=pd.concat(preds, ignore_index=True), truth=fr(imp))
    ds.notes += ds.validate()
    return ds
