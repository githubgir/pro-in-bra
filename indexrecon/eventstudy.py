"""Event-study statistics with inference that respects common event dates."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import Config
from .panel import EventPanel


def windows(cfg: Config) -> dict[str, tuple]:
    return {
        "run_in": (("A", -cfg.runin_days + 1), ("A", 0)),          # anticipation + selection
        "announce": (("A", 1), ("A", 1)),
        "drift": (("A", 2), ("E", 0)),                             # tradable after the news
        "run_up": (("A", 1), ("E", 0)),                            # announcement to trade close
        "reversal": (("E", 1), ("E", cfg.reversal_days)),
        "permanent": (("A", 1), ("E", cfg.reversal_days)),
    }


def cluster_mean(y: np.ndarray, g: np.ndarray) -> tuple[float, float, int]:
    """Mean, cluster-robust standard error, number of clusters."""
    ok = ~np.isnan(y)
    y, g = y[ok], np.asarray(g)[ok]
    if len(y) < 2:
        return (float(y.mean()) if len(y) else np.nan), np.nan, len(set(g))
    m = y.mean()
    s = pd.Series(y - m).groupby(g).sum().to_numpy()
    G = len(s)
    return m, (np.sqrt((s ** 2).sum() * G / (G - 1)) / len(y) if G > 1 else np.nan), G


def kp_test(p: EventPanel, car: np.ndarray, ndays: np.ndarray) -> float:
    """Boehmer-Musumeci-Poulsen t-stat with the Kolari-Pynnonen correction for
    cross-correlation between stocks that share an event date."""
    z = car / (p.ev.sigma.to_numpy() * np.sqrt(ndays))
    ok = ~np.isnan(z)
    if ok.sum() < 5 or np.nanstd(z) == 0:
        return np.nan
    z = z[ok]
    est = p.ar[ok][:, : p.pre - 20] / p.ev.sigma.to_numpy()[ok, None]
    num = den = 0.0                       # average within-date pairwise correlation
    for _, j in pd.Series(np.arange(ok.sum())).groupby(p.ev.cluster.to_numpy()[ok]):
        if len(j) > 1:
            c = np.nan_to_num(est[j.to_numpy()])
            v = (c ** 2).sum(0)
            num += (c.sum(0) ** 2 - v).mean()
            den += len(j) * (len(j) - 1)
    r = np.clip(num / den, 0, 0.9) if den else 0.0
    n = len(z)
    nbar = (den / n + 1)                  # size-weighted cluster size
    return float(z.mean() / (z.std(ddof=1) / np.sqrt(n)) * np.sqrt((1 - r) / (1 + (nbar - 1) * r)))


def cluster_boot(fn, groups: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Resample whole event dates; `fn` maps row indices to a statistic."""
    rng = np.random.default_rng(seed)
    codes, u = pd.factorize(np.asarray(groups))
    rows = [np.flatnonzero(codes == i) for i in range(len(u))]
    return np.array([fn(np.concatenate([rows[i] for i in rng.integers(0, len(u), len(u))]))
                     for _ in range(n_boot)])


def summary(p: EventPanel, cfg: Config, by: str = "group") -> pd.DataFrame:
    """Mean CAR per group and window: clustered t, KP t and bootstrap interval."""
    out = []
    for w, (s, e) in windows(cfg).items():
        car, nd = p.car(s, e), (p.col(*e) - p.col(*s) + 1)
        tru = p.car(s, e, "truth") if p.truth is not None else None
        for grp, j in p.ev.groupby(by).indices.items():
            sub, y, g = p.subset(np.isin(np.arange(len(p.ev)), j)), car[j], p.ev.cluster.to_numpy()[j]
            m, se, G = cluster_mean(y, g)
            row = dict(group=grp, window=w, n=int((~np.isnan(y)).sum()), dates=G, mean=m,
                       median=np.nanmedian(y) if np.isfinite(y).any() else np.nan,
                       hit=np.nanmean(np.sign(y[~np.isnan(y)]) > 0) if np.isfinite(y).any() else np.nan,
                       se=se, t=m / se if se else np.nan, t_kp=kp_test(sub, y, nd[j]))
            row["p"] = 2 * stats.t.sf(abs(row["t"]), max(G - 1, 1)) if np.isfinite(row["t"]) else np.nan
            if G > 2:
                b = cluster_boot(lambda i: np.nanmean(y[i]), g, cfg.n_boot, cfg.seed)
                row["lo"], row["hi"] = np.nanpercentile(b, [2.5, 97.5])
            if tru is not None:
                row["true"] = np.nanmean(tru[j])
            out.append(row)
    return pd.DataFrame(out)


def car_path(p: EventPanel, mask, before=20, after=40, mid=10, src="ar") -> pd.DataFrame:
    """Mean cumulative AR in event time. Announcement-to-trade gaps differ, so that
    segment is rescaled to `mid` steps; both sides are in trading days. Zero at A."""
    q = p.subset(mask)
    m = np.nan_to_num(getattr(q, src))
    c = np.cumsum(m, axis=1)
    r = np.arange(len(q.ev))
    base = c[r, q.col("A", 0)]
    gap = (q.ev.iE - q.ev.iA).to_numpy()
    rows = []
    for k in range(-before, 1):
        rows.append((k, c[r, q.col("A", k)] - base))
    for s in range(1, mid + 1):
        f = s / mid * gap
        lo = np.floor(f).astype(int); hi = np.minimum(lo + 1, gap); w = f - lo
        a = q.pre
        rows.append((s, (1 - w) * c[r, a + lo] + w * c[r, a + hi] - base))
    for k in range(1, after + 1):
        rows.append((mid + k, c[r, np.minimum(q.col("E", k), m.shape[1] - 1)] - base))
    out = []
    for x, y in rows:
        mean, se, _ = cluster_mean(y, q.ev.cluster.to_numpy())
        out.append((x, mean, se))
    return pd.DataFrame(out, columns=["step", "mean", "se"])


def placebo(p: EventPanel, mask, shift: int = 40) -> tuple[float, float]:
    """Run-up measured on pre-event data `shift` days earlier; should be about zero
    unless benchmarking leaves the pre-event trend of selected stocks in the residual."""
    q = p.subset(mask)
    gap = int(np.median(q.ev.iE - q.ev.iA))
    m, se, _ = cluster_mean(q.car(("A", 1 - shift), ("A", gap - shift)), q.ev.cluster.to_numpy())
    return m, m / se
