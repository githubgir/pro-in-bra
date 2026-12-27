"""Monte Carlo check: do the estimators recover the impact injected in synthetic data?"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from . import eventstudy as es, impact
from .config import Config
from .panel import build_panel
from .synthetic import SynthParams, generate


def _one(seed: int, params: dict, models=("raw", "market", "style")) -> pd.DataFrame:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    cfg = Config(n_boot=2)
    ds = generate(SynthParams(seed=seed, **params))
    rows = []
    for model in models:
        p = build_panel(ds, cfg, model)
        core = p.subset(p.ev.group != "reweight")
        for w in ("run_in", "run_up", "reversal"):
            s, e = es.windows(cfg)[w]
            y, tr = core.car(s, e), core.car(s, e, "truth")
            for g in ("add", "delete"):
                j = (core.ev.group == g).to_numpy() & np.isfinite(y)
                m, se, G = es.cluster_mean(y[j], core.ev.cluster.to_numpy()[j])
                rows.append((seed, model, f"CAR {g}", w, m, se, tr[j].mean(), G))
        f = impact.fit(core, cfg).set_index("window")
        for w in ("run_up", "reversal"):
            rows.append((seed, model, "impact k", w, f.k[w], f.se[w], f.true[w], f.dates[w]))
    return pd.DataFrame(rows, columns=["seed", "model", "stat", "window", "est", "se", "true", "G"])


def monte_carlo(n_seeds: int = 40, workers: int | None = None,
                models=("raw", "market", "style"), **params) -> pd.DataFrame:
    """Bias, precision and 95% coverage by benchmark model."""
    from scipy import stats
    with ProcessPoolExecutor(workers or min(4, os.cpu_count() or 1)) as ex:
        r = pd.concat(ex.map(partial(_one, params=params, models=models), range(100, 100 + n_seeds)))
    r["err"] = r.est - r.true
    r["cover"] = r.err.abs() <= stats.t.ppf(0.975, r.G - 1) * r.se
    g = r.groupby(["stat", "window", "model"], sort=False)
    out = g.agg(true=("true", "mean"), estimate=("est", "mean"), bias=("err", "mean"),
                rmse=("err", lambda v: np.sqrt((v ** 2).mean())), coverage=("cover", "mean"))
    out["bias_t"] = out.bias / (g.err.std() / np.sqrt(n_seeds))
    return out.reset_index()
