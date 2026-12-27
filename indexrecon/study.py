"""Run the full study on one Dataset."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import eventstudy as es, frontrun as fr, impact, passive as pv
from .config import Config
from .panel import EventPanel, build_panel
from .schema import Dataset
from .tcost import CostModel


@dataclass
class Study:
    ds: Dataset
    cfg: Config
    panel: EventPanel                  # style-adjusted, additions/deletions/migrations only
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    paths: dict[str, pd.DataFrame] = field(default_factory=dict)
    true_paths: dict[str, pd.DataFrame] = field(default_factory=dict)
    pnl: dict[str, pd.Series] = field(default_factory=dict)

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for k, v in self.tables.items():
            v.to_csv(folder / f"{k}.csv", index=False, float_format="%.6g")


def label_groups(p: EventPanel, by_index: bool) -> None:
    p.ev["label"] = (p.ev.indices + " " if by_index else "") + p.ev.group.str.replace("_", " ")


def run(ds: Dataset, cfg: Config, cost: CostModel | None = None) -> Study:
    full = build_panel(ds, cfg, "style")
    core_mask = (full.ev.group != "reweight").to_numpy()
    core = full.subset(core_mask)
    # indices that never trade on the same day are separate experiments
    by_index = not core.ev.group.str.startswith("migration").any()
    label_groups(core, by_index)
    st = Study(ds, cfg, core)
    T = st.tables

    # 1. price effect, and its dependence on the benchmark
    T["event_study"] = es.summary(core, cfg, "label")
    bench = []
    for m in ("raw", "market", "style"):
        q = core if m == "style" else build_panel(ds, cfg, m).subset(core_mask)
        label_groups(q, by_index)
        for lab, j in q.ev.groupby("label").indices.items():
            y, g = q.car(*es.windows(cfg)["run_up"])[j], q.ev.cluster.to_numpy()[j]
            mean, se, _ = es.cluster_mean(y, g)
            pm, pt = es.placebo(q, (q.ev.label == lab).to_numpy())
            bench.append(dict(group=lab, benchmark=m, run_up=mean, t=mean / se, placebo=pm, placebo_t=pt))
    T["benchmarks"] = pd.DataFrame(bench)
    for lab in sorted(core.ev.label.unique()):
        k = (core.ev.label == lab).to_numpy()
        st.paths[lab] = es.car_path(core, k)
        if core.truth is not None:
            st.true_paths[lab] = es.car_path(core, k, src="truth")

    # 2. demand curve
    dense = len(core.ev) / core.ev.cluster.nunique() >= 20
    scopes = {ix: core.subset(core.ev.indices == ix) for ix in sorted(core.ev.indices.unique())} if by_index \
        else {"all": core}
    fits, shape = [], []
    for nm, q in scopes.items():
        fits += [impact.fit(q, cfg, fe=dense).assign(scope=nm, spec="demand only"),
                 impact.fit(q, cfg, fe=dense, sign_term=True).assign(scope=nm, spec="demand + inclusion dummy"),
                 impact.fit(q, cfg, fe=dense, controls=True).assign(scope=nm, spec="with momentum, size"),
                 impact.fit(q, cfg, "q_mcap", fe=dense).assign(scope=nm, spec="price per % of market cap")]
        shape.append(dict(scope=nm, **{f"gamma_{k}": v for k, v in impact.exponent_profile(q, cfg).items()},
                          **{f"temporary_{k}": v for k, v in impact.temporary_share(q, cfg).items()}))
    T["impact_regressions"], T["impact_shape"] = pd.concat(fits, ignore_index=True), pd.DataFrame(shape)

    W = es.windows(cfg)
    signed = np.sign(core.ev.Q.to_numpy()) * core.car(*W["run_up"])
    core.ev["bucket"] = core.ev.groupby("indices" if by_index else lambda _: 0).x.transform(
        lambda s: pd.qcut(s.abs(), 4, labels=False) + 1)
    rows = []
    for (sc, b), j in core.ev.groupby([core.ev.indices if by_index else pd.Series("all", core.ev.index),
                                       "bucket"]).indices.items():
        m, se, _ = es.cluster_mean(signed[j], core.ev.cluster.to_numpy()[j])
        rows.append(dict(scope=sc, quartile=int(b), days_of_volume=core.ev.dtt.iloc[j].median(),
                         signed_run_up=m, se=se, n=len(j)))
    T["demand_quartiles"] = pd.DataFrame(rows)
    yr = core.ev.trade_date.dt.year.to_numpy()
    rows = []
    for (lab, y), j in core.ev.groupby(["label", yr]).indices.items():
        m, se, G = es.cluster_mean(core.car(*W["run_up"])[j], core.ev.cluster.to_numpy()[j])
        rows.append(dict(group=lab, year=y, n=len(j), dates=G, run_up=m, se=se))
    T["by_year"] = pd.DataFrame(rows)

    # 3. arbitrageurs
    names = (["anticipate"] if ds.predictions is not None else []) + ["announce", "reversal"]
    res = {n: fr.backtest(ds, full, cfg, n, cost) for n in names}
    T["strategies"] = pd.DataFrame([r["stats"] for r in res.values()])
    st.pnl = {n: r["pnl"] for n, r in res.items()}
    T["trades"] = pd.concat([r["trades"].query("notional > 0").assign(strategy=n)[
        ["strategy", "indices", "stock_id", "group", "announce_date", "trade_date", "side", "notional", "alpha",
         "payoff", "gross_pnl", "tcost", "borrow", "net_pnl"]] for n, r in res.items() if len(r["pnl"])])
    T["capacity"] = pd.concat([fr.capacity(ds, full, cfg, n, cost=cost) for n in names])
    if cost is None:
        T["cost_sensitivity"] = pd.concat([fr.cost_sensitivity(ds, full, cfg, n) for n in names])

    # 4. passive funds
    ic = pv.index_cost(ds, full, cfg)
    T["passive_events"], T["passive_cost"] = ic, pv.cost_summary(ic)
    T["opportunity"] = pv.opportunity(ds, full, cfg)
    T["execution"] = pv.execution_frontier(ds, full, cfg, cost)
    return st
