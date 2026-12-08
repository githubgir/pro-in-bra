"""Back-test the ML strategies in the three implementation settings and write Tables 2-7.

usage: python scripts/03_backtest.py [--cost-scale 0.10]
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlfactor.analytics import oos_r2, perf_summary, spanning_table, two_by_two  # noqa: E402
from mlfactor.config import CACHE_DIR, RESULTS_DIR, Config  # noqa: E402
from mlfactor.portfolios import aum_path, backtest, decile_returns  # noqa: E402
from mlfactor.training import ALL_SPECS  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
INFOS, MODELS = ("sparse", "nonsparse"), ("linear", "nonlinear")
SETTINGS = {
    # name: (hindsight, investable universe only, cost-aware construction, net of costs)
    "standard": (True, False, False, False),
    "intermediate": (False, True, False, False),
    "realistic": (False, True, True, True),
}


def main(cost_scale: float):
    cfg = Config(cost_scale=cost_scale)
    RESULTS_DIR.mkdir(exist_ok=True)
    panel = pd.read_parquet(CACHE_DIR / "panel.parquet",
                            columns=["permno", "mi", "ym", "ret", "target", "investable", "cost", "addtv", "raw_mvel1"])
    aum = aum_path(panel[panel["ym"] <= cfg.oos_end], cfg.aum_usd_2021)
    panel["cost"] = panel["cost"] * cfg.cost_scale
    preds = {s.name: pd.read_parquet(CACHE_DIR / f"pred_{s.name}.parquet") for s in ALL_SPECS}
    md = [f"# Replication results (cost_scale = {cost_scale})\n"]

    # ---------------- Table 2: out-of-sample R^2 (all stocks, equally weighted firm-months)
    t2 = pd.DataFrame(index=["Sparse factors", "Nonsparse factors"],
                      columns=pd.MultiIndex.from_product([["With hindsight", "Without hindsight"], ["Linear", "Nonlinear"]]))
    for s in ALL_SPECS:
        d = panel[["permno", "mi", "target"]].merge(preds[s.name], on=["permno", "mi"])
        t2.loc[f"{s.info.capitalize()} factors", ("With hindsight" if s.hindsight else "Without hindsight",
                                                  s.model.capitalize())] = f"{100 * oos_r2(d.target.to_numpy(), d.pred.to_numpy()):.2f}%"
    t2.columns = [f"{a} - {b}" for a, b in t2.columns]
    t2.to_csv(RESULTS_DIR / "table2.csv")
    md += ["## Table 2 - Out-of-sample R2\n", t2.to_markdown(), "\n"]

    # ---------------- back-tests
    monthly, stats = {}, []
    for setting, (hind, investable, aware, net) in SETTINGS.items():
        for info in INFOS:
            for model in MODELS:
                name = f"{info}_{model}_{'hind' if hind else 'nohind'}"
                d = panel.merge(preds[name], on=["permno", "mi"])
                if investable:
                    d = d[d["investable"]]
                bt = backtest(d, cfg.quantile, cost_aware=aware, aum=aum, participation=cfg.adv_participation)
                bt["ym"] = (bt["mi"] // 12) * 100 + bt["mi"] % 12 + 1
                monthly[(setting, info, model)] = bt
                logging.info("%s %s %s LS gross %.2f%% net %.2f%% TO %.1f%% cost %.0fbp", setting, info, model,
                             100 * bt.ls_gross.mean(), 100 * bt.ls_net.mean(), 100 * bt.turnover.mean(),
                             1e4 * bt.ls_cost.mean())
                if setting == "standard":
                    dec = decile_returns(d)
                    dec.to_csv(RESULTS_DIR / f"deciles_{name}.csv")

    def series(setting, col):
        return {(i, m): monthly[(setting, i, m)].set_index("ym")[col] for i in INFOS for m in MODELS}

    titles = {"standard": "Standard (incl. microcaps, factor hindsight, no costs)",
              "intermediate": "Intermediate (excl. microcaps, no hindsight, no costs)",
              "realistic": "Realistic (excl. microcaps, no hindsight, cost-aware, net of costs)"}
    for tab, (col_gross, col_net, label) in {"3": ("ls_gross", "ls_net", "long-short"),
                                            "6": ("lo_gross", "lo_net", "long-only minus EW market")}.items():
        md.append(f"## Table {tab} - Mean monthly returns, {label} (%, NW t-stats, 4 lags)\n")
        for setting, (_, _, _, net) in SETTINGS.items():
            t = two_by_two(series(setting, col_net if net else col_gross), cfg.nw_lags)
            t.to_csv(RESULTS_DIR / f"table{tab}_{setting}.csv")
            md += [f"**{titles[setting]}**\n", t.to_markdown(), "\n"]
        span_tab = "4" if tab == "3" else "7"
        md.append(f"## Table {span_tab} - Spanning-regression alphas, {label} (% per month)\n")
        for setting, (_, _, _, net) in SETTINGS.items():
            t = spanning_table(series(setting, col_net if net else col_gross), cfg.nw_lags)
            t.to_csv(RESULTS_DIR / f"table{span_tab}_{setting}.csv")
            md += [f"**{titles[setting]}**\n", t.to_markdown(), "\n"]

    # ---------------- Table 5: investability (cost-ignorant = intermediate, cost-aware = realistic)
    rows = []
    for info in INFOS:
        for model in MODELS:
            a, b = monthly[("intermediate", info, model)], monthly[("realistic", info, model)]
            rows.append({"info": info, "model": model,
                         "turnover_ignorant_%": 100 * a.turnover.mean(), "turnover_aware_%": 100 * b.turnover.mean(),
                         "cost_ignorant_bp": 1e4 * a.ls_cost.mean(), "cost_aware_bp": 1e4 * b.ls_cost.mean(),
                         "dtt95_ignorant": a.dtt95.mean(), "dtt95_aware": b.dtt95.mean()})
    t5 = pd.DataFrame(rows).round(1)
    t5.to_csv(RESULTS_DIR / "table5.csv", index=False)
    md += ["## Table 5 - Investability of long-short strategies\n", t5.to_markdown(index=False), "\n"]

    # ---------------- summary + monthly returns
    summ = []
    for (setting, info, model), bt in monthly.items():
        net = SETTINGS[setting][3]
        s = perf_summary(bt.set_index("ym")["ls_net" if net else "ls_gross"])
        summ.append({"setting": setting, "info": info, "model": model, **s})
    summ = pd.DataFrame(summ).round(2)
    summ.to_csv(RESULTS_DIR / "summary_long_short.csv", index=False)
    md += ["## Long-short performance summary\n", summ.to_markdown(index=False), "\n"]
    allm = pd.concat({f"{k[0]}_{k[1]}_{k[2]}": v.set_index("ym")[["ls_gross", "ls_net", "lo_gross", "lo_net",
                                                                    "turnover", "ls_cost"]] for k, v in monthly.items()}, axis=1)
    allm.to_csv(RESULTS_DIR / "monthly_strategy_returns.csv")
    (RESULTS_DIR / "results.md").write_text("\n".join(md))
    plot(monthly)
    print("\n".join(md))


def plot(monthly):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=False)
    colors = {("sparse", "linear"): "#9aa5b1", ("sparse", "nonlinear"): "#5b8def",
              ("nonsparse", "linear"): "#e8a33d", ("nonsparse", "nonlinear"): "#c2410c"}
    for ax, (setting, (_, _, _, net)) in zip(axes, SETTINGS.items()):
        for (i, m), col in colors.items():
            bt = monthly[(setting, i, m)]
            r = bt["ls_net" if net else "ls_gross"].to_numpy()
            dates = pd.to_datetime(bt["ym"].astype(str), format="%Y%m")
            ax.plot(dates, np.log(np.cumprod(1 + r)), color=col, lw=1.6, label=f"{i} / {m}")
        ax.set_title(f"{setting} ({'net' if net else 'gross'})")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("log cumulative long-short return")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "cumulative_long_short.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost-scale", type=float, default=Config().cost_scale)
    main(ap.parse_args().cost_scale)
