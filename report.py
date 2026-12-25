"""Tables and figures from results/:  python report.py [results_dir]"""
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from jepa_risk.features import ENC_BLOCKS
from jepa_risk.interpret import HORIZONS, PROBE_TARGETS
from jepa_risk.simulate import BLOCKS, REGIMES

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
FIG = Path("reports/figures") if len(sys.argv) < 2 else OUT / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"EWMA": "#666666", "JEPA": "#257de0", "Factor-EWMA": "#f47230", "Factor-HAR": "#00b894"}
BLUES = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
DIVERGE = LinearSegmentedColormap.from_list("d", ["#dc3c3d", "#efefef", "#257de0"])
ORDER = ["Sample", "Ledoit-Wolf", "EWMA", "JEPA", "JEPA + anchor", "Factor-EWMA", "Factor-HAR",
         "Factor-HAR + anchor", "Direct NN", "Random encoder", "Random encoder + anchor",
         "JEPA (rolling betas)", "Oracle"]
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "axes.titlesize": 10, "axes.titlelocation": "left", "figure.dpi": 100, "savefig.dpi": 180,
    "legend.frameon": False, "savefig.bbox": "tight"})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def paired(df, metric, base="JEPA"):
    """Mean of (method - base) across seeds with its t-statistic. Seeds are independent markets."""
    w = df.pivot(index="seed", columns="method", values=metric)
    d = w.sub(w[base], axis=0).drop(columns=base)
    return d.mean(), d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))


def main_tables(m):
    full = m[m.train_len == 3500]
    cols = ["stein", "vol_rmse_all", "vol_bias_all", "vol_rmse_EW", "vol_rmse_rand", "minvar_excess_vol",
            "minvar_vol_bias", "var95_breach", "var99_breach"]
    for (w, seg), d in full.groupby(["world", "segment"], sort=False):
        t = d.groupby("method")[cols].mean().reindex([o for o in ORDER if o in set(d.method)])
        t["stein_t_vs_JEPA"] = paired(d, "stein")[1]
        t["volrmse_t_vs_JEPA"] = paired(d, "vol_rmse_all")[1]
        t.round(4).to_csv(OUT / f"table_{w}_{seg}.csv")
        print(f"\n== {w} / {seg}  ({d.seed.nunique()} seeds)\n{t.round(3).to_string()}")
    t = m[(m.world == "structured")].pivot_table(index="method", columns="train_len",
                                                 values=["stein", "vol_rmse_all"]).reindex(ORDER).dropna()
    t.round(4).to_csv(OUT / "table_train_length.csv")
    print("\n== training length\n", t.round(3).to_string())


def fig_overview(m):
    m = m[m.train_len == 3500].copy()
    panels = [("static", "all", "Static covariance"), ("clustering", "all", "Vol clustering + regimes"),
              ("structured", "all", "+ spillover and leverage"), ("beta_break", "post-break", "After a break in betas")]
    methods = ["Sample", "Ledoit-Wolf", "EWMA", "JEPA", "JEPA (rolling betas)", "Factor-EWMA", "Factor-HAR",
               "Direct NN", "Random encoder", "Oracle"][::-1]
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True)
    for a, (w, s, title) in zip(ax, panels):
        g = m[(m.world == w) & (m.segment == s)].groupby("method").vol_rmse_all
        mu, se = 100 * g.mean(), 100 * g.std(ddof=1) / np.sqrt(g.count())
        for i, k in enumerate(methods):
            if k not in mu:
                continue
            c = COLOR["JEPA"] if k.startswith("JEPA") else "#b5b5b5"
            a.barh(i, mu[k], xerr=se[k], color=c, height=0.62, error_kw=dict(ecolor=MUTED, lw=1))
            a.text(mu[k] + se[k] + 0.02 * mu.max(), i, f"{mu[k]:.1f}", va="center", fontsize=8)
        a.set_title(title)
        a.set_xlim(0, mu.max() * 1.22)
        a.set_xlabel("portfolio vol error, %")
        a.grid(axis="y", visible=False)
    ax[0].set_yticks(range(len(methods)), methods, color=INK)
    fig.tight_layout()
    save(fig, "1_overview")


def heat(ax, M, rows, cols, cmap, vmin, vmax, fmt="{:.2f}"):
    ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            frac = (np.clip(M[i, j], vmin, vmax) - vmin) / (vmax - vmin)
            dark = frac > 0.6 if vmin >= 0 else abs(frac - 0.5) > 0.35
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=8.5, color="white" if dark else INK)
    ax.set_xticks(range(len(cols)), [c.replace(" ", "\n") for c in cols])
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def fig_latents(I):
    probe = np.median([i["probe"] for i in I], 0)
    spill = np.median([i["spillover"] for i in I], 0)
    resp = np.median([i["response"] for i in I], 0)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4), gridspec_kw=dict(width_ratios=[5, 4, 4]))
    heat(ax[0], np.clip(probe, 0, 1), ENC_BLOCKS, PROBE_TARGETS, BLUES, 0, 1)
    ax[0].set_title("A. What each latent block encodes\n(out-of-sample R² for the true state; negatives shown as 0)")
    ax[0].set_ylabel("latent block")
    heat(ax[1], np.clip(spill, 0, None), ENC_BLOCKS, [b + " vol" for b in BLOCKS], BLUES, 0, max(0.6, spill.max()))
    ax[1].set_title("B. What the predictor uses\n(R² lost when a block is shuffled; negatives shown as 0)")
    heat(ax[2], resp, BLOCKS, [b + " vol" for b in BLOCKS], DIVERGE, -0.4, 0.4, "{:+.2f}")
    ax[2].set_title("C. Response of forecast log vol\n(row block's latent raised by 2 sd)")
    fig.tight_layout()
    save(fig, "3_latent_blocks")
    for n, M, c in (("probe", probe, PROBE_TARGETS), ("spillover", spill, BLOCKS)):
        pd.DataFrame(M, ENC_BLOCKS, c).round(3).to_csv(OUT / f"table_{n}.csv")
        print(f"\n== {n} (median over seeds)\n", pd.DataFrame(M, ENC_BLOCKS, c).round(2).to_string())
    print("\n== response\n", pd.DataFrame(resp, BLOCKS, BLOCKS).round(2).to_string())
    r = np.array([i["response"] for i in I])
    print("macro->market response by seed", r[:, 1, 0].round(2), " market->macro", r[:, 0, 1].round(2))


def placebo_spillover(I, P):
    """Same readout where macro truly leads market (structured) and where it does not (clustering)."""
    rows = []
    for name, src in (("structured", I), ("clustering (placebo)", P)):
        for lbl, a, b in (("macro->market", 1, 0), ("market->macro", 0, 1)):
            for stat in ("response", "spillover"):
                v = np.array([i[stat][a, b] for i in src])
                rows.append(dict(world=name, channel=lbl, readout=stat, mean=v.mean(), median=np.median(v),
                                 t=v.mean() / (v.std(ddof=1) / np.sqrt(len(v))), positive=(v > 0).mean()))
    d = np.array([i["response"][1, 0] for i in I]) - np.array([i["response"][1, 0] for i in P])
    rows.append(dict(world="paired difference", channel="macro->market", readout="response", mean=d.mean(),
                     median=np.median(d), t=d.mean() / (d.std(ddof=1) / np.sqrt(len(d))), positive=(d > 0).mean()))
    t = pd.DataFrame(rows)
    t.round(3).to_csv(OUT / "table_spillover_placebo.csv", index=False)
    print("\n== spillover placebo\n", t.round(2).to_string(index=False))


def fig_predictability(I):
    h = pd.DataFrame([dict(seed=k, **r) for k, i in enumerate(I) for r in i["horizon"]])
    g = h.groupby(["block", "features", "horizon"]).r2.median().unstack()
    g.round(3).to_csv(OUT / "table_vol_predictability_horizon.csv")
    print("\n== vol predictability by horizon (median R2)\n", g.round(2).to_string())
    b = pd.concat([pd.DataFrame(i["block_r2"], index=BLOCKS).T for i in I]).groupby(level=0).median()
    b.round(3).to_csv(OUT / "table_vol_predictability_20d.csv")
    print("\n== 20d block log-vol R2 (median)\n", b.round(2).to_string())
    fig, ax = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
    for a, blk in zip(ax, BLOCKS):
        for name, c in (("JEPA latent", COLOR["JEPA"]), ("HAR features", COLOR["Factor-HAR"])):
            a.plot(range(6), g.loc[(blk, name)], color=c, marker="o", ms=5, label=name)
        a.plot(3, b.loc["Oracle", blk], marker="D", color=INK, ls="none", ms=6, label="Oracle ceiling, 20 days")
        a.set_title(f"{blk} vol")
        a.set_xticks(range(6), HORIZONS)
        a.axhline(0, color="#999999", lw=1)
        a.set_ylim(-0.15, 1)
        a.set_xlabel("forecast horizon, days")
    ax[0].set_ylabel("out-of-sample R²")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout()
    save(fig, "4_vol_predictability")


def state_tables(I):
    rows, conf = [], np.zeros((5, 5))
    for i in I:
        for k, s in i["state"].items():
            y = i["regime"]
            rec = [np.mean(s[y == c] == c) for c in range(5) if (y == c).any()]
            rows.append(dict(method=k, accuracy=np.mean(s == y), balanced=np.mean(rec)))
        np.add.at(conf, (i["regime"], i["state"]["JEPA"]), 1)
    t = pd.DataFrame(rows).groupby("method").mean()
    t.round(3).to_csv(OUT / "table_driver_state.csv")
    print("\n== driver-state labels vs simulator regime\n", t.round(3).to_string())
    c = pd.DataFrame(conf / conf.sum(1, keepdims=True), REGIMES, [f"-> {r}" for r in REGIMES])
    c.round(3).to_csv(OUT / "table_driver_confusion.csv")
    print(c.round(2).to_string())
    f = lambda k: np.mean([np.abs(i[k] - i["share_true"]).mean() for i in I])
    print(f"EW risk-share MAE: JEPA {f('share'):.4f}  static risk model {f('share_static'):.4f}")
    q = [np.corrcoef(i["corr"], i["corr_true"])[0, 1] for i in I]
    print(f"forecast vs true mkt-rates corr: mean correlation {np.mean(q):.2f}, by seed {np.round(q, 2)}")


def fig_drivers(I, k=0):
    i, days = I[k], I[k]["days"]
    pal = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    fig, ax = plt.subplots(3, 1, figsize=(11, 6.4), sharex=True, gridspec_kw=dict(height_ratios=[2, 2, 0.7]))
    for a, key, title in ((ax[0], "share_true", "True share of equal-weight portfolio variance, next 20 days"),
                          (ax[1], "share", "JEPA forecast of the same shares")):
        a.stackplot(days, np.clip(i[key], 0, None).T, colors=pal, labels=BLOCKS, edgecolor="white", lw=0.4)
        a.set_title(title), a.set_ylim(0, 1), a.set_xlim(days[0], days[-1])
        a.set_ylabel("share")
    ax[0].legend(ncol=4, loc="lower left", bbox_to_anchor=(0.62, 1.0), handlelength=1)
    cm = matplotlib.colors.ListedColormap(["#efefef"] + pal)
    for y, s in ((1, i["regime"]), (0, i["state"]["JEPA"])):
        ax[2].pcolormesh(np.append(days, days[-1] + 5), [y - 0.4, y + 0.4], s[None], cmap=cm, vmin=0, vmax=4)
    ax[2].set_yticks([1, 0], ["true regime", "JEPA driver label"], color=INK)
    ax[2].set_title("Dominant abnormal driver (grey = calm, colours as above)")
    ax[2].grid(False), ax[2].set_xlabel("simulation day (test period)")
    fig.tight_layout()
    save(fig, "5_risk_drivers")


def fig_events(E):
    ev = E[0]
    A = np.mean([e["abs_err"] for e in E], 0)
    mth = ["EWMA", "Factor-EWMA", "Factor-HAR", "JEPA"]
    fig, ax = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    for a, sc in zip(ax.flat, range(len(ev["scenarios"]))):
        a.axvspan(0, 80, color="#f3f3f3", zorder=0)
        for m in mth:
            a.plot(ev["rel"], 100 * A[sc, ev["methods"].index(m)], color=COLOR[m], label=m)
        a.set_title(ev["scenarios"][sc])
        a.set_ylim(0)
    for a in ax[1]:
        a.set_xlabel("days since switch (shaded: stressed)")
    for a in ax[:, 0]:
        a.set_ylabel("mean abs. vol error, %")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    save(fig, "2_regime_switch")
    rel, rows = ev["rel"], []
    for w, lo, hi in (("on: day 5-20", 5, 20), ("on: day 25-60", 25, 60), ("off: day 85-120", 85, 120)):
        k = (rel >= lo) & (rel <= hi)
        for s, sc in enumerate(ev["scenarios"]):
            for j, m in enumerate(ev["methods"]):
                rows.append(dict(scenario=sc, window=w, method=m, err=100 * A[s, j, k].mean()))
    t = pd.DataFrame(rows).pivot_table(index=["scenario", "window"], columns="method", values="err")
    t = t[[o for o in ORDER if o in t]]
    t.round(2).to_csv(OUT / "table_regime_switch.csv")
    print("\n== regime switch: mean abs vol error %\n", t.round(1).to_string())


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 40)
    m = pd.read_csv(OUT / "metrics.csv")
    with open(OUT / "raw" / "runs.pkl", "rb") as fh:
        runs = pickle.load(fh)
    main_tables(m)
    fig_overview(m)
    interp = lambda w: [r["interpret"] for r in runs if "interpret" in r and r["metrics"][0]["world"] == w]
    I = interp("structured")
    placebo_spillover(I, interp("clustering"))
    fig_latents(I), fig_predictability(I), state_tables(I), fig_drivers(I)
    fig_events([r["events"] for r in runs if "events" in r])
    print("\ntuned\n", pd.read_csv(OUT / "tuned.csv").groupby("world").agg(lambda s: s.mode()[0]).to_string())
