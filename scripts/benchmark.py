"""Train CorrFlow on past correlation matrices and score it on a later period.

    python scripts/benchmark.py                        # 20 S&P 500 stocks from skfolio
    python scripts/benchmark.py --prices prices.csv    # dates x tickers, adjusted closes

Splits are chronological and no return is shared between them. Every method is
asked for the same regimes as the evaluation windows, and sees nothing else of them.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import leaves_list, linkage

from corrflow import CorrFlow, TrainConfig, rolling_correlations
from corrflow.baselines import gaussian_gft, historical_replay
from corrflow.data import REGIMES
from corrflow.metrics import FEATURES, evaluate, summaries

INK, MUTED = "#191919", "#666666"
COLORS = {"real": "#257de0", "CorrFlow": "#f47230", "historical replay": "#00b894"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--prices", type=Path, help="CSV of prices (default: skfolio S&P 500 set)")
    p.add_argument("--train-end", default="2011-12-31")
    p.add_argument("--test-start", default="2015-01-01")
    p.add_argument("--evaluate-on", choices=["test", "validation", "train"], default="test",
                   help="validation: the gap between train-end and test-start, for tuning;\n"
                        "train: in-sample fit, which separates model error from market drift")
    p.add_argument("--n-assets", type=int, help="use random asset subsets of this size")
    p.add_argument("--subsets", type=int, default=4, help="subsets per window with --n-assets")
    p.add_argument("--window", type=int, default=252)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    p.add_argument("--width", type=int, default=TrainConfig.width)
    p.add_argument("--depth", type=int, default=TrainConfig.depth)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--workers", type=int, default=os.cpu_count(), help="seeds run in parallel")
    p.add_argument("--out", type=Path, default=Path("results"))
    return p.parse_args()  # fmt: skip


def load_returns(path: Path | None) -> pd.DataFrame:
    if path is None:
        from skfolio.datasets import load_sp500_dataset

        prices = load_sp500_dataset()
    else:
        prices = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    return prices.pct_change(fill_method=None).iloc[1:]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#cccccc")
    ax.tick_params(colors=MUTED, labelsize=8, length=0)


def plot_matrices(test, gen, regimes, path):
    """Two real and two generated matrices per regime, each in clustered order."""
    present = [r for r in REGIMES if (regimes == r).any()]
    fig, axes = plt.subplots(
        len(present), 4, figsize=(9, 2.4 * len(present)), squeeze=False, layout="constrained"
    )
    rng = np.random.default_rng(0)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "div", ["#f47230", "#efefef", "#257de0"]
    )
    for row, r in zip(axes, present):
        idx = rng.choice(np.flatnonzero(regimes == r), 2)
        for ax, c, name in zip(row, [*test[idx], *gen[idx]], ["real"] * 2 + ["CorrFlow"] * 2):
            o = leaves_list(
                linkage(np.sqrt(2 * (1 - c[np.triu_indices(len(c), 1)]).clip(0)), "average")
            )
            im = ax.imshow(c[np.ix_(o, o)], vmin=-1, vmax=1, cmap=cmap)
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            ax.set_title(f"{name}, {REGIMES[r]}", fontsize=9, color=INK)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, label="correlation")
    cb.outline.set_visible(False)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_summaries(samples, path):
    panels = {
        "corr_mean": "Mean correlation",
        "corr_std": "Std of correlations",
        "eig1_share": "Variance share of first eigenvalue",
        "eig_min": "Smallest eigenvalue",
        "cophenetic_corr": "Cophenetic correlation",
        "mst_mean_dist": "Mean MST edge length",
    }
    feats = {name: summaries(c) for name, c in samples.items()}
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), layout="constrained")
    for ax, (key, title) in zip(axes.flat, panels.items()):
        k = FEATURES.index(key)
        for name, f in feats.items():
            x = np.sort(f[:, k])
            ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=COLORS[name], lw=2, label=name)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.grid(color="#eeeeee", lw=0.6)
        style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("cumulative share", fontsize=8, color=MUTED)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper left", ncols=3, frameon=False, fontsize=9)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run_seed(job):
    args, train, test, seed = job
    torch.set_num_threads(1)
    t0 = time.time()
    model = CorrFlow(TrainConfig(epochs=args.epochs, width=args.width, depth=args.depth, seed=seed))
    loss = model.fit(train)
    samples = {
        "CorrFlow": model.sample(test.regime, seed=seed),
        "historical replay": historical_replay(train, test.regime, seed),
        "Gaussian in GFT": gaussian_gft(train, test.regime, seed),
    }
    metrics = [
        {"method": name, "seed": seed, **evaluate(corr, test.corr, train.corr, seed)}
        for name, corr in samples.items()
    ]
    log = f"seed {seed}: loss {loss[0]:.3f} -> {loss[-1]:.3f}, {time.time() - t0:.0f}s"
    return log, metrics, samples


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = rolling_correlations(
        load_returns(args.prices), args.window, args.stride, args.n_assets, args.subsets
    )
    train = data.between(last=args.train_end)
    if args.evaluate_on == "train":
        test = train
    elif args.evaluate_on == "validation":
        after = pd.Timestamp(args.train_end) + pd.Timedelta(days=1)
        before = pd.Timestamp(args.test_start) - pd.Timedelta(days=1)
        test = data.between(after, before)
    else:
        test = data.between(first=args.test_start)
    for name, d in (("train", train), ("evaluation", test)):
        if not len(d):
            raise SystemExit(f"no {name} windows; check the split dates")
        counts = {REGIMES[r]: int((d.regime == r).sum()) for r in REGIMES}
        print(f"{name:>10}: {len(d)} windows, {d.start.min():%Y-%m-%d} to {d.end.max():%Y-%m-%d}, {counts}")

    jobs = [(args, train, test, seed) for seed in range(args.seeds)]
    rows = []
    with mp.get_context("spawn").Pool(min(args.workers, args.seeds)) as pool:
        for seed, (log, metrics, samples) in enumerate(pool.imap(run_seed, jobs)):
            print(log, flush=True)
            rows += metrics
            if seed == 0:
                plot_matrices(test.corr, samples["CorrFlow"], test.regime, args.out / "matrices.png")
                plot_summaries(
                    {"real": test.corr, **{k: samples[k] for k in list(COLORS)[1:]}},
                    args.out / "summaries.png",
                )

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "metrics.csv", index=False)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    agg = df.drop(columns="seed").groupby("method", sort=False)
    cols = ["valid_fraction", "sliced_wasserstein", "coverage", "classifier_auc"]
    print(agg[cols].agg(["mean", "std"]).round(3).to_string())
    print("worst min eigenvalue:", agg["min_eigenvalue"].min().to_dict())


if __name__ == "__main__":
    main()
