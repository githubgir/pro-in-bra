"""Run the PCA / OU stat-arb backtest on US large caps and write a report.

    python scripts/run_backtest.py --start 2010-01-01 --out reports

Writes reports/report.md, reports/*.png and reports/*.csv.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from statarb import Config, lo_mackinlay, run_backtest, stats_table, yearly_returns  # noqa: E402
from statarb.analytics import leg_attribution  # noqa: E402
from statarb.data import load_yahoo  # noqa: E402
from statarb.signals import Thresholds  # noqa: E402


def variants(base: Config) -> dict[str, Config]:
    return {
        "Baseline (MP factors, lag 1, costs)": base,
        "Same-close fill (lag 0, bid-ask bounce)": replace(base, exec_lag=0),
        "Fixed K = 15 (paper)": replace(base, factor_method=15, max_factors=None),
        "No regression intercept": replace(base, regression_intercept=False),
        "Drift-adjusted s-score": replace(base, use_drift=True),
        "No AR(1) bias correction": replace(base, bias_correct=False),
        "10-day time stop": replace(base, thresholds=Thresholds(max_holding=10)),
        "Frictionless": replace(base, half_spread_bps=0, impact_coef=0, borrow_bps_annual=0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--out", default="reports")
    ap.add_argument("--cache", default="data")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    px, vol = load_yahoo(start=args.start, end=args.end, cache_dir=args.cache)
    print(f"Loaded {px.shape[1]} stocks, {px.index[0].date()} to {px.index[-1].date()}")

    base = Config()
    results, rows = {}, {}
    for name, cfg in variants(base).items():
        res = run_backtest(px, vol, cfg)
        results[name] = res
        st = stats_table(res.returns[["gross", "net"]])
        d = res.diagnostics
        rows[name] = {
            "Sharpe (gross)": st.loc["sharpe", "gross"], "Sharpe (net)": st.loc["sharpe", "net"],
            "Ann. ret net": st.loc["ann_return", "net"], "Ann. vol net": st.loc["ann_vol", "net"],
            "Max DD net": st.loc["max_drawdown", "net"],
            "Avg gross lev": d["gross"].mean(), "Daily turnover": d["turnover"].mean(),
            "Cost drag p.a.": res.returns[["spread", "impact", "borrow"]].sum(axis=1).mean() * 252,
        }
        print(f"{name:42s} SR gross {rows[name]['Sharpe (gross)']:5.2f}  net {rows[name]['Sharpe (net)']:5.2f}")

    summary = pd.DataFrame(rows).T
    summary.to_csv(out / "variants.csv")

    b = results["Baseline (MP factors, lag 1, costs)"]
    b.returns.to_csv(out / "baseline_returns.csv")
    full_stats = stats_table(b.returns[["gross", "net"]])
    yearly = pd.DataFrame({c: yearly_returns(b.returns[c]) for c in ["gross", "net"]})
    rets = px.pct_change(fill_method=None).iloc[1:]
    legs = leg_attribution(b.weights, rets)
    costs = b.returns[["spread", "impact", "borrow"]].mean() * 252
    lm = pd.DataFrame([lo_mackinlay(rets.loc[b.returns.index[0]:], lag=k) for k in (1, 2, 5)]).set_index("lag")

    # ---------- charts ----------
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for name in ["Baseline (MP factors, lag 1, costs)", "Frictionless",
                 "Same-close fill (lag 0, bid-ask bounce)", "Fixed K = 15 (paper)"]:
        ax.plot((1 + results[name].returns["net"]).cumprod(), label=name, lw=1.2)
    ax.set_yscale("log")
    ax.set_title("Cumulative net return (log scale)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "equity_curves.png", dpi=130)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    eq = (1 + b.returns["net"]).cumprod()
    axes[0].fill_between(eq.index, eq / eq.cummax() - 1, 0, color="tab:red", alpha=0.5)
    axes[0].set_title("Baseline drawdown (net)")
    axes[1].plot(b.n_factors, color="tab:blue", lw=1)
    axes[1].set_title("Number of factors above the Marchenko-Pastur edge")
    axes[2].plot(b.diagnostics["n_long"].rolling(20).mean(), label="long names", lw=1)
    axes[2].plot(b.diagnostics["n_short"].rolling(20).mean(), label="short names", lw=1)
    axes[2].plot(b.diagnostics["gross"].rolling(20).mean() * 10, label="gross leverage x10", lw=1)
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].set_title("Book composition (20d avg)")
    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "diagnostics.png", dpi=130)

    q = b.returns["net"]
    q07 = q.loc["2007-07-15":"2007-09-15"] if q.index[0] < pd.Timestamp("2007-07-15") else None

    # ---------- markdown ----------
    fmt = lambda df, f="{:.3f}": df.map(lambda x: f.format(x) if isinstance(x, (float, np.floating)) else x)  # noqa: E731
    md = [
        "# PCA / OU Statistical Arbitrage: Backtest Report",
        "",
        f"Universe: {px.shape[1]} US large caps (fixed current list, so survivorship-biased). "
        f"Data {px.index[0].date()} to {px.index[-1].date()}; trading from {b.returns.index[0].date()}.",
        "",
        "Baseline: 252d PCA with Marchenko-Pastur factor count, 60d OU window, kappa > 252/30, "
        "thresholds 1.25 / 1.25 / 0.50 / 0.75, factor- and dollar-neutral closed-form weights, "
        f"{base.position_size:.0%} raw position per name, fill at the next close, "
        f"{base.half_spread_bps} bp half-spread, square-root impact (AUM ${base.aum/1e6:.0f}m), "
        f"{base.borrow_bps_annual} bp/yr borrow.",
        "",
        "![equity](equity_curves.png)",
        "",
        "## Variants",
        "",
        fmt(summary).to_markdown(),
        "",
        "## Baseline statistics",
        "",
        fmt(full_stats).to_markdown(),
        "",
        "### Calendar-year returns",
        "",
        fmt(yearly, "{:.2%}").to_markdown(),
        "",
        "### Cost breakdown (annualised, fraction of equity)",
        "",
        fmt(costs.to_frame("cost"), "{:.4f}").to_markdown(),
        "",
        "### Leg attribution (gross, annualised)",
        "",
        fmt(legs.to_frame("pnl"), "{:.4f}").to_markdown(),
        "",
        "![diagnostics](diagnostics.png)",
        "",
        "## Lo-MacKinlay decomposition of a simple contrarian strategy on the same universe",
        "",
        "E[profit] = C (cross-serial) - O (own autocovariance) - sigma^2(mu) (mean dispersion), daily units.",
        "",
        fmt(lm, "{:.2e}").to_markdown(),
        "",
    ]
    if q07 is not None and len(q07):
        md += [f"August 2007 window cumulative net return: {(1 + q07).prod() - 1:.2%}", ""]
    (out / "report.md").write_text("\n".join(md))
    print(f"Report written to {out / 'report.md'}")


if __name__ == "__main__":
    main()
