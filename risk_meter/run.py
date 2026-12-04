"""CLI: python -m risk_meter.run [--refresh] [--freq D|W|M] [--threshold 3] [--cost 5]"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from . import data, report, signals

ROOT = Path(__file__).resolve().parent.parent


def main(argv=None):
    ap = argparse.ArgumentParser(description="Market Risk Meter: signals, backtest and dashboard")
    ap.add_argument("--refresh", action="store_true", help="re-download all data (ignore cache)")
    ap.add_argument("--freq", default="D", choices=list("DWM"), help="rebalance frequency")
    ap.add_argument("--threshold", type=int, default=3, help="go to cash when score >= threshold")
    ap.add_argument("--cost", type=float, default=5.0, help="one-way cost in bps per switch")
    ap.add_argument("--out", default=str(ROOT / "reports"))
    a = ap.parse_args(argv)

    p = replace(signals.Params(), cash_threshold=a.threshold)
    market = data.load_market(refresh=a.refresh)
    fred = data.load_fred(refresh=a.refresh)
    members = data.load_constituent_prices(refresh=a.refresh)
    sig = signals.compute(market, members, p)
    sig.attrs["n_members"] = members.shape[1]

    payload, bt = report.build_payload(market, fred, sig, p, a.freq, a.cost)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sig.to_csv(out / "signals.csv", float_format="%.6g")
    bt.to_csv(out / "backtest_daily.csv", float_format="%.6g")
    stats = pd.DataFrame(payload["stats"]).T
    stats.to_csv(out / "performance.csv", float_format="%.6g")
    pd.DataFrame(payload["sweep"]).to_csv(out / "robustness.csv", index=False, float_format="%.6g")
    idx, standalone = report.write_dashboard(payload, out / "dashboard")

    c = payload["current"]
    flags = ", ".join(report.FLAG_NAMES[k] for k, v in c["flags"].items() if v) or "none"
    print(f"As of {c['date']}: score {c['score']}/4 -> {'CASH' if c['risk_off'] else 'INVESTED'} "
          f"(flags: {flags}); regime since {c['regime_since']}")
    cols = ["CAGR", "Volatility", "Sharpe", "Max Drawdown", "Calmar", "Time invested", "Switches / yr"]
    with pd.option_context("display.width", 160):
        print(stats.reindex(columns=cols).astype(float).round(3))
    print(f"Dashboard: {idx}\nStandalone: {standalone}")


if __name__ == "__main__":
    main()
