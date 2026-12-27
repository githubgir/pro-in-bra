"""Command line.

python -m indexrecon demo                   real free-data study + synthetic check -> results/
python -m indexrecon run DIR --out OUT      your own data (layout: schema.load_dir)
python -m indexrecon template DIR           write a small example of that layout
python -m indexrecon montecarlo             estimator bias and coverage (about a minute)
"""
import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .config import Config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("demo"); d.add_argument("--out", default="results")
    r = sp.add_parser("run"); r.add_argument("data"); r.add_argument("--out", default="results/own")
    for q in (d, r):
        q.add_argument("--nav", type=float, default=Config.nav)
        q.add_argument("--fund-aum", type=float, default=Config.fund_aum)
    r.add_argument("--min-train", type=int, default=Config.min_train_clusters)
    t = sp.add_parser("template"); t.add_argument("folder")
    m = sp.add_parser("montecarlo"); m.add_argument("--seeds", type=int, default=40); m.add_argument("--out", default="results")
    a = ap.parse_args()

    from .synthetic import SynthParams, generate
    if a.cmd == "template":
        from .schema import save_dir
        save_dir(generate(SynthParams(n_stocks=150, years=3, n_large=40, n_small=70, n_tech=15)), a.folder)
        return
    if a.cmd == "montecarlo":
        from .validate import monte_carlo
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        mc = monte_carlo(a.seeds)
        mc.to_csv(out / "montecarlo.csv", index=False, float_format="%.6g")
        print(mc.round(4).to_string())
        return

    from .report import render
    from .study import run
    cfg = Config(nav=a.nav, fund_aum=a.fund_aum)
    out = Path(a.out)
    if a.cmd == "run":
        from .schema import load_dir
        s = run(load_dir(a.data), replace(cfg, min_train_clusters=a.min_train))
        s.save(out)
        render([s], out / "report.html")
    else:
        from .realdata import build
        ds, audit = build()
        # many small event dates, so demand a longer track record before trading
        real = run(ds, replace(cfg, min_train_clusters=12))
        syn = run(generate(), cfg)
        real.save(out / "real"); syn.save(out / "synthetic")
        audit.drop(columns=["clean"]).to_csv(out / "real" / "event_audit.csv", index=False)
        mc = out / "montecarlo.csv"
        render([real, syn], out / "report.html", pd.read_csv(mc) if mc.exists() else None)
    print("wrote", out / "report.html")


if __name__ == "__main__":
    main()
