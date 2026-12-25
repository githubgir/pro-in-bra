"""Run all experiments:  python run.py [--quick]   then   python report.py"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from jepa_risk.experiments import TRAIN_END, run_one
from jepa_risk.simulate import WORLDS

# seeds 100-103 were used for design choices and seed 0 for a smoke test; neither is reported
SEEDS = range(1, 11)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="two seeds, for a smoke test")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count()))
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    seeds = list(SEEDS)[:2] if a.quick else list(SEEDS)
    jobs = [(w, s, TRAIN_END, True) for w in ("structured", "beta_break", "clustering", "static") for s in seeds]
    jobs += [("structured", s, n, False) for n in (750, 1500) for s in seeds]
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(run_one, j): j for j in jobs}
        for i, f in enumerate(as_completed(fut), 1):
            res[fut[f]] = f.result()
            print(f"{i}/{len(jobs)} {fut[f][:3]} {res[fut[f]]['seconds']:.0f}s", flush=True)
    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    res = [res[j] for j in jobs]
    pd.DataFrame([m for r in res for m in r["metrics"]]).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame([r["tuned"] for r in res]).drop_duplicates().to_csv(out / "tuned.csv", index=False)
    with open(out / "raw" / "runs.pkl", "wb") as fh:
        pickle.dump(res, fh)
