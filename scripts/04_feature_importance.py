"""Statistical (in-sample R2 reduction) and economic (out-of-sample strategy return reduction)
feature importance for the nonsparse models (Section 3.4, Figures 4-6).

As in the paper, the models with factor hindsight are used so every characteristic is
available over the whole sample. Muting a feature = setting it to 0 (its cross-sectional median).

usage: python scripts/04_feature_importance.py [linear|nonlinear ...] [--cost-scale x] [--r2-frac 0.1]
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlfactor.characteristics import ALL_CHARS  # noqa: E402
from mlfactor.config import CACHE_DIR, RESULTS_DIR, Config  # noqa: E402
from mlfactor.portfolios import backtest  # noqa: E402
from mlfactor.training import load_model  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def main(models, cost_scale, r2_frac):
    cfg = Config(cost_scale=cost_scale)
    panel = pd.read_parquet(CACHE_DIR / "panel.parquet",
                            columns=["permno", "mi", "ym", "ret", "target", "investable", "cost"] + ALL_CHARS)
    panel["cost"] *= cfg.cost_scale
    ym = panel["ym"].to_numpy()
    M = np.nan_to_num(panel[ALL_CHARS].to_numpy(np.float32))   # ranked characteristics, missing -> 0
    col = {c: k for k, c in enumerate(ALL_CHARS)}
    rng = np.random.default_rng(cfg.seed)
    for model in models:
        name = f"nonsparse_{model}_hind"
        years = range(cfg.oos_start_year, cfg.oos_end // 100 + 1)
        fitted = {Y: load_model(CACHE_DIR / "models" / name / f"{Y}.pt", cfg) for Y in years}
        base_pred = pd.read_parquet(CACHE_DIR / f"pred_{name}.parquet")
        idx = panel.reset_index()[["index", "permno", "mi"]].merge(base_pred[["permno", "mi"]], on=["permno", "mi"])
        te_rows = idx["index"].to_numpy()
        year_of = np.where(ym[te_rows] % 100 > cfg.refit_month, ym[te_rows] // 100, ym[te_rows] // 100 - 1)

        def predict(mute=None):
            out = np.empty(len(te_rows), dtype=np.float32)
            for Y, (feats, m) in fitted.items():
                sel = year_of == Y
                X = M[np.ix_(te_rows[sel], [col[f] for f in feats])]
                if mute in feats:
                    X[:, feats.index(mute)] = 0.0
                out[sel] = m.predict(X)
            return out

        def strategies(pred):
            d = panel.iloc[te_rows][["permno", "mi", "ret", "investable", "cost"]].assign(pred=pred)
            std = backtest(d, cfg.quantile)["ls_gross"].mean()
            inv = d[d["investable"]]
            mid = backtest(inv, cfg.quantile)["ls_gross"].mean()
            real = backtest(inv, cfg.quantile, cost_aware=True)["ls_net"].mean()
            return np.array([std, mid, real])

        base = strategies(predict())
        # statistical importance on a subsample of each refit's training window
        r2_rows = {}
        for Y, (feats, m) in fitted.items():
            hist = np.flatnonzero((ym >= cfg.sample_start) & (ym <= Y * 100 + cfg.refit_month) & panel["target"].notna())
            hist = rng.choice(hist, size=max(int(r2_frac * len(hist)), 1000), replace=False)
            X = M[np.ix_(hist, [col[f] for f in feats])]
            y = panel["target"].to_numpy(np.float32)[hist]
            sst = np.sum(y ** 2)
            r2 = 1 - np.sum((y - m.predict(X)) ** 2) / sst
            for j, f in enumerate(feats):
                Xm = X.copy()
                Xm[:, j] = 0.0
                r2_rows.setdefault(f, []).append(r2 - (1 - np.sum((y - m.predict(Xm)) ** 2) / sst))
        stat = pd.Series({f: np.mean(v) for f, v in r2_rows.items()})
        stat = (stat / stat.sum()).rename("r2_reduction_share")
        econ = {}
        for f in ALL_CHARS:
            econ[f] = 1e4 * (base - strategies(predict(mute=f)))
            logging.info("%s %s econ importance (bp): %s", model, f, np.round(econ[f], 1))
        econ = pd.DataFrame(econ, index=["standard_bp", "intermediate_bp", "realistic_bp"]).T
        res = econ.join(stat).sort_values("standard_bp", ascending=False)
        res.to_csv(RESULTS_DIR / f"feature_importance_{model}.csv")
        logging.info("\n%s", res.head(20).round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=["linear", "nonlinear"])
    ap.add_argument("--cost-scale", type=float, default=Config().cost_scale)
    ap.add_argument("--r2-frac", type=float, default=0.10)
    a = ap.parse_args()
    main(a.models, a.cost_scale, a.r2_frac)
