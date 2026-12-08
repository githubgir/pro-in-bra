"""Expanding-window training with annual (June) refits - Figure 1 of the paper.

At the June Y refit, all rows with DATE <= June Y (returns known) are used; the last
`val_years` years form the validation block, everything before is the training block.
The fitted model predicts rows July Y ... June Y+1 (i.e. returns of those months,
using characteristics known at the end of the previous month).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .characteristics import feature_set
from .config import CACHE_DIR, Config
from .models import fit_nn, fit_ridge

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Spec:
    info: str        # "sparse" | "nonsparse"
    model: str       # "linear" | "nonlinear"
    hindsight: bool  # True = standard setting (all 94 characteristics from the start)

    @property
    def name(self) -> str:
        return f"{self.info}_{self.model}_{'hind' if self.hindsight else 'nohind'}"


ALL_SPECS = [Spec(i, m, h) for h in (True, False) for i in ("sparse", "nonsparse") for m in ("linear", "nonlinear")]


def design(M: np.ndarray, rows: np.ndarray, cols: list[int]) -> np.ndarray:
    """Rows/columns of the ranked characteristic matrix; missing -> 0 (cross-sectional median)."""
    return np.nan_to_num(M[np.ix_(rows, cols)], nan=0.0, copy=False)


def missing_share(M: np.ndarray, cols: list[int], chunk: int = 500_000) -> np.ndarray:
    out = np.empty(M.shape[0], dtype=np.float32)
    for s in range(0, M.shape[0], chunk):
        out[s:s + chunk] = np.isnan(M[s:s + chunk][:, cols]).mean(axis=1)
    return out


def run_spec(meta_df: pd.DataFrame, M: np.ndarray, colnames: list[str], spec: Spec, cfg: Config,
             out_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Annual refits for one spec.

    meta_df: permno, ym, mi, target (row-aligned with M); M: float32 ranked characteristics (NaN = missing).
    Each refit year is checkpointed (model + predictions), so an interrupted run resumes where it stopped.
    """
    out_dir = Path(out_dir)
    mdir, pdir = out_dir / "models" / spec.name, out_dir / "preds" / spec.name
    mdir.mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)
    col = {c: k for k, c in enumerate(colnames)}
    ym = meta_df["ym"].to_numpy()
    target = meta_df["target"].to_numpy(np.float32)
    has_ret = ~np.isnan(target)
    max_miss = cfg.max_missing_sparse if spec.info == "sparse" else cfg.max_missing_nonsparse
    end_year = cfg.oos_end // 100
    params = None
    for k, Y in enumerate(range(cfg.oos_start_year, end_year + 1)):
        if (mdir / f"{Y}.pt").exists():
            saved = torch.load(mdir / f"{Y}.pt", weights_only=False)
            params = saved.get("params", saved["state"].get("params", params))
            if not (pdir / f"{Y}.parquet").exists():   # model saved but predictions lost: re-predict
                _repredict(saved, meta_df, M, col, ym, Y, max_miss, cfg, pdir, mdir)
            continue
        t0 = time.time()
        refit = Y * 100 + cfg.refit_month
        val_start = (Y - cfg.val_years) * 100 + cfg.refit_month
        hist = (ym >= cfg.sample_start) & (ym <= refit)
        feats = feature_set(spec.info, spec.hindsight, Y)
        # drop characteristics that are > 2/3 missing over the available history
        hist_rows = np.flatnonzero(hist)
        miss_hist = {f: float(np.isnan(M[hist_rows, col[f]]).mean()) for f in feats}
        feats = [f for f in feats if miss_hist[f] <= cfg.max_hist_missing]
        cols = [col[f] for f in feats]
        ok = missing_share(M, cols) <= max_miss
        tr = np.flatnonzero(hist & has_ret & ok & (ym <= val_start))
        va = np.flatnonzero(hist & has_ret & ok & (ym > val_start))
        nxt_end = (Y + 1) * 100 + cfg.refit_month
        te = np.flatnonzero((ym > refit) & (ym <= min(nxt_end, cfg.oos_end)) & ok)
        Xtr, Xva = design(M, tr, cols), design(M, va, cols)
        ytr, yva = target[tr], target[va]
        if spec.model == "linear":
            m = fit_ridge(Xtr, ytr, Xva, yva, cfg.ridge_alphas)
            info = {"alpha": m.alpha}
        else:
            retune = params is None or k % cfg.nn.retune_every == 0
            m = fit_nn(Xtr, ytr, Xva, yva, cfg.nn, seed=cfg.seed + Y, params=None if retune else params)
            params = m.params
            info = dict(m.params)
        del Xtr, Xva
        p = m.predict(design(M, te, cols))
        torch.save({"feats": feats, "model": spec.model, "state": m.state(), "params": params,
                    "info": {"year": Y, "n_feats": len(feats), "n_train": len(tr), "n_val": len(va), **info,
                             "secs": round(time.time() - t0, 1)}}, mdir / f"{Y}.pt")
        pd.DataFrame({"permno": meta_df["permno"].to_numpy()[te], "mi": meta_df["mi"].to_numpy()[te],
                      "pred": p.astype(np.float32)}).to_parquet(pdir / f"{Y}.parquet")
        log.info("%s %d feats=%d train=%d val=%d %s %.0fs", spec.name, Y, len(feats), len(tr), len(va),
                 info, time.time() - t0)
    years = range(cfg.oos_start_year, end_year + 1)
    out = pd.concat([pd.read_parquet(pdir / f"{Y}.parquet") for Y in years], ignore_index=True)
    out.to_parquet(out_dir / f"pred_{spec.name}.parquet")
    pd.DataFrame([torch.load(mdir / f"{Y}.pt", weights_only=False)["info"] for Y in years]).to_csv(
        out_dir / f"meta_{spec.name}.csv", index=False)
    return out


def _repredict(saved, meta_df, M, col, ym, Y, max_miss, cfg, pdir, mdir):
    from .models import MLP, NNEnsemble, RidgeModel

    feats, st = saved["feats"], saved["state"]
    cols = [col[f] for f in feats]
    ok = missing_share(M, cols) <= max_miss
    nxt_end = (Y + 1) * 100 + cfg.refit_month
    te = np.flatnonzero((ym > Y * 100 + cfg.refit_month) & (ym <= min(nxt_end, cfg.oos_end)) & ok)
    if saved["model"] == "linear":
        m = RidgeModel(st["coef"], st["intercept"], st["alpha"])
    else:
        nets = []
        for sd in st["states"]:
            net = MLP(st["n_in"], cfg.nn.hidden, cfg.nn.batch_norm)
            net.load_state_dict(sd)
            net.eval()
            nets.append(net)
        m = NNEnsemble(nets, st["params"])
    p = m.predict(design(M, te, cols))
    pd.DataFrame({"permno": meta_df["permno"].to_numpy()[te], "mi": meta_df["mi"].to_numpy()[te],
                  "pred": p.astype(np.float32)}).to_parquet(pdir / f"{Y}.parquet")
    if "info" not in saved:
        saved["info"] = {"year": Y, "n_feats": len(feats), "recovered": True}
        saved["params"] = st.get("params")
        torch.save(saved, mdir / f"{Y}.pt")
    log.info("%s %d re-predicted from saved model", mdir.name, Y)


def load_model(path: Path, cfg: Config):
    """Rebuild a saved model -> (features, predict function)."""
    from .models import MLP, NNEnsemble, RidgeModel

    obj = torch.load(path, weights_only=False)
    st = obj["state"]
    if obj["model"] == "linear":
        return obj["feats"], RidgeModel(st["coef"], st["intercept"], st["alpha"])
    models = []
    for s in st["states"]:
        m = MLP(st["n_in"], cfg.nn.hidden, cfg.nn.batch_norm)
        m.load_state_dict(s)
        m.eval()
        models.append(m)
    return obj["feats"], NNEnsemble(models, st["params"])
