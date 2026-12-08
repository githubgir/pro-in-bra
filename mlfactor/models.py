"""Return-prediction models (Section 2.2-2.3).

* Linear: ridge regression, penalty tuned on the validation block.
* Nonlinear: feed-forward network with three hidden layers (32-16-8), ReLU, batch norm,
  Adam, MSE + L1 penalty on all weights, early stopping (patience 5, max 100 epochs),
  batch size 10,000, ensemble over random initialisations; learning rate and L1 penalty
  chosen by random search on the validation block (Table A1).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .config import NNConfig


# --------------------------------------------------------------------------- ridge
@dataclass
class RidgeModel:
    coef: np.ndarray
    intercept: float
    alpha: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.coef + self.intercept

    def state(self) -> dict:
        return {"coef": self.coef, "intercept": self.intercept, "alpha": self.alpha}


def fit_ridge(Xtr, ytr, Xva, yva, alphas, chunk: int = 250_000) -> RidgeModel:
    """Ridge on centred data; penalty chosen by validation MSE. Moments accumulated in chunks (low memory)."""
    n, k = Xtr.shape
    sx, sy = np.zeros(k), 0.0
    XtX, Xty = np.zeros((k, k)), np.zeros(k)
    for s in range(0, n, chunk):
        x = Xtr[s:s + chunk].astype(np.float64)
        y = ytr[s:s + chunk].astype(np.float64)
        sx += x.sum(0)
        sy += y.sum()
        XtX += x.T @ x
        Xty += x.T @ y
    mx, my = sx / n, sy / n
    XtX -= n * np.outer(mx, mx)
    Xty -= n * mx * my
    best = None
    eye = np.eye(k)
    for a in alphas:
        b = np.linalg.solve(XtX + a * eye, Xty)
        c = my - mx @ b
        mse = float(np.mean((yva - (Xva @ b.astype(np.float32) + c)) ** 2))
        if best is None or mse < best[0]:
            best = (mse, b, c, a)
    _, b, c, a = best
    return RidgeModel(b.astype(np.float32), float(c), float(a))


# --------------------------------------------------------------------------- neural net
class MLP(nn.Module):
    def __init__(self, n_in: int, hidden=(32, 16, 8), batch_norm: bool = True):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers.append(nn.Linear(d, h))
            if batch_norm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def l1(self):
        return sum(p.abs().sum() for n, p in self.named_parameters() if n.endswith("weight") and p.dim() == 2)


def _train_one(Xtr, ytr, Xva, yva, lr, l1, seed, cfg: NNConfig):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = MLP(Xtr.shape[1], cfg.hidden, cfg.batch_norm)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = Xtr.shape[0]
    best_loss, best_state, bad = np.inf, None, 0
    for _ in range(cfg.max_epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for s in range(0, n, cfg.batch_size):
            idx = perm[s:s + cfg.batch_size]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss = torch.mean((model(Xtr[idx]) - ytr[idx]) ** 2) + l1 * model.l1()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = _predict(model, Xva, cfg.batch_size * 10)
            vloss = float(torch.mean((vl - yva) ** 2))
        if vloss < best_loss - 1e-12:
            best_loss, best_state, bad = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, best_loss


def _predict(model, X, bs=100_000):
    with torch.no_grad():
        return torch.cat([model(X[s:s + bs]) for s in range(0, X.shape[0], bs)])


class NNEnsemble:
    def __init__(self, models, params):
        self.models = models
        self.params = params

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        return torch.stack([_predict(m, Xt) for m in self.models]).mean(0).numpy()

    def state(self) -> dict:
        return {"params": self.params, "states": [m.state_dict() for m in self.models],
                "n_in": self.models[0].net[0].in_features}


def tune_nn(Xtr, ytr, Xva, yva, cfg: NNConfig, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xva_t, yva_t = torch.from_numpy(Xva), torch.from_numpy(yva)
    best = None
    lo, hi = np.log10(cfg.l1_range[0]), np.log10(cfg.l1_range[1])
    for t in range(cfg.n_trials):
        lr = float(rng.choice(cfg.lr_grid))
        l1 = float(10 ** rng.uniform(lo, hi))
        losses = [_train_one(Xtr_t, ytr_t, Xva_t, yva_t, lr, l1, seed + 1000 * t + k, cfg)[1]
                  for k in range(cfg.tuning_inits)]
        score = float(np.mean(losses))
        if best is None or score < best["val_mse"]:
            best = {"lr": lr, "l1": l1, "val_mse": score}
    return best


def fit_nn(Xtr, ytr, Xva, yva, cfg: NNConfig, seed: int, params: dict | None = None) -> NNEnsemble:
    torch.set_num_threads(cfg.threads)
    Xtr = np.ascontiguousarray(Xtr, dtype=np.float32)
    Xva = np.ascontiguousarray(Xva, dtype=np.float32)
    ytr = ytr.astype(np.float32)
    yva = yva.astype(np.float32)
    if params is None:
        params = tune_nn(Xtr, ytr, Xva, yva, cfg, seed)
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xva_t, yva_t = torch.from_numpy(Xva), torch.from_numpy(yva)
    models = [_train_one(Xtr_t, ytr_t, Xva_t, yva_t, params["lr"], params["l1"], seed + 7 + k, cfg)[0]
              for k in range(cfg.n_init)]
    return NNEnsemble(models, params)
