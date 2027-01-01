"""Flow matching in GFT coordinates: training and sampling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .data import CorrelationDataset
from .gft import gft, inverse_gft, to_hollow, vecl
from .model import VelocityNet


@dataclass
class TrainConfig:
    epochs: int = 60
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    width: int = 64
    depth: int = 4
    seed: int = 0


class CorrFlow:
    """Conditional generator of correlation matrices.

    `fit` regresses the velocity X1 - X0 along X_t = (1 - t) X0 + t X1, where X0 is
    symmetric Gaussian noise and X1 the standardised GFT of an empirical matrix.
    `sample` integrates the velocity from noise and applies the inverse GFT.

    Coordinates are standardised with one scalar mean and std for all pairs:
    per-pair scaling would break equivariance to asset relabelling.
    """

    def __init__(self, config: TrainConfig | None = None):
        self.config = config or TrainConfig()
        self.net: VelocityNet | None = None

    def fit(self, data: CorrelationDataset) -> list[float]:
        """Train and return the mean loss of each epoch."""
        cfg = self.config
        gen = torch.Generator().manual_seed(cfg.seed)

        z = gft(torch.as_tensor(data.corr))
        coords = vecl(z)
        self.z_mean, self.z_std = coords.mean().item(), coords.std().item()
        self.y_mean, self.y_std = float(data.score.mean()), float(data.score.std()) or 1.0
        self.n_assets = z.shape[-1]
        # empirical scores per regime, resampled when `sample` is not given scores
        self.scores_by_regime = {
            int(r): np.sort(data.score[data.regime == r]) for r in np.unique(data.regime)
        }
        # regimes without training data keep an embedding but cannot be sampled
        n_regimes = int(data.regime.max()) + 1

        x1 = ((coords - self.z_mean) / self.z_std).float()
        regime = torch.as_tensor(data.regime, dtype=torch.long)
        score = self._standardise_score(data.score)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            self.net = VelocityNet(n_regimes, cfg.width, cfg.depth)
        opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        n = len(x1)
        steps = cfg.epochs * -(-n // cfg.batch_size)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.1
        )

        history = []
        self.net.train()
        for _ in range(cfg.epochs):
            total = 0.0
            for idx in torch.randperm(n, generator=gen).split(cfg.batch_size):
                target = x1[idx]
                x0 = torch.randn(target.shape, generator=gen)
                t = torch.rand(len(idx), generator=gen)
                xt = (1 - t[:, None]) * x0 + t[:, None] * target
                v = vecl(self.net(to_hollow(xt), t, regime[idx], score[idx]))
                loss = ((v - (target - x0)) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.grad_clip)
                opt.step()
                sched.step()
                total += loss.item() * len(idx)
            history.append(total / n)
        self.net.eval()
        return history

    @torch.no_grad()
    def sample(
        self,
        regime: int | np.ndarray,
        score: float | np.ndarray | None = None,
        n: int | None = None,
        n_assets: int | None = None,
        steps: int = 25,
        seed: int | None = None,
        batch_size: int = 256,
    ) -> np.ndarray:
        """Generate correlation matrices, (n, p, p) float64.

        `regime` and `score` are scalars (with `n`) or one value per sample. Without
        `score`, scores are resampled from training windows in the same regime.
        `n_assets` other than the training size is allowed by the network, but it
        does not follow that the samples are realistic at that size.
        """
        if self.net is None:
            raise RuntimeError("call fit() or load() first")
        n = n if n is not None else np.size(regime)
        regime = np.broadcast_to(np.asarray(regime, dtype=np.int64), (n,)).copy()
        unseen = set(np.unique(regime).tolist()) - set(self.scores_by_regime)
        if unseen:
            raise ValueError(f"regimes {sorted(unseen)} were not in the training data")
        rng = np.random.default_rng(seed)
        if score is None:
            score = np.array([rng.choice(self.scores_by_regime[r]) for r in regime.tolist()])
        score = np.broadcast_to(np.asarray(score, dtype=float), (n,)).copy()

        p = n_assets or self.n_assets
        gen = torch.Generator().manual_seed(int(rng.integers(2**62)))
        x = to_hollow(torch.randn(n, p * (p - 1) // 2, generator=gen, dtype=torch.float64))
        r, y = torch.as_tensor(regime), self._standardise_score(score)
        return np.concatenate(
            [
                self._decode(heun(self._velocity(r[i], y[i]), x[i], steps)).numpy()
                for i in torch.arange(n).split(batch_size)
            ]
        )

    def save(self, path) -> None:
        state = {k: v for k, v in self.__dict__.items() if k not in ("net", "config")}
        state["scores_by_regime"] = {k: v.tolist() for k, v in self.scores_by_regime.items()}
        torch.save(
            {
                "config": vars(self.config),
                "state": state,
                "net_config": self.net.config,
                "net": self.net.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path) -> CorrFlow:
        ckpt = torch.load(path, weights_only=True)
        model = cls(TrainConfig(**ckpt["config"]))
        model.__dict__.update(ckpt["state"])
        model.scores_by_regime = {k: np.array(v) for k, v in model.scores_by_regime.items()}
        model.net = VelocityNet(**ckpt["net_config"])
        model.net.load_state_dict(ckpt["net"])
        model.net.eval()
        return model

    def _standardise_score(self, score: np.ndarray) -> Tensor:
        return torch.as_tensor((score - self.y_mean) / self.y_std, dtype=torch.float32)

    def _velocity(self, regime: Tensor, score: Tensor):
        # the state stays float64; only the network evaluation is float32
        return lambda x, t: self.net(x.float(), torch.full((len(x),), t), regime, score).double()

    def _decode(self, x: Tensor) -> Tensor:
        return inverse_gft(self.z_mean + self.z_std * x)


def heun(velocity, x: Tensor, steps: int) -> Tensor:
    """Integrate dx/dt = velocity(x, t) from t=0 to t=1 with Heun's method."""
    h = 1.0 / steps
    for k in range(steps):
        a = velocity(x, k * h)
        b = velocity(x + h * a, (k + 1) * h)
        x = x + (h / 2) * (a + b)
    return x
