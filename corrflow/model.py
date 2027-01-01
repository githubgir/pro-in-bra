"""Permutation-equivariant velocity network v(x, t, regime, score).

Assets are nodes and GFT coordinates are edges. Nodes pool their edges with
symmetric statistics (mean, std); every edge is updated by one shared rule that is
symmetric in its endpoints. Relabelling assets therefore relabels the output, and
the same parameters apply to any number of assets.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def _mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.SiLU(), nn.Linear(d_hidden, d_out))


def _pool_neighbours(messages: Tensor) -> Tensor:
    """(B, p, p, c) -> (B, p, 2c): mean and std over j != i."""
    p = messages.shape[1]
    off_diag = ~torch.eye(p, dtype=torch.bool, device=messages.device)
    w = off_diag[None, :, :, None] / (p - 1)
    mean = (w * messages).sum(2)
    var = (w * (messages - mean.unsqueeze(2)) ** 2).sum(2)
    return torch.cat([mean, (var + 1e-6).sqrt()], dim=-1)


class _Block(nn.Module):
    def __init__(self, d: int, d_cond: int):
        super().__init__()
        self.edge_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.node_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.film = nn.Linear(d_cond, 4 * d)
        self.message = _mlp(2 * d, d, d)
        self.node_update = _mlp(3 * d, d, d)
        self.edge_update = _mlp(3 * d, d, d)

    def forward(self, node: Tensor, edge: Tensor, cond: Tensor) -> tuple[Tensor, Tensor]:
        p = node.shape[1]
        ns, nb, es, eb = self.film(cond).chunk(4, dim=-1)
        n = self.node_norm(node) * (1 + ns[:, None]) + nb[:, None]
        e = self.edge_norm(edge) * (1 + es[:, None, None]) + eb[:, None, None]

        n_j = n[:, None, :, :].expand(-1, p, -1, -1)
        pooled = _pool_neighbours(self.message(torch.cat([e, n_j], dim=-1)))
        node = node + self.node_update(torch.cat([n, pooled], dim=-1))

        # sum and product are symmetric in (i, j), so the edge stays symmetric
        h = self.node_norm(node)
        h_i, h_j = h[:, :, None, :], h[:, None, :, :]
        edge = edge + self.edge_update(torch.cat([e, h_i + h_j, h_i * h_j], dim=-1))
        return node, edge


class VelocityNet(nn.Module):
    def __init__(self, n_regimes: int = 3, width: int = 64, depth: int = 4, n_freq: int = 16):
        super().__init__()
        self.config = dict(n_regimes=n_regimes, width=width, depth=depth, n_freq=n_freq)
        self.register_buffer("freq", torch.linspace(0, math.log(100), n_freq).exp())
        self.time = _mlp(2 * n_freq, width, width)
        self.regime = nn.Embedding(n_regimes, width)
        self.score = _mlp(1, width, width)
        self.edge_in = nn.Linear(1, width)
        self.node_in = nn.Linear(2 * width, width)
        self.blocks = nn.ModuleList(_Block(width, width) for _ in range(depth))
        self.out = nn.Linear(width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: Tensor, t: Tensor, regime: Tensor, score: Tensor) -> Tensor:
        """x: (B, p, p) hollow symmetric; t, score: (B,); regime: (B,) long."""
        ang = t[:, None] * self.freq
        cond = (
            self.time(torch.cat([ang.sin(), ang.cos()], dim=-1))
            + self.regime(regime)
            + self.score(score[:, None])
        )
        edge = self.edge_in(x.unsqueeze(-1))
        node = self.node_in(_pool_neighbours(edge))
        for block in self.blocks:
            node, edge = block(node, edge, cond)
        v = self.out(edge).squeeze(-1)
        return v * (1 - torch.eye(x.shape[1], device=x.device, dtype=v.dtype))
