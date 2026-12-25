"""A small JEPA for market risk.

    context (120 days) --E--> z --predictor--> zhat   ~   sg[ Ebar(next 20 days) ]
                                                |
                                     linear decoder -> factor vols, correlations, residual vol

* E is split by risk block. z_market is computed from market data only, and so on, so
  names are guaranteed by construction. Only the predictor mixes blocks, which makes
  cross-block spillovers readable from the predictor.
* A fifth `free` block sees normalised co-movement and signs. It is unnamed and is
  labelled after the fact by probing.
* Training never uses a covariance target: the loss lives in latent space. VICReg-style
  variance/covariance terms plus an EMA target encoder prevent collapse.
* The decoder is linear and is fitted afterwards on the frozen, *predicted* latent.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from .features import ENC_BLOCKS
from .simulate import FACTOR_BLOCK, K


DZ = 2                               # latent dimension per block
SLICES = {b: slice(i * DZ, (i + 1) * DZ) for i, b in enumerate(ENC_BLOCKS)}


class BlockEncoder(nn.Module):
    def __init__(self, dims, hidden=16):
        super().__init__()
        self.inp = nn.ModuleList(nn.Linear(d, hidden) for d in dims)
        self.gru = nn.ModuleList(nn.GRU(hidden, hidden, batch_first=True) for _ in dims)
        self.out = nn.ModuleList(nn.Linear(hidden, DZ) for _ in dims)

    def forward(self, xs):
        return torch.cat([o(g(torch.tanh(i(x)))[0][:, -1])
                          for x, i, g, o in zip(xs, self.inp, self.gru, self.out)], dim=1)


class Predictor(nn.Module):
    def __init__(self, d, hidden=32):
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))

    def forward(self, z):
        return self.lin(z) + self.mlp(z)


class CovDecoder(nn.Module):
    """zhat -> Sigma. A factor's vol may load only on its own block and the free block."""

    def __init__(self, rm):
        super().__init__()
        d = DZ * len(ENC_BLOCKS)
        self.vol = nn.Linear(d, K + 1)
        self.cor = nn.Linear(d, K * (K - 1) // 2)
        for m in (self.vol, self.cor):   # start at the unconditional covariance
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)
        mask = torch.zeros(K + 1, d)
        for k, b in enumerate(list(FACTOR_BLOCK) + [3]):
            mask[k, SLICES[ENC_BLOCKS[b]]] = 1
        mask[:, SLICES["free"]] = 1
        self.register_buffer("mask", mask)
        for n, v in dict(B=rm.B, d0=rm.d, fstd=rm.fstd, L0=np.linalg.cholesky(rm.corr)).items():
            self.register_buffer(n, torch.tensor(v, dtype=torch.float32))
        self.register_buffer("tril", torch.tril_indices(K, K, -1))

    def logvol(self, z, anchor=None):
        """anchor: optional current log-vol estimate; the latent then forecasts the change."""
        lv = nn.functional.linear(z, self.vol.weight * self.mask, self.vol.bias)
        return lv if anchor is None else lv + anchor

    def factor_cov(self, z, anchor=None):
        L = self.L0.expand(len(z), K, K).clone()
        L[:, self.tril[0], self.tril[1]] = L[:, self.tril[0], self.tril[1]] + self.cor(z)
        L = L / L.norm(dim=2, keepdim=True)
        v = torch.exp(self.logvol(z, anchor)[:, :K]) * self.fstd
        L = L * v[:, :, None]
        return L @ L.transpose(1, 2)

    def forward(self, z, anchor=None):
        dv = torch.exp(2 * self.logvol(z, anchor)[:, K:]) * self.d0
        return self.B @ self.factor_cov(z, anchor) @ self.B.T + torch.diag_embed(dv)


def cov_loss(sig, S):
    # returns are ~1% a day: rescale to unit order for stable float32 Cholesky factors
    L = torch.linalg.cholesky(sig * 1e4)
    logdet = 2 * torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1)
    return (logdet + torch.diagonal(torch.cholesky_solve(S * 1e4, L), dim1=1, dim2=2).sum(1)).mean()


def vicreg_terms(z):
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    c = z.T @ z / (len(z) - 1)
    return torch.relu(1 - std).mean(), (c - torch.diag(torch.diag(c))).pow(2).sum() / z.shape[1]


def _t(xs):
    return [torch.from_numpy(x) for x in xs]


class JEPA(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.enc = BlockEncoder(dims)
        self.pred = Predictor(DZ * len(dims))
        self.tgt = copy.deepcopy(self.enc).requires_grad_(False)
        self.history = []

    def pretrain(self, ctx, tgt, epochs=12, bs=256, lr=2e-3, tau=0.99, seed=0):
        """Self-supervised: predict the latent of the next 20 days."""
        g = torch.Generator().manual_seed(seed)
        ctx, tgt = _t(ctx), _t(tgt)
        n = len(ctx[0])
        opt = torch.optim.AdamW([*self.enc.parameters(), *self.pred.parameters()], lr=lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for _ in range(epochs):
            log = []
            for idx in torch.randperm(n, generator=g).split(bs):
                if len(idx) < bs // 2:
                    continue
                xc, xt = [c[idx] for c in ctx], [c[idx] for c in tgt]
                z = self.enc(xc)
                with torch.no_grad():
                    y = self.tgt(xt)
                mse = (self.pred(z) - y).pow(2).mean()
                # anti-collapse terms act on future windows only, so the context latent is free to
                # keep whatever helps prediction
                v, c = vicreg_terms(self.enc(xt))
                loss = mse + v + 0.04 * c
                opt.zero_grad(), loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    for p, q in zip(self.tgt.parameters(), self.enc.parameters()):
                        p.lerp_(q, 1 - tau)
                log.append((mse.item(), 1 - (mse / y.var(0).mean()).item(), z.std(0).min().item()))
            sched.step()
            self.history.append(np.mean(log, 0))
        return self

    @torch.no_grad()
    def encode(self, ctx):
        return self.enc(_t(ctx))

    @torch.no_grad()
    def forecast_latent(self, ctx):
        return self.pred(self.encode(ctx))


def fit_decoder(rm, z, S, zv, Sv, a=None, av=None, steps=600, lr=1e-2, seed=0):
    """Linear decoder on frozen latents, early-stopped on validation likelihood."""
    torch.manual_seed(seed)
    mu, sd = z.mean(0), z.std(0) + 1e-6
    dec = CovDecoder(rm)
    dec.register_buffer("mu", mu), dec.register_buffer("sd", sd)
    z, zv = (z - mu) / sd, (zv - mu) / sd
    S, Sv = torch.tensor(S, dtype=torch.float32), torch.tensor(Sv, dtype=torch.float32)
    a, av = (None if q is None else torch.tensor(q, dtype=torch.float32) for q in (a, av))
    opt = torch.optim.AdamW(dec.parameters(), lr=lr, weight_decay=1e-2)
    best = (np.inf, None)
    for i in range(steps):
        idx = torch.randint(len(z), (256,))
        loss = cov_loss(dec(z[idx], None if a is None else a[idx]), S[idx])
        opt.zero_grad(), loss.backward(), opt.step()
        if i % 20 == 19:
            with torch.no_grad():
                v = cov_loss(dec(zv, av), Sv).item()
            if v < best[0]:
                best = (v, copy.deepcopy(dec.state_dict()))
    dec.load_state_dict(best[1])
    return dec


class LatentCovModel:
    """Covariance forecaster built on an encoder + predictor.

    mode = "jepa"   : latent pretraining, then a linear decoder on frozen latents
           "random" : same, but encoder/predictor stay at random initialisation
           "direct" : same architecture trained end to end on the covariance likelihood
    """

    def __init__(self, mode, rm, dims, seed=0):
        torch.manual_seed(seed)
        self.mode, self.rm, self.seed, self.net = mode, rm, seed, JEPA(dims)

    def fit(self, ctx, tgt, S, ctx_v, S_v, a=None, a_v=None):
        """a, a_v: log-vol anchors; if given, a second decoder is fitted on top of them."""
        if self.mode == "direct":
            return self._fit_direct(ctx, S, ctx_v, S_v)
        if self.mode == "jepa":
            self.net.pretrain(ctx, tgt, seed=self.seed)
        f = self.net.forecast_latent
        z, zv = f(ctx), f(ctx_v)
        self.dec = fit_decoder(self.rm, z, S, zv, S_v, seed=self.seed)
        if a is not None:
            self.dec_anchored = fit_decoder(self.rm, z, S, zv, S_v, a, a_v, seed=self.seed)
        return self

    def _fit_direct(self, ctx, S, ctx_v, S_v, epochs=30, patience=8, bs=256):
        d = DZ * len(ctx)
        self.dec = CovDecoder(self.rm)
        # a zero decoder would block encoder gradients, so start from small weights
        nn.init.normal_(self.dec.vol.weight, std=0.02), nn.init.normal_(self.dec.cor.weight, std=0.02)
        self.dec.register_buffer("mu", torch.zeros(d)), self.dec.register_buffer("sd", torch.ones(d))
        x, xv = _t(ctx), _t(ctx_v)
        S, Sv = torch.tensor(S, dtype=torch.float32), torch.tensor(S_v, dtype=torch.float32)
        mods = nn.ModuleList([self.net.enc, self.net.pred, self.dec])
        opt = torch.optim.AdamW(mods.parameters(), lr=2e-3, weight_decay=1e-3)
        best, bad = (np.inf, None), 0
        for _ in range(epochs):
            for idx in torch.randperm(len(S)).split(bs):
                loss = cov_loss(self.dec(self.net.pred(self.net.enc([c[idx] for c in x]))), S[idx])
                opt.zero_grad(), loss.backward()
                nn.utils.clip_grad_norm_(mods.parameters(), 1.0)
                opt.step()
            with torch.no_grad():
                v = cov_loss(self.dec(self.net.pred(self.net.enc(xv))), Sv).item()
            if v < best[0]:
                best, bad = (v, copy.deepcopy(mods.state_dict())), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        mods.load_state_dict(best[1])
        return self

    @torch.no_grad()
    def predict_from_latent(self, zhat, B=None, anchor=None):
        dec = self.dec if anchor is None else self.dec_anchored
        anchor = None if anchor is None else torch.tensor(anchor, dtype=torch.float32)
        z = (zhat - dec.mu) / dec.sd
        lv = dec.logvol(z, anchor).double().numpy()
        F = dec.factor_cov(z, anchor).double().numpy()
        B = self.rm.B if B is None else B
        dv = np.exp(2 * lv[:, K:]) * self.rm.d
        sig = B @ F @ np.swapaxes(B, -1, -2) + dv[:, :, None] * np.eye(len(self.rm.d))
        return sig, lv, F

    def predict(self, ctx, B=None, anchor=None):
        return self.predict_from_latent(self.net.forecast_latent(ctx), B, anchor)
