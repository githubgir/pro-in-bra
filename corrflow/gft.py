"""Generalized Fisher transform (Archakov & Hansen, 2021).

The coordinates of a positive-definite correlation matrix R are the off-diagonal
entries of log(R). Any real symmetric off-diagonal maps back to exactly one such R.

Coordinates are kept as symmetric matrices with zero diagonal ("hollow"), since
those are the edge features of a graph over assets. `vecl` / `to_hollow` convert
to and from the p(p-1)/2 vector. Everything is batched over leading dimensions
and runs in float64.
"""

from __future__ import annotations

import torch
from torch import Tensor


def gft(corr: Tensor) -> Tensor:
    """Correlation matrices (..., p, p) -> hollow coordinates (..., p, p)."""
    lam, q = torch.linalg.eigh(corr.double())
    if not (lam > 0).all():
        raise ValueError(
            "gft needs positive-definite matrices "
            f"(smallest eigenvalue {lam.min().item():.3g}); "
            "the estimation window must be longer than the number of assets"
        )
    log_r = (q * lam.log().unsqueeze(-2)) @ q.mT
    return _hollow(log_r)


def inverse_gft(z: Tensor, tol: float = 1e-12, max_iter: int = 1000) -> Tensor:
    """Hollow coordinates (..., p, p) -> correlation matrices (..., p, p).

    Finds the diagonal d for which exp(z + diag(d)) has unit diagonal, using the
    fixed point d <- d - log(diag(exp(z + diag(d)))).
    """
    b = _hollow(z.double())
    if not torch.isfinite(b).all():
        raise ValueError("coordinates must be finite")
    d = b.new_zeros(b.shape[:-1])
    for _ in range(max_iter):
        lam, q = torch.linalg.eigh(b + torch.diag_embed(d))
        # log-space diagonal: the first iterates can overflow exp() for large z
        log_diag = torch.logsumexp(2 * q.abs().log() + lam.unsqueeze(-2), dim=-1)
        if torch.expm1(log_diag).abs().max() <= tol:
            half = q * (lam / 2).exp().unsqueeze(-2)
            return half @ half.mT
        d = d - log_diag
    raise RuntimeError(
        f"inverse GFT did not reach tol={tol} in {max_iter} iterations "
        f"(worst log-diagonal {log_diag.abs().max().item():.3g})"
    )


def vecl(a: Tensor) -> Tensor:
    """Strictly lower triangle, row by row: (21, 31, 32, 41, ...)."""
    p = a.shape[-1]
    i, j = torch.tril_indices(p, p, offset=-1, device=a.device)
    return a[..., i, j]


def to_hollow(v: Tensor) -> Tensor:
    """Inverse of `vecl`: vector (..., p(p-1)/2) -> symmetric zero-diagonal matrix."""
    m = v.shape[-1]
    p = round((1 + (1 + 8 * m) ** 0.5) / 2)
    if p * (p - 1) // 2 != m:
        raise ValueError(f"{m} is not of the form p(p-1)/2")
    i, j = torch.tril_indices(p, p, offset=-1, device=v.device)
    out = v.new_zeros(*v.shape[:-1], p, p)
    out[..., i, j] = v
    out[..., j, i] = v
    return out


def _hollow(a: Tensor) -> Tensor:
    a = (a + a.mT) / 2
    return a - torch.diag_embed(torch.diagonal(a, dim1=-2, dim2=-1))
