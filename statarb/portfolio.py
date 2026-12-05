"""Closed-form factor-neutral weights against a structured risk model.

Risk model: Sigma = B F B' + D, with B the (N, K) loadings from the residual
regression and D = diag(specific variance).

Given raw signal weights w0 (+unit for long residuals, -unit for short), find
the closest portfolio, in the specific-risk metric, with zero factor exposure
(and optionally zero net dollars):

    min_w (w - w0)' D^{-1} (w - w0)   s.t.  C' w = 0,   C = [B, 1]

Lagrange conditions give

    w = w0 - D C (C' D C)^{-1} C' w0.

The metric D^{-1} makes the hedge cheap to place in names with large specific
variance and expensive in names whose residual we want to keep. It is the
dollar-for-dollar analogue of the paper's "long 1$ of stock, short beta$ of
eigenportfolios", netted across the book. Because F drops out once B'w = 0,
the remaining portfolio variance is purely specific: w' D w.
"""
from __future__ import annotations

import numpy as np


def factor_neutral_weights(w0: np.ndarray, B: np.ndarray, spec_var: np.ndarray,
                           dollar_neutral: bool = True) -> np.ndarray:
    if not np.any(w0):
        return np.zeros_like(w0)
    C = np.column_stack([B, np.ones(len(w0))]) if dollar_neutral else B
    D = np.where(np.isfinite(spec_var) & (spec_var > 0), spec_var, np.nanmedian(spec_var))
    DC = D[:, None] * C
    lam = np.linalg.lstsq(C.T @ DC, C.T @ w0, rcond=None)[0]   # robust to collinear C
    return w0 - DC @ lam


def scale_to_gross(w: np.ndarray, gross: float) -> np.ndarray:
    g = np.abs(w).sum()
    return w * (gross / g) if g > 0 else w
