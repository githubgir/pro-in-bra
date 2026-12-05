"""PCA eigenportfolios with Random-Matrix-Theory factor selection.

Follows Avellaneda & Lee (2010), Sec. 2.1:

* Returns over an estimation window of M days are standardised,
  Y_ik = (R_ik - mean_i) / sigma_i, and the empirical correlation matrix is
  diagonalised.
* Eigenportfolio j holds Q_i^(j) = v_i^(j) / sigma_i dollars of stock i,
  so its return is F_j = sum_i Q_i^(j) R_i. Dividing by sigma_i makes the
  eigenportfolio dollar-denominated (it down-weights volatile names).
* The number of factors K is chosen with the Marchenko-Pastur upper edge
  lambda_+ = (1 + sqrt(N/T))^2. Eigenvalues above it are taken as signal.
  A fixed K or a variance-explained target are offered as alternatives.

Eigenvectors are defined only up to sign, and near-degenerate eigenvalues can
swap order between re-estimations. `align_eigenvectors` matches each new
eigenvector to the previous one with the largest absolute overlap and flips
its sign so that the overlap is positive, keeping factor-return series
continuous through time. (Residuals are invariant to sign and rotation within
the factor span, so this matters for factor attribution and reporting, not
for the s-scores themselves.)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def marchenko_pastur_edge(n_assets: int, n_obs: int, sigma2: float = 1.0) -> float:
    """Upper edge of the MP spectrum for a correlation matrix of pure noise."""
    q = n_assets / n_obs
    return sigma2 * (1.0 + np.sqrt(q)) ** 2


@dataclass
class EigenModel:
    eigvals: np.ndarray       # (N,) descending
    eigvecs: np.ndarray       # (N, N) columns = eigenvectors, descending order
    sigma: np.ndarray         # (N,) return vol used for standardisation
    n_factors: int
    mp_edge: float

    @property
    def Q(self) -> np.ndarray:
        """Eigenportfolio weights (N, K): Q_i^(j) = v_i^(j) / sigma_i."""
        return self.eigvecs[:, : self.n_factors] / self.sigma[:, None]

    def factor_returns(self, returns: np.ndarray) -> np.ndarray:
        """(T, N) stock returns -> (T, K) eigenportfolio returns."""
        return returns @ self.Q

    @property
    def explained_variance(self) -> float:
        return float(self.eigvals[: self.n_factors].sum() / self.eigvals.sum())


def choose_n_factors(eigvals: np.ndarray, n_obs: int, method: str | int = "mp",
                     var_target: float = 0.55, max_factors: int | None = None) -> tuple[int, float]:
    n = len(eigvals)
    edge = marchenko_pastur_edge(n, n_obs)
    if isinstance(method, (int, np.integer)):
        k = int(method)
    elif method == "mp":
        k = int((eigvals > edge).sum())
    elif method == "variance":
        k = int(np.searchsorted(np.cumsum(eigvals) / eigvals.sum(), var_target) + 1)
    else:
        raise ValueError(f"unknown factor-selection method {method!r}")
    k = max(1, k)
    if max_factors is not None:
        k = min(k, max_factors)
    return k, edge


def fit_eigenportfolios(returns: np.ndarray, method: str | int = "mp", var_target: float = 0.55,
                        max_factors: int | None = None) -> EigenModel:
    """Fit eigenportfolios on a (T, N) return window with no missing values."""
    t, _ = returns.shape
    mu = returns.mean(axis=0)
    sigma = returns.std(axis=0, ddof=1)
    sigma = np.where(sigma > 0, sigma, np.nan)
    y = (returns - mu) / sigma
    corr = (y.T @ y) / (t - 1)
    eigvals, eigvecs = np.linalg.eigh(corr)
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    # Sign convention: first eigenvector (market) is long-only on net.
    if eigvecs[:, 0].sum() < 0:
        eigvecs[:, 0] *= -1
    k, edge = choose_n_factors(eigvals, t, method, var_target, max_factors)
    return EigenModel(eigvals, eigvecs, sigma, k, edge)


def align_eigenvectors(prev: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Reorder and sign-flip columns of `new` (N, K) to best match `prev` (N, K).

    Greedy matching on |prev' new|: the pair with the largest overlap is
    matched first. Columns of `new` that match nothing are left in their
    remaining order. The result has the same shape as `new`.
    """
    k_prev, k_new = prev.shape[1], new.shape[1]
    overlap = np.abs(prev.T @ new)              # (k_prev, k_new)
    assignment = {}
    used_prev, used_new = set(), set()
    for flat in np.argsort(overlap, axis=None)[::-1]:
        i, j = divmod(int(flat), k_new)
        if i in used_prev or j in used_new:
            continue
        assignment[i] = j
        used_prev.add(i)
        used_new.add(j)
        if len(used_prev) == min(k_prev, k_new):
            break
    matched = sorted(assignment.items())            # [(prev_i, new_j)] by prev index
    order = [j for _, j in matched] + [j for j in range(k_new) if j not in used_new]
    out = new[:, order].copy()
    for c, (i, _) in enumerate(matched):
        if prev[:, i] @ out[:, c] < 0:
            out[:, c] *= -1
    return out
