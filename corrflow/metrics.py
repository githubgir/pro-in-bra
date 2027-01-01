"""Validity, fidelity and coverage of generated correlation matrices.

Distances are computed on 21 permutation-invariant summaries of each matrix, since
p(p-1)/2-dimensional distributions are out of reach of the sample sizes available.
"""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from scipy.stats import kurtosis, skew
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    # distribution of pairwise correlations
    "corr_mean", "corr_std", "corr_skew", "corr_kurt", "corr_min", "corr_q05", "corr_q25",
    "corr_q50", "corr_q75", "corr_q95", "corr_max",
    # spectrum
    "eig1_share", "eig2_share", "eig3_share", "eig_min", "eig_entropy_rank",
    "eig_participation",
    # market mode: dispersion and smallest entry of the first eigenvector
    "perron_std", "perron_min",
    # hierarchy and network
    "cophenetic_corr", "mst_mean_dist",
]  # fmt: skip


def summaries(corr: np.ndarray) -> np.ndarray:
    """(n, p, p) -> (n, 21), columns in the order of FEATURES."""
    n, p, _ = corr.shape
    i, j = np.triu_indices(p, 1)
    rho = corr[:, i, j]
    lam, vec = np.linalg.eigh(corr)
    share = np.clip(lam, 0, None) / p
    first = vec[:, :, -1] * np.sign(vec[:, :, -1].sum(1, keepdims=True)) * p**0.5
    entropy = -(share * np.log(np.clip(share, 1e-300, None))).sum(1)

    dist = np.sqrt(np.clip(2 * (1 - rho), 0, None))
    coph, mst = np.empty(n), np.empty(n)
    for k in range(n):
        coph[k] = cophenet(linkage(dist[k], "average"), dist[k])[0]
        full = np.zeros((p, p))
        full[i, j] = np.maximum(dist[k], 1e-12)  # csgraph reads 0 as "no edge"
        mst[k] = minimum_spanning_tree(full).sum() / (p - 1)

    return np.column_stack(
        [
            rho.mean(1), rho.std(1), skew(rho, axis=1), kurtosis(rho, axis=1), rho.min(1),
            *np.quantile(rho, [0.05, 0.25, 0.5, 0.75, 0.95], axis=1), rho.max(1),
            share[:, -1], share[:, -2], share[:, -3], lam[:, 0], np.exp(entropy),
            1 / (share**2).sum(1),
            first.std(1), first.min(1),
            coph, mst,
        ]
    )  # fmt: skip


def validity(corr: np.ndarray, tol: float = 1e-10) -> dict[str, float]:
    """Checks on raw generator output; nothing is repaired first."""
    lam_min = np.linalg.eigvalsh(corr)[:, 0]
    diag_err = np.abs(np.diagonal(corr, axis1=1, axis2=2) - 1).max(1)
    asym = np.abs(corr - corr.transpose(0, 2, 1)).max((1, 2))
    valid = (lam_min > 0) & (diag_err <= tol) & (asym <= tol)
    return {
        "valid_fraction": float(valid.mean()),
        "min_eigenvalue": float(lam_min.min()),
        "max_diag_error": float(diag_err.max()),
    }


def sliced_wasserstein(a: np.ndarray, b: np.ndarray, n_proj: int = 500, seed: int = 0) -> float:
    """Mean 1-Wasserstein distance over random unit projections."""
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((a.shape[1], n_proj))
    u /= np.linalg.norm(u, axis=0)
    q = (np.arange(1000) + 0.5) / 1000
    return float(np.abs(np.quantile(a @ u, q, axis=0) - np.quantile(b @ u, q, axis=0)).mean())


def coverage(real: np.ndarray, gen: np.ndarray, k: int = 5) -> float:
    """Share of real points inside the k-nearest-neighbour ball of a generated point."""
    radius = np.partition(cdist(gen, gen), k, axis=1)[:, k]  # index 0 is the point itself
    return float((cdist(real, gen) <= radius).any(1).mean())


def classifier_auc(real: np.ndarray, gen: np.ndarray, folds: int = 5) -> float:
    """Cross-validated AUC of real vs generated; 0.5 means indistinguishable.

    Folds are contiguous in time: overlapping windows are near-duplicates, and
    shuffling would put copies of the same window on both sides of the split.
    """
    x = np.vstack([real, gen])
    y = np.r_[np.ones(len(real)), np.zeros(len(gen))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
    prob = cross_val_predict(clf, x, y, cv=StratifiedKFold(folds), method="predict_proba")[:, 1]
    return float(roc_auc_score(y, prob))


def evaluate(gen: np.ndarray, real: np.ndarray, train: np.ndarray, seed: int = 0) -> dict:
    """Compare generated with real matrices, in units of the training-set summaries."""
    f_train = summaries(train)
    mu, sd = f_train.mean(0), f_train.std(0)
    f_gen, f_real = (summaries(gen) - mu) / sd, (summaries(real) - mu) / sd
    return {
        **validity(gen),
        "sliced_wasserstein": sliced_wasserstein(f_gen, f_real, seed=seed),
        "coverage": coverage(f_real, f_gen),
        "classifier_auc": classifier_auc(f_real, f_gen),
    }
