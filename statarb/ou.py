"""Factor-residual regression, Ornstein-Uhlenbeck fit and s-scores.

Avellaneda & Lee (2010), Sec. 2.3 and Appendix A:

1. Over the last L (=60) days regress each stock on the factor returns,
       R_i = beta_0 + sum_j beta_ij F_j + eps_i.
2. Build the auxiliary process X_k = sum_{l<=k} eps_l (cumulative residual).
3. Fit X_{k+1} = a + b X_k + zeta as an AR(1). Its parameters map to the
   discretised OU process dX = kappa (m - X) dt + sigma dW:
       kappa    = -ln(b) * 252
       m        = a / (1 - b)
       sigma_eq = sqrt( var(zeta) / (1 - b^2) )
4. Keep only fast mean-reverters, kappa > 252 / 30 (half-life of under about
   21 trading days, i.e. tau = 1/kappa < 30 days).
5. s-score: s = (X_L - m) / sigma_eq. With an intercept in step 1 the
   residuals sum to zero, so X_L = 0 and s = -m / sigma_eq. The paper uses
   m centred across the cross-section (m_i - mean(m)), which removes a common
   bias from the intercepts.

Short-sample bias: OLS underestimates an AR(1) coefficient. With Kendall's
(1954) approximation E[b_hat] ~ b - (1 + 3b)/n, the corrected coefficient is
b = (n * b_hat + 1) / (n - 3). It is clipped below 1 so kappa stays defined.

Everything is vectorised across stocks: one least-squares solve with N
right-hand sides for step 1, closed-form AR(1) for step 3.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TRADING_DAYS = 252


@dataclass
class OUFit:
    beta: np.ndarray        # (N, K) factor loadings
    alpha: np.ndarray       # (N,) daily regression intercept (drift)
    resid_var: np.ndarray   # (N,) variance of daily residual eps
    a: np.ndarray
    b: np.ndarray
    kappa: np.ndarray       # annualised mean-reversion speed
    m: np.ndarray
    sigma_eq: np.ndarray
    s: np.ndarray           # s-score (with centred m)
    s_mod: np.ndarray       # drift-adjusted s-score: s - alpha / (kappa * sigma_eq)
    valid: np.ndarray       # bool: passes kappa filter and numerical checks


def regress_on_factors(stock_ret: np.ndarray, factor_ret: np.ndarray, intercept: bool = True):
    """OLS of each column of stock_ret (L, N) on [1, factor_ret] (L, K)."""
    L = stock_ret.shape[0]
    X = np.column_stack([np.ones(L), factor_ret]) if intercept else factor_ret
    coef, *_ = np.linalg.lstsq(X, stock_ret, rcond=None)
    resid = stock_ret - X @ coef
    if not intercept:
        coef = np.vstack([np.zeros(stock_ret.shape[1]), coef])
    return coef[0], coef[1:].T, resid


def fit_ar1(x: np.ndarray, bias_correct: bool = True):
    """Column-wise AR(1) X_{k+1} = a + b X_k + zeta for x of shape (L, N)."""
    x0, x1 = x[:-1], x[1:]
    n = x0.shape[0]
    mx0, mx1 = x0.mean(0), x1.mean(0)
    cov = ((x0 - mx0) * (x1 - mx1)).sum(0)
    var = ((x0 - mx0) ** 2).sum(0)
    b = np.divide(cov, var, out=np.full_like(cov, np.nan), where=var > 0)
    if bias_correct:
        b = (n * b + 1.0) / (n - 3.0)
    a = mx1 - b * mx0
    zeta = x1 - (a + b * x0)
    zeta_var = (zeta ** 2).sum(0) / (n - 2)
    return a, b, zeta_var


def ou_scores(stock_ret: np.ndarray, factor_ret: np.ndarray, kappa_min: float = TRADING_DAYS / 30,
              bias_correct: bool = True, center_m: bool = True, intercept: bool = True) -> OUFit:
    alpha, beta, eps = regress_on_factors(stock_ret, factor_ret, intercept)
    X = np.cumsum(eps, axis=0)
    a, b, zeta_var = fit_ar1(X, bias_correct)

    ok = np.isfinite(b) & (b > 0) & (b < 1)
    b_safe = np.where(ok, b, 0.5)
    kappa = np.where(ok, -np.log(b_safe) * TRADING_DAYS, np.nan)
    m = np.where(ok, a / (1 - b_safe), np.nan)
    sigma_eq = np.where(ok, np.sqrt(zeta_var / (1 - b_safe ** 2)), np.nan)
    valid = ok & (kappa > kappa_min) & (sigma_eq > 0)

    m_c = m - np.nanmean(m[valid]) if center_m and valid.any() else m
    x_last = X[-1]
    s = (x_last - m_c) / sigma_eq
    # Drift term (Avellaneda-Lee eq. 17): alpha is daily, kappa annual -> annualise alpha.
    s_mod = s - (alpha * TRADING_DAYS) / (kappa * sigma_eq)
    return OUFit(beta, alpha, eps.var(0, ddof=1), a, b, kappa, m_c, sigma_eq, s, s_mod, valid)
