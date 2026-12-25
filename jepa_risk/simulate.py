"""Synthetic equity market whose conditional covariance is known every day.

    r_t = B f_t + e_t,   Sigma_t = B F_t B' + D_t
    F_t = diag(v_t) R(s_t) diag(v_t),   v_k,t = base_k * exp(g_block(k),t)
    D_t = diag(idio_i^2) * exp(2 g_resid,t)
    g_t = jump(s_t) + h_t      (regime jump + persistent component, one per block)

Four risk blocks (market, macro, style, residual) have separate log-vol states g.
In the `structured` world macro vol leads market vol, negative market returns raise
market vol, and macro shocks tend to turn into market stress.

Timing: (s_t, h_t) are fixed before day t's returns. A forecast made after the close
of day t concerns days t+1..t+H.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

FACTORS = ["MKT", "RATES", "CREDIT", "VALUE", "MOM"]
BLOCKS = ["market", "macro", "style", "residual"]
FACTOR_BLOCK = np.array([0, 1, 1, 2, 2])  # factor -> block index
REGIMES = ["calm", "market stress", "macro shock", "style unwind", "residual dispersion"]
K, N_BLOCKS = len(FACTORS), len(BLOCKS)


@dataclass(frozen=True)
class SimConfig:
    n_assets: int = 20
    n_days: int = 6250
    # per-block persistence and innovation of h: predictability differs by design
    phi: tuple = (0.95, 0.985, 0.93, 0.975)
    vol_of_vol: tuple = (0.06, 0.035, 0.07, 0.03)
    regime_jump: float = 0.65          # log-vol jump of the stressed block
    calm_exit: float = 1 / 120
    stress_exit: float = 1 / 60
    macro_to_market: float = 0.5       # P(macro shock ends in market stress)
    spillover: float = 0.03            # lagged macro log-vol -> market log-vol
    leverage: float = 0.06             # negative market shock -> market log-vol
    regimes_on: bool = True
    beta_break_at: int | None = None   # day on which loadings are partly redrawn
    beta_break_size: float = 0.7
    shock_df: float = 8.0
    proxy_noise: float = 0.2           # noise in observed factor returns
    factor_vol: tuple = (0.010, 0.005, 0.005, 0.005, 0.005)
    idio_vol: tuple = (0.008, 0.016)


WORLDS = {
    # constant covariance: nothing to forecast
    "static": SimConfig(vol_of_vol=(0, 0, 0, 0), regimes_on=False, spillover=0.0, leverage=0.0),
    # each block's vol clusters and has regimes, but blocks are independent
    "clustering": SimConfig(spillover=0.0, leverage=0.0, macro_to_market=0.0),
    # clustering + cross-block lead-lag + leverage effect
    "structured": SimConfig(),
    # structured, with loadings changing half way through the test set
    "beta_break": SimConfig(beta_break_at=5250),
}


@dataclass
class Market:
    cfg: SimConfig
    returns: np.ndarray       # (P, T, N) asset returns
    factors: np.ndarray       # (P, T, K) observed, noisy factor proxies
    regime: np.ndarray        # (P, T)
    logvol: np.ndarray        # (P, T, 4) true block log-vol g
    h: np.ndarray             # (P, T, 4) persistent component
    shock_mkt: np.ndarray     # (P, T) standardised market shock
    F: np.ndarray             # (P, T, K, K) true factor covariance
    B: np.ndarray             # (N, K) loadings before any break
    B2: np.ndarray            # (N, K) loadings after the break
    idio: np.ndarray          # (N,) baseline residual vols

    def loadings(self, t: int) -> np.ndarray:
        brk = self.cfg.beta_break_at
        return self.B if brk is None or t < brk else self.B2

    def sigma(self, t: int, path: int = 0) -> np.ndarray:
        B = self.loadings(t)
        d = self.idio**2 * np.exp(2 * self.logvol[path, t, 3])
        return B @ self.F[path, t] @ B.T + np.diag(d)

    def future_sigma(self, t: int, horizon: int, path: int = 0) -> np.ndarray:
        """Average true daily covariance over t+1..t+horizon."""
        return np.mean([self.sigma(u, path) for u in range(t + 1, t + horizon + 1)], axis=0)

    def future_logvol(self, t, horizon: int, path: int = 0) -> np.ndarray:
        """0.5*log of the mean true variance multiplier per block over t+1..t+horizon."""
        v = np.exp(2 * self.logvol[path])
        return np.stack([0.5 * np.log(v[u + 1:u + horizon + 1].mean(0)) for u in np.atleast_1d(t)])


def _regime_corr() -> np.ndarray:
    """Factor correlation by regime; market-rates correlation flips sign in macro shocks."""
    R = np.tile(np.eye(K), (len(REGIMES), 1, 1))
    for s, rho in enumerate([-0.3, -0.5, 0.5, -0.3, -0.3]):
        R[s, 0, 1] = R[s, 1, 0] = rho
        R[s, 0, 2] = R[s, 2, 0] = 0.3
    R[1, 0, 4] = R[1, 4, 0] = -0.4      # momentum crash risk in market stress
    return R


REGIME_CORR = _regime_corr()
REGIME_CHOL = np.linalg.cholesky(REGIME_CORR)


def _next_regime(s, cfg, rng):
    if not cfg.regimes_on:
        return s
    u, v = rng.random(s.shape), rng.random(s.shape)
    out = s.copy()
    leave_calm = (s == 0) & (u < cfg.calm_exit)
    out[leave_calm] = 1 + (v[leave_calm] * 4).astype(int)
    leave = (s > 0) & (u < cfg.stress_exit)
    out[leave] = 0
    out[leave & (s == 2) & (v < cfg.macro_to_market)] = 1
    return out


def _logvol(s, h, cfg):
    g = h.copy()
    for b in range(N_BLOCKS):
        g[..., b] += cfg.regime_jump * (s == b + 1)
    return g


def _next_h(h, g, shock_mkt, cfg, rng):
    out = h * np.array(cfg.phi) + np.array(cfg.vol_of_vol) * rng.standard_normal(h.shape)
    out[..., 0] += cfg.spillover * g[..., 1] - cfg.leverage * shock_mkt
    return out


def _factor_cov(s, g, cfg):
    v = np.array(cfg.factor_vol) * np.exp(g[..., FACTOR_BLOCK])
    return REGIME_CORR[s] * v[..., :, None] * v[..., None, :]


def _shocks(rng, df, shape):
    return rng.standard_t(df, shape) * np.sqrt((df - 2) / df)


def draw_structure(cfg: SimConfig, rng):
    """Loadings and baseline residual vols."""
    def loadings():
        n = cfg.n_assets
        return np.column_stack([rng.uniform(0.6, 1.4, n), rng.normal(-0.3, 0.6, n),
                                rng.normal(0.4, 0.6, n), rng.normal(0, 0.8, n), rng.normal(0, 0.8, n)])
    B, new = loadings(), loadings()
    a = cfg.beta_break_size
    return B, (1 - a) * B + a * new, rng.uniform(*cfg.idio_vol, cfg.n_assets)


def simulate(cfg: SimConfig, seed: int, n_paths: int = 1, structure=None, forced=None) -> Market:
    """Simulate `n_paths` markets sharing the same loadings.

    forced: optional int array (T,) of regimes; -1 leaves that day to the Markov chain.
    """
    rng = np.random.default_rng(seed)
    B, B2, idio = structure if structure is not None else draw_structure(cfg, rng)
    P, T = n_paths, cfg.n_days
    s, h = np.zeros(P, int), np.zeros((P, N_BLOCKS))
    S, G, Hs = np.zeros((P, T), int), np.zeros((P, T, 4)), np.zeros((P, T, 4))
    fac, shock = np.zeros((P, T, K)), np.zeros((P, T))
    for t in range(-250, T):            # 250-day burn-in
        if forced is not None and t >= 0 and forced[t] >= 0:
            s = np.full(P, forced[t])
        g = _logvol(s, h, cfg)
        eps = np.einsum("pij,pj->pi", REGIME_CHOL[s], _shocks(rng, cfg.shock_df, (P, K)))
        if t >= 0:
            S[:, t], G[:, t], Hs[:, t], shock[:, t] = s, g, h, eps[:, 0]
            fac[:, t] = eps * np.array(cfg.factor_vol) * np.exp(g[:, FACTOR_BLOCK])
        h = _next_h(h, g, eps[:, 0], cfg, rng)
        s = _next_regime(s, cfg, rng)
    e = _shocks(rng, cfg.shock_df, (P, T, cfg.n_assets)) * idio * np.exp(G[..., 3:4])
    brk = T if cfg.beta_break_at is None else cfg.beta_break_at
    ret = np.concatenate([fac[:, :brk] @ B.T, fac[:, brk:] @ B2.T], axis=1) + e
    proxies = fac + cfg.proxy_noise * np.array(cfg.factor_vol) * rng.standard_normal(fac.shape)
    return Market(cfg, ret, proxies, S, G, Hs, shock, _factor_cov(S, G, cfg), B, B2, idio)


def oracle_forecast(mkt: Market, days, horizon: int, n_mc: int = 256, seed: int = 0, path: int = 0):
    """E[mean Sigma_{t+1..t+H} | true state at t], by Monte Carlo. Infeasible in practice.

    Returns (Sigma forecasts, block log-vol forecasts). This is the ceiling for any forecaster.
    """
    cfg, rng, days = mkt.cfg, np.random.default_rng(seed), np.asarray(days)
    rep = lambda x: np.repeat(x[path, days][:, None], n_mc, axis=1)
    s, h, g, z = rep(mkt.regime), rep(mkt.h), rep(mkt.logvol), rep(mkt.shock_mkt)
    F = np.zeros((len(days), K, K))
    var = np.zeros((len(days), n_mc, N_BLOCKS))
    for _ in range(horizon):
        h, s = _next_h(h, g, z, cfg, rng), _next_regime(s, cfg, rng)
        g = _logvol(s, h, cfg)
        z = _shocks(rng, cfg.shock_df, s.shape)
        F += _factor_cov(s, g, cfg).mean(1) / horizon
        var += np.exp(2 * g) / horizon
    # loadings as of the forecast date: a future break is not foreseeable
    sig = np.stack([(B := mkt.loadings(t)) @ F[i] @ B.T + np.diag(mkt.idio**2 * var[i, :, 3].mean())
                    for i, t in enumerate(days)])
    return sig, (0.5 * np.log(var)).mean(1)


def with_days(cfg: SimConfig, n_days: int) -> SimConfig:
    return replace(cfg, n_days=n_days, beta_break_at=None)
