"""Daily walk-forward backtest of PCA / OU statistical arbitrage.

Timeline on day t (all data up to and including close t):
  1. Fit eigenportfolios on the last `pca_window` (252) daily returns.
  2. Regress the last `ou_window` (60) returns on eigenportfolio returns,
     fit OU, compute s-scores.
  3. Advance the state machine and build factor-neutral target weights.
  4. Execution: the target is traded at close t + `exec_lag`. With
     exec_lag = 0 the signal and the fill share the same closing print, so
     part of the measured reversal is bid-ask bounce that no one can capture.
     The default exec_lag = 1 removes it.
  5. Weights held from close d earn the close-to-close return of day d+1.

Costs, charged on each traded dollar (|w_new - w_old|):
  * half_spread_bps                         linear spread cost
  * impact_coef * sigma_i * sqrt(trade$/ADV$)  square-root market impact,
    which needs dollar volume and a notional AUM
Borrow: borrow_bps_annual / 252 on short dollars, every day.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .ou import ou_scores
from .pca import align_eigenvectors, fit_eigenportfolios
from .portfolio import factor_neutral_weights, scale_to_gross
from .signals import Thresholds, step_states


@dataclass
class Config:
    pca_window: int = 252
    ou_window: int = 60
    factor_method: str | int = "mp"      # "mp", "variance" or a fixed int (paper: 15)
    var_target: float = 0.55
    max_factors: int | None = 20
    kappa_min: float = 252 / 30
    bias_correct: bool = True
    regression_intercept: bool = True   # paper default; False avoids drift absorbing displacement
    use_drift: bool = False              # use drift-adjusted s-score
    thresholds: Thresholds = field(default_factory=Thresholds)
    position_size: float = 0.05          # raw $ per open name, per $ of equity
    max_gross: float = 4.0               # cap on gross leverage after hedging
    dollar_neutral: bool = True
    exec_lag: int = 1
    half_spread_bps: float = 2.5
    impact_coef: float = 0.1
    aum: float = 1e8
    borrow_bps_annual: float = 50.0
    adv_window: int = 20


@dataclass
class Result:
    returns: pd.DataFrame        # gross / costs / net daily returns
    weights: pd.DataFrame        # executed weights (held over next day)
    s_scores: pd.DataFrame
    n_factors: pd.Series
    diagnostics: pd.DataFrame    # n_long, n_short, gross, net, turnover, factor exposure


def run_backtest(prices: pd.DataFrame, volume: pd.DataFrame | None = None,
                 cfg: Config | None = None, verbose: bool = False) -> Result:
    cfg = cfg or Config()
    rets = prices.pct_change(fill_method=None).iloc[1:]
    dates, tickers = rets.index, rets.columns
    R = rets.to_numpy()
    T, N = R.shape
    vol20 = rets.rolling(cfg.adv_window, min_periods=5).std().to_numpy()
    if volume is not None:
        dv = (prices * volume.reindex_like(prices)).iloc[1:]
        adv = dv.rolling(cfg.adv_window, min_periods=5).mean().to_numpy()
    else:
        adv = None

    state = np.zeros(N, dtype=int)
    age = np.zeros(N, dtype=int)
    target = np.zeros((T, N))
    S = np.full((T, N), np.nan)
    nfac = pd.Series(np.nan, index=dates)
    expo = np.full(T, np.nan)
    prev_vecs, prev_cols = None, None

    start = cfg.pca_window
    for t in range(start, T):
        win = R[t - cfg.pca_window + 1: t + 1]
        complete = ~np.isnan(win).any(0)
        cols = np.where(complete)[0]
        cols = cols[win[:, cols].std(0) > 0]
        if len(cols) < 10:
            continue
        win = win[:, cols]
        model = fit_eigenportfolios(win, cfg.factor_method, cfg.var_target, cfg.max_factors)
        k = model.n_factors
        if prev_vecs is not None and np.array_equal(prev_cols, cols):
            model.eigvecs[:, :k] = align_eigenvectors(prev_vecs, model.eigvecs[:, :k])
        prev_vecs, prev_cols = model.eigvecs[:, :k].copy(), cols
        nfac.iloc[t] = k

        ou_win = win[-cfg.ou_window:]
        fit = ou_scores(ou_win, model.factor_returns(ou_win), cfg.kappa_min, cfg.bias_correct,
                        intercept=cfg.regression_intercept)
        s_used = fit.s_mod if cfg.use_drift else fit.s

        s_full = np.full(N, np.nan)
        v_full = np.zeros(N, dtype=bool)
        s_full[cols], v_full[cols] = s_used, fit.valid
        S[t] = s_full
        state, age = step_states(state, age, s_full, v_full, cfg.thresholds)

        w0 = state[cols] * cfg.position_size
        w = factor_neutral_weights(w0, fit.beta, fit.resid_var, cfg.dollar_neutral)
        if np.abs(w).sum() > cfg.max_gross:
            w = scale_to_gross(w, cfg.max_gross)
        target[t, cols] = w
        expo[t] = np.abs(fit.beta.T @ w).sum()
        if verbose and t % 250 == 0:
            print(f"{dates[t].date()}  K={k:2d}  long={int((state == 1).sum()):3d} "
                  f"short={int((state == -1).sum()):3d}  gross={np.abs(w).sum():.2f}")

    # Execution lag: weights executed at close t are the targets of t - lag.
    W = np.zeros_like(target)
    if cfg.exec_lag > 0:
        W[cfg.exec_lag:] = target[:-cfg.exec_lag]
    else:
        W[:] = target

    Rz = np.nan_to_num(R)
    gross_pnl = np.zeros(T)
    gross_pnl[1:] = (W[:-1] * Rz[1:]).sum(1)

    trade = np.abs(np.diff(W, axis=0, prepend=np.zeros((1, N))))
    spread_cost = trade.sum(1) * cfg.half_spread_bps * 1e-4
    if adv is not None and cfg.impact_coef > 0:
        sig = np.nan_to_num(vol20, nan=0.02)
        adv_safe = np.where(np.isfinite(adv) & (adv > 0), adv, np.inf)
        impact = cfg.impact_coef * sig * np.sqrt(trade * cfg.aum / adv_safe) * trade
        impact_cost = impact.sum(1)
    else:
        impact_cost = np.zeros(T)
    borrow_cost = np.zeros(T)
    borrow_cost[1:] = np.clip(-W[:-1], 0, None).sum(1) * cfg.borrow_bps_annual * 1e-4 / 252

    out = pd.DataFrame({
        "gross": gross_pnl, "spread": spread_cost, "impact": impact_cost, "borrow": borrow_cost,
    }, index=dates)
    out["net"] = out["gross"] - out["spread"] - out["impact"] - out["borrow"]
    out = out.iloc[start + cfg.exec_lag:]

    W_df = pd.DataFrame(W, index=dates, columns=tickers).iloc[start:]
    diag = pd.DataFrame({
        "n_long": (W_df > 1e-6).sum(axis=1), "n_short": (W_df < -1e-6).sum(axis=1),
        "gross": W_df.abs().sum(axis=1), "net": W_df.sum(axis=1),
        "turnover": pd.Series(trade.sum(1), index=dates).iloc[start:],
        "factor_exposure": pd.Series(expo, index=dates).shift(cfg.exec_lag).iloc[start:],
    })
    return Result(out, W_df, pd.DataFrame(S, index=dates, columns=tickers).iloc[start:],
                  nfac.iloc[start:], diag)
