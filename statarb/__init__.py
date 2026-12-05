"""Statistical arbitrage with PCA eigenportfolios and factor-residual mean reversion.

Reference implementation of Avellaneda & Lee (2010), "Statistical arbitrage in
the U.S. equities market", Quantitative Finance 10(7), with the following
extensions:
Marchenko-Pastur factor selection, eigenvector alignment, AR(1) bias
correction, closed-form factor-neutral weights, execution lag, spread,
square-root impact, borrow fees, and the Lo-MacKinlay profit decomposition.
"""
from .analytics import lo_mackinlay, perf_stats, stats_table, yearly_returns
from .backtest import Config, Result, run_backtest
from .ou import ou_scores
from .pca import align_eigenvectors, fit_eigenportfolios, marchenko_pastur_edge
from .portfolio import factor_neutral_weights
from .signals import Thresholds, step_states

__all__ = [
    "Config", "Result", "run_backtest", "Thresholds", "step_states", "ou_scores",
    "fit_eigenportfolios", "align_eigenvectors", "marchenko_pastur_edge",
    "factor_neutral_weights", "perf_stats", "stats_table", "yearly_returns", "lo_mackinlay",
]
