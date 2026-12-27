"""All tunable assumptions in one place."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # event panel
    pre_days: int = 60            # days kept before the announcement
    post_days: int = 60           # days kept after the trade date
    runin_days: int = 20          # length of the pre-announcement window
    reversal_days: int = 20       # horizon at which "temporary" impact is measured
    est_days: int = 250           # estimation window for sigma and betas
    est_gap: int = 21             # gap between estimation window and announcement
    active_follow: float = 0.0    # share of benchmarked *active* AUM that also trades

    # inference
    n_boot: int = 1000
    seed: int = 7

    # transaction costs (default model; replace via tcost.CostModel)
    impact_coef: float = 0.7      # cost = half spread + coef * sigma * sqrt(participation)
    borrow_bps_add: float = 50.0      # annualised fee, shorting additions
    borrow_bps_del: float = 150.0     # annualised fee, shorting deletions
    hedge_cost_bps: float = 1.0       # one-way cost of the factor hedge, on gross

    # front-running portfolio
    nav: float = 500e6
    risk_aversion: float = 5.0
    leg_days: int = 3             # closes used to build (or unwind) the non-auction leg
    max_participation: float = 0.10   # of ADV, per day, on that leg
    max_name: float = 0.10        # of NAV
    max_gross: float = 2.0        # of NAV
    min_train_clusters: int = 2   # past reconstitution dates needed before trading

    # size of the individual passive fund in the execution study
    fund_aum: float = 20e9
