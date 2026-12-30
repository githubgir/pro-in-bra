"""Entry, bargaining and approval model for targeted therapies and process-based approval (PBDD).

Equation numbers refer to the 15 October 2026 draft.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy import stats as sps
from scipy.optimize import brentq


@dataclass(frozen=True)
class Params:
    """Table 2 calibration."""

    n_world: float = 1_250_000      # tested new cases per year
    x_adjust: float = 0.196         # price/penetration adjustment outside the US
    eligible: float = 0.10          # share of patients eligible for a trial
    r: float = 0.105                # discount rate
    tau: int = 4                    # years of Phase III
    rho: int = 6                    # years to Phase III
    gamma: float = 0.5              # firm bargaining power
    kappa_lo: float = -0.525        # kappa ~ U[lo, hi]: mean 0.35, P(kappa<0) = 0.3
    kappa_hi: float = 1.225
    s_treat: float = 0.8
    s_other: float = 0.95
    tax: float = 0.21
    orphan_credit: float = 0.25
    c_rct: float = 100_000          # per patient
    p_phase1: float = 0.168
    c_low: float = 50e6             # R&D cost ~ U[c_low, c_high]
    c_high: float = 1e9
    marginal_cost_share: float = 0.10
    alpha: float = 0.025            # one-sided test size; the paper only requires alpha >= 2.3%
    c_pbdd: float = 1_000           # per-patient cost of running the process

    @property
    def n_eff(self) -> float:
        return self.n_world * self.x_adjust

    @property
    def k_max(self) -> float:
        return self.n_world * self.eligible

    @property
    def a1(self) -> float:
        return (1 + self.r) ** -self.rho

    @property
    def c_rct_net(self) -> float:
        return self.c_rct * (1 - self.orphan_credit)

    def planner(self) -> "Params":
        """Taxes and credits are transfers, so the social planner ignores them (Section 4.11)."""
        return replace(self, tax=0.0, orphan_credit=0.0)


def a3(pi: float, p: Params) -> float:
    """After-tax present value of $1 per treated patient per year, with displacement risk pi (eq. 4)."""
    s = p.s_treat * p.s_other
    return ((1 - p.tax) * (1 - pi) / ((1 + p.r) ** p.tau * (p.r + pi))
            * (1 + p.r) / (1 + p.r - (1 - pi) * s))


# ---------------------------------------------------------------- approval probability

def _approval_by_arm(m: np.ndarray, kappa_lo: float, kappa_hi: float, alpha: float) -> np.ndarray:
    """Rejection probability with m patients per arm, averaged over kappa ~ U[lo, hi].

    Uses the non-central t distribution in small samples instead of the paper's Monte Carlo.
    """
    nodes, weights = np.polynomial.legendre.leggauss(80)
    kappa = 0.5 * (kappa_hi - kappa_lo) * nodes + 0.5 * (kappa_hi + kappa_lo)
    weights = weights / 2
    out = np.zeros(len(m))
    for i, size in enumerate(m):
        if size < 2:  # no variance estimate, so the trial cannot be read out
            continue
        shift = kappa * np.sqrt(size)
        if size <= 150:
            df = 2 * size - 2
            power = sps.nct.sf(sps.t.isf(alpha, df), df, shift)
        else:
            power = sps.norm.sf(sps.norm.isf(alpha) - shift)
        out[i] = weights @ np.nan_to_num(power, nan=0.0)
    return out


@lru_cache(maxsize=32)
def _approval_table(kappa_lo: float, kappa_hi: float, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Approval probability on a grid of expected enrolment lambda = K*q (eqs. 8-9)."""
    m = np.unique(np.concatenate([np.arange(0, 151), np.geomspace(151, 80_000, 90).astype(int)]))
    g = _approval_by_arm(m, kappa_lo, kappa_hi, alpha)
    lam = np.concatenate([[0.0], np.geomspace(0.5, 150_000, 400)])
    p = np.empty(len(lam))
    for i, rate in enumerate(lam):
        if rate < 400:
            count = np.arange(0, int(rate + 12 * np.sqrt(rate) + 20))
            p[i] = sps.poisson.pmf(count, rate) @ np.interp(count // 2, m, g)
        else:  # Poisson dispersion is immaterial once enrolment is this large
            p[i] = np.interp(rate / 2, m, g)
    return lam, p


def approval_probability(lam: np.ndarray | float, p: Params) -> np.ndarray | float:
    grid, table = _approval_table(p.kappa_lo, p.kappa_hi, p.alpha)
    return np.interp(lam, grid, table)


def _enrolment_grid(q: float, p: Params) -> np.ndarray:
    cap = p.k_max * q
    return np.concatenate([[0.0], np.geomspace(min(1.0, cap), cap, 1500)])


# ---------------------------------------------------------------- traditional approval

def phase3_value(price: float, cost: float, q: float, pi: float, p: Params) -> tuple[float, float]:
    """max_K PV_III of eq. (7). Returns (value, expected enrolment K*q)."""
    lam = _enrolment_grid(q, p)
    value = approval_probability(lam, p) * a3(pi, p) * (price - cost) * p.n_eff * q - p.c_rct_net * lam
    best = int(np.argmax(value))
    return float(value[best]), float(lam[best])


def breakeven_price(cost: float, q: float, pi: float, c_rd: float, p: Params) -> float:
    """Lowest price at which the firm recoups R&D (eq. 14), with enrolment chosen optimally."""
    lam = _enrolment_grid(q, p)[1:]
    denom = p.p_phase1 * p.a1 * approval_probability(lam, p) * a3(pi, p) * p.n_eff * q
    with np.errstate(divide="ignore"):
        price = cost + (p.p_phase1 * p.a1 * p.c_rct_net * lam + c_rd) / denom
    return float(price.min())


@dataclass(frozen=True)
class Equilibrium:
    q: float
    price: float
    mu: float           # probability that a potential entrant starts R&D
    pi: float           # probability that an entrant arrives with an approved drug
    cutoff: float       # highest R&D cost at which a firm enters
    approval: float
    enrolment: float
    pv: float           # present value for the average entrant, after its R&D cost
    p_breakeven: float


def _solve_entry(cutoff_of_pi, approval_of_pi, p: Params) -> tuple[float, float, float]:
    """Fixed point mu = clip((cutoff(pi) - c_low) / (c_high - c_low)), pi = p_phase1 * approval * mu.

    The map from mu to the implied mu is decreasing (more rivals, less value), so it is unique.
    """
    def implied(mu: float) -> tuple[float, float]:
        pi = 0.0
        for _ in range(60):  # approval depends on pi only through the choice of trial size
            new = p.p_phase1 * approval_of_pi(pi) * mu
            if abs(new - pi) < 1e-10:
                break
            pi = new
        return float(np.clip((cutoff_of_pi(pi) - p.c_low) / (p.c_high - p.c_low), 0, 1)), pi

    if implied(0.0)[0] <= 0:
        mu = 0.0
    elif implied(1.0)[0] >= 1:
        mu = 1.0
    else:
        mu = brentq(lambda m: implied(m)[0] - m, 0.0, 1.0, xtol=1e-8)
    pi = implied(mu)[1]
    return mu, pi, cutoff_of_pi(pi)


def solve_traditional(q: float, price: float, p: Params = Params()) -> Equilibrium:
    """Steady state for one alteration given its observed price (Section 6.2)."""
    cost = p.marginal_cost_share * price

    def cutoff(pi: float) -> float:
        return p.p_phase1 * p.a1 * phase3_value(price, cost, q, pi, p)[0]

    def approval(pi: float) -> float:
        return float(approval_probability(phase3_value(price, cost, q, pi, p)[1], p))

    mu, pi, cut = _solve_entry(cutoff, approval, p)
    c_mean = 0.5 * (p.c_low + max(cut, p.c_low))
    enrolment = phase3_value(price, cost, q, pi, p)[1]
    return Equilibrium(q, price, mu, pi, cut, float(approval_probability(enrolment, p)), enrolment,
                       cut - c_mean, breakeven_price(cost, q, pi, c_mean, p))


def entry_cutoff_incidence(price_fn, p: Params = Params()) -> float:
    """Incidence below which even the cheapest firm (R&D = c_low) stays out (Proposition 5)."""
    def slack(log_q: float) -> float:
        q = float(np.exp(log_q))
        price = price_fn(q)
        return p.p_phase1 * p.a1 * phase3_value(price, p.marginal_cost_share * price, q, 0.0, p)[0] - p.c_low

    return float(np.exp(brentq(slack, np.log(1e-6), np.log(0.1))))


def max_price(price: float, p_be: float, p: Params) -> float:
    """Insurer's reservation price implied by the observed price (eq. 28)."""
    return price / p.gamma - (1 - p.gamma) / p.gamma * p_be


def planner_breakeven(n: int, c_rd: float, price_fn, p: Params = Params()) -> float:
    """Cost per patient-year of covering n equal-sized alterations (Section 4.11, Table 3)."""
    q = 1 / n
    price = price_fn(q)
    pi = solve_traditional(q, price, p).pi
    return breakeven_price(p.marginal_cost_share * price, q, pi, c_rd, p.planner())


# ---------------------------------------------------------------- process-based approval

@dataclass(frozen=True)
class PBDD:
    q_t: float
    price: float
    p_breakeven: float
    mu: float
    pi: float
    pv: float           # average entrant, after technology cost
    pv_gross: float     # before technology cost


def pbdd_breakeven(q_t: float, c_new: float, pi: float, c_tech: float, p: Params) -> float:
    """Eq. (23). Independent of the number or rarity of alterations."""
    lam = _enrolment_grid(1.0, p)[1:]
    annuity = a3(pi, p)
    fixed = (c_tech + p.p_phase1 * p.a1 * p.c_rct_net * lam) / (
        p.p_phase1 * p.a1 * approval_probability(lam, p) * q_t * annuity * p.n_eff)
    return float(c_new + fixed.min() + p.c_pbdd / (q_t * annuity))


def _pbdd_value(q_t: float, price: float, c_new: float, pi: float, p: Params) -> tuple[float, float]:
    """max_M of eq. (20). Returns (value, enrolment)."""
    lam = _enrolment_grid(1.0, p)
    margin = q_t * a3(pi, p) * (price - c_new) - p.c_pbdd
    value = approval_probability(lam, p) * margin * p.n_eff - p.c_rct_net * lam
    best = int(np.argmax(value))
    return float(value[best]), float(lam[best])


def solve_pbdd(q_t: float, willingness: float, c_new: float, p: Params = Params()) -> PBDD:
    """Steady state when regulators approve the discovery process (Proposition 9)."""
    price = 0.5 * (willingness + c_new)
    for _ in range(200):  # price depends on the average entrant, which depends on the price
        def cutoff(pi: float) -> float:
            return p.p_phase1 * p.a1 * _pbdd_value(q_t, price, c_new, pi, p)[0]

        def approval(pi: float) -> float:
            return float(approval_probability(_pbdd_value(q_t, price, c_new, pi, p)[1], p))

        mu, pi, cut = _solve_entry(cutoff, approval, p)
        c_mean = 0.5 * (p.c_low + float(np.clip(cut, p.c_low, p.c_high)))
        p_be = pbdd_breakeven(q_t, c_new, pi, c_mean, p)
        new = p.gamma * willingness + (1 - p.gamma) * p_be
        if abs(new - price) < 1:
            break
        price = 0.5 * (price + new)
    return PBDD(q_t, new, p_be, mu, pi, cut - c_mean, cut)
