from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from sessions.personalized_medicine import data
from sessions.personalized_medicine.model import (Params, a3, approval_probability, breakeven_price,
                                                  entry_cutoff_incidence, pbdd_breakeven, phase3_value,
                                                  planner_breakeven, solve_pbdd, solve_traditional)
from sessions.personalized_medicine.run import fit_price_curve

P = Params()
PRICE, _, R2 = fit_price_curve(data.BEST_TREATMENTS)


def test_discount_factor_matches_the_explicit_sum():
    pi, s = 0.07, P.s_treat * P.s_other
    j = np.arange(1, 4000)
    # Stock of surviving patients j periods in, each year of new cases normalised to one.
    direct = (1 - P.tax) * ((1 - pi) ** j / (1 + P.r) ** (P.tau + j) * (1 - s ** j) / (1 - s)).sum()
    assert a3(pi, P) == pytest.approx(direct)


def test_approval_matches_simulated_trials():
    rng = np.random.default_rng(1)
    lam, n = 30.0, 40_000
    kappa = rng.uniform(P.kappa_lo, P.kappa_hi, n)
    m = rng.poisson(lam, n) // 2
    wins = 0
    for size in np.unique(m[m >= 2]):
        k = kappa[m == size]
        # Per-arm variances of 1/2 give the difference unit variance, so kappa is its mean.
        t = rng.normal(k[:, None], np.sqrt(0.5), (len(k), size))
        c = rng.normal(0, np.sqrt(0.5), (len(k), size))
        wins += (stats.ttest_ind(t, c, axis=1).statistic > stats.t.isf(P.alpha, 2 * size - 2)).sum()
    assert approval_probability(lam, P) == pytest.approx(wins / n, abs=0.01)


def test_approval_rises_with_enrolment_and_is_capped_by_true_efficacy():
    probs = approval_probability(np.array([0, 5, 50, 500, 50_000]), P)
    assert (np.diff(probs) > 0).all()
    assert probs[0] == 0 and probs[-1] < 0.70


def test_equilibrium_is_a_fixed_point():
    eq = solve_traditional(0.015, PRICE(0.015), P)
    assert eq.mu == pytest.approx((eq.cutoff - P.c_low) / (P.c_high - P.c_low), abs=1e-4)
    assert eq.pi == pytest.approx(P.p_phase1 * eq.approval * eq.mu, rel=1e-4)


def test_breakeven_price_zeroes_the_phase1_value():
    q, pi, c_rd, cost = 0.01, 0.05, 3e8, 3e4
    price = breakeven_price(cost, q, pi, c_rd, P)
    assert P.p_phase1 * P.a1 * phase3_value(price, cost, q, pi, P)[0] == pytest.approx(c_rd, rel=1e-3)


def test_rare_alterations_attract_no_entry():
    cutoff = entry_cutoff_incidence(PRICE, P)
    assert 0.0003 < cutoff < 0.0008  # paper: 0.06%
    assert solve_traditional(cutoff * 0.8, PRICE(cutoff * 0.8), P).mu == 0
    assert solve_traditional(cutoff * 1.5, PRICE(cutoff * 1.5), P).mu > 0


def test_matches_published_moments():
    t = data.BEST_TREATMENTS
    assert R2 == pytest.approx(0.70, abs=0.02)
    assert (t.incidence * t.price).sum() / t.incidence.sum() == pytest.approx(280_980, rel=0.01)


def test_planner_prices_track_table_3():
    for n in (10, 100, 500, 1000, 2000):
        for cost in (50, 100, 500):
            assert planner_breakeven(n, cost * 1e6, PRICE, P) == pytest.approx(
                data.PAPER_TABLE3.loc[n, cost], rel=0.10)


def test_pbdd_incentives():
    sols = [solve_pbdd(q, 447_110, 52_525, P) for q in (0.1, 0.5, 0.9)]
    assert sols[0].price > sols[1].price > sols[2].price
    assert sols[0].pv < sols[1].pv < sols[2].pv
    assert pbdd_breakeven(0.5, 52_525, 0.1, 5e8, P) < planner_breakeven(2000, 5e8, PRICE, P)


def test_competition_lowers_value():
    assert a3(0.0, P) > a3(0.05, P) > a3(0.15, P)
    assert a3(0.05, replace(P, s_treat=0.9)) > a3(0.05, P)
