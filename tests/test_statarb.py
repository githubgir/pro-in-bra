import numpy as np
import pandas as pd

from statarb import (Config, Thresholds, align_eigenvectors, factor_neutral_weights,
                     fit_eigenportfolios, lo_mackinlay, marchenko_pastur_edge, ou_scores,
                     run_backtest, step_states)
from statarb.data import synthetic_market
from statarb.ou import fit_ar1


def test_mp_edge_noise_has_no_factors():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, (500, 100))
    m = fit_eigenportfolios(r, "mp")
    assert m.eigvals[0] < marchenko_pastur_edge(100, 500) * 1.15
    assert m.n_factors <= 2


def test_mp_recovers_planted_factors():
    px, _, _ = synthetic_market(n_days=600, n_assets=80, n_factors=3, seed=2)
    r = px.pct_change().dropna().to_numpy()[-252:]
    assert fit_eigenportfolios(r, "mp").n_factors == 3


def test_align_eigenvectors_undoes_sign_and_swap():
    rng = np.random.default_rng(3)
    v, _ = np.linalg.qr(rng.normal(size=(20, 4)))
    shuffled = v[:, [1, 0, 3, 2]] * np.array([-1, 1, -1, 1])
    np.testing.assert_allclose(align_eigenvectors(v, shuffled), v, atol=1e-12)


def test_ar1_bias_correction_reduces_bias():
    rng = np.random.default_rng(4)
    b_true, n, sims = 0.9, 60, 4000
    x = np.zeros((n, sims))
    for t in range(1, n):
        x[t] = b_true * x[t - 1] + rng.normal(size=sims)
    _, b_raw, _ = fit_ar1(x, bias_correct=False)
    _, b_cor, _ = fit_ar1(x, bias_correct=True)
    assert abs(b_cor.mean() - b_true) < abs(b_raw.mean() - b_true) / 2


def test_ou_recovers_kappa_and_flags_extremes():
    px, _, truth = synthetic_market(n_days=400, n_assets=60, n_factors=3, kappa=30, seed=5)
    r = px.pct_change().dropna().to_numpy()
    m = fit_eigenportfolios(r[-252:], 3)
    win = r[-60:]
    fit = ou_scores(win, m.factor_returns(win))
    assert 10 < np.nanmedian(fit.kappa) < 80
    # s-score should track the true (stationary, zero-mean) residual level
    x_true = truth["X"][-1]
    assert np.corrcoef(fit.s[fit.valid], x_true[fit.valid])[0, 1] > 0.3


def test_state_machine_thresholds():
    th = Thresholds()
    st, age = np.zeros(4, int), np.zeros(4, int)
    st, age = step_states(st, age, np.array([-1.3, 1.3, -1.0, 0.0]), np.ones(4, bool), th)
    assert st.tolist() == [1, -1, 0, 0]
    st, age = step_states(st, age, np.array([-0.6, 0.8, 0, 0]), np.ones(4, bool), th)
    assert st.tolist() == [1, -1, 0, 0]          # inside the hold band
    st, age = step_states(st, age, np.array([-0.4, 0.7, 0, 0]), np.ones(4, bool), th)
    assert st.tolist() == [0, 0, 0, 0]
    st, age = step_states(np.array([1]), np.array([3]), np.array([-2.0]), np.array([True]),
                          Thresholds(max_holding=3))
    assert st.tolist() == [0]


def test_factor_neutral_weights_are_neutral():
    rng = np.random.default_rng(6)
    B = rng.normal(size=(50, 4))
    w0 = rng.choice([-1.0, 0, 1.0], 50)
    w = factor_neutral_weights(w0, B, rng.uniform(1e-4, 4e-4, 50))
    np.testing.assert_allclose(B.T @ w, 0, atol=1e-9)
    assert abs(w.sum()) < 1e-9


def test_lo_mackinlay_identity():
    rng = np.random.default_rng(7)
    r = pd.DataFrame(rng.normal(0.0005, 0.01, (3000, 30)))
    d = lo_mackinlay(r)
    assert abs(d["expected_profit"] - d["realised_mean_profit"]) < 5e-6


def test_backtest_profitable_on_planted_reversion():
    px, vol, _ = synthetic_market(n_days=900, n_assets=60, n_factors=3, kappa=40, seed=8)
    res = run_backtest(px, vol, Config(half_spread_bps=0, impact_coef=0, borrow_bps_annual=0))
    net = res.returns["net"]
    assert net.mean() / net.std() * np.sqrt(252) > 1.0
    assert res.diagnostics["factor_exposure"].dropna().max() < 1e-10


def test_backtest_handles_late_listings():
    px, vol, _ = synthetic_market(n_days=500, n_assets=40, n_factors=2, seed=9)
    px.iloc[:350, :3] = np.nan                     # three stocks list late
    res = run_backtest(px, vol, Config())
    assert res.weights.iloc[:80, :3].abs().to_numpy().sum() == 0
    assert np.isfinite(res.returns["net"]).all()
