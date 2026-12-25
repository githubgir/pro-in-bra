import numpy as np
import pytest
import torch

from jepa_risk import classical as C, evaluate as E, features as FT, interpret as I
from jepa_risk.jepa import SLICES, JEPA, CovDecoder, LatentCovModel
from jepa_risk.simulate import WORLDS, oracle_forecast, replace, simulate


@pytest.fixture(scope="module")
def data():
    mkt = simulate(replace(WORLDS["structured"], n_days=1600), 5)
    R, f = mkt.returns[0], mkt.factors[0]
    rm = FT.RiskModel.fit(R[:1000], f[:1000])
    x, e = FT.standardise(R, f, rm)
    feats = FT.patch_features(x, e)
    FT.fit_scaler(rm, feats, 1000)
    return mkt, R, f, rm, x, e, feats


def test_simulated_returns_match_known_covariance():
    mkt = simulate(replace(WORLDS["static"], n_days=40000), 1)
    S = mkt.returns[0].T @ mkt.returns[0] / 40000
    assert np.linalg.norm(S - mkt.sigma(0)) / np.linalg.norm(mkt.sigma(0)) < 0.04


def test_dynamic_returns_are_scaled_by_true_covariance():
    mkt = simulate(replace(WORLDS["structured"], n_days=4000), 2)
    # whitened returns have mean square one if Sigma_t is timed correctly
    q = [mkt.returns[0, t] @ np.linalg.solve(mkt.sigma(t), mkt.returns[0, t]) / 20 for t in range(4000)]
    assert abs(np.mean(q) - 1) < 0.03


def test_oracle_equals_truth_when_static_and_is_unbiased_when_not():
    m = simulate(replace(WORLDS["static"], n_days=300), 1)
    assert np.allclose(oracle_forecast(m, [100], 20, 8)[0][0], m.sigma(150))
    m = simulate(replace(WORLDS["structured"], n_days=5000), 3)
    d = np.arange(50, 4900, 10)
    o, t = oracle_forecast(m, d, 20, 128)[0], np.stack([m.future_sigma(k, 20) for k in d])
    assert abs(np.trace(o, axis1=1, axis2=2).mean() / np.trace(t, axis1=1, axis2=2).mean() - 1) < 0.08


def test_no_lookahead_in_inputs_and_classical_forecasts(data):
    mkt, R, f, rm, x, e, feats = data
    t = np.array([1200])
    R2, f2 = R.copy(), f.copy()
    R2[1201:] *= 7
    f2[1201:] *= 7
    x2, e2 = FT.standardise(R2, f2, rm)
    for a, b in zip(FT.context(rm, feats, t), FT.context(rm, FT.patch_features(x2, e2), t)):
        assert np.array_equal(a, b)
    assert np.array_equal(C.sample_cov(R, 1200, 250), C.sample_cov(R2, 1200, 250))
    assert np.array_equal(C.ewma_cov(R, 1200, 0.97), C.ewma_cov(R2, 1200, 0.97))
    m = C.FactorEWMA()
    m.lam = 0.97
    assert np.allclose(m.predict(rm, x, e, t)[0], m.predict(rm, x2, e2, t)[0])
    assert np.allclose(C.har_inputs(x, e)[1200], C.har_inputs(x2, e2)[1200])
    b1, b2 = FT.rolling_betas(R, f, 1000), FT.rolling_betas(R2, f2, 1000)
    assert np.allclose(b1[1201], b2[1201])


def test_target_window_is_strictly_after_context(data):
    _, R, f, rm, *_ = data
    t = np.array([1200])
    R2, f2 = R.copy(), f.copy()
    R2[:1201] *= 7
    f2[:1201] *= 7
    a = FT.target(rm, FT.patch_features(*FT.standardise(R, f, rm)), t)
    b = FT.target(rm, FT.patch_features(*FT.standardise(R2, f2, rm)), t)
    # rolling means are built from cumulative sums, so allow rounding
    assert all(np.allclose(p, q, atol=1e-4) for p, q in zip(a, b))


def test_named_latents_see_only_their_block(data):
    rm, feats = data[3], data[6]
    ctx = FT.context(rm, feats, np.arange(1000, 1010))
    net = JEPA([c.shape[2] for c in ctx])
    z = net.encode(ctx)
    ctx2 = [c.copy() for c in ctx]
    ctx2[1] += 1                                    # macro inputs only
    z2 = net.encode(ctx2)
    changed = {b: not torch.allclose(z[:, s], z2[:, s]) for b, s in SLICES.items()}
    assert changed == dict(market=False, macro=True, style=False, residual=False, free=False)


def test_decoder_starts_at_unconditional_covariance_and_is_pd(data):
    rm = data[3]
    dec = CovDecoder(rm)
    z = torch.randn(4, 10)
    F0 = rm.corr * np.outer(rm.fstd, rm.fstd)
    assert np.allclose(dec(z)[0].detach().numpy(), rm.B @ F0 @ rm.B.T + np.diag(rm.d), rtol=1e-3, atol=1e-8)
    torch.nn.init.normal_(dec.vol.weight, std=0.5), torch.nn.init.normal_(dec.cor.weight, std=2)
    assert torch.linalg.eigvalsh(dec(z).double()).min() > 0


@pytest.mark.parametrize("mode", ["jepa", "direct", "random"])
def test_models_fit_and_predict(data, mode):
    _, R, _, rm, x, e, feats = data
    tr, va = np.arange(FT.FIRST_DAY, 900, 2), np.arange(1000, 1200, 5)
    ctx = FT.context(rm, feats, tr)
    m = LatentCovModel(mode, rm, [c.shape[2] for c in ctx]).fit(
        ctx, FT.target(rm, feats, tr), C.future_scatter(R, tr), FT.context(rm, feats, va), C.future_scatter(R, va))
    sig, lv, F = m.predict(FT.context(rm, feats, va))
    assert sig.shape == (40, 20, 20) and lv.shape == (40, 6) and np.linalg.eigvalsh(sig).min() > 0
    if mode == "jepa":
        assert m.net.history[-1][2] > 0.1           # latents have not collapsed


def test_losses_and_attribution():
    A = np.eye(3)[None] * 2.0
    assert np.isclose(E.stein_loss(A, A)[0], 0) and E.stein_loss(A, 2 * A)[0] > 0
    s = I.risk_shares(np.ones(5), np.eye(5)[None], np.array([5.0]))
    assert np.allclose(s, [[0.1, 0.2, 0.2, 0.5]])
