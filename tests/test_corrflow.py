import numpy as np
import pytest
import torch

from corrflow import (
    CorrFlow, TrainConfig, VelocityNet, gft, inverse_gft, rolling_correlations,
    simulate_returns, to_hollow, vecl,
)  # fmt: skip
from corrflow.baselines import gaussian_gft, historical_replay
from corrflow.flow import heun
from corrflow.metrics import FEATURES, coverage, sliced_wasserstein, summaries, validity


@pytest.fixture(scope="module")
def data():
    return rolling_correlations(simulate_returns(3000, 10, seed=1), window=126, stride=10)


@pytest.fixture(scope="module")
def model(data):
    m = CorrFlow(TrainConfig(epochs=15, width=32, depth=2))
    m.history = m.fit(data)
    return m


def test_gft_2x2_is_fisher_transform():
    z = gft(torch.tensor([[1.0, 0.6], [0.6, 1.0]], dtype=torch.float64))
    assert z[0, 1].item() == pytest.approx(np.arctanh(0.6), abs=1e-14)


def test_inverse_gft_published_example():
    # worked example from part 3 of the article series
    r = vecl(inverse_gft(to_hollow(torch.tensor([0.7, -0.4, 0.2], dtype=torch.float64))))
    np.testing.assert_allclose(r, [0.568422, -0.309973, 0.069192], atol=1e-6)


@pytest.mark.parametrize("p", [3, 20, 80])
def test_gft_round_trip(p):
    x = np.random.default_rng(p).standard_normal((5, 252, p))
    c = torch.as_tensor(np.stack([np.corrcoef(a, rowvar=False) for a in x]))
    assert (inverse_gft(gft(c)) - c).abs().max() < 1e-11


def test_any_coordinates_give_a_valid_matrix():
    for scale in (0.1, 1.0, 3.0):
        z = to_hollow(scale * torch.randn(20, 15, generator=torch.Generator().manual_seed(0)))
        assert validity(inverse_gft(z).numpy())["valid_fraction"] == 1


def test_gft_rejects_singular():
    with pytest.raises(ValueError, match="positive-definite"):
        gft(-torch.eye(3))


def test_network_is_equivariant_and_symmetric():
    torch.manual_seed(0)
    net = VelocityNet(width=16, depth=3).double()
    torch.nn.init.normal_(net.out.weight)  # the zero-initialised head would pass trivially
    x = to_hollow(torch.randn(4, 21, dtype=torch.float64))
    args = (torch.rand(4).double(), torch.tensor([0, 1, 2, 0]), torch.randn(4).double())
    perm = torch.randperm(7)
    v = net(x, *args)
    assert v.abs().max() > 1e-3
    torch.testing.assert_close(v, v.mT)
    torch.testing.assert_close(net(x[:, perm][:, :, perm], *args), v[:, perm][:, :, perm])


def test_heun_matches_gaussian_closed_form():
    mu, s = 2.0, 0.75

    def velocity(x, t):
        q = (1 - t) ** 2 + (t * s) ** 2
        return mu + (t * s**2 - (1 - t)) / q * (x - t * mu)

    x0 = torch.linspace(-2, 2, 9, dtype=torch.float64)
    err = [(heun(velocity, x0, n) - (mu + s * x0)).abs().max().item() for n in (25, 50)]
    assert err[0] < 1e-2
    assert err[0] / err[1] == pytest.approx(4, rel=0.25)  # second order


def test_rolling_correlations(data):
    returns = simulate_returns(3000, 10, seed=1)
    w = returns.loc[data.start[3] : data.end[3]]
    assert len(w) == 126
    np.testing.assert_allclose(data.corr[3], w.corr(), atol=1e-12)
    port = w.mean(axis=1)
    assert data.score[3] == pytest.approx(port.mean() / port.std() * 252**0.5)
    assert ((data.score < -0.5) == (data.regime == 0)).all()
    assert ((data.score >= 2) == (data.regime == 2)).all()


def test_splits_do_not_share_returns(data):
    cut = data.end[len(data) // 2]
    a, b = data.between(last=cut), data.between(first=cut + np.timedelta64(1, "D"))
    assert len(a) and len(b) and a.end.max() < b.start.min()


def test_subsets_skip_assets_with_gaps():
    returns = simulate_returns(300, 6)
    returns.iloc[:, 0] = np.nan
    d = rolling_correlations(returns, window=100, stride=50, n_assets=4, subsets_per_window=3)
    assert d.corr.shape[1:] == (4, 4) and len(d) == 15 and np.isfinite(d.corr).all()


def test_training_and_valid_samples(model):
    assert model.history[-1] < 0.8 * model.history[0]
    s = model.sample(regime=1, n=50, seed=0)
    assert validity(s)["valid_fraction"] == 1
    np.testing.assert_array_equal(s, model.sample(regime=1, n=50, seed=0))
    assert model.sample(regime=1, n=2, n_assets=6).shape == (2, 6, 6)


def test_unseen_regime_is_rejected(model):
    with pytest.raises(ValueError, match="not in the training data"):
        model.sample(regime=7, n=1)


def test_save_load(model, tmp_path):
    model.save(tmp_path / "m.pt")
    again = CorrFlow.load(tmp_path / "m.pt")
    np.testing.assert_array_equal(model.sample(1, n=5, seed=3), again.sample(1, n=5, seed=3))


def test_baselines(data):
    for baseline in (historical_replay, gaussian_gft):
        out = baseline(data, data.regime)
        assert out.shape == data.corr.shape and validity(out)["valid_fraction"] == 1


def test_metrics(data):
    f = summaries(data.corr)
    assert f.shape == (len(data), len(FEATURES)) == (len(data), 21)
    perm = np.random.default_rng(0).permutation(10)
    np.testing.assert_allclose(summaries(data.corr[:, perm][:, :, perm]), f, atol=1e-9)
    assert sliced_wasserstein(f, f) == 0
    x = np.random.default_rng(0).standard_normal((300, 3))
    assert coverage(x, x) == 1 and coverage(x + 100, x) == 0
