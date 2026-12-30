import numpy as np
import pandas as pd
import pytest

from sessions.seen_it.model import (Config, abnormal, expanding_forecast, seen_it, similarity,
                                    state_vectors)

CFG = Config(window=24, skip=6, peers=5, min_gap=24, min_history=30, active_share=0.25)


@pytest.fixture
def panel():
    rng = np.random.default_rng(0)
    idx = pd.date_range("1950-01-31", periods=400, freq="ME")
    return (pd.DataFrame(rng.normal(size=(400, 20)), idx).add_prefix("t"),
            pd.DataFrame(rng.normal(size=(400, 2)), idx, ["a", "b"]), pd.Series(rng.normal(size=400), idx))


def test_abnormal_matches_brute_force(panel):
    x = panel[0][["t0"]]
    t = 100
    pool = np.r_[x["t0"].iloc[t], x["t0"].iloc[t - 6 - 24:t - 6]]
    assert abnormal(x, CFG)["t0"].iloc[t] == pytest.approx((pool[0] - pool.mean()) / pool.std(ddof=1))


def test_state_is_sparse_with_tone_blocks(panel):
    s = state_vectors(panel[0], panel[1], CFG)
    assert s.shape[1] == 60
    assert ((s["level"] != 0).sum(axis=1) == 5).all()
    row = s.iloc[10]
    active = row["level"] != 0
    ratio = (row["a"][active] / row["level"][active])
    assert ratio.std() == pytest.approx(0, abs=1e-9)


def test_no_look_ahead(panel):
    themes, tone, ret = panel
    cut = 300

    def signal(th, to, r):
        return seen_it(similarity(state_vectors(th, to, CFG)), r, CFG)

    base = signal(themes, tone, ret)
    th2, to2, r2 = themes.copy(), tone.copy(), ret.copy()
    th2.iloc[cut + 1:] = 99.0 * np.random.default_rng(1).normal(size=th2.iloc[cut + 1:].shape)
    to2.iloc[cut + 1:] = -5.0
    r2.iloc[cut + 1:] = 7.0
    pd.testing.assert_frame_equal(base.loc[:themes.index[cut]], signal(th2, to2, r2).loc[:themes.index[cut]])


def test_recovers_state_dependent_returns():
    rng = np.random.default_rng(2)
    n = 600
    idx = pd.date_range("1900-01-31", periods=n, freq="ME")
    regime = rng.integers(0, 4, n)
    themes = pd.DataFrame(rng.normal(size=(n, 20)), idx)
    for k in range(4):
        themes.loc[regime == k, list(range(5 * k, 5 * k + 5))] += 6
    ret = pd.Series(rng.normal(0, 0.5, n), idx)
    ret.iloc[1:] += np.array([-2, -1, 1, 2])[regime[:-1]]
    sim = similarity(state_vectors(themes, None, CFG))
    good = seen_it(sim, ret, CFG)["mean"].corr(ret.shift(-1))
    placebo = seen_it(sim, ret, CFG, placebo_shift=12)["mean"].corr(ret.shift(-1))
    assert good > 0.8 and abs(placebo) < 0.2


def test_expanding_forecast_matches_naive_loop(panel):
    ret = panel[2]
    x, y = panel[0]["t0"], ret.shift(-1)
    out = expanding_forecast(y, x, "1970-01-01")
    t = out.index[50]
    known = pd.concat([y, x], axis=1).loc[: t].iloc[:-1]
    slope, icept = np.polyfit(known.iloc[:, 1], known.iloc[:, 0], 1)
    assert out.loc[t, "model"] == pytest.approx(icept + slope * x[t])
    assert out.loc[t, "mean"] == pytest.approx(known.iloc[:, 0].mean())
