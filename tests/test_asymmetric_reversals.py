import numpy as np
import pandas as pd
import pytest

from sessions.asymmetric_reversals import data, model

N, T = 260, 900


@pytest.fixture(scope="module")
def panel():
    """Residual shocks reverse: 20% of a positive one the next day, 40% of a negative one."""
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2015-01-01", periods=T)
    names = [f"S{i}" for i in range(N)]
    noise = rng.normal(0, 0.01, (T, N))
    ret = noise.copy()
    ret[1:] -= 0.2 * np.maximum(noise[:-1], 0) + 0.4 * np.minimum(noise[:-1], 0)
    ret, noise = (pd.DataFrame(a, days, names) for a in (ret, noise))
    d = model.Decomposition(noise, noise, ret - noise, pd.Series(0.0, days))
    return ret, d, pd.DataFrame(1.0, days, names)


def test_basis_is_a_partition_of_unity_with_27_functions():
    b = model.spline_basis()
    assert b.shape == (252, 27) and np.allclose(b.sum(axis=1), 1) and np.allclose(b[:5, :5], np.eye(5))


def test_decomposition_orthogonal_and_adds_up():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2020-01-01", periods=80)
    names = [f"S{i}" for i in range(150)]
    ret = pd.DataFrame(rng.normal(0, 0.02, (80, 150)), days, names)
    ends = model.last_days(days)
    chars = {"a": pd.DataFrame(rng.normal(size=(len(ends), 150)), ends, names)}
    members = pd.DataFrame({"ticker": names, "industry": ["x", "y", "z"] * 50, "sector": "s"})
    earnings = pd.DataFrame(False, days, names)
    earnings.iloc[50, 7] = True
    cap = pd.DataFrame(1.0, days, names)
    d = model.decompose(ret, chars, model.industry_dummies(members), cap, earnings)
    assert d.residual[: ends[0]].isna().all().all()
    day = d.residual.iloc[50]
    assert abs(day.groupby(np.array(["x", "y", "z"] * 50)).sum()).max() < 1e-12
    x = model.rank_standardise(chars["a"]).loc[ends[ends < days[50]][-1]]
    assert abs(day @ x) < 1e-12
    assert (d.shock.iloc[49:52, 7] == 0).all() and d.shock.iloc[52, 7] != 0
    pd.testing.assert_frame_equal((d.shock + d.systematic).dropna(), ret.loc[d.shock.dropna().index])


def test_spline_regression_recovers_signed_reversal(panel):
    ret, d, cap = panel
    # The systematic component is a linear function of the lagged shocks here, so leave it out.
    d = model.Decomposition(d.residual, d.shock, d.systematic * 0, d.r2)
    basis = model.spline_basis()
    gamma = model.spline_regressions(d, ret, cap, basis, step=3)
    assert gamma["res_pos"][0].mean() == pytest.approx(-0.2, abs=0.03)
    assert gamma["res_neg"][0].mean() == pytest.approx(-0.4, abs=0.03)
    assert abs(gamma["res_pos"][2].mean()) < 0.03


def test_asres_does_not_use_future_returns(panel):
    ret, d, cap = panel
    full = model.asres(d, ret, cap, burn_in=60, step=5)[0.4]
    cut = full.index[-3]
    changed = ret.copy()
    changed.loc[changed.index > cut] = 0.5
    shock = d.shock.copy()
    shock.loc[shock.index > cut] = 9.0
    other = model.asres(model.Decomposition(shock, shock, changed - shock, d.r2), changed, cap, burn_in=60, step=5)[0.4]
    pd.testing.assert_frame_equal(full.loc[:cut], other.loc[:cut])


def test_month_sums_skip_the_last_day_and_split_by_sign(panel):
    ret, d, _ = panel
    m = model.monthly_measures(d, ret)
    first = m["RES"].index[0]
    days = d.shock.loc[:first].iloc[:-1]
    assert np.allclose(m["RES"].loc[first], days.sum())
    assert np.allclose(m["RES+"] + m["RES-"], m["RES"])
    assert (m["CONC+"] <= 1 + 1e-12).all().all() and (m["CONC-"] >= -1 - 1e-12).all().all()


def test_after_hours_releases_move_to_the_next_session():
    cal = pd.DatetimeIndex(["2024-01-04", "2024-01-05", "2024-01-08"])
    stamps = pd.DatetimeIndex(["2024-01-05 07:00", "2024-01-05 16:05", "2003-01-01 08:00", "2024-01-08 17:00"])
    got = data.reaction_days(stamps.tz_localize("America/New_York"), cal)
    assert list(got) == [cal[1], cal[2]]
