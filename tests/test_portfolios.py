import numpy as np
import pandas as pd
import pytest

from mlfactor.characteristics import ALL_CHARS, feature_set, nonsparse_known
from mlfactor.costs import knn_impute
from mlfactor.data import rank_scale
from mlfactor.portfolios import LegState, backtest, select_leg


def _month(n=50, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"pred": rng.normal(0, 0.01, n), "cost": rng.uniform(0.001, 0.01, n),
                         "ret": rng.normal(0, 0.05, n)}, index=pd.Index(range(n), name="permno"))


def test_figure3_swap_gain():
    # Figure 3 of the paper: E[rj]=2%, E[ri]=1%, ci=cj=0.2%, wi=15%, N=10 -> gain = 0.06%
    N, Ej, Ei, c, wi = 10, 0.02, 0.01, 0.002, 0.15
    jscore = (Ej - c) / N
    iscore = Ei / N + c * (wi - abs(1 / N - wi))
    assert jscore - iscore == pytest.approx(0.0006)


@pytest.mark.parametrize("sign", [1, -1])
def test_zero_cost_equals_top_n(sign):
    m = _month()
    prev = LegState(pd.Series(0.2, index=[0, 1, 2, 3, 4]), pd.Series(0.01, index=[0, 1, 2, 3, 4]))
    held = select_leg(m, prev, 5, sign, cost_aware=False)
    expect = (sign * m["pred"]).nlargest(5).index
    assert set(held) == set(expect)


def test_cost_aware_keeps_incumbents_when_costly():
    m = _month()
    m["cost"] = 1.0                          # prohibitive costs -> never trade
    inc = m.index[:5]
    prev = LegState(pd.Series(0.2, index=inc), pd.Series(1.0, index=inc))
    assert set(select_leg(m, prev, 5, 1, cost_aware=True)) == set(inc)


def test_cost_aware_lowers_turnover():
    rng = np.random.default_rng(1)
    frames = []
    for t in range(24):
        d = pd.DataFrame({"permno": range(300), "mi": t, "pred": rng.normal(0, 0.01, 300),
                          "ret": rng.normal(0, 0.05, 300), "cost": rng.uniform(0.001, 0.02, 300)})
        frames.append(d)
    df = pd.concat(frames)
    a = backtest(df, cost_aware=False)
    b = backtest(df, cost_aware=True)
    assert b["turnover"].mean() < a["turnover"].mean()
    assert b["ls_cost"].mean() < a["ls_cost"].mean()
    assert (a["n_leg"] == 30).all()


def test_rank_scale_bounds():
    df = pd.DataFrame({"mi": [0] * 5 + [1] * 3, "x": [5, 1, np.nan, 3, 2, 1, 1, 9]})
    r = rank_scale(df, ["x"])["x"]
    assert r.min() == -1 and r.max() == 1 and np.isnan(r.iloc[2])


def test_knn_impute_fills():
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(100, 3))
    s = np.abs(rng.normal(0.01, 0.002, 100))
    s[:10] = np.nan
    out = knn_impute(s, feats, feats[:, 0], k=20)
    assert not np.isnan(out).any()


def test_publication_schedule():
    assert feature_set("sparse", False, 1993) == ["beta", "mvel1", "bm"]
    assert "mom12m" in feature_set("sparse", False, 1997)
    assert "operprof" in feature_set("sparse", False, 2015)
    assert "operprof" not in nonsparse_known(2015) and "operprof" in nonsparse_known(2016)
    assert len(feature_set("nonsparse", True, 1993)) == len(ALL_CHARS) == 94


def test_ridge_matches_sklearn():
    from sklearn.linear_model import Ridge

    from mlfactor.models import fit_ridge
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 4)).astype(np.float32)
    y = (X @ np.array([1.0, -2.0, 0.5, 0.0]) + rng.normal(size=5000)).astype(np.float32)
    m = fit_ridge(X, y, X[:500], y[:500], [3.0], chunk=777)
    r = Ridge(alpha=3.0).fit(X.astype(float), y)
    assert np.allclose(m.coef, r.coef_, atol=1e-4)
