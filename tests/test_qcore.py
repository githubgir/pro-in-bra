import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from qcore import portfolio, stats


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_hac_matches_statsmodels(rng):
    x = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    y = 0.5 * x["a"] + pd.Series(rng.normal(size=300)).rolling(3, min_periods=1).mean()
    ours = stats.ols_hac(y, x, lags=4)
    ref = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": False})
    np.testing.assert_allclose(ours.params, ref.params)
    np.testing.assert_allclose(ours.se, ref.bse)
    assert ours.r2 == pytest.approx(ref.rsquared)


def test_driscoll_kraay_matches_statsmodels(rng):
    t = np.repeat(np.arange(80), 12)
    common = rng.normal(size=80)[t]
    x = pd.Series(rng.normal(size=80)[t], name="x")
    y = pd.Series(0.3 * x + common + rng.normal(size=len(t)))
    ours = stats.ols_driscoll_kraay(y, x, pd.Series(t), lags=3)
    ref = sm.OLS(y, sm.add_constant(x)).fit(
        cov_type="hac-groupsum", cov_kwds={"time": t, "maxlags": 3, "use_correction": False})
    np.testing.assert_allclose(ours.se, ref.bse)
    naive = sm.OLS(y, sm.add_constant(x)).fit().bse["x"]
    assert ours.se["x"] > 1.5 * naive


def test_fama_macbeth_recovers_slopes(rng):
    idx = pd.MultiIndex.from_product([range(60), range(100)])
    p = pd.DataFrame({"a": rng.normal(size=6000), "b": rng.normal(size=6000), "w": 1.0}, index=idx)
    p["y"] = 0.2 * p["a"] - 0.1 * p["b"] + rng.normal(size=6000)
    summary, slopes = stats.fama_macbeth(p, "y", ["a", "b"], "w")
    assert summary.loc["a", "coef"] == pytest.approx(0.2, abs=0.04)
    assert summary.loc["b", "tstat"] < -3
    assert len(slopes) == 60


def test_oos_r2_sign():
    a = pd.Series([1.0, -1, 1, -1])
    assert stats.oos_r2(a, a, a * 0) == 1
    assert stats.oos_r2(a, -a, a * 0) < 0


def test_quantile_weights_and_backtest_costs():
    sig = pd.DataFrame([np.arange(10.0)] * 2)
    w = portfolio.quantile_weights(sig, 0.2)
    assert w.iloc[0, 9] == w.iloc[0, 8] == 0.5 and w.iloc[0, 0] == -0.5
    assert w.iloc[0].sum() == pytest.approx(0)
    flat = pd.DataFrame(0.0, index=sig.index, columns=sig.columns)
    bt = portfolio.backtest(w, flat, cost_bps=10)
    assert bt["turnover"].tolist() == pytest.approx([2.0, 0.0])
    assert bt["net"].iloc[0] == pytest.approx(-0.002)


def test_drawdown_counts_loss_from_inception():
    assert portfolio.drawdown(pd.Series([-0.1, 0.05])).min() == pytest.approx(-0.1)


def test_vol_target_uses_only_past_returns(rng):
    r = pd.Series(rng.normal(0, 0.01, 200))
    base = portfolio.vol_target(r, pd.Series(1.0, r.index), 0.1, 252, 20)
    shocked = r.copy()
    shocked.iloc[150] = 0.5
    after = portfolio.vol_target(shocked, pd.Series(1.0, r.index), 0.1, 252, 20)
    pd.testing.assert_series_equal(base.iloc[:151], after.iloc[:151])
    assert after.iloc[151] < base.iloc[151]


def test_report_tables_format_counts_and_nested_labels(tmp_path):
    from qcore.report import Report
    index = pd.MultiIndex.from_tuples([("A", "x"), ("A", "y")])
    report = Report("T", tmp_path)
    report.table("H", pd.DataFrame({"months": [1288.0, 235.0], "slope": [0.1234, np.nan]}, index=index), ".2f")
    body = report.write().read_text()
    assert "A: x" in body and "1,288 " in body and "0.12" in body and "nan" not in body
