import numpy as np
import pandas as pd
import pytest

from indexrecon import eventstudy as es, frontrun as fr, impact, passive as pv
from indexrecon.config import Config
from indexrecon.panel import build_panel, net_demand
from indexrecon.realdata import announce_from_url, parse_ndx
from indexrecon.schema import Dataset, load_dir, save_dir
from indexrecon.synthetic import SynthParams, generate
from indexrecon.tcost import SqrtCost

CFG = Config(n_boot=50)


@pytest.fixture(scope="module")
def ds():
    return generate(SynthParams(n_stocks=500, years=6, n_large=100, n_small=250, n_tech=40))


@pytest.fixture(scope="module")
def panel(ds):
    return build_panel(ds, CFG)


def toy(ar=None, n=2, T=400, a=300, e=305):
    """Hand-checkable market: stock X joins at weight 10%, stock Y leaves at 5%."""
    dates = pd.bdate_range("2020-01-01", periods=T)
    ids = ["X", "Y"]
    rng = np.random.default_rng(0)
    ret = pd.DataFrame(0.01 * rng.choice([-1, 1], (T, 2)), dates, ids)
    if ar is not None:
        ret.iloc[a + 1:] = 0.0
        for (d, s), v in ar.items():
            ret.at[dates[d], s] = v
    one = pd.DataFrame(1.0, dates, ids)
    ev = pd.DataFrame(dict(event_id=["E"], index_id=["I"], announce_date=[dates[a]], trade_date=[dates[e]]))
    w = pd.DataFrame(dict(event_id="E", stock_id=ids, w_before=[0, .05], w_after=[.10, 0]))
    aum = pd.DataFrame(dict(index_id="I", date=[dates[0], dates[e]], passive_aum=[1000.0, 9999.0]))
    fr_ = pd.DataFrame({"MKT": np.zeros(T)}, dates)
    return Dataset("toy", ret, one * 10, one * 1e6, ev, w, aum, factor_returns=fr_), a, e


def test_net_demand_uses_aum_known_at_announcement():
    d, *_ = toy()
    q = net_demand(d, CFG).set_index("stock_id")
    assert q.Q["X"] == pytest.approx(100) and q.Q["Y"] == pytest.approx(-50)   # not the later 9999
    assert q.group.to_dict() == {"X": "add", "Y": "delete"}


def test_migration_is_netted():
    d, a, e = toy()
    d.events = pd.concat([d.events, d.events.assign(event_id="F", index_id="J")], ignore_index=True)
    d.weights = pd.DataFrame(dict(event_id=["E", "F"], stock_id="X", w_before=[.10, 0], w_after=[0, .04]))
    d.aum = pd.concat([d.aum, d.aum.assign(index_id="J", passive_aum=2000.0)], ignore_index=True)
    q = net_demand(d, CFG).iloc[0]
    assert q.Q == pytest.approx(-100 + 80) and q.gross == pytest.approx(180) and q.group == "migration_sell"


def test_windows_and_passive_cost_by_hand():
    a, e = 300, 305
    d, *_ = toy({(a + 1, "X"): .04, (e, "X"): .06, (e + 1, "X"): -.02, (a + 2, "Y"): -.05})
    p = build_panel(d, CFG, "raw")
    W = es.windows(CFG)
    i = p.ev.stock_id.eq("X").to_numpy()
    assert p.car(*W["announce"])[i][0] == pytest.approx(.04)
    assert p.car(*W["drift"])[i][0] == pytest.approx(.06)
    assert p.car(*W["run_up"])[i][0] == pytest.approx(.10)
    assert p.car(*W["reversal"])[i][0] == pytest.approx(-.02)
    c = pv.index_cost(d, p, CFG).iloc[0]
    assert c.run_up == pytest.approx(100 * (1 - 1 / 1.10) + -50 * (1 - 1 / .95))
    assert c.reversal == pytest.approx(100 * .02)


def test_demand_restated_at_announcement_price():
    a, e = 300, 305
    d, *_ = toy({(a + 1, "X"): .25})
    p = build_panel(d, CFG, "raw")
    assert p.ev.set_index("stock_id").Q["X"] == pytest.approx(100 / 1.25)


def test_no_lookahead_in_characteristics_and_forecasts(ds):
    """Scrambling everything after a trade's entry must not change its size."""
    cut = ds.events.announce_date.sort_values().iloc[-4]
    k = ds.dates.get_loc(cut) + 2                       # after entry at A+1
    alt = Dataset(**{f: getattr(ds, f) for f in ds.__dataclass_fields__})
    alt.dollar_volume = ds.dollar_volume.copy()
    alt.dollar_volume.iloc[k:] *= 7
    p0, p1 = build_panel(ds, CFG), build_panel(alt, CFG)
    m = (p0.ev.announce_date <= cut).to_numpy()
    for c in ("sigma", "adv", "mcap", "mom", "x"):
        np.testing.assert_allclose(p0.ev[c][m], p1.ev[c][m])
    r0 = fr.backtest(ds, p0, CFG, "announce")["trades"]
    p2 = build_panel(ds, CFG)
    j = (p2.ev.announce_date >= cut).to_numpy()
    p2.ar[j] = np.where(np.arange(p2.ar.shape[1]) > p2.pre + 1, -9 * p2.ar[j], p2.ar[j])
    r1 = fr.backtest(ds, p2, CFG, "announce")["trades"]
    m = (r0.announce_date <= cut).to_numpy()
    np.testing.assert_allclose(r0.notional[m], r1.notional[m])


def test_missing_post_event_data_is_nan_not_zero():
    d, a, e = toy(T=310)
    p = build_panel(d, CFG, "raw")
    assert np.isnan(p.car(*es.windows(CFG)["reversal"])).all()
    s = pv.cost_summary(pv.index_cost(d, p, CFG)).set_index("measure")
    assert s.events["reversal"] == 0 and np.isnan(s.bps_per_year["reversal"])


def test_estimator_recovers_injected_impact(ds, panel):
    core = panel.subset(panel.ev.group != "reweight")
    f = impact.fit(core, CFG).set_index("window").loc["run_up"]
    assert abs(f.k - f.true) < 3 * f.se and f.t > 2


def test_cluster_ols_point_estimate_and_exact_fit():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((200, 2)); g = np.repeat(np.arange(20), 10)
    y = X @ [1.5, -2] + rng.standard_normal(200)
    b, se = impact.cluster_ols(y, X, g)
    np.testing.assert_allclose(b, np.linalg.lstsq(X, y, rcond=None)[0])
    assert ((se > .04) & (se < .15)).all()               # iid case: about 1/sqrt(200)
    assert impact.cluster_ols(X @ [1., 2.], X, g)[1].max() < 1e-10


def test_position_limits_and_pnl_identity(ds, panel):
    cfg = Config(nav=1e9)
    for name in ("anticipate", "announce", "reversal"):
        r = fr.backtest(ds, panel, cfg, name)
        t = r["trades"]
        assert (t.notional <= cfg.max_participation * t.adv * cfg.leg_days * (1 + 1e-9)).all()
        assert (t.notional <= cfg.max_name * cfg.nav * (1 + 1e-9)).all()
        assert (t.groupby("cluster").notional.sum() <= cfg.max_gross * cfg.nav * (1 + 1e-9)).all()
        assert r["pnl"].sum() == pytest.approx(t.net_pnl.sum(), abs=1)


def test_custom_cost_model_is_used(ds, panel):
    class Free(SqrtCost):
        def cost_frac(self, n, *a, **k):
            return np.zeros_like(n)
    free = fr.backtest(ds, panel, CFG, "announce", Free())["trades"]
    std = fr.backtest(ds, panel, CFG, "announce")["trades"]
    assert free.notional.sum() > std.notional.sum()


def test_schedules_sum_to_one(panel):
    for nm in pv.SCHEDULES:
        np.testing.assert_allclose(pv.schedule_matrix(panel, nm).sum(1), 1)


def test_disk_round_trip(tmp_path):
    d = generate(SynthParams(n_stocks=120, years=3, n_large=30, n_small=60, n_tech=10))
    save_dir(d, tmp_path)
    b = load_dir(tmp_path)
    x, y = build_panel(d, CFG), build_panel(b, CFG)
    np.testing.assert_allclose(x.ar, y.ar, atol=1e-6)
    np.testing.assert_allclose(x.ev.Q, y.ev.Q, rtol=1e-6)


def test_validation_rejects_bad_events():
    d, *_ = toy()
    d.events["trade_date"] = d.events.announce_date
    with pytest.raises(ValueError, match="precede"):
        d.validate()


def test_source_parsers():
    assert announce_from_url("https://x/announcements/20240301-1470541/a.pdf") == pd.Timestamp("2024-03-01")
    assert announce_from_url("https://press.spglobal.com/2026-12-04-X") == pd.Timestamp("2026-12-04")
    assert pd.isna(announce_from_url("https://example.com"))
    txt = ('{| id="changes"\n! h\n|-\n|December 23, 2024\n|PLTR\n|[[Palantir Technologies]]\n|ILMN\n|[[Illumina, Inc.|Illumina]]\n'
           '|Annual index reconstitution.<ref name="a">x</ref>\n|-\n|May 1, 2024\n|AAA\n|A\n|BBB\n|B\n|Acquired\n|}')
    r = parse_ndx(txt)
    assert r.ticker.tolist() == ["PLTR", "ILMN"] and (r.date == "2024-12-23").all()


def test_one_training_date_is_never_enough(ds, panel):
    r = fr.backtest(ds, panel, Config(min_train_clusters=1), "announce")["trades"]
    first_two = np.sort(r.cluster.unique())[:2]
    assert (r.notional[r.cluster.isin(first_two)] == 0).all()
