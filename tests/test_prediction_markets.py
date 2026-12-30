import numpy as np
import pandas as pd
import pytest

from sessions.prediction_markets import model

TZ = "America/New_York"


def orders(rows):
    frame = pd.DataFrame(rows, columns=["time", "wallet", "side", "size", "price"])
    frame["time"] = pd.to_datetime(frame["time"]).dt.tz_localize(TZ)
    return frame.assign(outcome="Yes")


def test_daily_change_uses_only_prices_before_the_cutoff_across_dst():
    price = pd.Series([0.40, 0.50, 0.60], pd.DatetimeIndex(
        ["2024-03-08 12:00", "2024-03-10 23:59", "2024-03-11 00:01"]).tz_localize(TZ))
    days = pd.DatetimeIndex(["2024-03-08", "2024-03-11"])
    midnight = model.daily_change(price, days)
    assert np.isnan(midnight.iloc[0]) and midnight.iloc[1] == pytest.approx(0.10)
    whole_gap = model.daily_change(price, days, accumulate=True)
    assert whole_gap.iloc[1] == pytest.approx(0.20)
    # 24 hours to midnight on Friday leaves out Sunday night's trade.
    assert model.price_at(price, pd.DatetimeIndex(["2024-03-11"]).tz_localize(TZ))[0] == 0.50


def test_no_token_trades_are_flipped():
    t = orders([("2024-05-01", "a", "BUY", 1, 0.3)]).assign(outcome="No")
    assert model.yes_price(t).iloc[0] == pytest.approx(0.7)


def test_spillover_recovers_next_day_effect():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2024-01-01", periods=600)
    signal = pd.Series(rng.normal(0, 0.02, 600), days, name="dP")
    noise = rng.normal(0, 0.005, (600, 8))
    returns = pd.DataFrame(np.expm1(0.2 * signal.shift(1).fillna(0).to_numpy()[:, None] + noise), days)
    out = model.spillover(returns, signal)
    assert out.loc[("dP", "t+1"), "slope"] == pytest.approx(0.2, abs=0.02)
    assert abs(out.loc[("dP", "t+2"), "t"]) < 3


def test_rank_signal_is_bounded_and_monotone():
    change = pd.Series(np.linspace(-1, 1, 100))
    s = model.rank_signal(change)
    assert s.dropna().eq(1).all() and model.rank_signal(-change).dropna().eq(-1).all()


@pytest.fixture
def market():
    """A price that rises 1% a day; `skilled` buys before jumps, `lucky` too rarely, `crowd` at random."""
    rng = np.random.default_rng(1)
    hours = pd.date_range("2024-05-01", periods=24 * 120, freq="h", tz=TZ)
    steps = np.zeros(len(hours))
    jumps = np.arange(100, len(hours) - 100, 90)
    steps[jumps] = 0.05 * np.where(np.arange(len(jumps)) % 2, 1, -1)
    price = pd.Series(0.5 + steps.cumsum(), hours)
    ups = [j for j in jumps if steps[j] > 0]
    rows = [(hours[j - 5], "skilled", "BUY", 300.0, price.iloc[j - 6]) for j in ups for _ in range(2)]
    rows += [(hours[ups[0] - 5], "lucky", "BUY", 5000.0, price.iloc[ups[0] - 6])]
    for i in rng.integers(1, len(hours) - 60, 4000):
        rows.append((hours[i], f"crowd{i % 50}", "BUY" if i % 2 else "SELL", 50.0, price.iloc[i - 1]))
    frame = pd.DataFrame(rows, columns=["time", "wallet", "side", "size", "price"]).sort_values("time")
    return frame.reset_index(drop=True), price


def test_classifier_finds_skill_and_requires_activity(market):
    frame, price = market
    informed = model.classify(frame, model.post_trade_return(frame, price))
    assert "skilled" in informed["BUY"] and "lucky" not in informed["BUY"]


def test_realtime_labels_do_not_depend_on_the_future(market):
    frame, price = market
    cut = pd.Timestamp("2024-07-15", tz=TZ)
    full = model.realtime_label(frame, model.post_trade_return(frame, price), first="2024-06-03")
    early = frame[frame["time"] < cut]
    early_out = model.post_trade_return(early, price[price.index < cut])
    known = model.realtime_label(early, early_out, first="2024-06-03")
    assert full[known.index].equals(known) and known.any()


def test_attribution_sends_moves_to_the_only_agreeing_side():
    t = orders([("2024-05-01 10:01", "i", "BUY", 10, 0.51), ("2024-05-01 10:02", "u", "SELL", 5, 0.52),
                ("2024-05-01 10:11", "u", "BUY", 5, 0.55), ("2024-05-01 10:21", "i", "BUY", 5, 0.57),
                ("2024-05-01 10:22", "u", "BUY", 5, 0.58)])
    price = pd.concat([pd.Series([0.50], pd.DatetimeIndex(["2024-05-01 09:00"]).tz_localize(TZ)), model.yes_price(t)])
    daily, shares = model.attributed_change(t, t["wallet"] == "i", price)
    assert daily["informed"].iloc[0] == pytest.approx(0.02) and daily["uninformed"].iloc[0] == pytest.approx(0.03)
    assert shares["both"] == pytest.approx(1 / 3)
