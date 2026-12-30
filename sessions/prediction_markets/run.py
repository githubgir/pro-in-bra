"""Run the prediction-market tests and write reports/prediction_markets.

    python -m sessions.prediction_markets.run
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from qcore.portfolio import backtest, performance
from qcore.report import MUTED, PALETTE, Report, plt
from qcore.stats import ols_hac

from . import data, model

START, ELECTION = pd.Timestamp("2024-01-05"), pd.Timestamp("2024-11-05")
CUTOFFS = {"midnight to midnight": 24, "9am to 9am": 33, "4pm to 4pm": 16}


def slope_row(result: pd.DataFrame, name: str, horizons=("t+1", "t+2", "t+3")) -> dict:
    row = {}
    for h in horizons:
        row |= {h: result.loc[(name, h), "slope"], f"{h} t-stat": result.loc[(name, h), "t"]}
    return row | {"days": result.loc[(name, horizons[0]), "days"]}


def lead_lag(returns: pd.DataFrame, change: pd.Series) -> pd.DataFrame:
    groups = {"All Trump trades": returns.columns,
              "Connected": [c for c in returns if data.ASSETS.category[c] == "Connected"],
              "Not connected": [c for c in returns if data.ASSETS.category[c] != "Connected"]}
    rows = {}
    for label, signal in (("Full sample", change), ("Without election night", change.drop(ELECTION))):
        for group, cols in groups.items():
            rows[(label, group)] = slope_row(model.spillover(returns[cols], signal.rename("dP")), "dP")
    return pd.DataFrame(rows).T


def robustness(returns, placebo, price, days) -> pd.DataFrame:
    rows = {}
    for label, hour in CUTOFFS.items():
        for name, accumulate in ((label, False), (f"{label}, weekends folded in", True)):
            change = model.daily_change(price, days, hour, accumulate).rename("dP")
            for suffix, sample in (("full", change), ("no election night", change.drop(ELECTION))):
                rows.setdefault(name, {}).update(
                    {k + f", {suffix}": v for k, v in slope_row(model.spillover(returns, sample), "dP", ("t+1",)).items()
                     if k != "days"})
    base = model.daily_change(price, days).rename("dP")
    variants = {"from 1 April": (returns, base["2024-04-01":]), "from 21 July": (returns, base["2024-07-21":]),
                "without Phunware": (returns.drop(columns="PHUN", errors="ignore"), base),
                "without Phunware and DJT": (returns.drop(columns=["PHUN", "DJT"], errors="ignore"), base),
                "placebo ETFs": (placebo, base)}
    for name, (rets, change) in variants.items():
        for suffix, sample in (("full", change), ("no election night", change.drop(ELECTION))):
            rows.setdefault(name, {}).update(
                {k + f", {suffix}": v for k, v in slope_row(model.spillover(rets, sample), "dP", ("t+1",)).items()
                 if k != "days"})
    return pd.DataFrame(rows).T


def impact(change: pd.Series, flows: pd.DataFrame) -> pd.DataFrame:
    """Price impact of net flow (paper Table 5) for calendar days before the outcome was known."""
    rows = {}
    for label, y in (("same day", change), ("next day", change.shift(-1))):
        for sample, last in (("full", ELECTION), ("no election night", ELECTION - pd.Timedelta(days=2))):
            reg = ols_hac(y[:last], flows[:last], lags=5)
            rows[(label, sample)] = {f"{c} {k}": getattr(reg, a)[c] for c in flows for k, a in (("slope", "params"), ("t", "tstats"))}
    return pd.DataFrame(rows).T


def run(out: str = "reports/prediction_markets") -> dict:
    trades = data.trades()
    price = model.yes_price(trades)
    raw, placebo = data.asset_returns()
    signed = raw * data.ASSETS.direction[raw.columns]
    days = signed.loc[START:ELECTION].index
    change = model.daily_change(price, days).rename("dP")
    after = signed.loc[START:]                     # keeps the days after the last signal for t+1..t+3

    table2 = lead_lag(after, change)
    robust = robustness(after, placebo.loc[START:], price, days)
    lagged = pd.concat([signed.mean(axis=1).shift(1).rename("r1"), signed.mean(axis=1).shift(2).rename("r2")], axis=1)
    reverse = {}
    for label, y in (("full", change), ("no election night", change.drop(ELECTION))):
        reg = ols_hac(y, lagged.reindex(y.index), lags=5)
        reverse[label] = {"yesterday's return": reg.params["r1"], "t": reg.tstats["r1"],
                          "two days ago": reg.params["r2"], "t ": reg.tstats["r2"]}

    # Strategy: signal at the end of day t, held over day t+1.
    position = model.rank_signal(model.daily_change(price, days, accumulate=True))
    hold = pd.DataFrame(np.tile(data.ASSETS.direction[raw.columns] / raw.shape[1], (len(days), 1)), days, raw.columns)
    weights = hold.mul(position, axis=0)
    window = slice("2024-04-01", ELECTION)
    books = {}
    for label, frame in (("Polymarket signal", weights), ("Always long Trump trades", hold)):
        for bps in (0, 5):
            res = backtest(frame.shift(1).loc[window], raw.loc[window], cost_bps=bps)
            books[f"{label}, {bps} bps"] = res["net"]
    fewer = [c for c in raw if c != "PHUN"]
    scale = raw.shape[1] / len(fewer)
    books["Polymarket signal without Phunware, 5 bps"] = backtest(scale * weights[fewer].shift(1).loc[window], raw[fewer].loc[window], cost_bps=5)["net"]
    books = pd.DataFrame(books)
    perf = books.apply(performance, periods=252).T
    by_category = {}
    for cat, cols in data.ASSETS.loc[raw.columns].groupby("category").groups.items():
        pnl = (position.shift(1) * signed[cols].mean(axis=1)).loc[window]
        by_category[cat] = performance(pnl, 252)
    by_category = pd.DataFrame(by_category).T

    orders = trades[(trades["outcome"].astype(str) == "Yes")
                    & (trades["time"] < (ELECTION + pd.Timedelta(days=1)).tz_localize(data.TZ))].reset_index(drop=True)
    outcome = model.post_trade_return(orders, price)
    wallets = model.classify(orders, outcome)
    informed = model.label(orders, wallets)
    live = model.realtime_label(orders, outcome)
    dollars = orders["size"] * orders["price"]
    calendar = pd.date_range(START, ELECTION)
    daily = model.daily_change(price, calendar)
    flows, live_flows = model.net_flow(orders, informed), model.net_flow(orders, live)
    impacts = pd.concat({"hindsight labels": impact(daily, flows.reindex(calendar, fill_value=0.0)),
                         "live labels, from April": impact(daily["2024-04-01":], live_flows["2024-04-01":])})
    parts, shares = model.attributed_change(orders, informed, price)
    parts = parts.reindex(days, fill_value=0.0)
    split = {}
    for label, sample in (("full", parts), ("no election night", parts.drop(ELECTION))):
        res = model.spillover(after, sample)
        for who in parts:
            split[(label, who)] = slope_row(res, who, ("t+1", "t+2", "t+3", "t+1 to t+3"))
    split = pd.DataFrame(split).T

    full, trimmed = table2.loc[("Full sample", "All Trump trades")], table2.loc[("Without election night", "All Trump trades")]
    next_day = signed.loc[ELECTION + pd.offsets.BDay(1)].mean()
    rep = Report("Learning from Prediction Markets: Polymarket and the Trump trades", out)
    kept = robust.loc["without Phunware"]
    rep.text(
        f"**The headline replicates.** A one-point rise in Trump's Polymarket price is followed by {full['t+1'] * 100:.1f} bp of next-day return on "
        f"the Trump trades (t = {full['t+1 t-stat']:.1f}); the paper reports 13.1 bp (t = 14.6). There is no sign that the assets lead Polymarket.")
    rep.text(
        f"**The evidence is much thinner than that t-statistic suggests.** Two things carry it:\n\n"
        f"- *Election night.* On 5 November the price rose {change[ELECTION] * 100:.0f} points as votes were counted, and the Trump trades returned "
        f"{next_day:.1%} the next day. No other trading day moved more than {change.drop(ELECTION).abs().max() * 100:.0f} points. Without that signal the "
        f"slope is similar, {trimmed['t+1'] * 100:.1f} bp, but its t-statistic falls to {trimmed['t+1 t-stat']:.1f}. The paper notes the jump in its "
        f"appendix (Table A.9) and keeps it in the headline estimate. That reaction is the result becoming known while US stocks were closed, "
        f"not stocks learning from a prediction market during the campaign.\n"
        f"- *One microcap.* Drop Phunware as well and the slope is {kept['t+1, no election night'] * 100:.1f} bp (t = {kept['t+1 t-stat, no election night']:.1f}). "
        f"Yahoo shows it up {raw['PHUN'].loc['2024-01-16']:.0%} on 16 January 2024 and down {-raw['PHUN'].loc['2024-01-17']:.0%} the next day; "
        f"I could not check that price against a second source.")
    note = "Pooled regressions of signed log returns on the change in Trump's price. Driscoll-Kraay t-statistics, five lags. "
    rep.table("Next-day returns on Polymarket price changes (paper Table 2)", table2, ".3f",
              note + "Paper, full sample: 0.131 at t+1 for all assets, 0.418 connected, 0.104 not connected; "
              "-0.235 at t+2 for connected.")

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    xy = pd.DataFrame({"x": change * 100, "y": signed.mean(axis=1).shift(-1).reindex(days) * 100}).dropna()
    rest, last = xy.drop(ELECTION), xy.loc[ELECTION]
    ax.scatter(rest.x, rest.y, s=14, color=PALETTE[0], alpha=0.6, label="Every other day")
    ax.scatter([last.x], [last.y], s=45, color=PALETTE[1], label="Election night")
    for frame, color, end in ((xy, PALETTE[1], xy.x.max()), (rest, PALETTE[0], rest.x.max())):
        b, a = np.polyfit(frame.x, frame.y, 1)
        grid = np.array([frame.x.min(), end])
        ax.plot(grid, a + b * grid, color=color, lw=1.5)
    ax.set(xlabel="Change in Trump's Polymarket price, points", ylabel="Next-day Trump-trade return, %",
           title="Same slope, but one observation supplies the precision")
    ax.legend(loc="upper left")
    rep.figure(fig, "one_night", "Next-day Trump-trade return against the Polymarket change, with and without election night")

    rep.table("Other windows, samples and the placebo: slope at t+1", robust, ".3f",
              "'Weekends folded in' uses the whole move since the previous trading day. Placebo ETFs: XLU, XLP, VNQ, MUB, USMV.")
    rep.table("Do the Trump trades lead Polymarket instead?", pd.DataFrame(reverse).T, ".3f",
              "Polymarket change on the two previous days' average Trump-trade return.")
    rep.table("Trading strategy, 1 April to 5 November 2024", perf, ".3f",
              "Five-day EMA of price changes, 60-day percentile rank, scaled to [-1, 1], traded one day later, equal weights. "
              "The paper reports a Sharpe ratio of 1.95, 18.9% annualised return, 9.7% volatility and a 4.6% drawdown "
              "before costs. This window is before election night, but it is only 150 days, so the Sharpe ratio's standard error is about 1.3. The connected stocks earn most of the return.")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for i, name in enumerate(["Polymarket signal, 5 bps", "Always long Trump trades, 5 bps"]):
        ax.plot(((1 + books[name]).cumprod() - 1) * 100, color=PALETTE[i], label=name)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set(ylabel="Cumulative return, %")
    ax.legend()
    rep.figure(fig, "strategy", "Cumulative return of the Polymarket strategy after costs")
    rep.table("The same signal by asset category, before costs", by_category, ".3f")

    counts = pd.DataFrame({
        "hindsight": {"informed buyers": len(wallets["BUY"]), "informed sellers": len(wallets["SELL"]),
                      "share of dollar volume": f"{dollars[informed].sum() / dollars.sum():.1%}"},
        "live": {"informed buyers": orders.loc[live & (orders.side == "BUY"), "wallet"].nunique(),
                 "informed sellers": orders.loc[live & (orders.side == "SELL"), "wallet"].nunique(),
                 "share of dollar volume": f"{dollars[live].sum() / dollars.sum():.1%}"},
        "paper": {"informed buyers": 529, "informed sellers": 3019, "share of dollar volume": "about 14% per side"}})
    rep.table("Informed wallets", counts, ".0f",
              "Informed: at least 20 market orders on a side, above-median volume, and size-weighted 24 to 48 hour returns 200 bp "
              "above that side's average. *Hindsight* labels use returns after the trade, as the paper does. *Live* labels use only "
              "outcomes already known at the start of each week.")
    rep.table("Price impact of net flow, per million contracts (paper Table 5)", impacts, ".3f",
              "Newey-West, five lags. The paper reports 1.006 informed and 0.257 uninformed on the day, then 0.733 and -0.203 the next day. "
              "Hindsight labels pick wallets because the price later moved their way, so their next-day effect is partly built in; "
              "live labels remove that. The paper's units do not appear to match its description, so compare signs and t-statistics, not sizes.")
    rep.table("Spillover from informed and uninformed price moves (paper Table 6)", split, ".3f",
              f"Ten-minute moves attributed to the only trader type on the right side: {shares['informed only']:.0%} informed, "
              f"{shares['uninformed only']:.0%} uninformed, {shares['both']:.0%} both and {shares['neither']:.0%} neither (the last two dropped). "
              "The paper reports 0.196 informed and 0.074 uninformed at t+1; 0.274 and 0.076 over three days.")
    rep.write()
    return {"table2": table2, "robustness": robust, "reverse": pd.DataFrame(reverse).T, "performance": perf,
            "category": by_category, "wallets": counts, "impact": impacts, "split": split}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="reports/prediction_markets")
    for table in run(parser.parse_args().out).values():
        print(table.round(3).to_string(), "\n")
