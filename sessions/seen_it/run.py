"""Run the SeenIt tests on public news data and write reports/seen_it.

    python -m sessions.seen_it.run
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from qcore.portfolio import backtest, performance
from qcore.report import MUTED, PALETTE, Report, plt
from qcore.stats import clark_west, ols_hac, oos_r2

from . import data
from .model import (Config, expanding_forecast, seen_it, similarity, smooth, state_vectors,
                    theme_importance)

PAPER_BETA, PAPER_SE = 0.364, 0.364 / 3.42  # Table 2, column 1
HORIZONS = [1, 3, 6, 12, 24, 36]

SPACES = {
    "News counts 1900+": (data.gpr_news, Config(), "1946-01-01"),
    # 33 years of topics leave too little history for a ten-year burn-in.
    "WSJ topics 1984-2017": (data.wsj_topics, Config(min_history=60), "2005-01-01"),
}


def predictive_row(y: pd.Series, x: pd.Series, oos_start: str) -> dict:
    """In-sample slope and out-of-sample skill of ``x`` for next month's ``y``."""
    target = y.shift(-1)
    reg = ols_hac(target, x.rename("x"), lags=3)
    fc = expanding_forecast(target, x, oos_start)
    return {"slope": reg.params["x"], "t": reg.tstats["x"], "effect_1sd": reg.params["x"] * x.std(),
            "R2": reg.r2, "OOS R2": oos_r2(fc["actual"], fc["model"], fc["mean"]),
            "Clark-West t": clark_west(fc["actual"], fc["model"], fc["mean"]), "months": reg.nobs}


def timing(returns: pd.DataFrame, signal: pd.Series, start: str) -> pd.DataFrame:
    """Mean-variance equity weight in [0, 1.5] from recursive forecasts, against the past-mean version."""
    fc = expanding_forecast(returns["mkt"].shift(-1), signal, start)
    var = returns["mkt"].rolling(60).var().reindex(fc.index)
    rf = returns["rf"].reindex(fc.index)
    next_excess = (returns["mkt"] - returns["rf"]).shift(-1).reindex(fc.index)
    out = {}
    for label, forecast in (("SeenIt timing", fc["model"]), ("Past-mean timing", fc["mean"])):
        weight = ((forecast - rf) / (4 * var)).clip(0, 1.5)
        out[label] = backtest(weight.to_frame("mkt"), next_excess.to_frame("mkt"), cost_bps=5)["net"]
    out["Buy and hold"] = next_excess
    return pd.DataFrame(out).dropna()


def run(out: str = "reports/seen_it") -> dict:
    market = data.market_returns()
    outcomes = data.macro_outcomes().reindex(market.index)
    returns, broad, horizon, books, familiarity, themes_table = {}, {}, {}, {}, {}, {}

    for space, (loader, cfg, start) in SPACES.items():
        themes, tone = loader()
        sim = similarity(state_vectors(themes, tone, cfg))
        base = seen_it(sim, market["mkt"], cfg)
        fake = seen_it(sim, market["mkt"], cfg, placebo_shift=12)
        signals = {"SeenItRet": base["mean"], "SeenItRet, 12m average": smooth(base["mean"]),
                   "Placebo (peers a year earlier)": fake["mean"], "SeenItRisk, 12m average": smooth(base["risk"])}
        for name, signal in signals.items():
            returns[(space, name)] = predictive_row(market["mkt"], signal, start)

        novelty = 1 - base["familiarity"]
        inter = pd.DataFrame({"ret": base["mean"], "novelty": novelty, "ret_x_novelty": base["mean"] * novelty})
        reg = ols_hac(market["mkt"].shift(-1), inter, lags=3)
        familiarity[space] = {"SeenItRet": reg.params["ret"], "t": reg.tstats["ret"],
                              "x (1 - familiarity)": reg.params["ret_x_novelty"], "t ": reg.tstats["ret_x_novelty"]}

        std = smooth(base["mean"])
        std = (std - std.mean()) / std.std()
        horizon[space] = {}
        for h in HORIZONS:
            reg = ols_hac(market["mkt"].shift(-h), std.rename("x"), lags=3)
            horizon[space][h] = (reg.params["x"], reg.se["x"])

        for name in outcomes:
            target = outcomes[name]
            signal = seen_it(sim, target, cfg)["mean"]
            row = predictive_row(target, signal, start)
            # Persistent outcomes predict themselves, so ask what similarity adds to the latest value.
            both = pd.DataFrame({"seen_it": signal, "latest": target})
            row["t given latest value"] = ols_hac(target.shift(-1), both, lags=3).tstats["seen_it"]
            broad[(space, name)] = row
        books[space] = timing(market, smooth(base["mean"]), start)
        if themes.shape[1] <= 60:
            themes_table[space] = theme_importance(themes, tone, market["mkt"], cfg)

    ret_table = pd.DataFrame(returns).T
    gpr = "News counts 1900+"
    slope, t = ret_table.loc[(gpr, "SeenItRet"), ["slope", "t"]]
    # Distance from the paper's slope, allowing for sampling error in both estimates.
    gap = (slope - PAPER_BETA) / np.hypot(slope / t, PAPER_SE)
    perf = pd.concat({s: b.apply(performance, periods=12).T for s, b in books.items()})

    rep = Report("Haven't We Seen This Before? SeenIt on public news data", out)
    wsj = ret_table.loc[("WSJ topics 1984-2017", "SeenItRet")]
    rep.text(
        f"**The paper's return predictability does not carry over to these public news proxies.** With news counts since "
        f"1900, the slope of next-month returns on SeenItRet is {slope:.2f} (t = {t:.1f}); the paper reports {PAPER_BETA} "
        f"(t = 3.4) from 160 million articles. The two estimates are {abs(gap):.1f} standard errors apart. With Wall Street "
        f"Journal topics the slope is {wsj['slope']:.2f} (t = {wsj['t']:.1f}): negative, the opposite of the paper's sign, "
        f"on only {wsj['months']:.0f} months.\n\n"
        f"The method is the same but the state spaces are not. The long one has 52 geopolitical themes instead of 162 "
        f"economic ones, and the topical one covers 33 years instead of about 200. So this shows the result depends on "
        f"the text archive; it does not refute the paper. Do not trade either version.")
    rep.table("Predicting next-month US market returns", ret_table, ".3f",
              "Newey-West t-statistics, three lags. `effect_1sd` is the return change per one-standard-deviation signal "
              "move. Out-of-sample R² is against the expanding past mean; Clark-West above 1.645 is significant at 5%.")
    rep.table("Does familiarity help? (paper eq. 7)", pd.DataFrame(familiarity).T, ".2f",
              "The paper predicts a positive first slope and a negative interaction. Both proxies give the opposite signs.")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3), sharey=True)
    for ax, (space, res) in zip(axes, horizon.items()):
        est = np.array(list(res.values())) * 100
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.errorbar(range(len(res)), est[:, 0], yerr=1.96 * est[:, 1], fmt="o", capsize=3)
        ax.set(xticks=range(len(res)), xticklabels=res.keys(), title=space, xlabel="Months ahead")
    axes[0].set_ylabel("% per month, per 1 s.d. of signal")
    fig.tight_layout()
    rep.figure(fig, "horizons", "Slope of future monthly returns on smoothed SeenItRet, with 95% intervals")

    rep.table("Predicting other outcomes with the same operator", pd.DataFrame(broad).T, ".3f",
              "The paper finds these predictable too. The last column adds the outcome's latest value as a control: "
              "a small t-statistic there means similarity adds nothing beyond persistence. Only inflation survives with the "
              "expected sign, and not out of sample. Volatility is significant with the wrong sign.")
    rep.table("Allocation test: mean-variance equity weight, 0 to 1.5x, 5 bps costs", perf, ".3f",
              "Excess returns over T-bills. Risk aversion 4; five-year trailing variance.")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
    for ax, (space, book) in zip(axes, books.items()):
        for i, name in enumerate(book):
            ax.plot((1 + book[name]).cumprod(), color=PALETTE[i], label=name, lw=1.4)
        ax.set(yscale="log", title=space)
    axes[0].set_ylabel("Growth of $1 over T-bills")
    axes[0].legend()
    fig.tight_layout()
    rep.figure(fig, "timing", "Cumulative excess return of the timing strategies")
    for space, imp in themes_table.items():
        rep.table(f"Themes whose removal hurts most: {space}", (1e4 * imp.head(5)).to_frame("R2 loss, basis points"), ".2f",
                  "With no overall predictability to explain, read these as noise.")
    rep.write()
    return {"returns": ret_table, "broad": pd.DataFrame(broad).T, "performance": perf}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="reports/seen_it")
    for table in run(parser.parse_args().out).values():
        print(table.round(3).to_string(), "\n")
