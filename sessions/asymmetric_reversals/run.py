"""Run the asymmetric-reversal tests on S&P 500 stocks and write reports/asymmetric_reversals.

    python -m sessions.asymmetric_reversals.run
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from qcore.data import ken_french
from qcore.portfolio import backtest, factor_alpha, performance, quantile_weights
from qcore.report import MUTED, PALETTE, Report, plt
from qcore.stats import fama_macbeth, nw_mean

from . import data, model

CONTROLS = ["beta", "size_proxy", "mom_12_2"]
PAPER_FACTORS = {"STREV": (0.26, 0.22), "RES": (1.07, 2.12), "ASRES": (1.18, 2.55),
                 "ASRES, first 21 lags": (np.nan, np.nan)}


def monthly_factors() -> pd.DataFrame:
    five = ken_french("F-F_Research_Data_5_Factors_2x3")
    out = five.join(ken_french("F-F_Momentum_Factor")).rename(columns=str.strip).drop(columns="RF")
    out.index = out.index.to_period("M")
    return out.dropna()


def sort_table(measures: dict, fwd: pd.DataFrame, cap: pd.DataFrame) -> pd.DataFrame:
    """Next-month return of quintiles sorted on RES and on SYS (paper Table 1), % per month."""
    rows = {}
    for name in ("RES", "SYS", "RET"):
        signal = measures[name]
        bucket = np.ceil(signal.rank(axis=1, pct=True) * 5)
        for label, w in (("value-weighted", cap.loc[signal.index]), ("equal-weighted", cap.loc[signal.index] * 0 + 1)):
            legs = {}
            for q in range(1, 6):
                held = w.where((bucket == q) & fwd.notna())
                legs[f"Q{q}"] = (held * fwd).sum(axis=1, min_count=1) / held.sum(axis=1)
            legs = pd.DataFrame(legs).dropna()
            spread = legs["Q5"] - legs["Q1"]
            rows[(name, label)] = {**(100 * legs.mean()), "High-low": 100 * spread.mean(), "t": nw_mean(spread)[1]}
    return pd.DataFrame(rows).T


def signed_regressions(measures: dict, chars: dict, fwd: pd.DataFrame, cap: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """IVOL on signed residuals (eq. 15) and return forecasts (paper Table 2)."""
    index = measures["RES"].index
    columns = {k: measures[k] for k in ("IVOL", "RES+", "RES-", "CONC+", "CONC-")}
    columns |= {k: chars[k].reindex(index) for k in CONTROLS}
    columns |= {"fwd": fwd, "cap": cap.loc[index].clip(upper=cap.loc[index].quantile(0.8, axis=1), axis=0)}
    panel = pd.DataFrame({k: v.stack() for k, v in columns.items()})
    link, _ = fama_macbeth(panel, "IVOL", ["RES+", "RES-"], "cap")
    specs = {"(1) IVOL": ["IVOL"], "(2) RES+": ["RES+"], "(3) RES-": ["RES-"], "(4) Both": ["RES+", "RES-"],
             "(5) IVOL, RES+": ["IVOL", "RES+"], "(6) IVOL, RES-": ["IVOL", "RES-"],
             "(7) All": ["IVOL", "RES+", "RES-"], "(8) Concentration": ["RES+", "RES-", "CONC+", "CONC-"]}
    rows, gap = {}, {}
    for label, xs in specs.items():
        summary, slopes = fama_macbeth(panel, "fwd", xs + CONTROLS, "cap")
        rows[label] = {k: v for x in xs for k, v in ((x, summary.loc[x, "coef"]), (f"t({x})", summary.loc[x, "tstat"]))}
        if label == "(4) Both":
            mean, t = nw_mean(slopes["RES+"] - slopes["RES-"])
            gap = pd.Series({"difference": mean, "t": t})
    order = [c for x in ("IVOL", "RES+", "RES-", "CONC+", "CONC-") for c in (x, f"t({x})")]
    return link, pd.DataFrame(rows).T[order], gap


def factor_returns(signals: dict[str, pd.DataFrame], fwd: pd.DataFrame, cap: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Long-short quintile portfolios on the same months and stocks."""
    common = signals["ASRES"].index[:-1]
    out = {}
    for name, signal in signals.items():
        signal = signal.reindex(common).where(signals["ASRES"].reindex(common).notna() & fwd.reindex(common).notna())
        weight = cap.loc[common].clip(upper=cap.loc[common].quantile(0.8, axis=1), axis=0)
        out[name] = backtest(quantile_weights(signal, 0.2, weight), fwd.loc[common])
    return out


def run(out: str = "reports/asymmetric_reversals") -> dict:
    raw = data.load()
    ret = raw["adj"].pct_change(fill_method=None)
    # Median dollar volume stands in for market equity, which free data does not provide historically.
    cap = (raw["close"] * raw["volume"]).replace(0, np.nan).rolling(63, min_periods=40).median()
    chars = model.characteristics(raw["adj"], raw["close"], raw["volume"], ret.mean(axis=1))
    chars = {k: v.loc["2004-12-31":] for k, v in chars.items()}
    d = model.decompose(ret, chars, model.industry_dummies(raw["members"]), cap, raw["earnings"])
    measures = {k: v.loc["2005-01-31":] for k, v in model.monthly_measures(d, ret).items()}
    ends = measures["RES"].index
    fwd = raw["adj"].loc[ends].pct_change(fill_method=None).shift(-1)

    sorts = sort_table(measures, fwd, cap)
    link, table2, gap = signed_regressions(measures, chars, fwd, cap)

    basis = model.spline_basis()
    with ThreadPoolExecutor(2) as pool:
        gamma_job = pool.submit(model.spline_regressions, d, ret, cap, basis)
        score_job = pool.submit(model.asres, d, ret, cap)
        gamma, score = gamma_job.result(), score_job.result()
    paths = {c: model.impulse_response(gamma, basis, c) for c in model.COMPONENTS}

    signals = {"STREV": -measures["RET"], "RES": -measures["RES"], "ASRES": score[0.4],
               "ASRES, first 21 lags": score[0.0]}
    books = factor_returns(signals, fwd, cap)
    factors = monthly_factors()
    rows, cost_rows = {}, {}
    for name, book in books.items():
        gross = book["gross"]
        gross.index = book.index.to_period("M") + 1             # the month in which the return is earned
        alpha = factor_alpha(gross, factors, 12)
        perf = performance(gross, 12)
        rows[name] = {"mean, % a month": 100 * gross.mean(), "t": perf["t_stat_nw"], "volatility, %": 100 * perf["ann_vol"],
                      "Sharpe": perf["sharpe"], "FF6 alpha, % a month": 100 * alpha["alpha_ann"] / 12, "alpha t": alpha["alpha_t"],
                      "paper mean": PAPER_FACTORS[name][0], "paper Sharpe": PAPER_FACTORS[name][1]}
        turnover = book["turnover"].iloc[1:].mean()
        cost_rows[name] = {"turnover, x a month": turnover, "break-even cost, bp": 1e4 * gross.mean() / turnover}
        for bps in (2, 5, 10):
            net = gross - bps / 1e4 * book["turnover"].to_numpy()
            cost_rows[name][f"Sharpe at {bps} bp"] = performance(net, 12)["sharpe"]
    factor_table, costs = pd.DataFrame(rows).T, pd.DataFrame(cost_rows).T
    split = {}
    for label, window in (("to 2015", slice(None, "2015-12")), ("2016 on", slice("2016-01", None))):
        split[label] = {f"{n}{s}": f(b["gross"].set_axis(b.index.to_period("M") + 1).loc[window]) for n, b in books.items()
                        for s, f in ((", % a month", lambda x: 100 * x.mean()), (" t", lambda x: nw_mean(x)[1]))}
    split = pd.DataFrame(split).T

    r2 = d.r2.dropna()
    rep = Report("Asymmetric Reversals: signed residual returns in S&P 500 stocks", out)
    rep.text(headline(factor_table, table2, link, gap, costs, split, books["ASRES"].index[0]))
    rep.text(f"**Treat this as a test of the method, not a tradable backtest.** The universe is today's {len(raw['members'])} index members "
             f"traced back, so every stock survived. Accounting characteristics are not included: the decomposition uses "
             f"{len(chars)} price and volume characteristics plus industries instead of 151, and explains "
             f"{r2.mean():.0%} of weighted cross-sectional variance on an average day.")
    rep.table("Quintile sorts: next-month return, % (paper Table 1)", sorts, ".2f",
              "The paper finds residual returns (RES) reverse, t = -8.5, and systematic returns (SYS) continue, t = 5.4.")
    rep.table("Does the reversal explain idiosyncratic volatility? (paper Table 2)", table2, ".3f",
              "Monthly Fama-MacBeth, weighted, with beta, size proxy and momentum controls. Paper: IVOL alone -0.195 (t = -5.3); "
              "together RES+ -0.063 (-12.4) and RES- -0.035 (-4.3); with all three IVOL is 0.050 (1.3).")
    rep.table("What IVOL is made of (paper eq. 15)", link, ".3f", "Paper slopes: 0.078 on RES+, -0.067 on RES-.")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    titles = {"res_pos": "Positive residual, +1%", "res_neg": "Negative residual, -1%", "sys": "Systematic, +1%"}
    for ax, (name, path), color in zip(axes, paths.items(), PALETTE):
        anchor = -1 if name == "res_neg" else 1
        ax.fill_between(path.index, 100 * path["low"], 100 * path["high"], color=color, alpha=0.2, lw=0)
        ax.plot(path.index, 100 * path["mean"], color=color)
        ax.axhline(anchor, color=MUTED, lw=0.8, ls=":")
        ax.set(title=titles[name], xlabel="Trading days after the shock")
    axes[0].set_ylabel("Cumulative response, %")
    fig.tight_layout()
    rep.figure(fig, "impulse", "Response of returns to signed daily shocks, with 95 percent bands")
    revenue = pd.DataFrame({f"day {h}": {"positive shock": 100 - 1e4 * paths["res_pos"]["mean"][h],
                                        "negative shock": 1e4 * paths["res_neg"]["mean"][h] + 100}
                            for h in (1, 5, 21, 63, 126, 252)})
    rep.table("Reversal of a 1% residual shock, basis points", revenue, ".1f",
              "Distance back from the initial 100 bp move. The paper finds negative shocks reverse faster and positive ones for longer; "
              "neither shows clearly here.")

    rep.table("Reversal factors: long-short quintiles, before costs (paper Table 7)", factor_table, ".2f",
              "All use the same stocks and months. 'First 21 lags' drops the longer lags, which leaves out residual momentum. Paper figures cover all large-enough US stocks, 1974 to 2022.")
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for i, (name, book) in enumerate(books.items()):
        ax.plot(book.index, 100 * book["gross"].cumsum(), color=PALETTE[i], label=name)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set(ylabel="Cumulative return, % (simple sum)")
    ax.legend()
    rep.figure(fig, "factors", "Cumulative long-short return of the reversal factors before costs")
    rep.table("Can it be traded?", costs, ".2f", "Costs are per dollar traded, one way. Turnover counts both legs.")
    rep.table("By period", split, ".2f")
    rep.write()
    return {"sorts": sorts, "table2": table2, "gap": gap.to_frame().T, "link": link, "revenue": revenue, "factors": factor_table,
            "costs": costs, "split": split}


def headline(factors, table2, link, gap, costs, split, first) -> str:
    a, r = factors.loc["ASRES"], factors.loc["RES"]
    both, alone = table2.loc["(4) Both"], table2.loc["(1) IVOL"]
    return (
        f"**The monthly asymmetry does not replicate in large caps, and most of what ASRES earns comes from its older lags.** From {first:%B %Y}, "
        f"ASRES earns {a['mean, % a month']:.2f}% a month before costs (t = {a['t']:.1f}, Sharpe {a['Sharpe']:.2f}), against "
        f"{r['mean, % a month']:.2f}% for plain residual reversal and {factors.loc['STREV', 'mean, % a month']:.2f}% for raw reversal. "
        f"The paper reports 0.60% for ASRES after 2001 and a full-sample Sharpe ratio of 2.55. Two cautions: scoring only the first 21 lags, "
        f"the reversal part, earns {factors.loc['ASRES, first 21 lags', 'mean, % a month']:.2f}%, no better than plain residual reversal, and "
        f"the return since 2016 is not significant (t = {split.loc['2016 on', 'ASRES t']:.1f}).\n\n"
        f"The paper's central claim is that positive residuals reverse more than negative ones over a month, which explains why volatile "
        f"stocks underperform. Here the slope is {both['RES+']:.3f} on positive residuals and {both['RES-']:.3f} on negative ones, the "
        f"reverse ordering (difference t = {gap['t']:.1f}), and volatile stocks *outperform* ({alone['IVOL']:.2f}, t = {alone['t(IVOL)']:.1f}). "
        f"Survivorship is the likely cause: a volatile stock that is in today's index is one whose large moves ended well. What does match is "
        f"the mechanical link between volatility and signed residuals ({link.loc['RES+', 'coef']:.3f} and {link.loc['RES-', 'coef']:.3f}; "
        f"paper 0.078 and -0.067).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="reports/asymmetric_reversals")
    for table in run(parser.parse_args().out).values():
        print(table.round(3).to_string(), "\n")
