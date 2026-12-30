"""Search for accounting signals, filter for luck, and write reports/hypothesis_discovery.

    python -m sessions.hypothesis_discovery.run            # random-grammar proposer
    python -m sessions.hypothesis_discovery.run --claude   # Claude proposes (56 or more paid API calls)
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from qcore.data import ken_french
from qcore.report import MUTED, PALETTE, Report, plt

from . import data, evaluate, search
from . import language as lang

DISCOVERY, HOLDOUT = ("2010-07", "2018-06"), ("2018-07", "2026-10")
SEEDS = 20
SHUFFLES = 50
KNOWN = {"value": "div(equity, market_cap)", "profitability": "div(gross_profit, assets)",
         "asset growth": "growth(assets)", "accruals": "div(sub(net_income, cfo), assets)",
         "R&D": "div(rnd, market_cap)", "payout": "div(add(dividends, buybacks), market_cap)"}
PAPER_SIGNAL = "mul(div(debt, assets), growth(ppe))"


def known_signals(raw: dict, groups: pd.Series) -> dict[str, np.ndarray]:
    books = raw["books"]
    out = {name: evaluate.standardise(lang.evaluate(lang.parse(f, set(books)), books, groups)) for name, f in KNOWN.items()}
    # Dollar amounts are barred from formulas, so size is ranked directly.
    out["size"] = evaluate.standardise(books["market_cap"])
    return out | {"momentum": evaluate.standardise(raw["momentum"])}


def factor_table() -> pd.DataFrame:
    five = ken_french("F-F_Research_Data_5_Factors_2x3")
    out = five.join(ken_french("F-F_Momentum_Factor")).rename(columns=str.strip).drop(columns="RF")
    out.index = out.index.to_period("M")
    return out.dropna()


def shuffled_search(lab: evaluate.Laboratory, validate: search.Validator, seed: int) -> dict:
    trials = search.discover(search.GrammarProposer(seed), lab.shuffled(np.random.default_rng(1000 + seed)), validate)
    t = np.abs([x.t for x in trials])
    return {"share above 1.96": (t > 1.96).mean(), "largest |t|": t.max()}


def another_search(lab: evaluate.Laboratory, late: evaluate.Laboratory, validate: search.Validator, seed: int) -> dict:
    """Summary of one full random-grammar search, to show how much a single search depends on its seed."""
    trials = search.discover(search.GrammarProposer(seed), lab, validate)
    scores = {x.idea.formula: x.scores for x in trials}
    t = pd.Series({x.idea.formula: x.t for x in trials})
    strong = t[t.abs() > 1.96]
    after = pd.Series({f: late.t_stat(scores[f]) for f in strong.index}, dtype=float)
    combined = combine(lab, late, scores, t.to_frame("t"), evaluate.distinct(scores, t))
    return {"|t| > 1.96": len(strong), "largest |t|": t.abs().max(), "same sign in holdout": (np.sign(after) == np.sign(strong)).mean(),
            "holdout |t| > 1.96, same sign": ((np.sign(after) == np.sign(strong)) & (after.abs() > 1.96)).mean(),
            "holdout Sharpe": combined.loc["holdout", "sharpe"] if "holdout" in combined.index else np.nan}


def run(out: str = "reports/hypothesis_discovery", claude: bool = False, seed: int = 0) -> dict:
    raw = data.load()
    books, groups = raw["books"], raw["members"].set_index("ticker")["sector"]
    years = books["assets"].index
    lab, late = (evaluate.Laboratory.build(raw["returns"], years, *w) for w in (DISCOVERY, HOLDOUT))
    validate = search.Validator(books, groups)
    proposer = search.ClaudeProposer() if claude else search.GrammarProposer(seed)
    trials = search.discover(proposer, lab, validate)
    who = "Claude" if claude else "The random-grammar search"

    scores = {t.idea.formula: t.scores for t in trials}
    table = pd.DataFrame({"formula": [t.idea.formula for t in trials], "theme": [" x ".join(t.theme) for t in trials],
                          "generation": [t.generation for t in trials], "t": [t.t for t in trials]}).set_index("formula")
    table["holdout t"] = [late.t_stat(scores[f]) for f in table.index]
    table = table.join(evaluate.adjust(table["t"]))

    # What the same number of tries finds when there is nothing to find.
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        luck = pd.DataFrame(pool.map(partial(shuffled_search, lab, validate), range(seed, seed + SHUFFLES)))
        others = pd.DataFrame(pool.map(partial(another_search, lab, late, validate), range(seed, seed + SEEDS)))
    bar = luck["largest |t|"].quantile(0.95)

    size = len(table)
    picks = evaluate.distinct(scores, table["t"])
    strong = table["t"].abs() > 1.96
    tests = {"|t| > 1.96": strong, "|t| > 3": table["t"].abs() > 3, "BHY, 5%": table["BHY"] < 0.05, "Holm, 5%": table["Holm"] < 0.05,
             "Bonferroni, 5%": table["Bonferroni"] < 0.05, "Bayesian p < 5%": table["Bayes"] < 0.05,
             "Above 95% of shuffled searches": table["t"].abs() > bar}
    same_sign = np.sign(table["t"]) == np.sign(table["holdout t"])
    filters = pd.DataFrame({name: {"signals": hit.sum(), "distinct": sum(hit[p] for p in picks),
                                   "same sign in holdout": same_sign[hit].mean() if hit.any() else np.nan,
                                   "holdout |t| > 1.96, same sign": (same_sign & (table["holdout t"].abs() > 1.96))[hit].mean() if hit.any() else np.nan}
                            for name, hit in ({"All tested": table["t"].abs() >= 0} | tests).items()}).T

    known, factors = known_signals(raw, groups), factor_table()
    rows = {}
    for f in picks[:10]:
        alpha, alpha_t = evaluate.spanning_alpha(lab, scores[f], factors)
        nearest = max(known, key=lambda k: abs(evaluate.correlation(scores[f], known[k])))
        rows[f"`{f}`"] = {"t": table.loc[f, "t"], "t with known signals": evaluate.horse_race(lab, scores[f], known), "FF6 alpha t": alpha_t, "holdout t": table.loc[f, "holdout t"],
                          "closest known": nearest, "correlation": evaluate.correlation(scores[f], known[nearest])}
    best = pd.DataFrame(rows).T.infer_objects()
    combined = combine(lab, late, scores, table, picks)

    paper = validate(search.Idea("LeveragedPPEGrowth", "", PAPER_SIGNAL), [])
    paper_row = {"discovery": lab.t_stat(paper), "holdout": late.t_stat(paper)}
    by_generation = table.groupby("generation")["t"].agg(hit_rate=lambda t: (t.abs() > 1.96).mean(), mean_abs_t=lambda t: t.abs().mean())
    by_generation["holdout_hit_rate"] = (same_sign & (table["holdout t"].abs() > 1.96)).groupby(table["generation"]).mean()

    rep = Report("LLM-guided hypothesis discovery: a signal laboratory on public data", out)
    found, real = filters.loc["|t| > 1.96"], int(tests["Above 95% of shuffled searches"].sum())
    verdict = "In this search, no single signal clears" if not real else f"In this search, {real} signal{'s' if real > 1 else ''} clear{'' if real > 1 else 's'}"
    rep.text(
        f"**{verdict} the bar that luck sets.** {who} found {int(found['signals'])} signals with |t| above 1.96 out of {size}. The same search on "
        f"returns shuffled across firms finds {luck['share above 1.96'].mean() * size:.0f} on average, and its best one exceeds |t| = {bar:.1f} in one run out of "
        f"twenty, so that is the hurdle a search of this size has to beat. Across {SEEDS} random-grammar searches with different seeds, the best signal cleared it in "
        f"{(others['largest |t|'] > bar).sum()}, where luck alone would give about {0.05 * SEEDS:.0f}: some signal is there, but which formula a single search crowns is unreliable.")
    if "holdout" in combined.index:
        rep.text(
            f"**As a group they carry some information.** Formulas were chosen on {DISCOVERY[0][:4]}-{DISCOVERY[1][:4]} data only. In {HOLDOUT[0][:4]}-{HOLDOUT[1][:4]}, "
            f"{found['same sign in holdout']:.0%} kept their sign, {found['holdout |t| > 1.96, same sign']:.0%} were significant again, and their average had a Sharpe ratio of "
            f"{combined.loc['holdout', 'sharpe']:.2f} before costs (discovery: {combined.loc['discovery', 'sharpe']:.2f}). Part of that is likely survivorship: the "
            f"universe is today's index members, and a bias that favours the same kind of firm in both periods also passes a holdout test.")
    if not claude:
        rep.text("**No language model was used here.** No API credentials were available, so formulas came from a random grammar that mutates "
                 "its best earlier ones. This is the baseline a language model has to beat, not a test of the paper's agent. "
                 "Run with `--claude` for the real thing.")
    rep.table("How many signals survive each filter", filters, ".2f",
              "'Distinct' counts signals whose correlation with every stronger one is below 0.7. The paper tests 280 candidates on about 60 years of "
              "data for all US stocks: 159 significant, 38 distinct, and 6 to 9 left after the strictest filters.")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.scatter(table["t"], table["holdout t"], s=16, alpha=0.6, color=PALETTE[0])
    for x in (-bar, bar):
        ax.axvline(x, color=PALETTE[1], lw=1.2, ls="--", label="Luck bar" if x > 0 else None)
    ax.set(xlabel="t-statistic, discovery sample", ylabel="t-statistic, holdout", title="Discovery strength against what came next")
    ax.legend()
    rep.figure(fig, "holdout", "Discovery t-statistic of every signal against its holdout t-statistic")
    rep.table("The ten strongest distinct signals", best, ".2f",
              "'With known signals' adds size, value, profitability, asset growth, accruals, R&D, payout and momentum to the regression.")
    rep.table("Did the search learn?", by_generation, ".2f",
              "Hit rate is |t| above 1.96 in the discovery sample. The paper's agent rises from 44% to 78% over seven generations. "
              "A rising rate alone shows the search fits the discovery data; the holdout column shows whether that carried over.")
    rep.table("The same search on shuffled returns", luck.describe().loc[["mean", "50%", "max"]], ".2f", f"{SHUFFLES} full searches.")
    rep.table("How much one search depends on its seed", others.describe().loc[["mean", "min", "50%", "max"]], ".2f",
              f"{SEEDS} random-grammar searches on the real returns. The tables above show {'the Claude search' if claude else 'the first of them'}.")
    rep.table("Portfolio of the distinct signals, weighted by discovery sign", combined, ".2f",
              "Equal weight across distinct signals with |t| above 1.96, before costs, per unit of a rank-weighted long-short portfolio.")
    rep.text(f"The paper highlights leverage times growth in property, plant and equipment. On this sample its t-statistic is "
             f"{paper_row['discovery']:.1f} in the discovery years and {paper_row['holdout']:.1f} in the holdout.")
    rep.write()
    table.to_csv(rep.out / "signals.csv", float_format="%.4f")
    return {"filters": filters, "best": best, "generations": by_generation, "luck": luck.describe(), "seeds": others.describe(), "combined": combined,
            "paper": pd.DataFrame([paper_row])}


def combine(lab, late, scores, table, picks) -> pd.DataFrame:
    """Performance of the average signal, chosen and signed on the discovery sample only."""
    from qcore.portfolio import performance

    chosen = [p for p in picks if abs(table.loc[p, "t"]) > 1.96]
    if not chosen:
        return pd.DataFrame({"no signal qualified": [np.nan]})
    average = sum(np.sign(table.loc[p, "t"]) * scores[p] for p in chosen) / len(chosen)
    average = evaluate.standardise(pd.DataFrame(np.where(average == 0, np.nan, average)))
    rows = {name: performance(pd.Series(x.slopes(average)), 12) for name, x in (("discovery", lab), ("holdout", late))}
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="reports/hypothesis_discovery")
    parser.add_argument("--claude", action="store_true", help="let Claude propose the formulas")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for result in run(args.out, args.claude, args.seed).values():
        print(result.round(3).to_string(), "\n")
