"""Run the announcement-return benchmark and write reports/agentic_earnings.

    python -m sessions.agentic_earnings.run                          # offline predictors
    python -m sessions.agentic_earnings.run --llm --events 200       # adds Claude, GEPA and ACE (paid API calls)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from qcore.report import MUTED, PALETTE, Report, plt
from qcore.stats import nw_mean

from . import agent, benchmark, data, optimise, text

FIRST = 2018               # first year predicted; training text starts in 2005
NAMES = {"surprise_rank": "Earnings surprise", "tone": "Word-list tone", "ridge": "Ridge on transcript words",
         "ridge_change": "Ridge, plus change since last call"}


def offline_predictions(events: pd.DataFrame) -> pd.DataFrame:
    counts = data.term_counts(events)
    out = events.copy()
    out["surprise_rank"] = data.prank(out["surprise"], out["quarter"])
    out["return_rank"] = data.prank(out["abnormal"], out["quarter"])
    out["tone"] = text.lexicon_tone(counts)
    out["ridge"] = text.walk_forward(counts, out, out["return_rank"], FIRST, use_change=False)
    out["ridge_change"] = text.walk_forward(counts, out, out["return_rank"], FIRST, use_change=True)
    return out


def drift(frame: pd.DataFrame, signals: list[str]) -> pd.DataFrame:
    """Return over the next 20 days, top minus bottom quintile within each quarter."""
    rows = {}
    frame = frame[frame.groupby("quarter")["row"].transform("size") >= 100]
    for name in signals:
        part = frame.dropna(subset=[name, "drift"])
        bucket = np.ceil(part.groupby("quarter")[name].rank(pct=True) * 5)
        means = part.groupby(["quarter", bucket])["drift"].mean().unstack()
        spread = means[5.0] - means[1.0]
        mean, t = nw_mean(spread, 2)
        rows[NAMES.get(name, name)] = {"bottom fifth, %": 100 * means[1.0].mean(), "top fifth, %": 100 * means[5.0].mean(),
                                       "spread, %": 100 * mean, "t": t, "quarters": len(spread.dropna())}
    return pd.DataFrame(rows).T


def llm_study(frame: pd.DataFrame, n_events: int, budget: int, out: Path) -> tuple[pd.DataFrame, dict]:
    """The paper's design on the most recent quarter: tune on early reporters, test on late ones."""
    size = frame.groupby("quarter").size()
    last = size[size >= 50].index.max()             # skip a quarter that has only just begun
    sample = frame[frame["quarter"] == last]
    sample = sample.sample(min(n_events, len(sample)), random_state=0).sort_values(["day", "ticker"])
    half = benchmark.early_late(sample)
    train, test = sample[half == "early"], sample[half == "late"].copy()
    # Tune on what the surprise leaves unexplained, re-centred on the 0-1 percentile scale the model answers in.
    goal = benchmark.residual_target(train, "return_rank", "surprise_rank") + 0.5
    words = dict(zip(sample["row"], data.transcripts(sample["row"].to_numpy())))

    def examples(rows: pd.DataFrame, targets: pd.Series | None = None) -> list[agent.Example]:
        return [agent.Example(f"{r.ticker} {r.day:%Y-%m-%d}", words[r.row],
                              None if targets is None else float(np.clip(targets[i], 0, 1))) for i, r in rows.iterrows()]

    shown = examples(train, goal)
    cut = 2 * len(shown) // 3
    backend = agent.Claude()
    prompts = {"Claude, base prompt": agent.BASE_PROMPT,
               "Claude, GEPA prompt": optimise.gepa(backend, agent.BASE_PROMPT, shown[:cut], shown[cut:], budget).best,
               "Claude, ACE rulebook": optimise.ace(backend, agent.BASE_PROMPT, shown).render(agent.BASE_PROMPT)}
    for name, prompt in prompts.items():
        test[name] = [p.percentile for p in agent.predict(backend, prompt, examples(test))]
    (out / "prompts.json").write_text(json.dumps(prompts, indent=2))
    return benchmark.evaluate(test, "return_rank", "surprise_rank", [*prompts, "ridge_change"]), prompts


def run(out: str = "reports/agentic_earnings", llm: bool = False, n_events: int = 200, budget: int = 600) -> dict:
    events = data.events()
    frame = offline_predictions(events)
    frame = frame[(frame["day"].dt.year >= FIRST) & frame["surprise"].notna()].reset_index(drop=True)
    signals = ["tone", "ridge", "ridge_change"]
    table = benchmark.evaluate(frame, "return_rank", "surprise_rank", signals).rename(index=NAMES)
    half = benchmark.early_late(frame)
    halves = pd.DataFrame({(h): benchmark.evaluate(frame[half == h], "return_rank", "surprise_rank", signals, draws=100)["with control"]
                           for h in ("early", "late")}).rename(index=NAMES)
    by_quarter = pd.DataFrame({q: benchmark.evaluate(part, "return_rank", "surprise_rank", signals, draws=100)["with control"]
                               for q, part in frame.groupby("quarter") if len(part) >= 100}).T.rename(columns=NAMES)
    later = drift(frame, ["surprise_rank", *signals])

    base, best = table.loc[NAMES["surprise_rank"]], table.loc[NAMES["ridge_change"]]
    rep = Report("Optimized agentic AI for asset pricing: the earnings-announcement benchmark", out)
    rep.text(
        f"**Transcript text adds {100 * best['gain']:.1f} points to the {base['alone']:.1%} that the surprise explains, even without a language model.** Across {base['events']:,.0f} calls by "
        f"S&P 500 members, {FIRST} to {frame['day'].max():%B %Y}, the earnings surprise explains {base['alone']:.1%} of the variation in "
        f"announcement-day return ranks. Adding a regression on transcript words, retrained each January on earlier years only, raises that to "
        f"{best['with control']:.1%}. There is no sign of a tradable edge afterwards: the 20-day drift after the event is insignificant for every predictor (largest |t| "
        f"{later['t'].abs().max():.1f}). The paper reports 5.0% for surprise alone and 14.3% with Claude Opus 4.5, on 1,849 firms of all sizes in one quarter, "
        f"so the levels are not directly comparable.")
    if not llm:
        rep.text("**The Claude, GEPA and ACE predictors were not run for this report**, because no API credentials were available. They are "
                 "implemented and tested against a scripted model; run with `--llm` to add them.")
    rep.table("Share of announcement-return variation explained (R²)", table, ".3f",
              "Percentile ranks within quarter. 99% bootstrap intervals, paired across rows. 'Gain' is the increase over the surprise alone.")
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = by_quarter.index.to_timestamp()
    for i, name in enumerate([NAMES["surprise_rank"], NAMES["ridge_change"]]):
        label = name if i == 0 else "Surprise plus ridge on words"
        ax.plot(x, 100 * by_quarter[name], color=PALETTE[i], marker="o", ms=3, label=label)
    ax.set(ylabel="R², %", ylim=(0, None))
    ax.legend()
    rep.figure(fig, "by_quarter", "R-squared by quarter for the surprise alone and with transcript words")
    rep.table("Early and late reporters: R² with the surprise included (paper Table 5)", halves, ".3f")
    rep.table("Can it be traded after the event?", later, ".2f",
              "Predictions need the transcript, so they explain the announcement-day move rather than forecast it. This table "
              "asks what is left: market-adjusted return over the 20 trading days that start one close after the event day.")
    results = {"r2": table, "halves": halves, "by_quarter": by_quarter, "drift": later}
    if llm:
        results["llm"], _ = llm_study(frame, n_events, budget, Path(out))
        rep.table("Claude with optimised instructions, late reporters of the last quarter", results["llm"].rename(index=NAMES), ".3f",
                  "Instructions were tuned on early reporters only. The model may have seen these outcomes in pre-training, so only "
                  "quarters after its knowledge cutoff give a clean test. Prompts are saved in prompts.json.")
    rep.write()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="reports/agentic_earnings")
    parser.add_argument("--llm", action="store_true", help="call the Claude API")
    parser.add_argument("--events", type=int, default=200, help="calls sampled from the last quarter")
    parser.add_argument("--budget", type=int, default=600, help="model calls allowed for the GEPA search")
    args = parser.parse_args()
    for table in run(args.out, args.llm, args.events, args.budget).values():
        print(table.round(3).to_string(), "\n")
