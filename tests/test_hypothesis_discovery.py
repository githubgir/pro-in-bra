import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests

from qcore.stats import nw_mean
from sessions.hypothesis_discovery import evaluate, search
from sessions.hypothesis_discovery import language as lang
from sessions.hypothesis_discovery.data import filing_date

N, YEARS = 200, range(2008, 2020)


@pytest.fixture(scope="module")
def world():
    """Random accounts; returns rise with debt/assets x PPE growth and with nothing else."""
    rng = np.random.default_rng(0)
    names = [f"F{i}" for i in range(N)]
    items = sorted({i for t in lang.THEMES.values() for i in t})
    books = {k: pd.DataFrame(np.exp(rng.normal(3, 1, N) + rng.normal(0, 0.3, (len(YEARS), N))), YEARS, names) for k in items}
    groups = pd.Series(rng.integers(0, 5, N), names)
    truth = lang.evaluate(lang.parse("mul(div(debt, assets), growth(ppe))", set(items)), books, groups)
    months = pd.period_range("2010-07", "2020-06", freq="M")
    signal = np.vstack([np.zeros(N), evaluate.standardise(truth.iloc[1:])])
    row = np.where(months.month >= 7, months.year - 1, months.year - 2) - YEARS[0]
    returns = pd.DataFrame(0.01 * signal[row] + rng.normal(0, 0.05, (len(months), N)), months, names)
    return books, groups, returns


def lab_for(returns, first="2010-07", last="2020-06"):
    return evaluate.Laboratory.build(returns, pd.Index(YEARS), first, last)


@pytest.mark.parametrize("text, message", [
    ("__import__('os')", "unknown operator"), ("assets.__class__", "only item names"), ("growth(price)", "unknown item"),
    ("div(assets)", "takes 2"), ("add(assets, div(debt, assets))", "dollars with"), ("mul(debt, assets)", "dollars times"),
    ("sub(debt, assets)", "unit-free"), ("rank(sub(debt, assets))", "unit-free inputs"),
    ("div(debt, debt)", "same input"), ("div(", "not a valid"), ("neg(" * 7 + "div(debt, assets)" + ")" * 7, "too complex")])
def test_bad_formulas_are_rejected_with_a_reason(text, message):
    with pytest.raises(lang.FormulaError, match=message):
        lang.check(lang.parse(text, {"assets", "debt"}))


def test_operators_only_look_backwards(world):
    books, groups, _ = world
    changed = {k: v.copy() for k, v in books.items()}
    for v in changed.values():
        v.iloc[-1] = 1e6
    for name, op in lang.OPERATORS.items():
        args = [lang.parse("div(debt, assets)", set(books)), lang.parse("div(ppe, assets)", set(books))][: op.arity]
        node = lang.Node(name, tuple(args))
        pd.testing.assert_frame_equal(lang.evaluate(node, books, groups).iloc[:-1], lang.evaluate(node, changed, groups).iloc[:-1])


def test_accounting_year_is_used_only_from_the_next_july(world):
    lab = lab_for(world[2])
    used = pd.Series(np.array(YEARS)[lab.year_row], lab.months)
    assert used["2011-06"] == 2009 and used["2011-07"] == 2010


def test_newey_west_matches_the_shared_version():
    x = np.random.default_rng(1).normal(0.1, 1, 150).cumsum() * 0.05
    assert evaluate.nw_t(x) == pytest.approx(nw_mean(pd.Series(x))[1])


def test_adjusted_p_values_match_statsmodels():
    t = pd.Series(np.random.default_rng(2).normal(0, 2, 40))
    got, p = evaluate.adjust(t), 2 * sps.norm.sf(t.abs())
    for column, method in (("Bonferroni", "bonferroni"), ("Holm", "holm"), ("BHY", "fdr_by")):
        assert np.allclose(got[column], multipletests(p, method=method)[1])


def test_search_finds_the_planted_signal_but_not_in_shuffled_returns(world):
    books, groups, returns = world
    lab, validate = lab_for(returns), search.Validator(books, groups)
    truth = validate(search.Idea("t", "", "mul(div(debt, assets), growth(ppe))"), [])
    assert lab.t_stat(truth) > 5
    trials = search.discover(search.GrammarProposer(0), lab, validate, generations=3)
    assert len(trials) == 8 * 3 * 5 and len({t.idea.formula for t in trials}) == len(trials)
    shuffled = search.discover(search.GrammarProposer(0), lab.shuffled(np.random.default_rng(0)), validate, generations=3)
    assert max(abs(t.t) for t in trials) > max(abs(t.t) for t in shuffled)


def test_near_duplicates_are_refused(world):
    books, groups, returns = world
    validate = search.Validator(books, groups)
    idea = search.Idea("a", "", "div(debt, assets)")
    done = search.Trial(idea, ("a", "b"), 1, 1.0, validate(idea, []))
    with pytest.raises(lang.FormulaError, match="repeats"):
        validate(search.Idea("b", "", "neg(slog(div(debt, assets)))"), [done])


def test_claude_proposer_reports_failures_back_and_reads_ideas():
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        ideas = [{"name": "n", "hypothesis": "h", "formula": "div(debt, assets)"}] * 3
        return SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=json.dumps({"reflection": "", "ideas": ideas}))])
    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    proposer = search.ClaudeProposer(client=client)
    trial = search.Trial(search.Idea("x", "", "growth(ppe)"), ("investment", "financing"), 2, 2.5, np.zeros(1))
    stop = "end_turn"
    ideas = proposer.propose(("investment", "financing"), [trial], ["div(a): bad"], 2)
    assert len(ideas) == 2 and ideas[0].formula == "div(debt, assets)"
    prompt = sent["messages"][0]["content"]
    assert "growth(ppe), t = 2.50" in prompt and "div(a): bad" in prompt
    stop = "refusal"
    with pytest.raises(RuntimeError, match="refusal"):
        proposer.propose(("investment", "financing"), [], [], 2)


def test_filing_date_follows_the_accession_year():
    assert filing_date("0000320193-20-000096", "2019-09-28").year == 2020
    assert filing_date("0000320193-19-000119", "2019-09-28") == pd.Timestamp("2019-12-12")
