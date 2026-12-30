import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sessions.agentic_earnings import agent, benchmark, data, optimise, text


# --- data and benchmark ---------------------------------------------------------------------------

def test_event_day_follows_the_four_oclock_rule():
    cal = pd.DatetimeIndex(["2024-05-02", "2024-05-03", "2024-05-06"])
    stamps = pd.Series(pd.to_datetime(["2024-05-03 08:30", "2024-05-03 16:00", "2024-05-03 16:30", "2024-05-04 10:00",
                                       "2024-05-06 17:00", "2024-05-02 09:00"]))
    # The last two fall outside: no later day in the calendar, and no previous close.
    assert data.event_day(stamps, cal).tolist() == [1, 1, 2, 2, -1, -1]


def test_bootstrap_r2_agrees_with_least_squares():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 2))
    y = x @ [0.5, 0.2] + rng.normal(size=400)
    assert benchmark._batched_r2(y[None], x[None])[0] == pytest.approx(benchmark.r_squared(y, x))
    frame = pd.DataFrame({"y": y, "s": x[:, 0], "good": x[:, 1], "noise": rng.normal(size=400)})
    out = benchmark.evaluate(frame, "y", "s", ["good", "noise"], draws=200)
    assert out.loc["good", "gain low"] > 0 and out.loc["noise", "gain"] < 0.01
    assert out.loc["good", "low"] < out.loc["good", "with control"] < out.loc["good", "high"]


def test_early_late_splits_each_quarter_by_date():
    days = pd.to_datetime(["2024-01-10", "2024-01-11", "2024-01-12", "2024-01-13", "2024-04-10", "2024-04-20"])
    frame = pd.DataFrame({"day": days, "quarter": days.to_period("Q")})
    assert benchmark.early_late(frame).tolist() == ["early", "early", "late", "late", "early", "late"]


# --- offline text model ---------------------------------------------------------------------------

def corpus(n=900):
    rng = np.random.default_rng(1)
    good = rng.random(n) < 0.5
    words = ["filler%s" % chr(97 + i) for i in range(20)]
    docs = [" ".join(rng.choice(words, 30)) + (" upbeat" if g else " gloomy") * 3 for g in good]
    days = pd.date_range("2018-01-01", periods=n, freq="D")
    frame = pd.DataFrame({"ticker": [f"T{i % 9}" for i in range(n)], "day": days, "quarter": days.to_period("Q")})
    return data._vectorise(docs), frame, pd.Series(good + rng.normal(0, 0.3, n))


def test_walk_forward_learns_and_never_sees_its_own_year():
    counts, frame, y = corpus()
    out = text.walk_forward(counts, frame, y, 2019, use_change=True)
    year = frame["day"].dt.year
    assert out[year < 2019].isna().all() and out.corr(y) > 0.7
    # Flipping the outcomes of 2020 must leave the 2019 and 2020 predictions unchanged.
    other = text.walk_forward(counts, frame, y.where(year < 2020, -y), 2019, use_change=True)
    pd.testing.assert_series_equal(out, other)


def test_change_since_last_call_is_zero_without_a_previous_one():
    x = sparse.csr_matrix(np.array([[1.0, 0], [3, 1]]))
    assert text.change_since_last_call(x, np.array([-1, 0])).toarray().tolist() == [[0, 0], [2, 1]]


def test_lexicon_sign():
    tone = text.lexicon_tone(data._vectorise(["record growth and strong momentum", "weak demand and headwinds", "nothing"]))
    assert tone.tolist() == [1, -1, 0]


# --- optimisers, against a scripted model ---------------------------------------------------------

class ScriptedModel:
    """Knows the direction of the news but not that 'priced in' firms fall, until its instructions say so."""
    HINT = "If results were priced in, predict 0.2."

    def ask(self, system, user, schema):
        if schema is agent.PREDICTION:
            low = "priced in" in user.split("</transcript>")[0]
            value = (0.2 if self.HINT in system else 0.9) if low else 0.7
            return {"reasoning": "scripted", "percentile": value}
        if schema is optimise.REVISION:
            old = user.split("<instructions>\n")[1].split("\n</instructions>")[0]
            return {"diagnosis": "too optimistic", "instructions": old + "\n" + self.HINT}
        return {"helpful": [1], "harmful": [], "changes": [{"action": "add", "rule_id": 0, "text": self.HINT}]}


EXAMPLES = [agent.Example(f"E{i}", "good and priced in" if i % 2 else "good", 0.2 if i % 2 else 0.7) for i in range(24)]


def test_gepa_adopts_a_better_prompt_within_budget():
    result = optimise.gepa(ScriptedModel(), "Base.", EXAMPLES[:16], EXAMPLES[16:], budget=100)
    assert ScriptedModel.HINT in result.best and result.calls <= 100
    first, best = result.pool[0].scores.mean(), min(c.scores.mean() for c in result.pool)
    assert best < 1e-12 < first


def test_gepa_rejects_revisions_that_do_not_help():
    class Useless(ScriptedModel):
        def ask(self, system, user, schema):
            return {"diagnosis": "", "instructions": "Worse."} if schema is optimise.REVISION else super().ask(system, user, schema)
    result = optimise.gepa(Useless(), "Base.", EXAMPLES[:16], EXAMPLES[16:], budget=80)
    assert result.best == "Base." and len(result.pool) == 1


def test_ace_adds_the_rule_once_and_improves():
    book = optimise.ace(ScriptedModel(), "Base.", EXAMPLES, epochs=2)
    assert [r.text for r in book.rules.values()] == [ScriptedModel.HINT]
    made = agent.predict(ScriptedModel(), book.render("Base."), EXAMPLES)
    assert optimise.losses(made, EXAMPLES).max() < 1e-12


def test_rulebook_drops_harmful_rules_and_resets_revised_ones():
    book = optimise.Rulebook({1: optimise.Rule("a b c", 0, 1), 2: optimise.Rule("d e f", 5, 0)}, 3)
    book.curate({"helpful": [], "harmful": [1, 99], "changes": [{"action": "revise", "rule_id": 2, "text": "d e g h"}]})
    assert list(book.rules) == [2] and book.rules[2] == optimise.Rule("d e g h")


# --- Claude request -------------------------------------------------------------------------------

def fake_client(stop_reason="end_turn", body=None):
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        blocks = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=json.dumps(body))]
        return SimpleNamespace(stop_reason=stop_reason, content=blocks if body is not None else [])
    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create))), sent


def test_claude_sends_the_whole_transcript_and_parses_the_answer():
    client, sent = fake_client(body={"reasoning": "r", "percentile": 0.3})
    long_text = "word " * 50_000
    got = agent.predict_one(agent.Claude(client=client), "Instructions", agent.Example("X", long_text))
    assert got == agent.Prediction(0.3, "r")
    assert long_text in sent["messages"][0]["content"] and sent["system"] == "Instructions"
    assert sent["output_config"]["format"]["schema"] is agent.PREDICTION


@pytest.mark.parametrize("stop, body", [("refusal", None), ("max_tokens", {"percentile": 0.5}), ("end_turn", {"reasoning": "", "percentile": 7})])
def test_unusable_answers_raise(stop, body):
    client, _ = fake_client(stop, body)
    with pytest.raises(agent.LLMError):
        agent.predict_one(agent.Claude(client=client), "I", agent.Example("X", "t"))


def test_llm_study_tunes_on_early_reporters_and_scores_late_ones(monkeypatch, tmp_path):
    from sessions.agentic_earnings import run

    rng = np.random.default_rng(0)
    n = 90
    days = pd.date_range("2024-04-10", periods=n, freq="8h").normalize()
    good = rng.random(n) < 0.5
    frame = pd.DataFrame({"row": np.arange(n), "ticker": [f"T{i}" for i in range(n)], "day": days, "quarter": days.to_period("Q"),
                          "surprise_rank": rng.random(n), "return_rank": 0.25 + 0.4 * good + rng.normal(0, 0.05, n), "ridge_change": rng.random(n)})
    seen = []
    monkeypatch.setattr(run.data, "transcripts", lambda rows: ["good" if good[r] else "good and priced in" for r in rows])

    class Spy(ScriptedModel):
        def ask(self, system, user, schema):
            if schema is not agent.PREDICTION:
                seen.append(user)
            return super().ask(system, user, schema)
    monkeypatch.setattr(run.agent, "Claude", Spy)
    table, prompts = run.llm_study(frame, n, budget=150, out=tmp_path)
    assert table.loc["Claude, base prompt", "gain"] > 0.5 and (tmp_path / "prompts.json").exists()
    assert ScriptedModel.HINT in prompts["Claude, ACE rulebook"]
    late = frame.loc[benchmark.early_late(frame) == "late", "ticker"]
    assert not any(f"- {t} " in text for t in late for text in seen)


def test_transcripts_stream_in_the_order_asked(monkeypatch, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"content": [f"word{chr(97 + i % 26)} call {'again ' * i}" for i in range(700)]}), path, row_group_size=90)
    monkeypatch.setattr(data, "_download", lambda *_: path)
    monkeypatch.setattr(data, "CACHE", tmp_path)
    (tmp_path / "huggingface").mkdir()
    rows = np.array([650, 3, 260, 3, 499])
    texts = data.transcripts(rows)
    assert [t.count("again") for t in texts] == rows.tolist()
    counts = data.term_counts(pd.DataFrame({"row": rows}), workers=2)
    assert (counts != data._vectorise(texts)).nnz == 0
