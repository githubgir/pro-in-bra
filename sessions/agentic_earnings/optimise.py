"""Two gradient-free ways to improve the instructions: GEPA prompt search and an ACE rulebook."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .agent import Backend, Example, Prediction, predict

REVISION = {"type": "object", "additionalProperties": False, "required": ["diagnosis", "instructions"],
            "properties": {"diagnosis": {"type": "string"}, "instructions": {"type": "string"}}}
RATINGS = {"type": "object", "additionalProperties": False, "required": ["helpful", "harmful", "changes"],
           "properties": {
               "helpful": {"type": "array", "items": {"type": "integer"}},
               "harmful": {"type": "array", "items": {"type": "integer"}},
               "changes": {"type": "array", "items": {
                   "type": "object", "additionalProperties": False, "required": ["action", "rule_id", "text"],
                   "properties": {"action": {"type": "string", "enum": ["add", "revise"]},
                                  "rule_id": {"type": "integer", "description": "The rule to revise; 0 when adding."},
                                  "text": {"type": "string"}}}}}}


def losses(predictions: list[Prediction], examples: list[Example]) -> np.ndarray:
    """Squared errors against the training target (paper eq. 10)."""
    return np.array([(p.percentile - e.target) ** 2 for p, e in zip(predictions, examples)])


def diagnostics(predictions: list[Prediction], examples: list[Example]) -> str:
    """What the reflecting model sees: each prediction, its reasoning and the outcome."""
    bias = np.mean([p.percentile - e.target for p, e in zip(predictions, examples)])
    lines = [f"Average error (predicted minus actual): {bias:+.2f}"]
    for p, e in sorted(zip(predictions, examples), key=lambda pe: -abs(pe[0].percentile - pe[1].target)):
        lines.append(f"- {e.key}: predicted {p.percentile:.2f}, actual {e.target:.2f}. Reasoning: {p.reasoning}")
    return "\n".join(lines)


# --- GEPA -----------------------------------------------------------------------------------------

@dataclass
class Candidate:
    instructions: str
    scores: np.ndarray            # loss on each validation example
    parent: int | None = None


@dataclass
class SearchResult:
    best: str
    pool: list[Candidate]
    calls: int


def pareto_weights(pool: list[Candidate]) -> np.ndarray:
    """Chance of choosing each candidate: its share of the examples on which it is (joint) best."""
    table = np.stack([c.scores for c in pool])
    leads = np.isclose(table, table.min(axis=0))
    return (leads / leads.sum(axis=0)).sum(axis=1) / table.shape[1]


def gepa(backend: Backend, seed_instructions: str, train: list[Example], valid: list[Example], budget: int,
         batch: int = 8, seed: int = 0) -> SearchResult:
    """Genetic-Pareto search: reflect on a mini-batch, keep a revision only if it beats its parent there.

    ``budget`` caps the number of model calls. The result is the pool member with the lowest validation loss.
    """
    rng = np.random.default_rng(seed)
    batch = min(batch, len(train))
    pool = [Candidate(seed_instructions, losses(predict(backend, seed_instructions, valid), valid))]
    calls = len(valid)
    while calls + 2 * batch + 1 + len(valid) <= budget:
        parent = int(rng.choice(len(pool), p=pareto_weights(pool)))
        sample = [train[i] for i in rng.choice(len(train), batch, replace=False)]
        before = predict(backend, pool[parent].instructions, sample)
        revision = backend.ask(
            "You improve instructions given to a forecasting model. Find the pattern behind its errors and rewrite "
            "the instructions to fix it. Keep what works. State general rules, never facts about named companies.",
            f"<instructions>\n{pool[parent].instructions}\n</instructions>\n\n<results>\n"
            f"{diagnostics(before, sample)}\n</results>", REVISION)["instructions"]
        after = predict(backend, revision, sample)
        calls += 2 * batch + 1
        if losses(after, sample).mean() < losses(before, sample).mean():
            pool.append(Candidate(revision, losses(predict(backend, revision, valid), valid), parent))
            calls += len(valid)
    best = min(pool, key=lambda c: c.scores.mean())
    return SearchResult(best.instructions, pool, calls)


# --- ACE ------------------------------------------------------------------------------------------

@dataclass
class Rule:
    text: str
    helpful: int = 0
    harmful: int = 0


@dataclass
class Rulebook:
    """Numbered rules that change by small edits, never by rewriting the whole."""
    rules: dict[int, Rule] = field(default_factory=dict)
    next_id: int = 1

    def render(self, base: str) -> str:
        if not self.rules:
            return base
        return base + "\n\nRules learned from earlier calls:\n" + "\n".join(f"[{i}] {r.text}" for i, r in self.rules.items())

    def curate(self, ratings: dict, max_rules: int = 40) -> None:
        """Apply one reflection: count votes, add or revise, then drop duplicates and rules that hurt."""
        for name in ("helpful", "harmful"):
            for i in set(ratings[name]) & set(self.rules):
                setattr(self.rules[i], name, getattr(self.rules[i], name) + 1)
        for change in ratings["changes"]:
            text = " ".join(change["text"].split())
            if not text or any(overlap(text, r.text) > 0.8 for i, r in self.rules.items() if i != change["rule_id"]):
                continue
            if change["action"] == "revise":
                if change["rule_id"] in self.rules:
                    self.rules[change["rule_id"]] = Rule(text)      # new wording starts with a clean record
            else:
                self.rules[self.next_id] = Rule(text)
                self.next_id += 1
        self.rules = {i: r for i, r in self.rules.items() if r.harmful <= r.helpful + 1}
        ranked = sorted(self.rules, key=lambda i: (self.rules[i].helpful - self.rules[i].harmful, i), reverse=True)
        self.rules = {i: self.rules[i] for i in sorted(ranked[:max_rules])}


def overlap(a: str, b: str) -> float:
    """Jaccard similarity of the words in two rules."""
    x, y = set(a.lower().split()), set(b.lower().split())
    return len(x & y) / max(len(x | y), 1)


def ace(backend: Backend, base: str, train: list[Example], epochs: int = 1, batch: int = 8, seed: int = 0) -> Rulebook:
    """Agentic context engineering: generate predictions, reflect on them, curate the rulebook."""
    rng = np.random.default_rng(seed)
    book = Rulebook()
    for _ in range(epochs):
        order = rng.permutation(len(train))
        for start in range(0, len(train), batch):
            sample = [train[i] for i in order[start:start + batch]]
            made = predict(backend, book.render(base), sample)
            ratings = backend.ask(
                "You maintain a rulebook for a forecasting model. From the results, list the ids of rules that helped or "
                "misled it, then propose at most three small changes: a new rule, or a sharper wording of an existing one. "
                "Rules must be general and testable, with a suggested percentile range, and never name a company.",
                f"<rulebook>\n{book.render(base)}\n</rulebook>\n\n<results>\n{diagnostics(made, sample)}\n</results>", RATINGS)
            book.curate(ratings)
    return book
