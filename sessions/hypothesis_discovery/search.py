"""The propose-test-reflect loop, with a random-grammar proposer and a Claude proposer."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd

from . import language as lang
from .evaluate import Laboratory, standardise

MODEL = os.environ.get("DSF_LLM_MODEL", "claude-opus-5-6")


@dataclass(frozen=True)
class Idea:
    name: str
    hypothesis: str
    formula: str


@dataclass
class Trial:
    """One valid idea after testing on the discovery sample."""
    idea: Idea
    theme: tuple[str, str]
    generation: int
    t: float
    scores: np.ndarray = field(repr=False)

    def __post_init__(self):
        self.direction = unit_vector(self.scores)


def unit_vector(scores: np.ndarray) -> np.ndarray:
    """Flattened to length one, so a dot product is a fast stand-in for correlation (scores are centred)."""
    flat = scores.ravel()
    return flat / max(np.linalg.norm(flat), 1e-12)


class Proposer(Protocol):
    def propose(self, theme: tuple[str, str], history: list[Trial], rejected: list[str], n: int) -> list[Idea]:
        """Return ``n`` ideas given what has been learned on this theme."""


class GrammarProposer:
    """No language model: random formulas first, then variations on the best ones so far."""

    def __init__(self, seed: int = 0, explore: float = 0.3):
        self.rng, self.explore = np.random.default_rng(seed), explore

    def pick(self, options):
        return options[int(self.rng.integers(len(options)))]

    def ratio(self, items: list[str]) -> lang.Node:
        """A scaled level, a growth rate, a scaled change or a scaled difference."""
        a, b, c = (lang.Node(self.pick(items)) for _ in range(3))
        kind = self.rng.random()
        if kind < 0.45:
            return lang.Node("div", (a, b))
        if kind < 0.70:
            return lang.Node(self.pick(["growth", "growth3"]), (a,))
        if kind < 0.90:
            return lang.Node("div", (lang.Node("delta", (a,)), lang.Node("lag", (b,))))
        return lang.Node("div", (lang.Node("sub", (a, b)), c))

    def random(self, theme: tuple[str, str]) -> lang.Node:
        left, right = (self.ratio(lang.THEMES[t]) for t in theme)
        wrap = self.pick(["rank", "indrank", None])
        if wrap:
            left, right = lang.Node(wrap, (left,)), lang.Node(wrap, (right,))
        return lang.Node(self.pick(["mul", "add", "sub"]), (left, right))

    def vary(self, node: lang.Node, items: list[str]) -> lang.Node:
        """Replace one random part: an item with another item, or an operator with one of the same shape."""
        target = int(self.rng.integers(node.size))

        def walk(n: lang.Node, position: int) -> lang.Node:
            if position == target:
                if not n.args:
                    return lang.Node(self.pick(items))
                same = [k for k, op in lang.OPERATORS.items() if op.arity == len(n.args) and k != n.name]
                return lang.Node(self.pick(same), n.args)
            at, args = position + 1, []
            for child in n.args:
                args.append(walk(child, at))
                at += child.size
            return lang.Node(n.name, tuple(args))
        return walk(node, 0)

    def propose(self, theme, history, rejected, n):
        items = sorted(set(lang.THEMES[theme[0]] + lang.THEMES[theme[1]]))
        parents = sorted(history, key=lambda trial: -abs(trial.t))[:5]
        ideas = []
        while len(ideas) < n:
            if parents and self.rng.random() > self.explore:
                node = self.vary(lang.parse(self.pick(parents).idea.formula, set(items) | {"market_cap"}), items)
            else:
                node = self.random(theme)
            try:
                lang.check(node)
            except lang.FormulaError:
                continue
            ideas.append(Idea(str(node), "", str(node)))
        return ideas


IDEAS = {"type": "object", "additionalProperties": False, "required": ["reflection", "ideas"], "properties": {
    "reflection": {"type": "string", "description": "What the results so far suggest, in two or three sentences."},
    "ideas": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["name", "hypothesis", "formula"],
        "properties": {"name": {"type": "string"}, "formula": {"type": "string"},
                       "hypothesis": {"type": "string", "description": "The economic mechanism and the expected sign."}}}}}}


class ClaudeProposer:
    """Claude writes the hypotheses; it only ever sees discovery-sample results."""

    def __init__(self, model: str = MODEL, effort: str = "medium", client=None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client, self.model, self.effort = client, model, effort
        operators = "\n".join(f"- {k}({', '.join('ab'[:op.arity])}): {op.help}" for k, op in lang.OPERATORS.items())
        self.system = (
            "You are a finance researcher looking for accounting signals that predict the cross-section of stock returns. "
            "Start from an economic mechanism, then express it as a formula. Prefer ideas that differ from known anomalies and "
            "from each other. Explain failures before changing direction.\n\n"
            f"Operators:\n{operators}\n\nItems are annual dollar amounts. A formula must be unit-free, use at most "
            f"{lang.MAX_NODES} names and operators in total, and nest at most {lang.MAX_DEPTH} deep.\n"
            "Example: mul(div(debt, assets), growth(ppe))")

    def propose(self, theme, history, rejected, n):
        items = sorted(set(lang.THEMES[theme[0]] + lang.THEMES[theme[1]]))
        tested = "\n".join(f"- generation {h.generation}: {h.idea.formula}, t = {h.t:.2f}" for h in history) or "None yet."
        failed = "\n".join(f"- {r}" for r in rejected) or "None."
        prompt = (f"Theme: {theme[0]} and {theme[1]}\nItems you may use: {', '.join(items)}\n\nTested so far:\n{tested}\n\n"
                  f"Rejected before testing:\n{failed}\n\nPropose exactly {n} new formulas.")
        response = self.client.beta.messages.create(
            model=self.model, max_tokens=16000,
            # If a safety classifier declines, the API retries on another model instead of failing.
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            system=self.system, messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": IDEAS}})
        if response.stop_reason != "end_turn":
            raise RuntimeError(f"the model stopped with {response.stop_reason}")
        text = [block.text for block in response.content if block.type == "text"][-1]
        return [Idea(**idea) for idea in json.loads(text)["ideas"]][:n]


@dataclass
class Validator:
    """Turns an idea into standardised scores, or explains why it cannot be tested."""
    books: dict[str, pd.DataFrame]
    groups: pd.Series
    min_coverage: float = 0.4
    max_correlation: float = 0.95

    def __call__(self, idea: Idea, tested: list[Trial]) -> np.ndarray:
        node = lang.parse(idea.formula, set(self.books))
        lang.check(node)
        raw = lang.evaluate(node, self.books, self.groups).iloc[1:]
        # The first years cannot support three-year operators, so judge coverage on the later ones.
        recent = raw.iloc[4:]
        if recent.notna().mean().mean() < self.min_coverage:
            raise lang.FormulaError("too few firms have the data")
        if recent.nunique(axis=1).min() < 20:
            raise lang.FormulaError("too few distinct values")
        scores = np.vstack([np.zeros(raw.shape[1]), standardise(raw)])
        flat = unit_vector(scores)
        if any(abs(flat @ t.direction) > self.max_correlation for t in tested):
            raise lang.FormulaError("repeats a formula already tested")
        return scores


def discover(proposer: Proposer, lab: Laboratory, validate: Validator, generations: int = 7, per_generation: int = 5,
             attempts: int = 4) -> list[Trial]:
    """Eight theme pairs x seven generations x five candidates, as in the paper: 280 tests."""
    trials: list[Trial] = []
    for theme in lang.THEME_PAIRS:
        mine: list[Trial] = []
        rejected: list[str] = []
        for generation in range(generations):
            batch: list[Trial] = []
            for _ in range(attempts):
                missing = per_generation - len(batch)
                if not missing:
                    break
                # The proposer sees earlier generations only; results within a generation stay hidden.
                for idea in proposer.propose(theme, mine, rejected, missing):
                    try:
                        scores = validate(idea, trials + batch)
                    except lang.FormulaError as exc:
                        rejected.append(f"{idea.formula}: {exc}")
                        continue
                    batch.append(Trial(idea, theme, generation + 1, lab.t_stat(scores), scores))
            batch = [t for t in batch if np.isfinite(t.t)]
            mine += batch
            trials += batch
    return trials
