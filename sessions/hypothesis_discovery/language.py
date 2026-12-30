"""A small formula language for signals, with the checks a formula must pass before it is tested.

A formula such as ``mul(div(debt, assets), growth(ppe))`` is parsed, unit-checked and evaluated on tables of
years x firms. Only names and operators listed here exist, so nothing else can run.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

MAX_NODES, MAX_DEPTH = 13, 5
THEMES = {
    "profitability": ["gross_profit", "operating_income", "net_income", "cfo", "revenue", "assets", "equity"],
    "investment": ["assets", "ppe", "capex", "inventory", "acquisitions", "current_assets"],
    "valuation": ["market_cap", "equity", "net_income", "cfo", "revenue", "dividends"],
    "quality": ["gross_profit", "cfo", "net_income", "assets", "liabilities", "interest", "retained_earnings"],
    "financing": ["debt", "equity", "buybacks", "dividends", "stock_comp", "assets"],
    "intangibles": ["rnd", "sga", "goodwill", "intangibles", "assets", "revenue"],
    "accruals": ["net_income", "cfo", "receivables", "inventory", "payables", "assets", "current_liabilities"],
}
THEME_PAIRS = [("profitability", "investment"), ("valuation", "quality"), ("investment", "financing"),
               ("profitability", "intangibles"), ("profitability", "valuation"), ("accruals", "quality"),
               ("valuation", "financing"), ("investment", "accruals")]


class FormulaError(ValueError):
    """The formula is not valid in this language."""


# Unit rules: 'usd' is a dollar amount, 'pure' has no unit.
def _same(*units: str) -> str:
    if len(set(units)) != 1:
        raise FormulaError("cannot add or compare dollars with a unit-free number")
    return units[0]


def _ratio(a: str, b: str) -> str:
    if a == "pure" and b == "usd":
        raise FormulaError("a unit-free number divided by dollars has no meaning here")
    return "usd" if (a, b) == ("usd", "pure") else "pure"


def _product(a: str, b: str) -> str:
    if a == b == "usd":
        raise FormulaError("dollars times dollars")
    return "pure" if a == b else "usd"


def _pure(*units: str) -> str:
    if set(units) != {"pure"}:
        raise FormulaError("this operator needs unit-free inputs")
    return "pure"


def _to_pure(_: str) -> str:
    return "pure"


def _divide(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    return a / b.where(b.abs() > 1e-9)


def _growth(x: pd.DataFrame, years: int = 1) -> pd.DataFrame:
    base = x.shift(years)
    return x / base.where(base > 0) - 1


def _rank(x: pd.DataFrame) -> pd.DataFrame:
    return x.rank(axis=1, pct=True) - 0.5


@dataclass(frozen=True)
class Operator:
    arity: int
    unit: Callable[..., str]
    apply: Callable[..., pd.DataFrame]
    help: str
    needs_group: bool = False


OPERATORS: dict[str, Operator] = {
    "add": Operator(2, _same, lambda a, b: a + b, "a + b"),
    "sub": Operator(2, _same, lambda a, b: a - b, "a - b"),
    "mul": Operator(2, _product, lambda a, b: a * b, "a * b, at most one in dollars"),
    "div": Operator(2, _ratio, _divide, "a / b"),
    "neg": Operator(1, _same, lambda a: -a, "-a"),
    "abs": Operator(1, _same, lambda a: a.abs(), "|a|"),
    "max": Operator(2, _same, lambda a, b: a.where(a >= b, b).where(a.notna() & b.notna()), "larger of a and b"),
    "min": Operator(2, _same, lambda a, b: a.where(a <= b, b).where(a.notna() & b.notna()), "smaller of a and b"),
    "avg": Operator(2, _same, lambda a, b: (a + b) / 2, "mean of a and b"),
    "lag": Operator(1, _same, lambda a: a.shift(1), "last year's value"),
    "delta": Operator(1, _same, lambda a: a.diff(), "change from last year"),
    "mean3": Operator(1, _same, lambda a: a.rolling(3).mean(), "three-year average"),
    "growth": Operator(1, _to_pure, _growth, "one-year growth rate"),
    "growth3": Operator(1, _to_pure, lambda a: _growth(a, 3), "three-year growth"),
    "vol3": Operator(1, _same, lambda a: a.rolling(3).std(), "three-year standard deviation"),
    "slog": Operator(1, _pure, lambda a: np.sign(a) * np.log1p(a.abs()), "sign(a) log(1 + |a|)"),
    "sqrt": Operator(1, _pure, lambda a: np.sign(a) * np.sqrt(a.abs()), "sign(a) sqrt(|a|)"),
    "square": Operator(1, _pure, lambda a: a * a, "a squared"),
    "rank": Operator(1, _pure, _rank, "percentile among all firms, centred on 0"),
    "indrank": Operator(1, _pure, lambda a, g: _rank(a.sub(a.T.groupby(g).transform("median").T)),
                        "rank of the gap to the sector median", needs_group=True),
}


@dataclass(frozen=True)
class Node:
    name: str
    args: tuple["Node", ...] = ()

    def __str__(self) -> str:
        return f"{self.name}({', '.join(map(str, self.args))})" if self.args else self.name

    @property
    def size(self) -> int:
        return 1 + sum(a.size for a in self.args)

    @property
    def depth(self) -> int:
        return 1 + max((a.depth for a in self.args), default=0)

    def leaves(self) -> set[str]:
        return {self.name} if not self.args else set().union(*(a.leaves() for a in self.args))


def parse(text: str, primitives: set[str]) -> Node:
    """Read a formula without executing anything."""
    def build(item: ast.AST) -> Node:
        if isinstance(item, ast.Name):
            if item.id not in primitives:
                raise FormulaError(f"unknown item '{item.id}'")
            return Node(item.id)
        if isinstance(item, ast.Call) and isinstance(item.func, ast.Name) and not item.keywords:
            op = OPERATORS.get(item.func.id)
            if op is None:
                raise FormulaError(f"unknown operator '{item.func.id}'")
            if len(item.args) != op.arity:
                raise FormulaError(f"'{item.func.id}' takes {op.arity} input(s)")
            return Node(item.func.id, tuple(build(a) for a in item.args))
        raise FormulaError("only item names and operator calls are allowed")
    if len(text) > 500:
        raise FormulaError("formula too long")
    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as exc:
        raise FormulaError("not a valid formula") from exc
    return build(tree)


def unit(node: Node) -> str:
    return "usd" if not node.args else OPERATORS[node.name].unit(*(unit(a) for a in node.args))


def repeats_input(node: Node) -> bool:
    return (len(node.args) == 2 and node.args[0] == node.args[1]) or any(map(repeats_input, node.args))


def check(node: Node) -> None:
    """Structural rules: size, depth, no degenerate pairs and a unit-free result.

    Units matter because a ranked dollar amount is just firm size under another name.
    """
    if node.size > MAX_NODES or node.depth > MAX_DEPTH:
        raise FormulaError("formula too complex")
    if repeats_input(node):
        raise FormulaError("an operator gets the same input twice")
    if unit(node) != "pure":
        raise FormulaError("the result must be unit-free; scale it by another item")


def evaluate(node: Node, books: dict[str, pd.DataFrame], groups: pd.Series) -> pd.DataFrame:
    if not node.args:
        return books[node.name]
    op = OPERATORS[node.name]
    inputs = [evaluate(a, books, groups) for a in node.args]
    out = op.apply(*inputs, groups) if op.needs_group else op.apply(*inputs)
    return out.replace([np.inf, -np.inf], np.nan)
