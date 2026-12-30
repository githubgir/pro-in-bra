"""Reproduce the calibration and write reports/personalized_medicine.

    python -m sessions.personalized_medicine.run
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from qcore.report import MUTED, PALETTE, Report, plt

from . import data
from .model import (Params, entry_cutoff_incidence, max_price, pbdd_breakeven, planner_breakeven,
                    solve_pbdd, solve_traditional)


def fit_price_curve(table: pd.DataFrame) -> tuple[callable, float, float]:
    """log(price) on log(incidence), used to extrapolate prices to unobserved incidences."""
    lx, ly = np.log(table["incidence"]), np.log(table["price"])
    slope, intercept = np.polyfit(lx, ly, 1)
    return (lambda q: float(np.exp(intercept + slope * np.log(q)))), float(slope), float(np.corrcoef(lx, ly)[0, 1] ** 2)


def insurer_willingness(table: pd.DataFrame, price_fn, p: Params) -> tuple[pd.DataFrame, float]:
    """Equilibrium by alteration and C/q, the insurer's average reservation price (eq. 29)."""
    rows = {}
    for name, row in table.iterrows():
        eq = solve_traditional(row["incidence"], row["price"], p)
        rows[name] = {"incidence_pct": 100 * eq.q, "price": eq.price, "breakeven": eq.p_breakeven,
                      "max_price": max_price(eq.price, eq.p_breakeven, p), "entry_mu": eq.mu,
                      "success_pi": eq.pi, "approval": eq.approval, "enrolment": eq.enrolment,
                      "pv_musd": eq.pv / 1e6}
    out = pd.DataFrame(rows).T
    residual = 1 - table["incidence"].sum() - data.NON_TARGETABLE_SHARE
    q_rare = residual / data.N_RARE_RESIDUAL
    rare = solve_traditional(q_rare, price_fn(q_rare), p)
    c_over_q = ((out["incidence_pct"] / 100 * out["max_price"]).sum()
                + data.NON_TARGETABLE_SHARE * data.IMMUNOTHERAPY_PRICE
                + residual * max_price(rare.price, rare.p_breakeven, p))
    return out, float(c_over_q)


def run(out: str = "reports/personalized_medicine") -> dict:
    p = Params()
    table = data.BEST_TREATMENTS
    price_fn, slope, r2 = fit_price_curve(table)
    by_alteration, willingness = insurer_willingness(table, price_fn, p)
    targetable = np.average(by_alteration["max_price"], weights=by_alteration["incidence_pct"])
    cutoff = entry_cutoff_incidence(price_fn, p)
    c_new = p.marginal_cost_share * table.loc["NTRK", "price"]

    grid = data.PAPER_TABLE3.index
    table3 = pd.DataFrame({f"${c}m R&D": [planner_breakeven(n, c * 1e6, price_fn, p) for n in grid]
                           for c in data.PAPER_TABLE3}, index=grid)
    ratio = table3.to_numpy() / data.PAPER_TABLE3.to_numpy()

    own = {q: solve_pbdd(q, willingness, c_new, p) for q in data.PAPER_TABLE4.index}
    base = {q: solve_pbdd(q, data.PAPER_WILLINGNESS, c_new, p) for q in data.PAPER_TABLE4.index}
    pbdd = pd.DataFrame({
        "price_own_wtp": {q: e.price for q, e in own.items()},
        "price": {q: e.price for q, e in base.items()}, "paper_price": data.PAPER_TABLE4["price"],
        "breakeven": {q: e.p_breakeven for q, e in base.items()},
        "pv_bn": {q: e.pv / 1e9 for q, e in base.items()}, "paper_pv_bn": data.PAPER_TABLE4["pv_bn"],
        "entry_mu": {q: e.mu for q, e in base.items()}})
    planner = {q: pbdd_breakeven(q, c_new, base[q].pi, 500e6, p.planner()) for q in base}

    crossover = next((n for n in range(10, 20001, 10)
                      if planner_breakeven(n, 500e6, price_fn, p) > data.VSLY_RANGE[1]), None)

    checks = pd.DataFrame([
        ("Average price of targeted therapies ($)", f"{(table.incidence * table.price).sum() / table.incidence.sum():,.0f}", "280,980"),
        ("log(price) on log(incidence), R²", f"{r2:.2f}", "0.70"),
        ("Incidence below which nobody enters", f"{cutoff:.3%}", "0.06%"),
        ("Insurer willingness to pay C/q, eq. 29 ($)", f"{willingness:,.0f}", "447,110"),
        ("Same, over targetable patients only ($)", f"{targetable:,.0f}", "447,110"),
        ("Table 3 break-even prices, median |error|", f"{np.median(np.abs(ratio - 1)):.1%}", "-"),
        ("Table 3 break-even prices, largest |error|", f"{np.abs(ratio - 1).max():.1%}", "-"),
        ("PBDD price range at the paper's C/q ($)", f"{pbdd.price.min():,.0f} to {pbdd.price.max():,.0f}", "269,531 to 355,244"),
    ], columns=["Quantity", "This model", "Paper"]).set_index("Quantity")

    sens = pd.DataFrame({
        label: {"entry cutoff (% of patients)": 100 * entry_cutoff_incidence(price_fn, q),
                "break-even at n=1000, $500m R&D": planner_breakeven(1000, 500e6, price_fn, q)}
        for label, q in {"base": p, "test size 5%": replace(p, alpha=0.05),
                         "R&D floor $25m": replace(p, c_low=25e6),
                         "Phase I success 25%": replace(p, p_phase1=0.25),
                         "discount rate 8%": replace(p, r=0.08),
                         "all patients eligible": replace(p, eligible=1.0)}.items()}).T

    rep = Report("A Pathway to Personalized Medicine: model calibration", out)
    rep.text(
        f"Under molecule-by-molecule approval, no firm enters for alterations below **{cutoff:.3%}** of lung-cancer "
        f"patients (paper: 0.06%). Approving the discovery *process* removes that floor, because neither the trial "
        f"size nor the market depends on how rare an alteration is.")
    rep.table("Check against the paper", checks)
    rep.table("Equilibrium by alteration, observed prices", by_alteration, ",.2f",
              "`entry_mu` is the chance a potential entrant starts R&D; `success_pi` the chance it arrives approved; "
              "`enrolment` is expected Phase III patients with the alteration.")

    q_grid = np.geomspace(3e-4, 0.145, 60)
    eqs = [solve_traditional(q, price_fn(q), p) for q in q_grid]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
    for a, vals, title in ((ax[0], [max(e.cutoff, 0) / 1e6 for e in eqs], "Highest R&D cost worth paying, $m"),
                           (ax[1], [e.mu for e in eqs], "Probability a firm enters"),
                           (ax[2], [e.approval for e in eqs], "Phase III approval probability")):
        a.plot(100 * q_grid, vals)
        a.axvline(100 * cutoff, color=MUTED, ls="--", lw=1)
        a.set(xscale="log", title=title, xlabel="% of patients with the alteration", ylim=(0, None))
    ax[1].annotate("no entry", (100 * cutoff, 0.5), xytext=(-5, 0), textcoords="offset points",
                   ha="right", va="center", rotation=90, color=MUTED)
    fig.tight_layout()
    rep.figure(fig, "entry", "Entry incentives fall to zero as alterations get rarer")

    rep.table("Social planner: break-even price per patient-year (paper Table 3)", table3, ",.0f",
              f"With $500m of R&D per drug, cost passes the top of the HHS value-of-a-life-year range "
              f"(${data.VSLY_RANGE[1]:,.0f}) at about {crossover} alterations.")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(grid, table3["$500m R&D"] / 1e6, label="Per-molecule approval")
    ax.plot(grid, data.PAPER_TABLE3[500] / 1e6, "o", color=PALETTE[0], mfc="white", label="Paper, Table 3")
    ax.axhline(planner[0.5] / 1e6, color=PALETTE[1], label="Process approval, $Q_T$ = 0.5")
    ax.axhspan(*(v / 1e6 for v in data.VSLY_RANGE), color=PALETTE[2], alpha=0.15, lw=0, label="Value of a life year (HHS)")
    ax.set(xscale="log", yscale="log", xlabel="Number of alterations", ylabel="$m per patient-year",
           title="Break-even cost, $500m R&D")
    ax.legend()
    rep.figure(fig, "planner_cost", "Break-even cost by number of alterations under both regimes")

    rep.table("Process-based approval, survival 0.8 (paper Table 4)", pbdd.rename_axis("Q_T"), ",.3f",
              "`Q_T` is the probability that the process finds a treatment. Prices fall and profits rise with it, "
              "as in Proposition 8. `price` uses the paper's C/q of $447,110 so the two price columns are comparable; "
              "`price_own_wtp` uses this model's own C/q. Profits come out well above the paper's: see the session README.")
    rep.table("Sensitivity of the traditional regime", sens, ",.3f")
    rep.write()
    return {"checks": checks, "table3": table3, "pbdd": pbdd, "cutoff": cutoff, "willingness": willingness}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="reports/personalized_medicine")
    results = run(parser.parse_args().out)
    print(results["checks"].to_string())
