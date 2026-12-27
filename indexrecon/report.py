"""Self-contained HTML report (static charts, all numbers also in CSV)."""
from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .study import Study

BLUE, ORANGE, AQUA, INK, MUTE, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTE,
    "xtick.color": MUTE, "ytick.color": MUTE, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": .7, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
    "legend.frameon": False, "lines.linewidth": 2, "axes.axisbelow": True})
NAMES = {"run_in": "Run-in (A-19 to A)", "announce": "Announcement day (A+1)", "drift": "Drift (A+2 to E)",
         "run_up": "Run-up (A+1 to E)", "reversal": "After (E+1 to E+20)", "permanent": "Net (A+1 to E+20)"}
STRAT = {"anticipate": "Anticipate", "announce": "Trade the news", "reversal": "Fade at the close"}


def _img(fig, alt) -> str:
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}">'


def _pct(ax, axis="y", d=0):
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.{d}f}%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def _table(df: pd.DataFrame, fmt: dict, names: dict) -> str:
    h = "".join(f"<th>{html.escape(names[c])}</th>" for c in names)
    body = ""
    for _, r in df.iterrows():
        body += "<tr>" + "".join(
            f"<td>{'–' if (isinstance(r[c], float) and not np.isfinite(r[c])) else html.escape(fmt[c](r[c]) if c in fmt else str(r[c]))}</td>"
            for c in names) + "</tr>"
    return f'<div class="scroll"><table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table></div>'


pc = lambda v: f"{100 * v:+.2f}%"
f1, f2 = (lambda v: f"{v:+.1f}"), (lambda v: f"{v:+.2f}")
it = lambda v: f"{int(v):,}"


def usd(v):
    a = abs(v)
    s = f"${a / 1e9:.1f}bn" if a >= 1e9 else f"${a / 1e6:.1f}m"
    return ("-" if v < 0 else "") + s


def _stars(p):
    return "significant at 5%" if p < 0.05 else "not significant"


# ----------------------------------------------------------------------- charts
def fig_paths(s: Study) -> str:
    labs = list(s.paths)
    fam = {}
    for l in labs:
        fam.setdefault(l.rsplit(" ", 1)[0] if " " in l else "Index entry and exit", []).append(l)
    fig, axs = plt.subplots(1, len(fam), figsize=(9.6, 3.5), sharey=True, squeeze=False)
    for ax, (nm, ls) in zip(axs[0], fam.items()):
        ax.axvspan(0, 10, color="#f3f3f3", lw=0)
        ax.axhline(0, color=MUTE, lw=.8)
        for l in ls:
            c = BLUE if l.endswith(("add", "buy")) else ORANGE
            d = s.paths[l]
            ax.fill_between(d.step, d["mean"] - 1.96 * d.se, d["mean"] + 1.96 * d.se, color=c, alpha=.13, lw=0)
            ax.plot(d.step, d["mean"], color=c, label=f"{l.rsplit(' ', 1)[-1].capitalize()} (n={int((s.panel.ev.label == l).sum())})")
            if l in s.true_paths:
                t = s.true_paths[l]
                ax.plot(t.step, t["mean"], color=INK, lw=1.2, ls=(0, (3, 2)), label="True impact" if l == ls[-1] else None)
        ax.set_xticks([-20, -10, 0, 10, 20, 30, 50], ["A-20", "A-10", "A", "E", "E+10", "E+20", "E+40"])
        ax.set_title({"SP500": "S&P 500", "NDX100": "Nasdaq-100 annual", "migration": "Moves between indices"}.get(nm, nm))
        _pct(ax); ax.legend(loc="upper left", fontsize=8)
    axs[0][0].set_ylabel("Cumulative abnormal return")
    fig.tight_layout()
    return _img(fig, "Cumulative abnormal return in event time by group")


def fig_dose(s: Study) -> str:
    d = s.tables["demand_quartiles"]
    sc = list(d.scope.unique())
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 2.9))
    ax = axs[0]
    for i, (k, c) in enumerate(zip(sc, (AQUA, "#6a4ce2", BLUE))):
        q = d[d.scope == k]; x = q.quartile + (i - (len(sc) - 1) / 2) * .16
        ax.errorbar(x, q.signed_run_up, yerr=1.96 * q.se, fmt="o", ms=7, color=c, lw=1.5,
                    label={"SP500": "S&P 500", "NDX100": "Nasdaq-100"}.get(k, k))
    ax.axhline(0, color=MUTE, lw=.8); ax.set_xticks([1, 2, 3, 4], ["Smallest", "2", "3", "Largest"])
    ax.set_xlabel("Quartile of demand pressure"); ax.set_title("Run-up in the direction of the flow"); _pct(ax)
    if len(sc) > 1:
        ax.legend(fontsize=8)
    ax = axs[1]
    y = s.tables["by_year"]
    first = [l for l in y.group.unique() if l.endswith(("add", "delete")) and not l.startswith("NDX")]
    for i, l in enumerate(sorted(first)):
        q = y[y.group == l]; c = BLUE if l.endswith("add") else ORANGE
        ax.bar(q.year + (i - .5) * .38, q.run_up, width=.34, color=c, label=l.replace("SP500", "S&P 500"))
    ax.axhline(0, color=MUTE, lw=.8); ax.set_title("Run-up by year"); _pct(ax); ax.legend(fontsize=8)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.tight_layout()
    return _img(fig, "Run-up by demand quartile and by year")


def fig_hf(s: Study) -> str:
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 2.9))
    col = dict(zip(("announce", "reversal", "anticipate"), (BLUE, ORANGE, AQUA)))
    for n, d in s.pnl.items():
        if len(d):
            axs[0].plot(d.index, d.cumsum() / s.cfg.nav, color=col[n], label=STRAT[n], lw=1.8)
        c = s.tables["capacity"].query("strategy == @n")
        if "net_pnl" in c and c.net_pnl.notna().any():
            axs[1].plot(c.nav / 1e6, c.net_pnl / 1e6, "o-", ms=5, color=col[n], label=STRAT[n])
    axs[0].set_title(f"Cumulative net P&L, % of {usd(s.cfg.nav)} NAV"); _pct(axs[0], d=1)
    axs[1].set_xscale("log"); axs[1].set_title("Total net P&L by fund size ($m)"); axs[1].set_xlabel("NAV, $m (log scale)")
    axs[1].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    for a in axs:
        a.axhline(0, color=MUTE, lw=.8); a.legend(fontsize=8)
    fig.tight_layout()
    return _img(fig, "Strategy P&L and capacity")


def fig_exec(s: Study) -> str:
    e = s.tables["execution"]; ix = list(e.index_id.unique())
    fig, axs = plt.subplots(1, len(ix), figsize=(9.6, 2.9), sharey=True, squeeze=False)
    for ax, k in zip(axs[0], ix):
        d = e[(e.index_id == k)].iloc[1:][::-1]; y = np.arange(len(d))
        ax.barh(y, d.net_bps, height=.55, color=BLUE)
        ax.errorbar(d.net_bps, y, xerr=1.96 * d.se, fmt="none", ecolor=INK, lw=1)
        ax.set_yticks(y, d.schedule); ax.axvline(0, color=MUTE, lw=.8); ax.grid(axis="x"); ax.grid(visible=False, axis="y")
        ax.set_title({"SP500": "S&P 500", "NDX100": "Nasdaq-100"}.get(k, k)); ax.set_xlabel("Net saving, bps of fund AUM per year")
    fig.tight_layout()
    return _img(fig, "Net saving from alternative execution schedules")


# --------------------------------------------------------------------- sections
def headline(s: Study) -> str:
    T = s.tables
    out = []
    e = T["event_study"]
    for l in e.group.unique():
        r = e[(e.group == l)].set_index("window")
        a, b, c = r.loc["run_up"], r.loc["drift"], r.loc["reversal"]
        out.append(f"<b>{html.escape(l)}</b>: {pc(a['mean'])} from announcement to trade close (t = {a['t']:.1f}, {_stars(a['p'])}), "
                   f"of which {pc(b['mean'])} (t = {b['t']:.1f}) after the first day. "
                   f"Next 20 days: {pc(c['mean'])} (t = {c['t']:.1f}).")
    st = T["strategies"]
    if "sharpe" in st:
        for _, r in st.iterrows():
            if np.isfinite(r.get("sharpe", np.nan)):
                out.append(f"<b>{STRAT[r.strategy]}</b> at {usd(r.nav)} NAV: net {usd(r.net_pnl)} over the test, "
                           f"Sharpe {r.sharpe:.2f}, {it(r.trades)} trades.")
    for _, r in T["passive_cost"].iterrows():
        if r.measure == "run_up":
            v = T["passive_cost"].query("index_id == @r.index_id and measure == 'reversal'").iloc[0]
            out.append(f"<b>{r.index_id} index funds</b>: {r.bps_per_year:.1f} bps of AUM a year (s.e. {r.se:.1f}) against "
                       f"the announcement price; {v.bps_per_year:.1f} bps (s.e. {v.se:.1f}) later reversed.")
    return "<ul>" + "".join(f"<li>{x}</li>" for x in out) + "</ul>"


def section(s: Study) -> str:
    T, syn = s.tables, s.panel.truth is not None
    title = {"real": "Real data: S&P 500 and Nasdaq-100", "synthetic": "Synthetic market with known impact"}.get(s.ds.name, s.ds.name)
    n = len(s.panel.ev)
    h = [f"<h2>{html.escape(title)}</h2>",
         f"<p>{n:,} stock changes on {s.panel.ev.cluster.nunique()} trade dates, "
         f"{s.panel.ev.trade_date.min():%b %Y} to {s.panel.ev.trade_date.max():%b %Y}. Returns are style-adjusted unless stated.</p>",
         headline(s)]
    h += ["<h3>1. Price effect of additions and deletions</h3>",
          "<p>A is the announcement close and E the close at which index funds trade. The shaded span is A to E, rescaled "
          "because its length varies. Bands are 95%, clustered by date."
          + (" Dashed lines are the impact built into the data." if syn else "") + "</p>", fig_paths(s)]
    e = T["event_study"].assign(window=lambda d: d.window.map(NAMES),
                                ci=lambda d: [f"{pc(a)} to {pc(b)}" if np.isfinite(a) else "–" for a, b in zip(d.lo, d.hi)])
    cols = dict(group="Group", window="Window", n="Stocks", dates="Dates", mean="Mean", median="Median", t="t (clustered)",
                t_kp="t (KP)", ci="95% bootstrap")
    if syn:
        cols["true"] = "True"
    h.append(_table(e, dict(n=it, dates=it, mean=pc, median=pc, t=f1, t_kp=f1, true=pc), cols))
    h += ["<h4>Does the benchmark matter?</h4><p>The placebo repeats the run-up window 40 days earlier. A placebo far from zero "
          "means the benchmark leaves the trend that got the stock selected in the first place.</p>",
          _table(T["benchmarks"], dict(run_up=pc, t=f1, placebo=pc, placebo_t=f1),
                 dict(group="Group", benchmark="Benchmark", run_up="Run-up", t="t", placebo="Placebo", placebo_t="Placebo t"))]
    h += ["<h3>2. Does more index demand mean more impact?</h3>", fig_dose(s)]
    f = T["impact_regressions"]
    f = f[f.window.isin(["announce", "drift", "run_up", "reversal"])].assign(window=lambda d: d.window.map(NAMES))
    cols = dict(scope="Sample", spec="Specification", window="Window", k="k", se="s.e.", t="t", n="Stocks")
    if syn:
        cols["true"] = "True k"
    h += ["<p>k is the impact coefficient in return = k × volatility × √(days of volume). In the market-cap row, k is the "
          "% price move per 1% of market cap bought.</p>", _table(f, dict(k=f2, se=lambda v: f"{v:.2f}", t=f1, n=it, true=f2), cols)]
    sh = T["impact_shape"]
    for _, r in sh.iterrows():
        # an interval this wide means the data do not identify the quantity
        g = "size exponent not identified" if r.gamma_hi - r.gamma_lo > 1 else \
            f"best-fitting size exponent {r.gamma_gamma:.2f} (95% {r.gamma_lo:.2f} to {r.gamma_hi:.2f})"
        v = "share of run-up that reverses not identified" if r.temporary_hi - r.temporary_lo > 1 else \
            f"share of run-up reversed within 20 days {r.temporary_share:.0%} (95% {r.temporary_lo:.0%} to {r.temporary_hi:.0%})"
        h.append(f"<p><b>{r.scope}</b>: {g}; {v}" + (f", true {r.temporary_true:.0%}" if syn else "") + ".</p>")
    h += ["<h3>3. Hedge-fund opportunity</h3>",
          "<p>Walk-forward: forecasts use only events that closed before each entry. Net of spread, market impact, borrow and hedge costs.</p>",
          fig_hf(s)]
    st = T["strategies"].assign(strategy=lambda d: d.strategy.map(STRAT))
    if "sharpe" in st:
        h.append(_table(st, dict(dates=it, trades=it, signal_mean=pc, signal_t=f1, gross_pnl=usd, costs=usd, net_pnl=usd,
                                 net_bps_per_trade=f1, sharpe=f2, max_drawdown=pc),
                        dict(strategy="Strategy", dates="Dates", trades="Trades", signal_mean="Avg move captured", signal_t="t",
                             gross_pnl="Gross", costs="Costs", net_pnl="Net", net_bps_per_trade="Net bps", sharpe="Sharpe",
                             max_drawdown="Max drawdown")))
    h += ["<h4>Where the money is</h4><p>Price move times net passive flow, per year. This is the ceiling for everyone trading "
          "against the flow, before costs. The run-in row is hindsight: stocks are added because they rose, so most of it is "
          "selection that no one could have earned without predicting the changes.</p>",
          _table(T["opportunity"].assign(window=lambda d: d.window.map(NAMES)), dict(usd_per_year=usd, se=usd, bps_of_flow=f1),
                 dict(window="Window", usd_per_year="$ per year", se="s.e.", bps_of_flow="bps of flow"))]
    c = T["passive_cost"].assign(measure=lambda d: d.measure.map({"run_up": "vs announcement price", "reversal": "later reversed"}))
    cols = dict(index_id="Index", measure="Measure", years="Years", bps_per_year="bps of AUM / year", se="s.e.", usd_per_year="$ per year")
    if syn:
        cols["true_bps"] = "True bps"
    h += ["<h3>4. Cost to passive funds</h3><p>The first measure is an upper bound, because some of the move may be information. "
          "The reversed part is the clean transfer. Neither shows up as tracking difference. Negative means the fund gained.</p>",
          _table(c, dict(years=it, bps_per_year=f2, se=lambda v: f"{v:.2f}", usd_per_year=usd, true_bps=f2), cols),
          f"<h4>Trading away from the benchmark close</h4><p>One {usd(s.cfg.fund_aum)} fund, after its own trading costs. "
          "Lines are 95% intervals.</p>", fig_exec(s),
          _table(T["execution"], dict(gross_bps=f2, tcost_bps=lambda v: f"{v:.2f}", net_bps=f2, te_bps=lambda v: f"{v:.1f}", se=lambda v: f"{v:.2f}"),
                 dict(index_id="Index", schedule="Schedule", gross_bps="Gross saving", tcost_bps="Trading cost", net_bps="Net saving",
                      se="s.e.", te_bps="Tracking error (bps / yr)"))]
    if s.ds.notes:
        h.append("<h4>Data limits</h4><ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in s.ds.notes) + "</ul>")
    return "\n".join(h)


CSS = """body{font:15px/1.55 system-ui,sans-serif;color:#191919;background:#fff;max-width:980px;margin:32px auto;padding:0 20px}
h1{font-size:26px;margin-bottom:4px}h2{font-size:21px;margin-top:48px;border-top:1px solid #ddd;padding-top:24px}h3{font-size:17px;margin-top:32px}
h4{font-size:15px;margin:22px 0 4px}p{max-width:75ch}li{max-width:85ch;margin:4px 0}img{width:100%;height:auto}.scroll{overflow-x:auto}
table{border-collapse:collapse;font-size:13px;margin:12px 0;font-variant-numeric:tabular-nums}th{color:#666;font-weight:600;text-align:right;vertical-align:bottom}
td{text-align:right;white-space:nowrap}th,td{padding:4px 10px;border-bottom:1px solid #e6e6e6}th:first-child,td:first-child{text-align:left}"""


def render(studies: list[Study], path: str | Path, mc: pd.DataFrame | None = None) -> None:
    body = "\n".join(section(s) for s in studies)
    if mc is not None:
        body += ("<h2>Can the estimators be trusted?</h2><p>Simulated markets, comparing each estimate with the impact built in. "
                 "The run-in is biased by construction: stocks enter an index because they have just risen. It should not be read as impact.</p>"
                 + _table(mc.assign(window=mc.window.map(NAMES)),
                          dict(true=lambda v: f"{v:+.4f}", estimate=lambda v: f"{v:+.4f}", bias=lambda v: f"{v:+.4f}",
                               rmse=lambda v: f"{v:.4f}", coverage=lambda v: f"{v:.0%}"),
                          dict(stat="Estimate", window="Window", model="Benchmark", true="True", estimate="Mean estimate", bias="Bias",
                               rmse="RMSE", coverage="95% interval covers truth")))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
                          f"<title>Index reconstitution study</title><style>{CSS}</style></head><body><h1>Index reconstitution study</h1>"
                          f"<p>Price impact, front-running opportunity and cost to passive funds.</p>{body}</body></html>")
