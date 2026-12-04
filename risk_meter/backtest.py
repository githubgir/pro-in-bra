"""Daily backtest of the risk meter as an on/off overlay on a US equity index."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def sample(signal: pd.Series, freq: str = "D") -> pd.Series:
    """Hold the signal between rebalance dates. freq: 'D' daily, 'W' weekly (last trading day), 'M' monthly."""
    signal = signal.dropna()
    if freq == "D":
        return signal
    last = signal.groupby(signal.index.to_period(freq)).tail(1)
    return last.reindex(signal.index).ffill()


def cash_returns(irx: pd.Series) -> pd.Series:
    """Daily T-bill return from the 13-week bill yield (in %)."""
    return (irx.ffill() / 100.0) / TRADING_DAYS


def run(index_px: pd.Series, exposure_signal: pd.Series, irx: pd.Series,
        cost_bps: float = 5.0, lag: int = 1) -> pd.DataFrame:
    """exposure_signal is the target equity weight decided at close t; it is applied from close t+lag.

    lag=1 means a signal observed at today's close is traded at tomorrow's close, so the
    first return earned is t+1 -> t+2. This is deliberately conservative (no look-ahead).
    """
    df = pd.DataFrame({"px": index_px, "sig": exposure_signal.astype(float)}).dropna()
    r_eq = df["px"].pct_change()
    r_cash = cash_returns(irx).reindex(df.index).fillna(0.0)
    w = df["sig"].shift(lag).shift(1)  # weight held over the return from t-1 to t
    turnover = w.diff().abs().fillna(0.0)
    strat = w * r_eq + (1 - w) * r_cash - turnover * cost_bps / 1e4
    out = pd.DataFrame({"bench": r_eq, "strategy": strat, "cash": r_cash, "weight": w,
                        "turnover": turnover}).dropna()
    return out


def perf_stats(r: pd.Series, rf: pd.Series | None = None) -> dict:
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / TRADING_DAYS
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(TRADING_DAYS)
    ex = r - (rf.reindex(r.index).fillna(0) if rf is not None else 0)
    sharpe = ex.mean() / r.std() * np.sqrt(TRADING_DAYS) if r.std() > 0 else np.nan
    dn = ex[ex < 0].std() * np.sqrt(TRADING_DAYS)
    dd = eq / eq.cummax() - 1
    mdd = dd.min()
    return {
        "CAGR": cagr, "Volatility": vol, "Sharpe": sharpe,
        "Sortino": ex.mean() * TRADING_DAYS / dn if dn > 0 else np.nan,
        "Max Drawdown": mdd, "Calmar": cagr / abs(mdd) if mdd < -0.01 else np.nan,
        "Worst Day": r.min(), "Best Day": r.max(),
        "Total Return": eq.iloc[-1] - 1,
    }


def drawdown(r: pd.Series) -> pd.Series:
    eq = (1 + r).cumprod()
    return eq / eq.cummax() - 1


def trade_stats(bt: pd.DataFrame) -> dict:
    w = bt["weight"]
    switches = int((w.diff().abs() > 0).sum())
    yrs = len(w) / TRADING_DAYS
    return {"Time invested": w.mean(), "Switches": switches, "Switches / yr": switches / yrs,
            "Avg turnover / yr": bt["turnover"].sum() / yrs}


def calendar_returns(r: pd.Series) -> pd.Series:
    return (1 + r).groupby(r.index.year).prod() - 1


def ten_month_sma_signal(px: pd.Series) -> pd.Series:
    """Classic 10-month SMA timing benchmark: invested if month-end close > 10-month SMA.

    Evaluated on the last trading day of each month and held until the next month-end.
    """
    px = px.dropna()
    month_end = px.groupby(px.index.to_period("M")).tail(1)
    on = (month_end > month_end.rolling(10).mean()).astype(float)
    on[month_end.rolling(10).mean().isna()] = np.nan
    return on.reindex(px.index).ffill()
