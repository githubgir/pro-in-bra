"""Annual accounting data from SEC XBRL frames, matched to monthly S&P 500 returns."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from qcore.data import fetch, sp500_constituents, yahoo_panel

FIRST_YEAR, LAST_YEAR = 2009, 2025
START, END = "2004-01-01", "2026-12-01"
FRAMES = "https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/{unit}/CY{year}{suffix}.json"

# name: (tags in order of preference, is it a balance-sheet item?)
CONCEPTS: dict[str, tuple[list[str], bool]] = {
    "assets": (["Assets"], True),
    "current_assets": (["AssetsCurrent"], True),
    "cash": (["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"], True),
    "receivables": (["AccountsReceivableNetCurrent", "ReceivablesNetCurrent"], True),
    "inventory": (["InventoryNet"], True),
    "ppe": (["PropertyPlantAndEquipmentNet",
             "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization"], True),
    "goodwill": (["Goodwill"], True),
    "intangibles": (["IntangibleAssetsNetExcludingGoodwill", "FiniteLivedIntangibleAssetsNet"], True),
    "liabilities": (["Liabilities"], True),
    "current_liabilities": (["LiabilitiesCurrent"], True),
    "payables": (["AccountsPayableCurrent", "AccountsPayableAndAccruedLiabilitiesCurrent"], True),
    "debt": (["LongTermDebt", "LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"], True),
    "equity": (["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"], True),
    "retained_earnings": (["RetainedEarningsAccumulatedDeficit"], True),
    "revenue": (["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet",
                 "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet"], False),
    "cogs": (["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"], False),
    "gross_profit": (["GrossProfit"], False),
    "sga": (["SellingGeneralAndAdministrativeExpense", "GeneralAndAdministrativeExpense"], False),
    "rnd": (["ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"], False),
    "depreciation": (["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet",
                      "DepreciationAndAmortization", "Depreciation"], False),
    "operating_income": (["OperatingIncomeLoss"], False),
    "interest": (["InterestExpense", "InterestExpenseDebt"], False),
    "tax": (["IncomeTaxExpenseBenefit"], False),
    "net_income": (["NetIncomeLoss", "ProfitLoss"], False),
    "cfo": (["NetCashProvidedByUsedInOperatingActivities",
             "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"], False),
    "capex": (["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"], False),
    "acquisitions": (["PaymentsToAcquireBusinessesNetOfCashAcquired"], False),
    "dividends": (["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"], False),
    "buybacks": (["PaymentsForRepurchaseOfCommonStock"], False),
    "stock_comp": (["ShareBasedCompensation"], False),
}
SHARES = ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]
# Not reported usually means none, for these items only.
ZERO_IF_MISSING = {"goodwill", "intangibles", "inventory", "rnd", "debt", "acquisitions", "dividends", "buybacks", "interest"}


def _frame(tag: str, year: int, instant: bool) -> pd.Series:
    """Value by CIK for one tag and calendar year (balance-sheet items at the fourth quarter-end)."""
    raw = fetch(FRAMES.format(tag=tag, unit="USD", year=year, suffix="Q4I" if instant else ""), missing_ok=True)
    if raw is None:
        return pd.Series(dtype=float)
    rows = json.loads(raw)["data"]
    return pd.Series({r["cik"]: float(r["val"]) for r in rows})


def accounting(ciks: pd.Index) -> dict[str, pd.DataFrame]:
    """Concept -> years x CIK. Later tags fill gaps left by earlier ones."""
    years = range(FIRST_YEAR - 1, LAST_YEAR + 1)
    jobs = [(name, tag, year, instant) for name, (tags, instant) in CONCEPTS.items() for tag in tags for year in years]
    with ThreadPoolExecutor(3) as pool:
        parts = list(pool.map(lambda j: _frame(j[1], j[2], j[3]).reindex(ciks), jobs))
    out: dict[str, pd.DataFrame] = {}
    for (name, _, year, _), values in zip(jobs, parts):
        table = out.setdefault(name, pd.DataFrame(np.nan, years, ciks))
        table.loc[year] = table.loc[year].fillna(values)
    reports = out["assets"].notna()
    for name in ZERO_IF_MISSING:
        out[name] = out[name].mask(out[name].isna() & reports, 0.0)
    out["gross_profit"] = out["gross_profit"].fillna(out["revenue"] - out["cogs"])
    out["liabilities"] = out["liabilities"].fillna(out["assets"] - out["equity"])
    return out


def later_splits(ticker: str) -> pd.Series:
    """Split ratios by date."""
    raw = fetch(f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}",
                {"period1": int(pd.Timestamp(START, tz="UTC").timestamp()), "period2": int(pd.Timestamp(END, tz="UTC").timestamp()),
                 "interval": "1d", "events": "div,splits"}, missing_ok=True)
    result = (json.loads(raw)["chart"]["result"] if raw else None) or [{}]
    events = result[0].get("events", {}).get("splits", {}).values()
    return pd.Series([e["numerator"] / e["denominator"] for e in events],
                     pd.to_datetime([e["date"] for e in events], unit="s"), dtype=float)


def filing_date(accession: str, period_end: str) -> pd.Timestamp:
    """Approximate filing date: the report season after the period, moved to the year in the accession number.

    A frame keeps the *latest* filing of each number, so a share count can come from a comparative column two
    years on and already be restated for a split in between.
    """
    guess = pd.Timestamp(period_end) + pd.Timedelta(days=75)
    filed = 2000 + int(accession.split("-")[1])
    return guess + pd.DateOffset(years=filed - guess.year)


def adjusted_shares(members: pd.DataFrame) -> pd.DataFrame:
    """Shares on today's split basis, comparable with Yahoo's split-adjusted close."""
    out = pd.DataFrame(np.nan, range(FIRST_YEAR - 1, LAST_YEAR + 1), members["ticker"])
    splits = {t: later_splits(t) for t in members["ticker"]}
    ticker_of = dict(zip(members["cik"], members["ticker"]))
    for tag in SHARES:
        for year in out.index:
            raw = fetch(FRAMES.format(tag=tag, unit="shares", year=year, suffix=""), missing_ok=True)
            for row in json.loads(raw)["data"] if raw else []:
                ticker = ticker_of.get(row["cik"])
                if ticker is None or not np.isnan(out.at[year, ticker]) or row["val"] <= 0:
                    continue
                history = splits[ticker]
                out.at[year, ticker] = row["val"] * history[history.index > filing_date(row["accn"], row["end"])].prod()
    # A few filings report shares in thousands or millions. Neighbouring years (past and future) expose those errors.
    typical = out.rolling(5, center=True, min_periods=1).median()
    return out.where((out / typical).ge(0.2) & (out / typical).le(5))


def load() -> dict:
    """Primitives (years x tickers), monthly returns and market equity.

    Fiscal data for calendar year t are used from July of t+1 to June of t+2.
    """
    members = sp500_constituents()
    adj_close = yahoo_panel([*members["ticker"], "SPY"], START, END)
    calendar = adj_close["close"]["SPY"].dropna().index
    # Alphabet, Fox and News Corp list two share classes with one set of accounts: keep the first.
    members = members[members["ticker"].isin(adj_close["close"].columns)].drop_duplicates("cik").reset_index(drop=True)
    tickers = members["ticker"]
    adj, close = (adj_close[k].reindex(calendar)[tickers] for k in ("adj", "close"))
    books = accounting(pd.Index(members["cik"]))
    books = {k: v.set_axis(tickers, axis=1) for k, v in books.items()}

    monthly = adj.groupby(calendar.to_period("M")).last()
    returns = monthly.pct_change(fill_method=None).loc["2005-02":]
    last_close = close.groupby(calendar.to_period("M")).last()
    cap = pd.DataFrame(np.nan, books["assets"].index, tickers)
    momentum, shares = cap.copy(), adjusted_shares(members)
    for year in cap.index:
        june = pd.Period(f"{year + 1}-06", "M")
        december = pd.Period(f"{year}-12", "M")
        if june not in last_close.index:
            continue
        cap.loc[year] = shares.loc[year] * last_close.loc[december]
        momentum.loc[year] = monthly.loc[june - 1] / monthly.loc[june - 12] - 1
    books["market_cap"] = cap
    return {"members": members, "books": books, "returns": returns, "momentum": momentum}
