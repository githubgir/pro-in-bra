"""Public stand-ins for the paper's proprietary newspaper archive, plus long outcome series."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from qcore.data import fetch, ken_french

GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"
WSJ_URL = "http://structureofnews.com/data/download/Monthly_Topic_Attention_Theta.csv"
GOETZMANN_URL = ("https://som.yale.edu/sites/default/files/2021-12/"
                 "Price-Weighted-Index-Returns-2020-08-20.xls")
SHILLER_URL = "http://www.econ.yale.edu/~shiller/data/ie_data.xls"

# NBER peaks and troughs since 1899; a month counts as a recession after the peak through the trough.
NBER = [("1899-06", "1900-12"), ("1902-09", "1904-08"), ("1907-05", "1908-06"), ("1910-01", "1912-01"),
        ("1913-01", "1914-12"), ("1918-08", "1919-03"), ("1920-01", "1921-07"), ("1923-05", "1924-07"),
        ("1926-10", "1927-11"), ("1929-08", "1933-03"), ("1937-05", "1938-06"), ("1945-02", "1945-10"),
        ("1948-11", "1949-10"), ("1953-07", "1954-05"), ("1957-08", "1958-04"), ("1960-04", "1961-02"),
        ("1969-12", "1970-11"), ("1973-11", "1975-03"), ("1980-01", "1980-07"), ("1981-07", "1982-11"),
        ("1990-07", "1991-03"), ("2001-03", "2001-11"), ("2007-12", "2009-06"), ("2020-02", "2020-04")]


def _month_end(index) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(index).to_period("M").to_timestamp("M").normalize()


def gpr_news() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Newspaper-count themes from 1900 (Caldara-Iacoviello): 44 countries and 8 event categories.

    The tone channels are the shares of articles on geopolitical threats and on acts.
    """
    raw = pd.read_excel(io.BytesIO(fetch(GPR_URL)))
    raw.index = _month_end(raw["month"])
    themes = raw.filter(regex=r"^(GPRHC_|SHAREH_CAT_)").astype(float)
    themes = themes.rename(columns=lambda c: c.replace("GPRHC_", "country_").replace("SHAREH_CAT_", "category_"))
    return themes, raw[["GPRHT", "GPRHA"]].astype(float).set_axis(["threats", "acts"], axis=1)


def wsj_topics() -> tuple[pd.DataFrame, None]:
    """Attention to 180 Wall Street Journal topics, 1984-2017 (Bybee, Kelly, Manela & Xiu)."""
    raw = pd.read_csv(io.BytesIO(fetch(WSJ_URL)))
    raw.index = _month_end(raw.pop("date"))
    return raw.astype(float), None


def market_returns() -> pd.DataFrame:
    """Total US market return since 1815 and the T-bill rate since 1926.

    Goetzmann-Ibbotson-Peng price-weighted NYSE index to June 1926, CRSP value-weighted after.
    """
    old = pd.read_csv(io.BytesIO(fetch(GOETZMANN_URL)), index_col=0)["2020 Index Returns"]
    old.index = _month_end(pd.to_datetime(old.index, format="%b-%Y"))
    ff = ken_french("F-F_Research_Data_Factors")
    ff.index = _month_end(ff.index)
    new = ff["Mkt-RF"] + ff["RF"]
    full = pd.concat([old[old.index < new.index[0]], new])
    full = full.reindex(pd.date_range(full.index[0], full.index[-1], freq="ME"))
    return pd.DataFrame({"mkt": full, "rf": ff["RF"].reindex(full.index)}, index=full.index)


def macro_outcomes() -> pd.DataFrame:
    """Monthly inflation, change in the 10-year yield, NBER recession flag and realised volatility."""
    raw = pd.read_excel(io.BytesIO(fetch(SHILLER_URL)), sheet_name="Data", skiprows=7)
    raw = raw[pd.to_numeric(raw["Date"], errors="coerce").notna()]
    stamp = (raw["Date"].astype(float) * 100).round().astype(int).astype(str)
    raw.index = _month_end(pd.to_datetime(stamp, format="%Y%m"))
    cpi, gs10 = raw["CPI"].astype(float), raw["Rate GS10"].astype(float)
    out = pd.DataFrame({"inflation": np.log(cpi).diff(), "yield_change": gs10.diff()})
    periods = out.index.to_period("M")
    out["recession"] = 0.0
    for peak, trough in NBER:
        out.loc[(periods > pd.Period(peak)) & (periods <= pd.Period(trough)), "recession"] = 1.0
    daily = ken_french("F-F_Research_Data_Factors_daily")["Mkt-RF"]
    vol = daily.groupby(daily.index.to_period("M")).std() * np.sqrt(252)
    vol.index = vol.index.to_timestamp("M").normalize()
    out["volatility"] = vol.reindex(out.index)
    return out
