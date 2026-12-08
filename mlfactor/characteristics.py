"""The 94 Gu-Kelly-Xiu (2020) characteristics and their publication years.

Publication years follow Table A.6 of Gu, Kelly & Xiu (2020) / Green, Hand & Zhang (2017).
They are used to remove "factor hindsight": a characteristic published in year P enters
the predictor set from the June (P + 1) refit onwards (footnote 9 of Esakia & Goltz).
"""
from __future__ import annotations

PUB_YEAR: dict[str, int] = {
    "absacc": 2010, "acc": 1996, "aeavol": 2008, "age": 2005, "agr": 2008,
    "baspread": 1989, "beta": 1973, "betasq": 1973, "bm": 1985, "bm_ia": 2000,
    "cash": 2012, "cashdebt": 1989, "cashpr": 2009, "cfp": 2004, "cfp_ia": 2000,
    "chatoia": 2008, "chcsho": 2008, "chempia": 1994, "chinv": 2002, "chmom": 2006,
    "chpmia": 2008, "chtx": 2011, "cinvest": 2004, "convind": 2016, "currat": 1989,
    "depr": 1992, "divi": 1995, "divo": 1995, "dolvol": 2001, "dy": 1982,
    "ear": 2008, "egr": 2005, "ep": 1977, "gma": 2013, "grcapx": 2006,
    "grltnoa": 2003, "herf": 2006, "hire": 2014, "idiovol": 2003, "ill": 2002,
    "indmom": 1999, "invest": 2010, "lev": 1988, "lgr": 2005, "maxret": 2011,
    "mom12m": 1990, "mom1m": 1990, "mom36m": 1993, "mom6m": 1993, "ms": 2005,
    "mve_ia": 2000, "mvel1": 1981, "nincr": 1999, "operprof": 2015, "orgcap": 2013,
    "pchcapx_ia": 1998, "pchcurrat": 1989, "pchdepr": 1992, "pchgm_pchsale": 1998,
    "pchquick": 1989, "pchsale_pchinvt": 1998, "pchsale_pchrect": 1998,
    "pchsale_pchxsga": 1998, "pchsaleinv": 1989, "pctacc": 2011, "pricedelay": 2005,
    "ps": 2000, "quick": 1989, "rd": 2004, "rd_mve": 2006, "rd_sale": 2006,
    "realestate": 2010, "retvol": 2006, "roaq": 2010, "roavol": 2004, "roeq": 2015,
    "roic": 2007, "rsup": 2009, "salecash": 1989, "saleinv": 1989, "salerec": 1989,
    "secured": 2016, "securedind": 2016, "sgr": 1994, "sin": 2009, "sp": 1996,
    "std_dolvol": 2001, "std_turn": 2001, "stdacc": 2010, "stdcf": 2009, "tang": 2007,
    "tb": 2004, "turn": 1998, "zerotrade": 2006,
}

ALL_CHARS: list[str] = sorted(PUB_YEAR)
assert len(ALL_CHARS) == 94

# Fama-French (2018) six-factor characteristics: beta, size, value, momentum (12-1),
# operating profitability, investment (asset growth).
SPARSE_CHARS: list[str] = ["beta", "mvel1", "bm", "mom12m", "operprof", "agr"]


def nonsparse_known(refit_year: int) -> list[str]:
    """Characteristics publicly known at the June `refit_year` refit."""
    return [c for c in ALL_CHARS if PUB_YEAR[c] + 1 <= refit_year]


def sparse_known(refit_year: int) -> list[str]:
    """Footnote 9: FF3 until 1997, Carhart 4F 1997-2015, FF5 + momentum since 2015."""
    if refit_year < 1997:
        return ["beta", "mvel1", "bm"]
    if refit_year < 2015:
        return ["beta", "mvel1", "bm", "mom12m"]
    return list(SPARSE_CHARS)


def feature_set(info: str, hindsight: bool, refit_year: int) -> list[str]:
    if info == "sparse":
        return list(SPARSE_CHARS) if hindsight else sparse_known(refit_year)
    if info == "nonsparse":
        return list(ALL_CHARS) if hindsight else nonsparse_known(refit_year)
    raise ValueError(info)
