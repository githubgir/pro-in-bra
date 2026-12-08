"""Statistics and table builders mirroring Tables 2-7 of the paper."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def nw_mean(x: pd.Series, lags: int = 4) -> tuple[float, float]:
    """Mean and Newey-West t-statistic."""
    x = pd.Series(x).dropna()
    res = sm.OLS(x.to_numpy(), np.ones((len(x), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(res.params[0]), float(res.tvalues[0])


def spanning_alpha(y: pd.Series, x: pd.Series, lags: int = 4) -> tuple[float, float]:
    """Intercept (and NW t-stat) from regressing strategy y on strategy x with a constant."""
    d = pd.concat([y, x], axis=1).dropna()
    res = sm.OLS(d.iloc[:, 0].to_numpy(), sm.add_constant(d.iloc[:, 1].to_numpy())).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(res.params[0]), float(res.tvalues[0])


def stars(t: float) -> str:
    a = abs(t)
    return "***" if a >= 2.576 else "**" if a >= 1.96 else "*" if a >= 1.645 else ""


def fmt(m: float, t: float, scale: float = 100.0) -> str:
    return f"{m * scale:.2f}{stars(t)} ({t:.2f})"


def two_by_two(r: dict[tuple[str, str], pd.Series], lags: int = 4) -> pd.DataFrame:
    """Table 3/6 layout. r keys: (info, model) -> monthly return series (decimal)."""
    out = pd.DataFrame(index=["Sparse", "Nonsparse", "Nonsparse minus Sparse"],
                       columns=["Linear", "Nonlinear", "Nonlinear minus Linear"], dtype=object)
    S = {(i, m): r[(i, m)] for i in ("sparse", "nonsparse") for m in ("linear", "nonlinear")}
    for i, row in (("sparse", "Sparse"), ("nonsparse", "Nonsparse")):
        for m, col in (("linear", "Linear"), ("nonlinear", "Nonlinear")):
            out.loc[row, col] = fmt(*nw_mean(S[(i, m)], lags))
        out.loc[row, "Nonlinear minus Linear"] = fmt(*nw_mean(S[(i, "nonlinear")] - S[(i, "linear")], lags))
    for m, col in (("linear", "Linear"), ("nonlinear", "Nonlinear")):
        out.loc["Nonsparse minus Sparse", col] = fmt(*nw_mean(S[("nonsparse", m)] - S[("sparse", m)], lags))
    out.loc["Nonsparse minus Sparse", "Nonlinear minus Linear"] = fmt(
        *nw_mean(S[("nonsparse", "nonlinear")] - S[("sparse", "linear")], lags))
    return out


def spanning_table(r: dict[tuple[str, str], pd.Series], lags: int = 4) -> pd.DataFrame:
    """Table 4/7 layout."""
    rows = {
        "Nonsparse over sparse (linear)": spanning_alpha(r[("nonsparse", "linear")], r[("sparse", "linear")], lags),
        "Nonsparse over sparse (nonlinear)": spanning_alpha(r[("nonsparse", "nonlinear")], r[("sparse", "nonlinear")], lags),
        "Nonlinear over linear (sparse)": spanning_alpha(r[("sparse", "nonlinear")], r[("sparse", "linear")], lags),
        "Nonlinear over linear (nonsparse)": spanning_alpha(r[("nonsparse", "nonlinear")], r[("nonsparse", "linear")], lags),
        "Nonlinear nonsparse over linear sparse": spanning_alpha(r[("nonsparse", "nonlinear")], r[("sparse", "linear")], lags),
    }
    return pd.Series({k: fmt(*v) for k, v in rows.items()}, name="alpha (t)").to_frame()


def oos_r2(y: np.ndarray, yhat: np.ndarray) -> float:
    """Out-of-sample R^2 against a zero forecast of cross-sectionally demeaned returns."""
    m = ~(np.isnan(y) | np.isnan(yhat))
    return 1.0 - np.sum((y[m] - yhat[m]) ** 2) / np.sum(y[m] ** 2)


def perf_summary(x: pd.Series) -> dict:
    x = x.dropna()
    return {"mean_%": 100 * x.mean(), "vol_%": 100 * x.std(), "ann_sharpe": np.sqrt(12) * x.mean() / x.std(),
            "t_nw": nw_mean(x)[1], "max_dd_%": 100 * float(((1 + x).cumprod() / (1 + x).cumprod().cummax() - 1).min())}
