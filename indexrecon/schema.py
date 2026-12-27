"""Input data contract.

Wide frames are indexed by trading date with one column per stock_id. Everything
downstream consumes a `Dataset`, so proprietary data only has to be mapped here
(see `load_dir` for the on-disk layout).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    name: str
    returns: pd.DataFrame          # daily total returns
    dollar_volume: pd.DataFrame    # daily traded value
    mcap: pd.DataFrame             # (float) market cap, close
    events: pd.DataFrame           # event_id, index_id, announce_date, trade_date[, rank_date]
    weights: pd.DataFrame          # event_id, stock_id, w_before (actual), w_after (target)
    aum: pd.DataFrame              # index_id, date, passive_aum[, universe_aum]
    exposures: dict[str, pd.DataFrame] | None = None   # factor -> dates x stocks
    factor_returns: pd.DataFrame | None = None         # tradable factors, if no exposures
    half_spread_bps: pd.DataFrame | None = None
    predictions: pd.DataFrame | None = None            # event_id, stock_id, w_before, w_after
    truth: pd.DataFrame | None = None                  # synthetic only: injected daily impact
    notes: list[str] = field(default_factory=list)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.returns.index

    def validate(self) -> list[str]:
        """Raise on errors that would corrupt results; return softer warnings."""
        warn: list[str] = []
        idx = self.returns.index
        if not (idx.is_monotonic_increasing and idx.is_unique):
            raise ValueError("returns index must be sorted and unique")
        for nm in ("dollar_volume", "mcap"):
            f = getattr(self, nm)
            if not (f.index.equals(idx) and f.columns.equals(self.returns.columns)):
                raise ValueError(f"{nm} is not aligned with returns")
        ev = self.events
        if ev.event_id.duplicated().any():
            raise ValueError("duplicate event_id")
        for c in ("announce_date", "trade_date"):
            bad = ~ev[c].isin(idx)
            if bad.any():
                raise ValueError(f"{c} not a trading day for {ev.event_id[bad].tolist()[:5]}")
        if (ev.announce_date >= ev.trade_date).any():
            raise ValueError("announce_date must precede trade_date")
        for nm in ("weights", "predictions"):
            w = getattr(self, nm)
            if w is None:
                continue
            if w.duplicated(["event_id", "stock_id"]).any():
                raise ValueError(f"duplicate (event_id, stock_id) in {nm}")
            if not w.event_id.isin(ev.event_id).all():
                raise ValueError(f"{nm} refers to unknown events")
            if (w[["w_before", "w_after"]] < 0).any().any() or w[["w_before", "w_after"]].isna().any().any():
                raise ValueError(f"{nm} must be non-negative and complete (use 0 for non-members)")
        missing = set(self.weights.stock_id) - set(self.returns.columns)
        if missing:
            raise ValueError(f"{len(missing)} weighted stocks have no returns, e.g. {sorted(missing)[:5]}")
        s = self.weights.groupby("event_id")[["w_before", "w_after"]].sum()
        off = (s - 1).abs().max(axis=1) > 0.02
        if off.any():
            warn.append(f"{off.sum()} of {len(s)} events have weights that do not sum to 1 "
                        "(partial constituent list: funding trades are missing)")
        if not set(ev.index_id) <= set(self.aum.index_id):
            raise ValueError("every index needs AUM history")
        if self.exposures is None and self.factor_returns is None:
            warn.append("no exposures or factor returns: only market-adjusted results are possible")
        big = (self.returns.abs() > 1).sum().sum()
        if big:
            warn.append(f"{big} daily returns exceed +/-100%: check corporate actions")
        return warn


# ------------------------------------------------------------------ disk layout
def _read(folder: Path, stem: str, required=True) -> pd.DataFrame | None:
    for ext, fn in ((".parquet", pd.read_parquet), (".csv", pd.read_csv)):
        p = folder / f"{stem}{ext}"
        if p.exists():
            df = fn(p)
            for c in df.columns:
                if c == "date" or c.endswith("_date"):
                    df[c] = pd.to_datetime(df[c])
            if "stock_id" in df:
                df["stock_id"] = df["stock_id"].astype(str)
            return df
    if required:
        raise FileNotFoundError(f"{folder}/{stem}.csv or .parquet")
    return None


def load_dir(folder: str | Path) -> Dataset:
    """Build a Dataset from long-format files.

    panel      date, stock_id, ret, dollar_volume, mcap[, half_spread_bps]
    events     event_id, index_id, announce_date, trade_date[, rank_date]
    weights    event_id, stock_id, w_before, w_after
    aum        index_id, date, passive_aum[, universe_aum]
    exposures  date, stock_id, <one column per factor>          (optional)
    factor_returns  date, <one column per factor>               (optional)
    predictions     event_id, stock_id, w_before, w_after       (optional)
    """
    folder = Path(folder)
    panel = _read(folder, "panel")
    if panel.duplicated(["date", "stock_id"]).any():
        raise ValueError("duplicate (date, stock_id) rows in panel")
    wide = lambda c: panel.pivot(index="date", columns="stock_id", values=c).sort_index()
    ret = wide("ret")
    exp = _read(folder, "exposures", required=False)
    exposures = None
    if exp is not None:
        exposures = {
            f: exp.pivot(index="date", columns="stock_id", values=f)
                  .reindex(columns=ret.columns)
                  .reindex(ret.index.union(exp.date.unique())).ffill().reindex(ret.index)
            for f in exp.columns if f not in ("date", "stock_id")}
    fr = _read(folder, "factor_returns", required=False)
    ds = Dataset(
        name=folder.name, returns=ret, dollar_volume=wide("dollar_volume"), mcap=wide("mcap"),
        events=_read(folder, "events"), weights=_read(folder, "weights"), aum=_read(folder, "aum"),
        exposures=exposures,
        factor_returns=None if fr is None else fr.set_index("date").reindex(ret.index),
        half_spread_bps=wide("half_spread_bps") if "half_spread_bps" in panel else None,
        predictions=_read(folder, "predictions", required=False))
    ds.notes += ds.validate()
    return ds


def save_dir(ds: Dataset, folder: str | Path) -> None:
    """Write the layout read by `load_dir` (useful as a template)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    long = lambda df, nm: df.rename_axis(index="date", columns="stock_id").stack().rename(nm)
    cols = [long(ds.returns, "ret"), long(ds.dollar_volume, "dollar_volume"), long(ds.mcap, "mcap")]
    if ds.half_spread_bps is not None:
        cols.append(long(ds.half_spread_bps, "half_spread_bps"))
    pd.concat(cols, axis=1).reset_index().to_csv(folder / "panel.csv", index=False)
    for nm in ("events", "weights", "aum", "predictions"):
        if getattr(ds, nm) is not None:
            getattr(ds, nm).to_csv(folder / f"{nm}.csv", index=False)
    if ds.exposures is not None:
        pd.concat([long(v, k) for k, v in ds.exposures.items()], axis=1).reset_index() \
            .to_csv(folder / "exposures.csv", index=False)
    if ds.factor_returns is not None:
        ds.factor_returns.rename_axis("date").reset_index().to_csv(folder / "factor_returns.csv", index=False)
