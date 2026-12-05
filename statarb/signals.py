"""s-score trading state machine (Avellaneda & Lee 2010, eq. 15).

States per stock: 0 flat, +1 long residual, -1 short residual.

    flat  -> long   if s < -s_bo        (buy to open,   default 1.25)
    flat  -> short  if s > +s_so        (sell to open,  default 1.25)
    long  -> flat   if s > -s_bc        (close long,    default 0.50)
    short -> flat   if s < +s_sc        (close short,   default 0.75)

The exit thresholds are asymmetric, as in the paper. A position is also
closed when the stock fails the mean-reversion filter (kappa too small),
when it leaves the universe, or, optionally, after `max_holding` days:
a time stop that limits the damage when the OU regime breaks mid-trade.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Thresholds:
    s_bo: float = 1.25
    s_so: float = 1.25
    s_bc: float = 0.50
    s_sc: float = 0.75
    max_holding: int | None = None


def step_states(state: np.ndarray, age: np.ndarray, s: np.ndarray, valid: np.ndarray,
                th: Thresholds) -> tuple[np.ndarray, np.ndarray]:
    """Advance the state machine one day. Returns (new_state, new_age)."""
    s = np.where(np.isfinite(s), s, 0.0)
    new = state.copy()

    flat, long_, short = state == 0, state == 1, state == -1
    new[flat & valid & (s < -th.s_bo)] = 1
    new[flat & valid & (s > th.s_so)] = -1
    new[long_ & (s > -th.s_bc)] = 0
    new[short & (s < th.s_sc)] = 0
    new[~valid] = 0

    new_age = np.where((new != 0) & (new == state), age + 1, np.where(new != 0, 1, 0))
    if th.max_holding is not None:
        stop = new_age > th.max_holding
        new[stop] = 0
        new_age[stop] = 0
    return new, new_age
