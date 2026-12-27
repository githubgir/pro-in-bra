"""Transaction-cost interface. Plug in a house model by implementing `cost_frac`."""
from __future__ import annotations

from typing import Protocol

import numpy as np


class CostModel(Protocol):
    def cost_frac(self, notional, adv, sigma, half_spread, days=1.0, impact_mult=1.0):
        """One-way cost as a fraction of notional."""


class SqrtCost:
    """cost = half spread + coef * sigma * sqrt(notional / (ADV * days))."""

    def __init__(self, coef: float = 0.7):
        self.coef = coef

    def cost_frac(self, notional, adv, sigma, half_spread, days=1.0, impact_mult=1.0):
        part = np.abs(notional) / (adv * days)
        return half_spread + impact_mult * self.coef * sigma * np.sqrt(part)


def spread_proxy(adv):
    """Half spread as a fraction, from ADV: about 30bp at $1m/day, 3bp at $100m/day."""
    return np.clip(30.0 * (np.asarray(adv) / 1e6) ** -0.5, 0.5, 60.0) / 1e4
