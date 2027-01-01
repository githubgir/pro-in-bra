"""CorrFlow: flow matching for correlation matrices in generalized Fisher coordinates."""

from .data import CorrelationDataset, rolling_correlations, simulate_returns
from .flow import CorrFlow, TrainConfig
from .gft import gft, inverse_gft, to_hollow, vecl
from .model import VelocityNet

__all__ = [
    "CorrFlow",
    "CorrelationDataset",
    "TrainConfig",
    "VelocityNet",
    "gft",
    "inverse_gft",
    "rolling_correlations",
    "simulate_returns",
    "to_hollow",
    "vecl",
]
