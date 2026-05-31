"""transferweight — Importance weighting for covariate-shift correction."""

__version__ = "0.1.0"

from transferweight import diagnostics
from transferweight._base import BaseWeighter, effective_sample_size, normalize_clip
from transferweight._domain_clf import DomainClassifierWeighter
from transferweight._iwcv import IWCVError, IWCVTuner
from transferweight._models import (
    BalanceFeature,
    BalanceSummary,
    CentroidShift,
    WeightSummary,
)
from transferweight._shimodaira import ShimodairaWeighter

__all__ = [
    "BaseWeighter",
    "BalanceFeature",
    "BalanceSummary",
    "CentroidShift",
    "ShimodairaWeighter",
    "DomainClassifierWeighter",
    "IWCVError",
    "IWCVTuner",
    "WeightSummary",
    "effective_sample_size",
    "normalize_clip",
    "diagnostics",
]
