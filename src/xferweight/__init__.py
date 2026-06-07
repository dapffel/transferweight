"""xferweight — Importance weighting for covariate-shift correction."""

__version__ = "0.2.0"

from xferweight import diagnostics
from xferweight._base import BaseWeighter, effective_sample_size, normalize_clip
from xferweight._density_ratio import DensityRatioWeighter
from xferweight._domain_clf import DomainClassifierWeighter
from xferweight._iwcv import IWCVError, IWCVTuner
from xferweight._models import (
    BalanceFeature,
    BalanceSummary,
    CentroidShift,
    WeightSummary,
)
from xferweight._shimodaira import ShimodairaWeighter

__all__ = [
    "BaseWeighter",
    "BalanceFeature",
    "BalanceSummary",
    "CentroidShift",
    "ShimodairaWeighter",
    "DensityRatioWeighter",
    "DomainClassifierWeighter",
    "IWCVError",
    "IWCVTuner",
    "WeightSummary",
    "effective_sample_size",
    "normalize_clip",
    "diagnostics",
]
