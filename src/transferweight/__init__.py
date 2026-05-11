"""transferweight — Importance weighting for covariate-shift correction."""

__version__ = "0.1.0"

from transferweight._base import BaseWeighter, effective_sample_size, normalize_clip
from transferweight._shimodaira import ShimodairaWeighter
from transferweight._domain_clf import DomainClassifierWeighter
from transferweight._iwcv import IWCVTuner
from transferweight import diagnostics

__all__ = [
    "BaseWeighter",
    "ShimodairaWeighter",
    "DomainClassifierWeighter",
    "IWCVTuner",
    "effective_sample_size",
    "normalize_clip",
    "diagnostics",
]
