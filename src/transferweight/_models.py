"""Structured public result models."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class TransferWeightModel(BaseModel):
    """Base model for structured transferweight outputs."""

    model_config = ConfigDict(frozen=True)


class WeightSummary(TransferWeightModel):
    """Summary statistics for an importance-weight vector."""

    n: int
    mean: float
    std: float
    min: float
    max: float
    cv: float
    ess: float
    ess_ratio: float


class CentroidShift(TransferWeightModel):
    """Centroid-shift diagnostic before and after weighting."""

    distance_unweighted: float
    distance_weighted: float
    reduction_pct: float
    source_centroid: list[float]
    weighted_centroid: list[float]
    target_centroid: list[float]


class BalanceFeature(TransferWeightModel):
    """Per-feature marginal balance diagnostic."""

    feature: str
    smd_unweighted: float
    smd_weighted: float
    variance_ratio_unweighted: float
    variance_ratio_weighted: float


class BalanceSummary(TransferWeightModel):
    """Feature-balance diagnostic before and after weighting."""

    features: list[BalanceFeature]
    smd_unweighted: list[float]
    smd_weighted: list[float]
    variance_ratio_unweighted: list[float]
    variance_ratio_weighted: list[float]
    max_abs_smd_unweighted: float
    max_abs_smd_weighted: float
    mean_abs_smd_unweighted: float
    mean_abs_smd_weighted: float
    max_variance_ratio_distance_unweighted: float
    max_variance_ratio_distance_weighted: float
