"""Base classes, protocols, and shared utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

import numpy as np

from transferweight._validation import clip_bounds, weight_vector


@runtime_checkable
class Estimator(Protocol):
    """Minimal protocol for a supervised estimator (sklearn-compatible)."""

    def fit(
        self, X: np.ndarray, y: np.ndarray, *, sample_weight: np.ndarray | None = None
    ) -> None: ...
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


class BaseWeighter(ABC):
    """Abstract base for importance-weight estimators.

    Follows a sklearn-style fit/transform API:
    - ``fit(X_source, X_target)`` learns distribution statistics.
    - ``transform(X_source)`` returns importance weights for source samples.
    - ``fit_transform(X_source, X_target)`` does both in one call.
    """

    _is_fitted: bool = False

    @abstractmethod
    def fit(self, X_source: np.ndarray, X_target: np.ndarray) -> BaseWeighter:
        """Learn distribution statistics from source and target samples."""
        ...

    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Compute importance weights for the given source samples."""
        ...

    def fit_transform(self, X_source: np.ndarray, X_target: np.ndarray) -> np.ndarray:
        """Fit on source/target pair and return weights for X_source."""
        return self.fit(X_source, X_target).transform(X_source)

    def _check_is_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(
                f"{type(self).__name__} has not been fitted. Call fit() first."
            )


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish's effective sample size: (sum w)^2 / sum(w^2)."""
    weights = weight_vector(weights)
    if weights.sum() <= 0:
        raise ValueError("weights must have positive sum")
    return float(weights.sum() ** 2 / (weights**2).sum())


def normalize_clip(
    w: np.ndarray,
    lo: float = 0.1,
    hi: float = 10.0,
    iterations: int = 2,
) -> np.ndarray:
    """Normalize weights to mean 1 while respecting hard clipping bounds."""
    w = weight_vector(w)
    clip_bounds(lo, hi)

    total = w.sum()
    if total <= 0:
        raise ValueError("weights must have positive sum")

    w = np.clip(w / total * len(w), lo, hi)
    target_sum = float(len(w))

    for _ in range(max(iterations, 1) * len(w)):
        diff = target_sum - w.sum()
        if abs(diff) <= 1e-10:
            break
        adjustable = w < hi - 1e-12 if diff > 0 else w > lo + 1e-12
        if not np.any(adjustable):
            break
        w[adjustable] += diff / adjustable.sum()
        w = np.clip(w, lo, hi)

    return w
