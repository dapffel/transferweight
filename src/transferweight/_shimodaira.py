"""Shimodaira-style density-ratio importance weighting."""

from __future__ import annotations

import numpy as np

from transferweight._base import BaseWeighter, normalize_clip
from transferweight._validation import (
    clip_bounds,
    feature_matrix,
    matching_n_features,
    nonnegative,
    probability,
    same_n_features,
)


class ShimodairaWeighter(BaseWeighter):
    """Density-ratio weights via shrinkage-regularised Mahalanobis distances.

    Parameters
    ----------
    shrink : float
        Covariance shrinkage toward diagonal (0 = full covariance, 1 = diagonal).
    sharpness : float
        Exponent controlling weight contrast. Higher = more aggressive reweighting.
    clip_lo : float
        Lower clipping bound (relative to mean weight after normalization).
    clip_hi : float
        Upper clipping bound (relative to mean weight after normalization).
    blend : float
        Blend factor toward uniform weights (0 = pure density-ratio, 1 = uniform).
    """

    def __init__(
        self,
        shrink: float = 0.50,
        sharpness: float = 2.00,
        clip_lo: float = 0.05,
        clip_hi: float = 20.0,
        blend: float = 0.0,
    ):
        probability(shrink, "shrink")
        nonnegative(sharpness, "sharpness")
        clip_bounds(clip_lo, clip_hi)
        probability(blend, "blend")

        self.shrink = shrink
        self.sharpness = sharpness
        self.clip_lo = clip_lo
        self.clip_hi = clip_hi
        self.blend = blend

        self._mu: np.ndarray | None = None
        self._sd: np.ndarray | None = None
        self._S_inv: np.ndarray | None = None
        self._mu_source_z: np.ndarray | None = None
        self._mu_target_z: np.ndarray | None = None
        self._n_features: int | None = None

    def fit(self, X_source: np.ndarray, X_target: np.ndarray) -> ShimodairaWeighter:
        X_source = feature_matrix(X_source, "X_source", min_rows=2)
        X_target = feature_matrix(X_target, "X_target")
        same_n_features(X_source, X_target)

        mu = X_source.mean(axis=0)
        sd = X_source.std(axis=0, ddof=1)
        sd[sd == 0] = 1e-9

        Z_source = (X_source - mu) / sd
        Z_target = (X_target - mu) / sd

        S = np.cov(Z_source, rowvar=False)
        if S.ndim == 0:
            S = np.atleast_2d(S)
        S_shrunk = (1 - self.shrink) * S + self.shrink * np.diag(np.diag(S))
        S_shrunk += np.eye(S.shape[0]) * 1e-6

        self._mu = mu
        self._sd = sd
        self._S_inv = np.linalg.inv(S_shrunk)
        self._mu_source_z = Z_source.mean(axis=0)
        self._mu_target_z = Z_target.mean(axis=0)
        self._n_features = X_source.shape[1]
        self._is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        X = feature_matrix(X, "X")
        matching_n_features(X, self._n_features)

        Z = (X - self._mu) / self._sd

        d2_target = np.sum(
            (Z - self._mu_target_z) @ self._S_inv * (Z - self._mu_target_z), axis=1
        )
        d2_source = np.sum(
            (Z - self._mu_source_z) @ self._S_inv * (Z - self._mu_source_z), axis=1
        )

        logw = self.sharpness * (-0.5) * (d2_target - d2_source)
        logw -= logw.max()
        w = np.exp(logw)
        if not np.all(np.isfinite(w)) or w.sum() <= 0:
            raise ValueError("could not compute finite importance weights")

        n = len(X)
        w *= n / w.sum()
        w = (1 - self.blend) * w + self.blend * w.mean()
        w *= n / w.sum()

        return normalize_clip(w, lo=self.clip_lo, hi=self.clip_hi)
