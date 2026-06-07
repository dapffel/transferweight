"""Framework-agnostic density ratio estimation via domain classification."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from xferweight._base import BaseWeighter, normalize_clip
from xferweight._validation import (
    clip_bounds,
    feature_matrix,
    matching_n_features,
    positive,
    same_n_features,
)


class DensityRatioWeighter(BaseWeighter):
    """Importance weights via a user-supplied domain classifier.

    Framework-agnostic: you provide either a trainer function that builds a
    classifier, or a pre-trained predict function. Works with PyTorch,
    TensorFlow, JAX, sklearn, or any callable.

    Parameters
    ----------
    trainer : callable, optional
        ``(X_train, y_train) -> predict_fn`` where predict_fn maps features to
        P(target|x). Called during fit() with concatenated source (label=0) and
        target (label=1) data.
    predict_fn : callable, optional
        Pre-trained ``(X) -> P(target|x)`` function. If provided, fit() skips
        training and only stores metadata for ratio correction.
        Exactly one of trainer or predict_fn must be given.
    clip_lo : float
        Lower clipping bound for normalized weights.
    clip_hi : float
        Upper clipping bound for normalized weights.
    prob_eps : float
        Epsilon for clamping probabilities away from 0 and 1.
    standardize : bool
        Whether to standardize features using source statistics before passing
        to the trainer/predict_fn.
    """

    def __init__(
        self,
        trainer: Callable[[np.ndarray, np.ndarray], Callable[[np.ndarray], np.ndarray]] | None = None,
        predict_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        clip_lo: float = 0.05,
        clip_hi: float = 20.0,
        prob_eps: float = 0.01,
        standardize: bool = True,
    ):
        if trainer is None and predict_fn is None:
            raise ValueError("Exactly one of 'trainer' or 'predict_fn' must be provided")
        if trainer is not None and predict_fn is not None:
            raise ValueError("Exactly one of 'trainer' or 'predict_fn' must be provided")
        if not callable(trainer or predict_fn):
            raise TypeError("trainer/predict_fn must be callable")

        clip_bounds(clip_lo, clip_hi)
        positive(prob_eps, "prob_eps")
        if prob_eps >= 0.5:
            raise ValueError("prob_eps must be less than 0.5")

        self._trainer = trainer
        self._predict_fn = predict_fn
        self.clip_lo = clip_lo
        self.clip_hi = clip_hi
        self.prob_eps = prob_eps
        self.standardize = standardize

        self._mu: np.ndarray | None = None
        self._sd: np.ndarray | None = None
        self._n_target: int = 0
        self._n_features: int = 0

    def fit(self, X_source: np.ndarray, X_target: np.ndarray) -> DensityRatioWeighter:
        """Fit the weighter on source and target data.

        If a trainer was provided, trains the domain classifier on the
        concatenated source/target data. If predict_fn was provided, stores
        metadata needed for ratio correction.
        """
        X_source = feature_matrix(X_source, "X_source", min_rows=2)
        X_target = feature_matrix(X_target, "X_target")
        same_n_features(X_source, X_target)

        self._n_features = X_source.shape[1]
        self._n_target = len(X_target)

        if self.standardize:
            self._mu = X_source.mean(axis=0)
            self._sd = X_source.std(axis=0, ddof=1)
            self._sd[self._sd == 0] = 1e-9
            Z_source = (X_source - self._mu) / self._sd
            Z_target = (X_target - self._mu) / self._sd
        else:
            self._mu = None
            self._sd = None
            Z_source = X_source
            Z_target = X_target

        if self._trainer is not None:
            X_all = np.vstack([Z_source, Z_target])
            y_all = np.concatenate([np.zeros(len(Z_source)), np.ones(len(Z_target))])
            self._predict_fn = self._trainer(X_all, y_all)

        self._is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Compute importance weights for the given source samples."""
        self._check_is_fitted()
        X = feature_matrix(X, "X")
        matching_n_features(X, self._n_features, "X")

        if self._mu is not None:
            Z = (X - self._mu) / self._sd
        else:
            Z = X

        p = np.asarray(self._predict_fn(Z), dtype=float)
        if p.ndim == 2:
            p = p[:, 1]
        p = p.ravel()

        if not np.all(np.isfinite(p)):
            raise RuntimeError("predict_fn returned non-finite values")

        p = np.clip(p, self.prob_eps, 1.0 - self.prob_eps)

        n = len(X)
        w = (p / (1 - p)) * (n / self._n_target)

        return normalize_clip(w, lo=self.clip_lo, hi=self.clip_hi)
