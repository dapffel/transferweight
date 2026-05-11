"""Importance-Weighted Cross-Validation for tuning weighting hyperparameters."""

from __future__ import annotations

import numpy as np
from itertools import product
from typing import Callable

from transferweight._base import Estimator
from transferweight._shimodaira import ShimodairaWeighter
from transferweight._validation import (
    binary_labels,
    clip_bounds,
    feature_matrix,
    nonnegative,
    same_n_features,
)


class IWCVTuner:
    """Grid-search Shimodaira hyperparameters via importance-weighted CV.

    Evaluates combinations of ``shrink`` and ``sharpness`` by minimizing
    importance-weighted log-loss across K folds, then returns the best
    parameters as a dict.

    Parameters
    ----------
    shrinks : list of float
        Candidate shrinkage values.
    sharpnesses : list of float
        Candidate sharpness values.
    k_folds : int
        Number of cross-validation folds.

    Examples
    --------
    >>> from sklearn.linear_model import LogisticRegression
    >>> tuner = IWCVTuner()
    >>> best = tuner.select(
    ...     X_train, y_train, X_target,
    ...     make_estimator=LogisticRegression,
    ... )
    >>> weighter = ShimodairaWeighter(**best)
    """

    def __init__(
        self,
        shrinks: list[float] | None = None,
        sharpnesses: list[float] | None = None,
        k_folds: int = 3,
    ):
        self.shrinks = shrinks or [0.1, 0.5, 0.8]
        self.sharpnesses = sharpnesses or [0.5, 1.0, 2.0, 4.0]
        if not self.shrinks:
            raise ValueError("shrinks must be non-empty")
        if not self.sharpnesses:
            raise ValueError("sharpnesses must be non-empty")
        for shrink in self.shrinks:
            if not 0 <= shrink <= 1:
                raise ValueError("shrinks must contain values between 0 and 1")
        for sharpness in self.sharpnesses:
            nonnegative(sharpness, "sharpnesses")
        if not isinstance(k_folds, int) or k_folds < 2:
            raise ValueError("k_folds must be at least 2")
        self.k_folds = k_folds

    def select(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_target: np.ndarray,
        make_estimator: Callable[[], Estimator],
        base_clip: tuple[float, float] = (0.05, 20.0),
        seed: int = 42,
    ) -> dict:
        """Return a dict of best Shimodaira parameters.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
            Source training features.
        y : array of shape (n_samples,)
            Source training labels (binary).
        X_target : array of shape (n_target, n_features)
            Target domain features.
        make_estimator : callable
            Factory that returns a fresh estimator with ``.fit(X, y, sample_weight=)``
            and ``.predict_proba(X)`` methods.
        base_clip : tuple of (lo, hi)
            Clipping bounds to use during search and in the returned config.
        seed : int
            Random seed for fold assignment.

        Returns
        -------
        dict
            Keys: ``shrink``, ``sharpness``, ``clip_lo``, ``clip_hi``.
            Can be unpacked directly into ``ShimodairaWeighter(**result)``.
        """
        X = feature_matrix(X, "X", min_rows=2)
        y = binary_labels(y, "y")
        X_target = feature_matrix(X_target, "X_target")
        same_n_features(X, X_target)
        if len(y) != len(X):
            raise ValueError("X and y must have the same number of rows")
        clip_bounds(*base_clip)

        rng = np.random.default_rng(seed)
        fold_ids = np.tile(np.arange(1, self.k_folds + 1), len(X) // self.k_folds + 1)[:len(X)]
        rng.shuffle(fold_ids)

        best_loss = np.inf
        best_shrink = self.shrinks[0]
        best_sharpness = self.sharpnesses[0]

        for shrink, sharpness in product(self.shrinks, self.sharpnesses):
            loss = self._cv_loss(
                X, y, X_target, shrink, sharpness, base_clip,
                fold_ids, self.k_folds, make_estimator,
            )
            if loss < best_loss:
                best_loss = loss
                best_shrink, best_sharpness = shrink, sharpness

        return {
            "shrink": best_shrink,
            "sharpness": best_sharpness,
            "clip_lo": base_clip[0],
            "clip_hi": base_clip[1],
        }

    def _cv_loss(
        self, X, y, X_target, shrink, sharpness, clip,
        fold_ids, K, make_estimator,
    ) -> float:
        fold_losses = []
        for k in range(1, K + 1):
            val_idx = np.where(fold_ids == k)[0]
            trn_idx = np.where(fold_ids != k)[0]
            if len(trn_idx) < 20 or len(np.unique(y[trn_idx])) < 2:
                continue
            if len(val_idx) < 10 or len(np.unique(y[val_idx])) < 2:
                continue

            X_trn, y_trn = X[trn_idx], y[trn_idx]
            X_val, y_val = X[val_idx], y[val_idx]

            weighter = ShimodairaWeighter(
                shrink=shrink, sharpness=sharpness,
                clip_lo=clip[0], clip_hi=clip[1],
            )
            try:
                w_trn = weighter.fit_transform(X_trn, X_target)
            except Exception:
                w_trn = np.ones(len(X_trn))

            estimator = make_estimator()
            try:
                estimator.fit(X_trn, y_trn, sample_weight=w_trn)
            except Exception:
                continue

            w_val = _validation_weights(X_trn, X_val, X_target, shrink, sharpness, clip)
            if w_val is None:
                continue

            probs_val = _positive_class_probability(estimator.predict_proba(X_val))
            loss = -np.sum(
                w_val * (y_val * np.log(probs_val) + (1 - y_val) * np.log(1 - probs_val))
            )
            fold_losses.append(loss)

        return np.mean(fold_losses) if fold_losses else np.inf


def _validation_weights(
    X_trn: np.ndarray,
    X_val: np.ndarray,
    X_target: np.ndarray,
    shrink: float,
    sharpness: float,
    clip: tuple[float, float],
) -> np.ndarray | None:
    mu = X_trn.mean(axis=0)
    sd = X_trn.std(axis=0, ddof=1)
    sd[sd == 0] = 1e-9

    Z_trn = (X_trn - mu) / sd
    Z_val = (X_val - mu) / sd
    Z_tg = (X_target - mu) / sd

    S = np.cov(Z_trn, rowvar=False)
    if S.ndim == 0:
        S = np.atleast_2d(S)
    S = (1 - shrink) * S + shrink * np.diag(np.diag(S))
    S += np.eye(S.shape[0]) * 1e-6
    S_inv = np.linalg.inv(S)

    mu_trn_z = Z_trn.mean(axis=0)
    mu_tg_z = Z_tg.mean(axis=0)
    d2_tg = np.sum((Z_val - mu_tg_z) @ S_inv * (Z_val - mu_tg_z), axis=1)
    d2_tr = np.sum((Z_val - mu_trn_z) @ S_inv * (Z_val - mu_trn_z), axis=1)

    logw = sharpness * (-0.5) * (d2_tg - d2_tr)
    logw -= logw.max()
    w = np.exp(logw)
    if not np.all(np.isfinite(w)) or w.sum() <= 0:
        return None
    w = np.clip(w, clip[0] * w.mean(), clip[1] * w.mean())
    if w.sum() <= 0:
        return None
    w /= w.sum()
    return w


def _positive_class_probability(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs)
    if probs.ndim == 2:
        if probs.shape[1] < 2:
            raise ValueError("predict_proba must return at least two columns")
        probs = probs[:, 1]
    elif probs.ndim != 1:
        raise ValueError("predict_proba must return a one- or two-dimensional array")
    return np.clip(probs, 1e-15, 1 - 1e-15)
