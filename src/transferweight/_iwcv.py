"""Importance-Weighted Cross-Validation for tuning weighting hyperparameters."""

from __future__ import annotations

from collections.abc import Callable
from itertools import product
from typing import Any

import numpy as np

from transferweight._base import Estimator
from transferweight._shimodaira import ShimodairaWeighter
from transferweight._validation import (
    binary_labels,
    clip_bounds,
    feature_matrix,
    nonnegative,
    same_n_features,
)


class IWCVError(RuntimeError):
    """Raised when IWCV cannot evaluate any candidate reliably."""

    def __init__(self, message: str, diagnostics: dict[str, Any]):
        super().__init__(message)
        self.diagnostics = diagnostics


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
        self.diagnostics_: dict[str, Any] | None = None

    def select(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_target: np.ndarray,
        make_estimator: Callable[[], Estimator],
        base_clip: tuple[float, float] = (0.05, 20.0),
        seed: int = 42,
        return_diagnostics: bool = False,
    ) -> dict | tuple[dict, dict[str, Any]]:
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
        return_diagnostics : bool
            If True, return ``(best_params, diagnostics)``. Diagnostics are also
            stored on ``diagnostics_`` after every call.

        Returns
        -------
        dict or tuple
            Best parameter dict, or ``(best_params, diagnostics)`` when
            ``return_diagnostics=True``. The parameter dict can be unpacked
            directly into ``ShimodairaWeighter(**result)``.

        Raises
        ------
        IWCVError
            If no candidate produces at least one valid fold. The exception has
            a ``diagnostics`` attribute with per-candidate and per-fold details.
        """
        X = feature_matrix(X, "X", min_rows=2)
        y = binary_labels(y, "y")
        X_target = feature_matrix(X_target, "X_target")
        same_n_features(X, X_target)
        if len(y) != len(X):
            raise ValueError("X and y must have the same number of rows")
        clip_bounds(*base_clip)

        rng = np.random.default_rng(seed)
        fold_ids = _stratified_fold_ids(y, self.k_folds, rng)

        best_loss = np.inf
        best_params: dict | None = None
        diagnostics: dict[str, Any] = {
            "status": "running",
            "k_folds": self.k_folds,
            "n_samples": len(X),
            "n_target": len(X_target),
            "n_candidates": len(self.shrinks) * len(self.sharpnesses),
            "candidates": [],
        }

        for shrink, sharpness in product(self.shrinks, self.sharpnesses):
            candidate = self._cv_loss(
                X,
                y,
                X_target,
                shrink,
                sharpness,
                base_clip,
                fold_ids,
                self.k_folds,
                make_estimator,
            )
            diagnostics["candidates"].append(candidate)
            loss = candidate["loss"]
            if np.isfinite(loss) and loss < best_loss:
                best_loss = loss
                best_params = {
                    "shrink": shrink,
                    "sharpness": sharpness,
                    "clip_lo": base_clip[0],
                    "clip_hi": base_clip[1],
                }

        valid_candidates = sum(
            candidate["valid_folds"] > 0 for candidate in diagnostics["candidates"]
        )
        diagnostics["valid_candidates"] = valid_candidates
        diagnostics["failed_candidates"] = (
            diagnostics["n_candidates"] - valid_candidates
        )

        if best_params is None:
            diagnostics["status"] = "failed"
            self.diagnostics_ = diagnostics
            raise IWCVError(_format_iwcv_failure(diagnostics), diagnostics)

        diagnostics["status"] = "ok"
        diagnostics["best_loss"] = float(best_loss)
        diagnostics["best_params"] = best_params
        self.diagnostics_ = diagnostics

        if return_diagnostics:
            return best_params, diagnostics
        return best_params

    def _cv_loss(
        self,
        X,
        y,
        X_target,
        shrink,
        sharpness,
        clip,
        fold_ids,
        K,
        make_estimator,
    ) -> dict[str, Any]:
        fold_losses = []
        result: dict[str, Any] = {
            "shrink": shrink,
            "sharpness": sharpness,
            "loss": np.inf,
            "valid_folds": 0,
            "skipped_folds": 0,
            "failed_folds": 0,
            "folds": [],
        }
        for k in range(1, K + 1):
            val_idx = np.where(fold_ids == k)[0]
            trn_idx = np.where(fold_ids != k)[0]
            fold_info: dict[str, Any] = {
                "fold": k,
                "n_train": len(trn_idx),
                "n_validation": len(val_idx),
            }

            if len(trn_idx) < 20 or len(np.unique(y[trn_idx])) < 2:
                fold_info.update(
                    {"status": "skipped", "reason": "insufficient_training_data"}
                )
                result["skipped_folds"] += 1
                result["folds"].append(fold_info)
                continue
            if len(val_idx) < 10 or len(np.unique(y[val_idx])) < 2:
                fold_info.update(
                    {"status": "skipped", "reason": "insufficient_validation_data"}
                )
                result["skipped_folds"] += 1
                result["folds"].append(fold_info)
                continue

            X_trn, y_trn = X[trn_idx], y[trn_idx]
            X_val, y_val = X[val_idx], y[val_idx]

            weighter = ShimodairaWeighter(
                shrink=shrink,
                sharpness=sharpness,
                clip_lo=clip[0],
                clip_hi=clip[1],
            )
            try:
                w_trn = weighter.fit_transform(X_trn, X_target)
            except Exception as exc:
                fold_info.update(
                    {
                        "status": "failed",
                        "reason": "training_weight_failure",
                        "error": str(exc),
                    }
                )
                result["failed_folds"] += 1
                result["folds"].append(fold_info)
                continue

            estimator = make_estimator()
            try:
                estimator.fit(X_trn, y_trn, sample_weight=w_trn)
            except Exception as exc:
                fold_info.update(
                    {
                        "status": "failed",
                        "reason": "estimator_fit_failure",
                        "error": str(exc),
                    }
                )
                result["failed_folds"] += 1
                result["folds"].append(fold_info)
                continue

            try:
                w_val = _validation_weights(
                    X_trn, X_val, X_target, shrink, sharpness, clip
                )
                probs_val = _positive_class_probability(estimator.predict_proba(X_val))
                if len(probs_val) != len(y_val):
                    raise ValueError("predict_proba returned the wrong number of rows")
                loss = -np.sum(
                    w_val
                    * (y_val * np.log(probs_val) + (1 - y_val) * np.log(1 - probs_val))
                )
                if not np.isfinite(loss):
                    raise ValueError("validation loss is not finite")
            except Exception as exc:
                fold_info.update(
                    {
                        "status": "failed",
                        "reason": "validation_loss_failure",
                        "error": str(exc),
                    }
                )
                result["failed_folds"] += 1
                result["folds"].append(fold_info)
                continue

            fold_losses.append(loss)
            fold_info.update({"status": "ok", "loss": float(loss)})
            result["valid_folds"] += 1
            result["folds"].append(fold_info)

        if fold_losses:
            result["loss"] = float(np.mean(fold_losses))
            result["status"] = "ok"
        else:
            result["status"] = "failed"
        return result


def _validation_weights(
    X_trn: np.ndarray,
    X_val: np.ndarray,
    X_target: np.ndarray,
    shrink: float,
    sharpness: float,
    clip: tuple[float, float],
) -> np.ndarray:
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
        raise ValueError("validation weights are not finite")
    w = np.clip(w, clip[0] * w.mean(), clip[1] * w.mean())
    if w.sum() <= 0:
        raise ValueError("validation weights have non-positive sum")
    w /= w.sum()
    return w


def _stratified_fold_ids(
    y: np.ndarray,
    k_folds: int,
    rng: np.random.Generator,
) -> np.ndarray:
    fold_ids = np.empty(len(y), dtype=int)
    for label in (0.0, 1.0):
        label_idx = np.where(y == label)[0]
        rng.shuffle(label_idx)
        assignments = np.tile(
            np.arange(1, k_folds + 1),
            len(label_idx) // k_folds + 1,
        )[: len(label_idx)]
        fold_ids[label_idx] = assignments
    return fold_ids


def _format_iwcv_failure(diagnostics: dict[str, Any]) -> str:
    reason_counts: dict[str, int] = {}
    for candidate in diagnostics["candidates"]:
        for fold in candidate["folds"]:
            reason = fold.get("reason", "unknown")
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

    if reason_counts:
        reasons = ", ".join(
            f"{reason}={count}" for reason, count in sorted(reason_counts.items())
        )
    else:
        reasons = "no folds were evaluated"

    return (
        "IWCV failed: no candidate produced a valid fold. "
        f"Fold outcomes: {reasons}. "
        "Inspect IWCVError.diagnostics or IWCVTuner.diagnostics_ for details."
    )


def _positive_class_probability(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs)
    if probs.ndim == 2:
        if probs.shape[1] < 2:
            raise ValueError("predict_proba must return at least two columns")
        probs = probs[:, 1]
    elif probs.ndim != 1:
        raise ValueError("predict_proba must return a one- or two-dimensional array")
    return np.clip(probs, 1e-15, 1 - 1e-15)
