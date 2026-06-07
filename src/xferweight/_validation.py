"""Small validation helpers for public NumPy-facing APIs."""

from __future__ import annotations

import numpy as np


def feature_matrix(X, name: str, *, min_rows: int = 1) -> np.ndarray:
    """Return X as a finite 2D float array."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"{name} must be a 2D array")
    if X.shape[0] < min_rows:
        raise ValueError(f"{name} must have at least {min_rows} rows")
    if X.shape[1] == 0:
        raise ValueError(f"{name} must have at least one feature")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{name} must contain only finite values")
    return X


def weight_vector(weights, name: str = "weights") -> np.ndarray:
    """Return weights as a finite, non-negative 1D float array."""
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1:
        raise ValueError(f"{name} must be a 1D array")
    if len(weights) == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(weights)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any(weights < 0):
        raise ValueError(f"{name} must be non-negative")
    return weights


def binary_labels(y, name: str = "y") -> np.ndarray:
    """Return y as a finite 1D binary float array."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 1:
        raise ValueError(f"{name} must be a 1D array")
    if len(y) == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(y)):
        raise ValueError(f"{name} must contain only finite values")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError(f"{name} must contain binary labels encoded as 0 and 1")
    return y


def same_n_features(X_source: np.ndarray, X_target: np.ndarray) -> None:
    if X_source.shape[1] != X_target.shape[1]:
        raise ValueError("X_source and X_target must have the same number of features")


def matching_n_features(X: np.ndarray, n_features: int, name: str = "X") -> None:
    if X.shape[1] != n_features:
        raise ValueError(f"{name} must have {n_features} features")


def clip_bounds(lo: float, hi: float) -> None:
    if lo <= 0 or hi <= 0 or lo > hi:
        raise ValueError("clip bounds must satisfy 0 < lo <= hi")
    if lo > 1 or hi < 1:
        raise ValueError("clip bounds must contain 1 to produce mean-one weights")


def probability(value: float, name: str) -> None:
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1")


def nonnegative(value: float, name: str) -> None:
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def positive(value: float, name: str) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive")
