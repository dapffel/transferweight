"""Domain-classifier importance weighting (requires scikit-learn)."""

from __future__ import annotations

import numpy as np

from transferweight._base import BaseWeighter, normalize_clip
from transferweight._validation import (
    clip_bounds,
    feature_matrix,
    matching_n_features,
    positive,
    same_n_features,
)


class DomainClassifierWeighter(BaseWeighter):
    """Importance weights via a logistic domain classifier.

    Trains a classifier to distinguish source from target samples,
    then converts predicted domain probabilities into importance weights.

    Requires ``scikit-learn``. Install with::

        pip install transferweight[domain-clf]

    Parameters
    ----------
    C : float
        Inverse regularization strength for the logistic classifier.
    clip_lo : float
        Lower clipping bound (relative to mean weight).
    clip_hi : float
        Upper clipping bound (relative to mean weight).
    """

    def __init__(
        self,
        C: float = 1.0,
        clip_lo: float = 0.05,
        clip_hi: float = 20.0,
    ):
        positive(C, "C")
        clip_bounds(clip_lo, clip_hi)

        self.C = C
        self.clip_lo = clip_lo
        self.clip_hi = clip_hi

        self._mu: np.ndarray | None = None
        self._sd: np.ndarray | None = None
        self._clf = None
        self._n_target: int = 0
        self._n_features: int | None = None

    def fit(
        self, X_source: np.ndarray, X_target: np.ndarray
    ) -> DomainClassifierWeighter:
        LogisticRegression = _import_sklearn()
        X_source = feature_matrix(X_source, "X_source", min_rows=2)
        X_target = feature_matrix(X_target, "X_target")
        same_n_features(X_source, X_target)

        mu = X_source.mean(axis=0)
        sd = X_source.std(axis=0, ddof=1)
        sd[sd == 0] = 1e-9

        Z_source = (X_source - mu) / sd
        Z_target = (X_target - mu) / sd

        X_all = np.vstack([Z_source, Z_target])
        y_all = np.concatenate([np.zeros(len(Z_source)), np.ones(len(Z_target))])

        clf = LogisticRegression(C=self.C, penalty="l2", solver="lbfgs", max_iter=1000)
        clf.fit(X_all, y_all)

        self._mu = mu
        self._sd = sd
        self._clf = clf
        self._n_target = len(X_target)
        self._n_features = X_source.shape[1]
        self._is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        X = feature_matrix(X, "X")
        matching_n_features(X, self._n_features)

        Z = (X - self._mu) / self._sd
        n = len(X)

        p = np.clip(self._clf.predict_proba(Z)[:, 1], 0.01, 0.99)
        w = (p / (1 - p)) * (n / self._n_target)

        return normalize_clip(w, lo=self.clip_lo, hi=self.clip_hi)


def _import_sklearn():
    try:
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression
    except ImportError:
        raise ImportError(
            "DomainClassifierWeighter requires scikit-learn. "
            "Install it with: pip install transferweight[domain-clf]"
        ) from None
