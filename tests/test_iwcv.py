import numpy as np
import pytest

from transferweight import IWCVError, IWCVTuner, ShimodairaWeighter


class SimpleEstimator:
    """Minimal estimator satisfying the Estimator protocol."""

    def __init__(self):
        self._coef = None

    def fit(self, X, y, *, sample_weight=None):
        self._coef = np.zeros(X.shape[1])

    def predict_proba(self, X):
        return np.full(len(X), 0.5)


class SklearnLikeEstimator:
    """Estimator returning sklearn-style two-column probabilities."""

    def fit(self, X, y, *, sample_weight=None):
        self._coef = np.zeros(X.shape[1])

    def predict_proba(self, X):
        return np.column_stack(
            [
                np.full(len(X), 0.4),
                np.full(len(X), 0.6),
            ]
        )


class FailingEstimator:
    """Estimator that makes every candidate fail during fitting."""

    def fit(self, X, y, *, sample_weight=None):
        raise RuntimeError("fit failed")

    def predict_proba(self, X):
        return np.full(len(X), 0.5)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def binary_classification_data(rng):
    X_source = rng.standard_normal((200, 2))
    y = (X_source[:, 0] > 0).astype(float)
    X_target = rng.standard_normal((150, 2)) + 1.0
    return X_source, y, X_target


class TestIWCVTuner:

    def test_returns_valid_config(self, binary_classification_data):
        X, y, X_target = binary_classification_data
        tuner = IWCVTuner(shrinks=[0.3, 0.7], sharpnesses=[1.0, 2.0], k_folds=2)
        result = tuner.select(X, y, X_target, make_estimator=SimpleEstimator)
        assert "shrink" in result
        assert "sharpness" in result
        assert "clip_lo" in result
        assert "clip_hi" in result
        assert result["shrink"] in [0.3, 0.7]
        assert result["sharpness"] in [1.0, 2.0]

    def test_result_unpacks_into_weighter(self, binary_classification_data):
        X, y, X_target = binary_classification_data
        tuner = IWCVTuner(shrinks=[0.5], sharpnesses=[1.0], k_folds=2)
        result = tuner.select(X, y, X_target, make_estimator=SimpleEstimator)
        weighter = ShimodairaWeighter(**result)
        w = weighter.fit_transform(X, X_target)
        assert w.shape == (len(X),)

    def test_respects_base_clip(self, binary_classification_data):
        X, y, X_target = binary_classification_data
        clip = (0.1, 10.0)
        tuner = IWCVTuner(shrinks=[0.5], sharpnesses=[1.0], k_folds=2)
        result = tuner.select(
            X, y, X_target, make_estimator=SimpleEstimator, base_clip=clip
        )
        assert result["clip_lo"] == 0.1
        assert result["clip_hi"] == 10.0

    def test_accepts_sklearn_style_predict_proba(self, binary_classification_data):
        X, y, X_target = binary_classification_data
        tuner = IWCVTuner(shrinks=[0.5], sharpnesses=[1.0], k_folds=2)
        result = tuner.select(X, y, X_target, make_estimator=SklearnLikeEstimator)
        assert result["shrink"] == 0.5
        assert result["sharpness"] == 1.0

    def test_can_return_diagnostics(self, binary_classification_data):
        X, y, X_target = binary_classification_data
        tuner = IWCVTuner(shrinks=[0.5], sharpnesses=[1.0], k_folds=2)
        result, diagnostics = tuner.select(
            X,
            y,
            X_target,
            make_estimator=SimpleEstimator,
            return_diagnostics=True,
        )
        assert result["shrink"] == 0.5
        assert diagnostics["status"] == "ok"
        assert diagnostics["valid_candidates"] == 1
        assert diagnostics["best_params"] == result
        assert tuner.diagnostics_ == diagnostics

    def test_insufficient_data_raises_iwcv_error(self, rng):
        X = rng.standard_normal((15, 2))
        y = np.ones(15)
        X_target = rng.standard_normal((10, 2))
        tuner = IWCVTuner(shrinks=[0.3, 0.8], sharpnesses=[1.0], k_folds=3)
        with pytest.raises(
            IWCVError, match="no candidate produced a valid fold"
        ) as exc:
            tuner.select(X, y, X_target, make_estimator=SimpleEstimator)
        assert exc.value.diagnostics["status"] == "failed"
        assert tuner.diagnostics_ == exc.value.diagnostics

    def test_estimator_failures_are_reported(self, binary_classification_data):
        X, y, X_target = binary_classification_data
        tuner = IWCVTuner(shrinks=[0.5], sharpnesses=[1.0], k_folds=2)
        with pytest.raises(IWCVError) as exc:
            tuner.select(X, y, X_target, make_estimator=FailingEstimator)
        candidate = exc.value.diagnostics["candidates"][0]
        assert candidate["failed_folds"] == 2
        assert {fold["reason"] for fold in candidate["folds"]} == {
            "estimator_fit_failure"
        }
