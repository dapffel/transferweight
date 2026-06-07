import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from xferweight import DensityRatioWeighter, diagnostics


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def shifted_data(rng):
    X_source = rng.normal(size=(200, 3))
    X_target = rng.normal(loc=[1.0, -0.5, 0.5], size=(150, 3))
    return X_source, X_target


def sklearn_trainer(X_train, y_train):
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    return lambda X: clf.predict_proba(X)[:, 1]


def constant_predict(X):
    return np.full(len(X), 0.5)


class TestTrainerMode:
    def test_weights_shape_and_positive(self, shifted_data):
        X_source, X_target = shifted_data
        w = DensityRatioWeighter(trainer=sklearn_trainer)
        weights = w.fit_transform(X_source, X_target)
        assert weights.shape == (len(X_source),)
        assert np.all(weights > 0)

    def test_weights_mean_near_one(self, shifted_data):
        X_source, X_target = shifted_data
        w = DensityRatioWeighter(trainer=sklearn_trainer)
        weights = w.fit_transform(X_source, X_target)
        assert abs(weights.mean() - 1.0) < 0.1

    def test_fit_then_transform(self, shifted_data):
        X_source, X_target = shifted_data
        w = DensityRatioWeighter(trainer=sklearn_trainer)
        w.fit(X_source, X_target)
        weights = w.transform(X_source)
        assert weights.shape == (len(X_source),)

    def test_shifted_distributions_nonuniform(self, shifted_data):
        X_source, X_target = shifted_data
        w = DensityRatioWeighter(trainer=sklearn_trainer)
        weights = w.fit_transform(X_source, X_target)
        assert weights.std() > 0.1

    def test_trainer_receives_correct_shapes(self, shifted_data):
        X_source, X_target = shifted_data
        received = {}

        def spy_trainer(X_train, y_train):
            received["X_shape"] = X_train.shape
            received["y_shape"] = y_train.shape
            received["labels"] = np.unique(y_train)
            return constant_predict

        w = DensityRatioWeighter(trainer=spy_trainer)
        w.fit(X_source, X_target)

        assert received["X_shape"] == (len(X_source) + len(X_target), 3)
        assert received["y_shape"] == (len(X_source) + len(X_target),)
        np.testing.assert_array_equal(received["labels"], [0.0, 1.0])


class TestPredictFnMode:
    def test_constant_predict_near_uniform(self, shifted_data):
        X_source, X_target = shifted_data
        w = DensityRatioWeighter(predict_fn=constant_predict)
        weights = w.fit_transform(X_source, X_target)
        assert weights.std() < 0.05

    def test_skips_training(self, shifted_data):
        X_source, X_target = shifted_data
        w = DensityRatioWeighter(predict_fn=constant_predict)
        w.fit(X_source, X_target)
        weights = w.transform(X_source)
        assert weights.shape == (len(X_source),)

    def test_2d_predict_output(self, shifted_data):
        X_source, X_target = shifted_data

        def predict_2d(X):
            p = np.full(len(X), 0.5)
            return np.column_stack([1 - p, p])

        w = DensityRatioWeighter(predict_fn=predict_2d)
        weights = w.fit_transform(X_source, X_target)
        assert weights.shape == (len(X_source),)


class TestEdgeCases:
    def test_extreme_probabilities_clamped(self, shifted_data):
        X_source, X_target = shifted_data

        def extreme_predict(X):
            p = np.zeros(len(X))
            p[0] = 1.0
            p[1] = 0.0
            return p

        w = DensityRatioWeighter(predict_fn=extreme_predict, prob_eps=0.01)
        weights = w.fit_transform(X_source, X_target)
        assert np.all(np.isfinite(weights))

    def test_standardize_false(self, shifted_data):
        X_source, X_target = shifted_data
        w = DensityRatioWeighter(trainer=sklearn_trainer, standardize=False)
        weights = w.fit_transform(X_source, X_target)
        assert weights.shape == (len(X_source),)
        assert np.all(weights > 0)

    def test_nonfinite_predict_raises(self, shifted_data):
        X_source, X_target = shifted_data

        def bad_predict(X):
            return np.full(len(X), np.nan)

        w = DensityRatioWeighter(predict_fn=bad_predict)
        w.fit(X_source, X_target)
        with pytest.raises(RuntimeError, match="non-finite"):
            w.transform(X_source)


class TestValidation:
    def test_both_trainer_and_predict_raises(self):
        with pytest.raises(ValueError, match="Exactly one"):
            DensityRatioWeighter(trainer=sklearn_trainer, predict_fn=constant_predict)

    def test_neither_trainer_nor_predict_raises(self):
        with pytest.raises(ValueError, match="Exactly one"):
            DensityRatioWeighter()

    def test_invalid_clip_bounds(self):
        with pytest.raises(ValueError):
            DensityRatioWeighter(trainer=sklearn_trainer, clip_lo=5.0, clip_hi=2.0)

    def test_invalid_prob_eps(self):
        with pytest.raises(ValueError, match="prob_eps"):
            DensityRatioWeighter(trainer=sklearn_trainer, prob_eps=0.5)

    def test_transform_before_fit_raises(self, shifted_data):
        X_source, _ = shifted_data
        w = DensityRatioWeighter(trainer=sklearn_trainer)
        with pytest.raises(RuntimeError, match="not been fitted"):
            w.transform(X_source)

    def test_mismatched_features_raises(self, shifted_data):
        X_source, X_target = shifted_data
        w = DensityRatioWeighter(trainer=sklearn_trainer)
        w.fit(X_source, X_target)
        with pytest.raises(ValueError, match="features"):
            w.transform(np.ones((10, 5)))


class TestDiagnosticsIntegration:
    def test_weight_summary(self, shifted_data):
        X_source, X_target = shifted_data
        w = DensityRatioWeighter(trainer=sklearn_trainer)
        weights = w.fit_transform(X_source, X_target)
        summary = diagnostics.weight_summary(weights)
        assert summary.ess > 0
        assert summary.ess_ratio <= 1.0

    def test_centroid_shift(self, shifted_data):
        X_source, X_target = shifted_data
        w = DensityRatioWeighter(trainer=sklearn_trainer)
        weights = w.fit_transform(X_source, X_target)
        shift = diagnostics.centroid_shift(X_source, X_target, weights)
        assert shift.reduction_pct > 0
