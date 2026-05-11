import numpy as np
import pytest

from transferweight import ShimodairaWeighter, diagnostics


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def weighted_data(rng):
    X_source = rng.standard_normal((200, 2))
    X_target = rng.standard_normal((150, 2)) + 2.0
    w = ShimodairaWeighter().fit_transform(X_source, X_target)
    return X_source, X_target, w


class TestWeightSummary:

    def test_keys(self, weighted_data):
        _, _, w = weighted_data
        s = diagnostics.weight_summary(w)
        assert set(s.keys()) == {"n", "mean", "std", "min", "max", "cv", "ess", "ess_ratio"}

    def test_values_finite(self, weighted_data):
        _, _, w = weighted_data
        s = diagnostics.weight_summary(w)
        for k, v in s.items():
            assert np.isfinite(v), f"{k} is not finite"

    def test_ess_ratio_between_0_and_1(self, weighted_data):
        _, _, w = weighted_data
        s = diagnostics.weight_summary(w)
        assert 0 < s["ess_ratio"] <= 1.0


class TestCentroidShift:

    def test_keys(self, weighted_data):
        X_source, X_target, w = weighted_data
        result = diagnostics.centroid_shift(X_source, X_target, w)
        assert "distance_unweighted" in result
        assert "distance_weighted" in result
        assert "reduction_pct" in result

    def test_weighting_reduces_distance(self, weighted_data):
        X_source, X_target, w = weighted_data
        result = diagnostics.centroid_shift(X_source, X_target, w)
        assert result["distance_weighted"] < result["distance_unweighted"]
        assert result["reduction_pct"] > 0

    def test_uniform_weights_no_shift(self, rng):
        X = rng.standard_normal((100, 2))
        w = np.ones(100)
        result = diagnostics.centroid_shift(X, X + 1.0, w)
        assert np.isclose(result["reduction_pct"], 0.0, atol=1e-10)


class TestPlots:

    def test_plot_weights_returns_axes(self, weighted_data):
        _, _, w = weighted_data
        ax = diagnostics.plot_weights(w)
        assert ax is not None
        import matplotlib.pyplot as plt
        plt.close("all")

    def test_plot_centroid_shift_returns_axes(self, weighted_data):
        X_source, X_target, w = weighted_data
        ax = diagnostics.plot_centroid_shift(X_source, X_target, w)
        assert ax is not None
        import matplotlib.pyplot as plt
        plt.close("all")

    def test_plot_with_feature_names(self, weighted_data):
        X_source, X_target, w = weighted_data
        ax = diagnostics.plot_centroid_shift(
            X_source, X_target, w, feature_names=["bio1", "bio12"],
        )
        assert ax.get_xlabel() == "bio1"
        import matplotlib.pyplot as plt
        plt.close("all")
