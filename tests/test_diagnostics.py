import numpy as np
import pytest

from transferweight import (
    BalanceSummary,
    CentroidShift,
    ShimodairaWeighter,
    WeightSummary,
    diagnostics,
)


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
        assert isinstance(s, WeightSummary)
        assert set(s.model_dump().keys()) == {
            "n",
            "mean",
            "std",
            "min",
            "max",
            "cv",
            "ess",
            "ess_ratio",
        }

    def test_values_finite(self, weighted_data):
        _, _, w = weighted_data
        s = diagnostics.weight_summary(w)
        for k, v in s.model_dump().items():
            assert np.isfinite(v), f"{k} is not finite"

    def test_ess_ratio_between_0_and_1(self, weighted_data):
        _, _, w = weighted_data
        s = diagnostics.weight_summary(w)
        assert 0 < s.ess_ratio <= 1.0


class TestCentroidShift:

    def test_keys(self, weighted_data):
        X_source, X_target, w = weighted_data
        result = diagnostics.centroid_shift(X_source, X_target, w)
        assert isinstance(result, CentroidShift)
        assert "distance_unweighted" in result.model_dump()
        assert "distance_weighted" in result.model_dump()
        assert "reduction_pct" in result.model_dump()

    def test_weighting_reduces_distance(self, weighted_data):
        X_source, X_target, w = weighted_data
        result = diagnostics.centroid_shift(X_source, X_target, w)
        assert result.distance_weighted < result.distance_unweighted
        assert result.reduction_pct > 0

    def test_uniform_weights_no_shift(self, rng):
        X = rng.standard_normal((100, 2))
        w = np.ones(100)
        result = diagnostics.centroid_shift(X, X + 1.0, w)
        assert np.isclose(result.reduction_pct, 0.0, atol=1e-10)


class TestBalanceSummary:

    def test_balance_summary_keys(self, weighted_data):
        X_source, X_target, w = weighted_data
        result = diagnostics.balance_summary(X_source, X_target, w)
        assert isinstance(result, BalanceSummary)
        assert "features" in result.model_dump()
        assert "smd_unweighted" in result.model_dump()
        assert "smd_weighted" in result.model_dump()
        assert "variance_ratio_unweighted" in result.model_dump()
        assert "variance_ratio_weighted" in result.model_dump()
        assert len(result.features) == X_source.shape[1]

    def test_weighting_reduces_mean_imbalance(self, weighted_data):
        X_source, X_target, w = weighted_data
        result = diagnostics.balance_summary(X_source, X_target, w)
        assert result.mean_abs_smd_weighted < result.mean_abs_smd_unweighted
        assert result.max_abs_smd_weighted < result.max_abs_smd_unweighted

    def test_feature_names_are_reported(self, weighted_data):
        X_source, X_target, w = weighted_data
        result = diagnostics.balance_summary(
            X_source,
            X_target,
            w,
            feature_names=["bio1", "bio12"],
        )
        assert [row.feature for row in result.features] == ["bio1", "bio12"]

    def test_feature_name_length_must_match(self, weighted_data):
        X_source, X_target, w = weighted_data
        with pytest.raises(ValueError, match="one name per feature"):
            diagnostics.balance_summary(X_source, X_target, w, feature_names=["bio1"])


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
            X_source,
            X_target,
            w,
            feature_names=["bio1", "bio12"],
        )
        assert ax.get_xlabel() == "bio1"
        import matplotlib.pyplot as plt

        plt.close("all")
