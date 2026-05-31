import numpy as np
import pytest

from transferweight import (
    DomainClassifierWeighter,
    IWCVTuner,
    ShimodairaWeighter,
    diagnostics,
    effective_sample_size,
    normalize_clip,
)


def test_fit_rejects_mismatched_feature_counts():
    X_source = np.ones((10, 2))
    X_target = np.ones((10, 3))
    with pytest.raises(ValueError, match="same number of features"):
        ShimodairaWeighter().fit(X_source, X_target)


def test_transform_rejects_mismatched_feature_counts():
    weighter = ShimodairaWeighter().fit(np.ones((10, 2)), np.ones((10, 2)))
    with pytest.raises(ValueError, match="must have 2 features"):
        weighter.transform(np.ones((5, 3)))


def test_fit_rejects_nonfinite_values():
    X_source = np.ones((10, 2))
    X_source[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        ShimodairaWeighter().fit(X_source, np.ones((10, 2)))


def test_invalid_hyperparameters_raise_clear_errors():
    with pytest.raises(ValueError, match="shrink"):
        ShimodairaWeighter(shrink=1.5)
    with pytest.raises(ValueError, match="C"):
        DomainClassifierWeighter(C=0)
    with pytest.raises(ValueError, match="k_folds"):
        IWCVTuner(k_folds=1)


def test_clip_bounds_must_allow_mean_one_weights():
    with pytest.raises(ValueError, match="contain 1"):
        normalize_clip(np.ones(5), lo=2.0, hi=3.0)


def test_effective_sample_size_rejects_zero_sum_weights():
    with pytest.raises(ValueError, match="positive sum"):
        effective_sample_size(np.zeros(5))


def test_weight_helpers_reject_negative_weights():
    with pytest.raises(ValueError, match="non-negative"):
        effective_sample_size(np.array([1.0, -0.5, 1.0]))


def test_diagnostics_reject_weight_length_mismatch():
    X_source = np.ones((10, 2))
    X_target = np.ones((10, 2))
    with pytest.raises(ValueError, match="one value per source row"):
        diagnostics.centroid_shift(X_source, X_target, np.ones(9))
