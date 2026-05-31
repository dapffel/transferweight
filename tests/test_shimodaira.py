import numpy as np
import pytest

from transferweight import ShimodairaWeighter, effective_sample_size


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def identical_distributions(rng):
    X = rng.standard_normal((200, 3))
    return X, X


@pytest.fixture
def shifted_distributions(rng):
    X_source = rng.standard_normal((300, 2))
    X_target = rng.standard_normal((200, 2)) + 2.0
    return X_source, X_target


class TestShimodairaWeighter:

    def test_identical_gives_near_uniform(self, identical_distributions):
        X_source, X_target = identical_distributions
        w = ShimodairaWeighter().fit_transform(X_source, X_target)
        assert w.shape == (len(X_source),)
        assert np.allclose(w.mean(), 1.0, atol=0.1)
        assert w.std() / w.mean() < 0.5

    def test_shifted_gives_nonuniform(self, shifted_distributions):
        X_source, X_target = shifted_distributions
        w = ShimodairaWeighter().fit_transform(X_source, X_target)
        assert w.std() > 0.1

    def test_weights_sum_to_n(self, shifted_distributions):
        X_source, X_target = shifted_distributions
        w = ShimodairaWeighter().fit_transform(X_source, X_target)
        assert np.isclose(w.sum(), len(X_source), rtol=0.01)

    def test_weights_are_positive(self, shifted_distributions):
        X_source, X_target = shifted_distributions
        w = ShimodairaWeighter().fit_transform(X_source, X_target)
        assert np.all(w > 0)

    def test_fit_then_transform(self, shifted_distributions):
        X_source, X_target = shifted_distributions
        weighter = ShimodairaWeighter()
        weighter.fit(X_source, X_target)
        w = weighter.transform(X_source)
        w2 = weighter.fit_transform(X_source, X_target)
        np.testing.assert_array_almost_equal(w, w2)

    def test_transform_before_fit_raises(self):
        with pytest.raises(RuntimeError, match="not been fitted"):
            ShimodairaWeighter().transform(np.ones((10, 2)))

    def test_higher_sharpness_increases_variance(self, shifted_distributions):
        X_source, X_target = shifted_distributions
        wide_clip = dict(clip_lo=0.001, clip_hi=1000.0)
        w_low = ShimodairaWeighter(sharpness=0.5, **wide_clip).fit_transform(
            X_source, X_target
        )
        w_high = ShimodairaWeighter(sharpness=4.0, **wide_clip).fit_transform(
            X_source, X_target
        )
        assert w_high.std() > w_low.std()

    def test_blend_toward_uniform(self, shifted_distributions):
        X_source, X_target = shifted_distributions
        w_no_blend = ShimodairaWeighter(blend=0.0).fit_transform(X_source, X_target)
        w_full_blend = ShimodairaWeighter(blend=0.99).fit_transform(X_source, X_target)
        assert w_full_blend.std() < w_no_blend.std()

    def test_tighter_clip_reduces_variance(self, shifted_distributions):
        X_source, X_target = shifted_distributions
        w_wide = ShimodairaWeighter(clip_lo=0.01, clip_hi=100.0).fit_transform(
            X_source, X_target
        )
        w_tight = ShimodairaWeighter(clip_lo=0.5, clip_hi=2.0).fit_transform(
            X_source, X_target
        )
        assert w_tight.std() < w_wide.std()

    def test_clip_bounds_are_respected(self, rng):
        X_source = rng.standard_normal((50, 2))
        X_target = rng.standard_normal((50, 2)) + 10.0
        w = ShimodairaWeighter(
            sharpness=4.0,
            clip_lo=0.05,
            clip_hi=20.0,
        ).fit_transform(X_source, X_target)
        assert w.min() >= 0.05
        assert w.max() <= 20.0
        assert np.isclose(w.mean(), 1.0)

    def test_extreme_shift_stays_finite(self, rng):
        X_source = rng.standard_normal((50, 2))
        X_target = rng.standard_normal((50, 2)) + 100.0
        w = ShimodairaWeighter(sharpness=4.0).fit_transform(X_source, X_target)
        assert np.all(np.isfinite(w))

    def test_single_feature(self, rng):
        X_source = rng.standard_normal((100, 1))
        X_target = rng.standard_normal((80, 1)) + 1.0
        w = ShimodairaWeighter().fit_transform(X_source, X_target)
        assert w.shape == (100,)
        assert np.all(np.isfinite(w))


class TestEffectiveSampleSize:

    def test_uniform_weights(self):
        w = np.ones(100)
        assert np.isclose(effective_sample_size(w), 100.0)

    def test_single_nonzero(self):
        w = np.zeros(100)
        w[0] = 1.0
        assert np.isclose(effective_sample_size(w), 1.0)

    def test_ess_between_bounds(self, shifted_distributions):
        X_source, X_target = shifted_distributions
        w = ShimodairaWeighter().fit_transform(X_source, X_target)
        ess = effective_sample_size(w)
        assert 1 <= ess <= len(X_source)
