import numpy as np
import pytest

from transferweight import DomainClassifierWeighter


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def shifted_distributions(rng):
    X_source = rng.standard_normal((300, 2))
    X_target = rng.standard_normal((200, 2)) + 2.0
    return X_source, X_target


class TestDomainClassifierWeighter:

    def test_weights_shape_and_positive(self, shifted_distributions):
        X_source, X_target = shifted_distributions
        w = DomainClassifierWeighter().fit_transform(X_source, X_target)
        assert w.shape == (len(X_source),)
        assert np.all(w > 0)

    def test_weights_sum_to_n(self, shifted_distributions):
        X_source, X_target = shifted_distributions
        w = DomainClassifierWeighter().fit_transform(X_source, X_target)
        assert np.isclose(w.sum(), len(X_source), rtol=0.05)

    def test_fit_then_transform(self, shifted_distributions):
        X_source, X_target = shifted_distributions
        weighter = DomainClassifierWeighter()
        weighter.fit(X_source, X_target)
        w = weighter.transform(X_source)
        assert w.shape == (len(X_source),)

    def test_transform_before_fit_raises(self):
        with pytest.raises(RuntimeError, match="not been fitted"):
            DomainClassifierWeighter().transform(np.ones((10, 2)))

    def test_identical_gives_lower_variance(self, rng):
        X = rng.standard_normal((200, 3))
        w_same = DomainClassifierWeighter().fit_transform(X, X)
        X_shifted = X + 3.0
        w_shifted = DomainClassifierWeighter().fit_transform(X, X_shifted)
        assert w_same.std() < w_shifted.std()
