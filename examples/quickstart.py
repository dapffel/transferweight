"""Minimal transferweight example."""

import numpy as np

from transferweight import ShimodairaWeighter, diagnostics, effective_sample_size


def main():
    rng = np.random.default_rng(42)
    X_source = rng.normal(size=(300, 2))
    y_source = (X_source[:, 0] + 0.5 * X_source[:, 1] > 0).astype(int)
    X_target = rng.normal(loc=[1.0, -0.5], scale=[1.0, 1.2], size=(200, 2))

    weighter = ShimodairaWeighter(shrink=0.5, sharpness=2.0)
    weights = weighter.fit_transform(X_source, X_target)

    print("weight summary:", diagnostics.weight_summary(weights))
    print("effective sample size:", round(effective_sample_size(weights), 1))
    print("first labels:", y_source[:5].tolist())
    print("first weights:", np.round(weights[:5], 3).tolist())

    # Pass weights to any downstream estimator that accepts sample_weight:
    # model.fit(X_source, y_source, sample_weight=weights)


if __name__ == "__main__":
    main()
