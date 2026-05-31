# transferweight

Importance weighting for covariate-shift correction in spatial and domain transfer.

When your training data comes from a different distribution than your target domain, standard models underperform. `transferweight` computes importance weights that correct for this distribution mismatch — making source samples that resemble the target count more, and dissimilar samples count less.

## Scope

`transferweight` is a small reference implementation of the weighting layer only. It does not include experiment runners, spatial preprocessing, model pipelines, or paper-specific research scripts.

The package is intended for covariate shift settings where the source and target feature distributions differ, but the conditional relationship between features and labels is assumed to transfer. The returned weights are designed to be passed to downstream estimators through `sample_weight`.

Use the diagnostics to check whether the weighting is reasonable before fitting a model. Very concentrated weights can reduce the effective sample size and make downstream estimates unstable.

## Installation

```bash
pip install transferweight                   # core (numpy only)
pip install transferweight[domain-clf]       # + domain classifier (needs sklearn)
pip install transferweight[diagnostics]      # + plotting (needs matplotlib)
pip install transferweight[all]              # everything
```

## Quick start

```python
import numpy as np
from transferweight import ShimodairaWeighter

# Your source (training) and target (deployment) feature matrices
X_source = ...  # (n_source, p)
X_target = ...  # (n_target, p)

# Compute importance weights for source samples
weighter = ShimodairaWeighter(shrink=0.5, sharpness=2.0)
weights = weighter.fit_transform(X_source, X_target)

# Use weights in any downstream model
model.fit(X_source, y_source, sample_weight=weights)
```

A runnable version is available in `examples/quickstart.py`.

## Weighters

### ShimodairaWeighter

Density-ratio weights via shrinkage-regularised Mahalanobis distances. Pure numpy, no extra dependencies.

```python
from transferweight import ShimodairaWeighter

w = ShimodairaWeighter(
    shrink=0.5,       # covariance shrinkage (0=full, 1=diagonal)
    sharpness=2.0,    # weight contrast exponent
    clip_lo=0.05,     # lower clip bound
    clip_hi=20.0,     # upper clip bound
    blend=0.0,        # blend toward uniform (0=pure, 1=uniform)
).fit_transform(X_source, X_target)
```

The `fit`/`transform` API lets you reuse fitted statistics:

```python
weighter = ShimodairaWeighter().fit(X_source, X_target)
w1 = weighter.transform(X_source)          # weights for full source
w2 = weighter.transform(X_source_subset)   # weights for a subset
```

### DomainClassifierWeighter

Trains a logistic regression to distinguish source from target, then converts domain probabilities to importance weights. Requires `scikit-learn`.

```python
from transferweight import DomainClassifierWeighter

w = DomainClassifierWeighter(C=1.0).fit_transform(X_source, X_target)
```

## Hyperparameter tuning with IWCV

`IWCVTuner` grid-searches over `shrink` and `sharpness` values, selecting the combination that minimizes importance-weighted cross-validation loss.

```python
from transferweight import IWCVTuner, ShimodairaWeighter

tuner = IWCVTuner(
    shrinks=[0.1, 0.5, 0.8],
    sharpnesses=[0.5, 1.0, 2.0, 4.0],
    k_folds=3,
)

# Pass any sklearn-compatible estimator factory
from sklearn.ensemble import GradientBoostingClassifier
best_params = tuner.select(
    X_train, y_train, X_target,
    make_estimator=GradientBoostingClassifier,
)

# Result unpacks directly into ShimodairaWeighter
weighter = ShimodairaWeighter(**best_params)
weights = weighter.fit_transform(X_train, X_target)
```

If no fold/candidate can be evaluated, `IWCVTuner` raises `IWCVError` instead
of silently returning a default. Use `return_diagnostics=True` to inspect
candidate and fold outcomes:

```python
best_params, iwcv_diagnostics = tuner.select(
    X_train,
    y_train,
    X_target,
    make_estimator=GradientBoostingClassifier,
    return_diagnostics=True,
)
```

## Diagnostics

```python
from transferweight import ShimodairaWeighter, diagnostics

w = ShimodairaWeighter().fit_transform(X_source, X_target)

# Summary statistics
diagnostics.weight_summary(w)
# {'n': 300, 'mean': 1.0, 'std': 0.42, 'cv': 0.42, 'ess': 218.5, 'ess_ratio': 0.73, ...}

# How much weighting shifts the source centroid toward the target
diagnostics.centroid_shift(X_source, X_target, w)
# {'distance_unweighted': 2.83, 'distance_weighted': 1.12, 'reduction_pct': 60.4, ...}

# Marginal feature balance: standardized mean differences and variance ratios
diagnostics.balance_summary(X_source, X_target, w, feature_names=["bio1", "bio12"])
# {'mean_abs_smd_unweighted': 1.2, 'mean_abs_smd_weighted': 0.4, ...}

# Plots
diagnostics.plot_weights(w)
diagnostics.plot_centroid_shift(X_source, X_target, w, feature_names=["bio1", "bio12"])
```

## Effective sample size

```python
from transferweight import effective_sample_size

ess = effective_sample_size(weights)  # Kish's ESS
ess_ratio = ess / len(weights)        # 1.0 = uniform, lower = more concentrated
```

## API design

All weighters follow a sklearn-style `fit`/`transform`/`fit_transform` pattern:

- `fit(X_source, X_target)` — learn distribution statistics
- `transform(X)` — compute importance weights for given samples
- `fit_transform(X_source, X_target)` — both in one call

`IWCVTuner.select()` accepts any estimator with `.fit(X, y, sample_weight=)` and `.predict_proba(X)` methods — works with sklearn, XGBoost, LightGBM, or any custom class.

Inputs are NumPy-compatible arrays. Feature matrices must be finite, 2D, non-empty, and have matching feature counts between source and target domains.

## Citation

If you use this package in your research, please cite:

```
@software{transferweight,
  author = {Apffel, Dor},
  title = {transferweight: Importance weighting for covariate-shift correction},
  year = {2026},
  url = {https://github.com/dapffel/transferweight}
}
```

## License

MIT
