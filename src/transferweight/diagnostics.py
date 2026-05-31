"""Weight diagnostics and visualization (requires matplotlib)."""

from __future__ import annotations

import numpy as np

from transferweight._base import effective_sample_size
from transferweight._models import (
    BalanceFeature,
    BalanceSummary,
    CentroidShift,
    WeightSummary,
)
from transferweight._validation import feature_matrix, same_n_features, weight_vector


def weight_summary(weights: np.ndarray) -> WeightSummary:
    """Compute summary statistics for a weight vector.

    Returns a ``WeightSummary`` model with: mean, std, min, max, cv
    (coefficient of variation), ess (effective sample size), and ess_ratio
    (ESS / n).
    """
    weights = weight_vector(weights)
    n = len(weights)
    ess = effective_sample_size(weights)
    return WeightSummary(
        n=n,
        mean=float(weights.mean()),
        std=float(weights.std()),
        min=float(weights.min()),
        max=float(weights.max()),
        cv=(
            float(weights.std() / weights.mean())
            if weights.mean() > 0
            else float("inf")
        ),
        ess=float(ess),
        ess_ratio=float(ess / n),
    )


def centroid_shift(
    X_source: np.ndarray,
    X_target: np.ndarray,
    weights: np.ndarray,
) -> CentroidShift:
    """Measure how weighting shifts the source centroid toward the target.

    Returns a ``CentroidShift`` model with unweighted/weighted Mahalanobis-like
    distances from source centroid to target centroid, and the percentage
    reduction.
    """
    X_source = feature_matrix(X_source, "X_source", min_rows=2)
    X_target = feature_matrix(X_target, "X_target")
    same_n_features(X_source, X_target)
    weights = weight_vector(weights)
    if len(weights) != len(X_source):
        raise ValueError("weights must have one value per source row")
    if weights.sum() <= 0:
        raise ValueError("weights must have positive sum")

    sd = X_source.std(axis=0, ddof=1)
    sd[sd == 0] = 1e-9

    source_centroid = X_source.mean(axis=0)
    target_centroid = X_target.mean(axis=0)
    weighted_centroid = np.average(X_source, axis=0, weights=weights)

    d_unweighted = float(
        np.sqrt(np.sum(((source_centroid - target_centroid) / sd) ** 2))
    )
    d_weighted = float(
        np.sqrt(np.sum(((weighted_centroid - target_centroid) / sd) ** 2))
    )
    reduction_pct = (
        100 * (d_unweighted - d_weighted) / d_unweighted if d_unweighted > 0 else 0.0
    )

    return CentroidShift(
        distance_unweighted=d_unweighted,
        distance_weighted=d_weighted,
        reduction_pct=float(reduction_pct),
        source_centroid=source_centroid.tolist(),
        weighted_centroid=weighted_centroid.tolist(),
        target_centroid=target_centroid.tolist(),
    )


def balance_summary(
    X_source: np.ndarray,
    X_target: np.ndarray,
    weights: np.ndarray,
    feature_names: list[str] | None = None,
) -> BalanceSummary:
    """Summarize feature balance before and after weighting.

    Returns a ``BalanceSummary`` model reporting standardized mean differences
    (SMDs) and source/target variance ratios for each feature. Lower absolute
    SMDs and variance ratios closer to 1 indicate better marginal balance.
    """
    X_source = feature_matrix(X_source, "X_source", min_rows=2)
    X_target = feature_matrix(X_target, "X_target", min_rows=2)
    same_n_features(X_source, X_target)
    weights = weight_vector(weights)
    if len(weights) != len(X_source):
        raise ValueError("weights must have one value per source row")
    if weights.sum() <= 0:
        raise ValueError("weights must have positive sum")

    names = _feature_names(feature_names, X_source.shape[1])

    source_mean = X_source.mean(axis=0)
    target_mean = X_target.mean(axis=0)
    weighted_mean = np.average(X_source, axis=0, weights=weights)

    source_var = X_source.var(axis=0, ddof=1)
    target_var = X_target.var(axis=0, ddof=1)
    weighted_var = _weighted_variance(X_source, weights)

    smd_unweighted = _standardized_difference(
        source_mean - target_mean, source_var, target_var
    )
    smd_weighted = _standardized_difference(
        weighted_mean - target_mean, weighted_var, target_var
    )
    variance_ratio_unweighted = _safe_ratio(source_var, target_var)
    variance_ratio_weighted = _safe_ratio(weighted_var, target_var)

    rows = []
    for i, name in enumerate(names):
        rows.append(
            BalanceFeature(
                feature=name,
                smd_unweighted=float(smd_unweighted[i]),
                smd_weighted=float(smd_weighted[i]),
                variance_ratio_unweighted=float(variance_ratio_unweighted[i]),
                variance_ratio_weighted=float(variance_ratio_weighted[i]),
            )
        )

    abs_smd_unweighted = np.abs(smd_unweighted)
    abs_smd_weighted = np.abs(smd_weighted)
    vr_unweighted_distance = _variance_ratio_distance(variance_ratio_unweighted)
    vr_weighted_distance = _variance_ratio_distance(variance_ratio_weighted)

    return BalanceSummary(
        features=rows,
        smd_unweighted=smd_unweighted.tolist(),
        smd_weighted=smd_weighted.tolist(),
        variance_ratio_unweighted=variance_ratio_unweighted.tolist(),
        variance_ratio_weighted=variance_ratio_weighted.tolist(),
        max_abs_smd_unweighted=float(abs_smd_unweighted.max()),
        max_abs_smd_weighted=float(abs_smd_weighted.max()),
        mean_abs_smd_unweighted=float(abs_smd_unweighted.mean()),
        mean_abs_smd_weighted=float(abs_smd_weighted.mean()),
        max_variance_ratio_distance_unweighted=float(vr_unweighted_distance.max()),
        max_variance_ratio_distance_weighted=float(vr_weighted_distance.max()),
    )


def plot_weights(
    weights: np.ndarray,
    ax=None,
    title: str = "Importance weight distribution",
    **hist_kwargs,
):
    """Histogram of importance weights with ESS annotation.

    Parameters
    ----------
    weights : array
        Importance weights to plot.
    ax : matplotlib Axes, optional
        Axes to draw on. Created if not provided.
    title : str
        Plot title.
    **hist_kwargs
        Passed to ``ax.hist()``.

    Returns
    -------
    matplotlib.axes.Axes
    """
    plt = _import_matplotlib()
    weights = weight_vector(weights)

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    defaults = {"bins": 40, "edgecolor": "white", "alpha": 0.8, "color": "#2c7bb6"}
    defaults.update(hist_kwargs)
    ax.hist(weights, **defaults)

    ess = effective_sample_size(weights)
    ax.axvline(
        weights.mean(),
        color="#d7191c",
        ls="--",
        lw=1.2,
        label=f"mean = {weights.mean():.2f}",
    )
    ax.set_xlabel("Weight")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend(title=f"ESS = {ess:.0f} / {len(weights)}", loc="upper right")
    return ax


def plot_centroid_shift(
    X_source: np.ndarray,
    X_target: np.ndarray,
    weights: np.ndarray,
    feature_names: list[str] | None = None,
    ax=None,
):
    """2D scatter showing source, target, and weighted centroid positions.

    Uses the first two features (columns) of X_source and X_target.

    Parameters
    ----------
    X_source, X_target : arrays
        Source and target feature matrices (must have >= 2 columns).
    weights : array
        Importance weights for source samples.
    feature_names : list of str, optional
        Names for the first two features. Defaults to ["Feature 1", "Feature 2"].
    ax : matplotlib Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    plt = _import_matplotlib()
    X_source = feature_matrix(X_source, "X_source", min_rows=2)
    X_target = feature_matrix(X_target, "X_target")
    same_n_features(X_source, X_target)
    weights = weight_vector(weights)
    if X_source.shape[1] < 2:
        raise ValueError("X_source and X_target must have at least two features")
    if len(weights) != len(X_source):
        raise ValueError("weights must have one value per source row")
    if weights.sum() <= 0:
        raise ValueError("weights must have positive sum")

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))

    names = feature_names or ["Feature 1", "Feature 2"]

    ax.scatter(
        X_source[:, 0],
        X_source[:, 1],
        s=weights * 5,
        alpha=0.3,
        c="#2c7bb6",
        label="Source (sized by weight)",
    )
    ax.scatter(
        X_target[:, 0],
        X_target[:, 1],
        s=3,
        alpha=0.2,
        c="#fdae61",
        label="Target",
    )

    src_c = X_source.mean(axis=0)
    wt_c = np.average(X_source, axis=0, weights=weights)
    tgt_c = X_target.mean(axis=0)

    ax.plot(
        *src_c[:2],
        "o",
        ms=12,
        color="#2c7bb6",
        markeredgecolor="black",
        label="Source centroid",
    )
    ax.plot(
        *wt_c[:2],
        "s",
        ms=12,
        color="#1a9850",
        markeredgecolor="black",
        label="Weighted centroid",
    )
    ax.plot(
        *tgt_c[:2],
        "^",
        ms=12,
        color="#d73027",
        markeredgecolor="black",
        label="Target centroid",
    )

    ax.annotate(
        "",
        xy=wt_c[:2],
        xytext=src_c[:2],
        arrowprops={"arrowstyle": "->", "color": "#1a9850", "lw": 2},
    )

    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
    ax.set_title("Centroid shift from importance weighting")
    ax.legend(fontsize=8)
    return ax


def _import_matplotlib():
    try:
        import matplotlib.pyplot as plt

        return plt
    except ImportError:
        raise ImportError(
            "Diagnostics plots require matplotlib. "
            "Install it with: pip install transferweight[diagnostics]"
        ) from None


def _feature_names(feature_names: list[str] | None, n_features: int) -> list[str]:
    if feature_names is None:
        return [f"feature_{i}" for i in range(n_features)]
    names = list(feature_names)
    if len(names) != n_features:
        raise ValueError("feature_names must have one name per feature")
    return names


def _weighted_variance(X: np.ndarray, weights: np.ndarray) -> np.ndarray:
    mean = np.average(X, axis=0, weights=weights)
    return np.average((X - mean) ** 2, axis=0, weights=weights)


def _standardized_difference(
    mean_diff: np.ndarray,
    var_source: np.ndarray,
    var_target: np.ndarray,
) -> np.ndarray:
    pooled_sd = np.sqrt((var_source + var_target) / 2)
    pooled_sd = np.where(pooled_sd > 0, pooled_sd, 1e-9)
    return mean_diff / pooled_sd


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    ratio = np.full_like(numerator, np.inf, dtype=float)
    both_zero = (numerator <= 0) & (denominator <= 0)
    positive_denominator = denominator > 0
    ratio[both_zero] = 1.0
    ratio[positive_denominator] = (
        numerator[positive_denominator] / denominator[positive_denominator]
    )
    return ratio


def _variance_ratio_distance(ratio: np.ndarray) -> np.ndarray:
    distance = np.full_like(ratio, np.inf, dtype=float)
    valid = np.isfinite(ratio) & (ratio > 0)
    distance[valid] = np.maximum(ratio[valid], 1 / ratio[valid]) - 1
    return distance
