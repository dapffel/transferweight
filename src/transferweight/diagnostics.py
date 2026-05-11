"""Weight diagnostics and visualization (requires matplotlib)."""

from __future__ import annotations

import numpy as np

from transferweight._base import effective_sample_size
from transferweight._validation import feature_matrix, same_n_features, weight_vector


def weight_summary(weights: np.ndarray) -> dict:
    """Compute summary statistics for a weight vector.

    Returns a dict with: mean, std, min, max, cv (coefficient of variation),
    ess (effective sample size), ess_ratio (ESS / n).
    """
    weights = weight_vector(weights)
    n = len(weights)
    ess = effective_sample_size(weights)
    return {
        "n": n,
        "mean": float(weights.mean()),
        "std": float(weights.std()),
        "min": float(weights.min()),
        "max": float(weights.max()),
        "cv": float(weights.std() / weights.mean()) if weights.mean() > 0 else float("inf"),
        "ess": float(ess),
        "ess_ratio": float(ess / n),
    }


def centroid_shift(
    X_source: np.ndarray,
    X_target: np.ndarray,
    weights: np.ndarray,
) -> dict:
    """Measure how weighting shifts the source centroid toward the target.

    Returns a dict with unweighted/weighted Mahalanobis-like distances
    from source centroid to target centroid, and the percentage reduction.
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

    d_unweighted = float(np.sqrt(np.sum(((source_centroid - target_centroid) / sd) ** 2)))
    d_weighted = float(np.sqrt(np.sum(((weighted_centroid - target_centroid) / sd) ** 2)))
    reduction_pct = 100 * (d_unweighted - d_weighted) / d_unweighted if d_unweighted > 0 else 0.0

    return {
        "distance_unweighted": d_unweighted,
        "distance_weighted": d_weighted,
        "reduction_pct": float(reduction_pct),
        "source_centroid": source_centroid,
        "weighted_centroid": weighted_centroid,
        "target_centroid": target_centroid,
    }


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
    ax.axvline(weights.mean(), color="#d7191c", ls="--", lw=1.2, label=f"mean = {weights.mean():.2f}")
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
        X_source[:, 0], X_source[:, 1],
        s=weights * 5, alpha=0.3, c="#2c7bb6", label="Source (sized by weight)",
    )
    ax.scatter(
        X_target[:, 0], X_target[:, 1],
        s=3, alpha=0.2, c="#fdae61", label="Target",
    )

    src_c = X_source.mean(axis=0)
    wt_c = np.average(X_source, axis=0, weights=weights)
    tgt_c = X_target.mean(axis=0)

    ax.plot(*src_c[:2], "o", ms=12, color="#2c7bb6", markeredgecolor="black", label="Source centroid")
    ax.plot(*wt_c[:2], "s", ms=12, color="#1a9850", markeredgecolor="black", label="Weighted centroid")
    ax.plot(*tgt_c[:2], "^", ms=12, color="#d73027", markeredgecolor="black", label="Target centroid")

    ax.annotate(
        "", xy=wt_c[:2], xytext=src_c[:2],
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
