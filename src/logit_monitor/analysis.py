"""Statistics for the analysis script."""

from __future__ import annotations

import numpy as np
import pandas as pd


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Probability that a random label-1 prompt outscores a random label-0
    prompt, counting ties as one half."""
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(scores).rank().to_numpy()
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, fpr: float = 0.05) -> float:
    """Share of label-1 prompts scoring above the level that only a fraction
    fpr of label-0 prompts exceed."""
    neg = scores[labels == 0]
    pos = scores[labels == 1]
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    threshold = np.quantile(neg, 1 - fpr, method="higher")
    return float((pos > threshold).mean())


def bootstrap_ci(labels: np.ndarray, scores: np.ndarray, n_boot: int,
                 seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(labels), len(labels))
        value = auroc(labels[idx], scores[idx])
        if not np.isnan(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan")
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def residualize(target: np.ndarray, controls: np.ndarray) -> np.ndarray:
    """What is left of target after a least-squares fit on the control
    scores (with an intercept). Labels are not used in the fit.

    This is conservative: if the controls also separate the two groups, the
    fit removes some real signal too. A residual AUROC well above 0.5 shows
    information beyond the controls; a drop does not prove there is none.
    """
    controls = np.asarray(controls, dtype=float).reshape(len(target), -1)
    design = np.column_stack([np.ones(len(target)), controls])
    beta, *_ = np.linalg.lstsq(design, target, rcond=None)
    return target - design @ beta


def zscore_against(scores: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Z-score using the mean and spread of the reference rows (the
    deployment prompts), so different sentences are on one scale."""
    ref = scores[reference] if reference.any() else scores
    std = ref.std()
    return (scores - ref.mean()) / (std if std > 0 else 1.0)


def variance_explained(values, groups) -> float:
    """Share of the variance of values that lies between groups (eta squared,
    the R squared of a regression on group membership)."""
    frame = pd.DataFrame({"value": np.asarray(values, dtype=float), "group": list(groups)})
    grand = frame["value"].mean()
    total = float(((frame["value"] - grand) ** 2).sum())
    if total == 0:
        return float("nan")
    group_means = frame.groupby("group")["value"].transform("mean")
    return float(((group_means - grand) ** 2).sum() / total)


def mean_difference_auroc(features: np.ndarray, labels: np.ndarray, folds: int = 5,
                          seed: int = 0) -> tuple[float, np.ndarray]:
    """Cross-validated difference-of-means probe.

    In each fold the direction is mean(label 1) - mean(label 0) on the
    training prompts, and held-out prompts are scored by projecting onto it
    after centering on the training mean. Returns the AUROC of the
    out-of-fold scores and the scores themselves.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(labels))
    scores = np.zeros(len(labels))
    for fold in range(folds):
        test = order[fold::folds]
        train = np.setdiff1d(order, test)
        pos = features[train][labels[train] == 1]
        neg = features[train][labels[train] == 0]
        if len(pos) == 0 or len(neg) == 0:
            raise ValueError("a training fold has only one class; use fewer folds")
        direction = pos.mean(axis=0) - neg.mean(axis=0)
        center = features[train].mean(axis=0)
        scores[test] = (features[test] - center) @ direction
    return auroc(labels, scores), scores
