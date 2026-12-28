"""Uncertainty from several models, and whether it actually finds errors."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import rankdata


def pairwise_dice(masks: list[np.ndarray], label: int) -> float | None:
    """Mean Dice between every pair of models; low means they disagree.

    None if no model found the structure: agreement on nothing is not evidence of quality.
    """
    if len(masks) < 2:
        raise ValueError("Need masks from at least two models")
    found = [mask == label for mask in masks]
    if not any(f.any() for f in found):
        return None
    scores = []
    for a, b in combinations(found, 2):
        total = a.sum() + b.sum()
        scores.append(2 * (a & b).sum() / total if total else 1.0)
    return float(np.mean(scores))


def disagreement_map(masks: list[np.ndarray]) -> np.ndarray:
    """Per voxel: share of models that differ from the most common label. 0 means unanimous."""
    stack = np.stack(masks)
    votes = np.stack([(stack == value).sum(axis=0) for value in np.unique(stack)])
    return (1 - votes.max(axis=0) / len(masks)).astype(np.float32)


def risk_coverage(confidence: list[float], error: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Mean error of the cases kept when only the most confident share is accepted."""
    c, e = _paired(confidence, error)
    order = np.argsort(-c, kind="stable")
    c, e = c[order], e[order]
    # Equal confidence cannot be separated by a threshold, so ties share their mean error.
    for value in np.unique(c):
        tied = c == value
        e[tied] = e[tied].mean()
    kept = np.arange(1, len(e) + 1)
    return kept / len(e), np.cumsum(e) / kept


def failure_auroc(confidence: list[float], failed: list[bool]) -> float | None:
    """Chance that a failed case has lower confidence than a good one. 0.5 is no better than
    guessing. None when there are no failures or no successes to compare."""
    c, f = _paired(confidence, failed)
    good = f == 0
    n_good, n_bad = int(good.sum()), int((f == 1).sum())
    if not n_bad or not n_good:
        return None
    # Mann-Whitney U from ranks; ties share their rank, which counts them as half.
    ranks = rankdata(c)
    return float((ranks[good].sum() - n_good * (n_good + 1) / 2) / (n_good * n_bad))


def _paired(a, b) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.array(a, dtype=float), np.array(b, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or not x.size:
        raise ValueError("Need two non-empty lists of equal length")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Values must be finite; drop or report unmeasured cases first")
    return x, y
