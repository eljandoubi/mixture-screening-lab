"""Error and rank metrics, with weighted forms for the group bootstrap."""

from __future__ import annotations

import numpy as np
from scipy import stats


def rmse(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(pred)) ** 2)))


def mae(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(pred))))


def spearman(y: np.ndarray, pred: np.ndarray) -> float:
    """Spearman rho with average ranks; 0.0 when either input is constant."""
    ry, rp = stats.rankdata(y), stats.rankdata(pred)
    if ry.std() == 0 or rp.std() == 0:
        return 0.0
    return float(np.corrcoef(ry, rp)[0, 1])


class Ranker:
    """Sorts once, then gives weighted average ranks for any weight vector."""

    def __init__(self, values: np.ndarray):
        values = np.asarray(values)
        self.order = np.argsort(values, kind="stable")
        sorted_values = values[self.order]
        starts = np.r_[True, sorted_values[1:] != sorted_values[:-1]]
        self.group = np.cumsum(starts) - 1

    def ranks(self, weights: np.ndarray) -> np.ndarray:
        """Average ranks when value i occurs weights[i] times in the sample."""
        ordered = np.asarray(weights, dtype=float)[self.order]
        size = np.bincount(self.group, weights=ordered)
        before = np.cumsum(size) - size
        sorted_ranks = before[self.group] + (size[self.group] + 1) / 2
        ranks = np.empty(len(ordered))
        ranks[self.order] = sorted_ranks
        return ranks


def weighted_spearman(
    ranker_y: Ranker, ranker_pred: Ranker, weights: np.ndarray
) -> float:
    """Spearman rho of the sample in which row i occurs weights[i] times."""
    weights = np.asarray(weights, dtype=float)
    total = weights.sum()
    ry, rp = ranker_y.ranks(weights), ranker_pred.ranks(weights)
    dy = ry - (weights * ry).sum() / total
    dp = rp - (weights * rp).sum() / total
    variance = np.sqrt((weights * dy**2).sum() * (weights * dp**2).sum())
    if variance == 0:
        return 0.0
    return float((weights * dy * dp).sum() / variance)


def drug_spearman(
    y: np.ndarray, pred: np.ndarray, groups: np.ndarray, n_groups: int
) -> np.ndarray:
    """Spearman rho inside each group; groups are numbered 0 to n_groups - 1."""
    return np.array(
        [spearman(y[groups == g], pred[groups == g]) for g in range(n_groups)]
    )


def group_sums(
    y: np.ndarray, pred: np.ndarray, groups: np.ndarray, n_groups: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row count, summed squared error and summed absolute error of each group."""
    error = np.asarray(pred, dtype=float) - np.asarray(y, dtype=float)
    count = np.bincount(groups, minlength=n_groups).astype(float)
    sse = np.bincount(groups, weights=error**2, minlength=n_groups)
    sae = np.bincount(groups, weights=np.abs(error), minlength=n_groups)
    return count, sse, sae
