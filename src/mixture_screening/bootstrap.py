"""Bootstrap over groups: resample drugs, never rows."""

from __future__ import annotations

import numpy as np

from mixture_screening.metrics import Ranker, weighted_spearman


def resample_counts(n_groups: int, replicates: int, seed: int) -> np.ndarray:
    """Row 0 is the sample itself; the other rows count the draws of each group."""
    draws = np.random.default_rng(seed).integers(0, n_groups, (replicates, n_groups))
    counts = np.zeros((replicates + 1, n_groups), dtype=np.int64)
    counts[0] = 1
    rows = np.repeat(np.arange(1, replicates + 1), n_groups)
    np.add.at(counts, (rows, draws.ravel()), 1)
    return counts


def interval(values: np.ndarray, level: float) -> tuple[float, float]:
    """Percentile interval of the replicates, which are values[1:]."""
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(np.asarray(values)[1:], [tail, 100 - tail])
    return float(low), float(high)


def error_replicates(
    count: np.ndarray, sse: np.ndarray, sae: np.ndarray, counts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """RMSE and MAE of every resample from the per-group sums."""
    rows = counts @ count
    return np.sqrt(counts @ sse / rows), counts @ sae / rows


def within_group_replicates(rho: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Mean over the drawn groups of a per-group value."""
    return (counts @ rho) / counts.sum(axis=1)


def pooled_spearman_replicates(
    y: np.ndarray,
    predictions: dict[str, np.ndarray],
    group_index: np.ndarray,
    counts: np.ndarray,
) -> dict[str, np.ndarray]:
    """Spearman rho over all rows for every resample, for several predictions."""
    ranker_y = Ranker(y)
    rankers = {name: Ranker(pred) for name, pred in predictions.items()}
    out = {name: np.zeros(len(counts)) for name in predictions}
    for b, draw in enumerate(counts):
        weights = draw[group_index]
        for name, ranker in rankers.items():
            out[name][b] = weighted_spearman(ranker_y, ranker, weights)
    return out
