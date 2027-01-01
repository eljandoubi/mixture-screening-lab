"""Fold assignment for random and grouped splits, and the inner validation split."""

from __future__ import annotations

import numpy as np


def random_folds(n_rows: int, n_folds: int, seed: int) -> np.ndarray:
    """Fold of every row from a random permutation; fold sizes differ by one at most."""
    order = np.random.default_rng(seed).permutation(n_rows)
    folds = np.empty(n_rows, dtype=np.int64)
    folds[order] = np.arange(n_rows) % n_folds
    return folds


def _side_of_groups(groups: np.ndarray, rows_per_part: np.ndarray, seed: int):
    """Shuffle the groups and cut them into parts by the midpoint of their rows."""
    labels, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(labels))
    cumulative = np.cumsum(counts[order])
    midpoint = cumulative - counts[order] / 2
    part_of_shuffled = np.searchsorted(np.cumsum(rows_per_part), midpoint, side="right")
    part = np.empty(len(labels), dtype=np.int64)
    part[order] = np.minimum(part_of_shuffled, len(rows_per_part) - 1)
    return part[inverse]


def group_folds(groups: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Shuffle the groups, then cut the list into folds of about equal row counts."""
    total = len(groups)
    part = _side_of_groups(groups, np.full(n_folds, total / n_folds), seed)
    if len(np.unique(part)) < n_folds:
        raise ValueError("a fold would be empty: too few groups or one group too large")
    return part


def inner_split(
    rows: np.ndarray, groups: np.ndarray | None, fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split rows into fit and validation rows, keeping whole groups when given."""
    rows = np.asarray(rows)
    if groups is None:
        order = np.random.default_rng(seed).permutation(len(rows))
        cut = round(fraction * len(rows))
        validation = np.zeros(len(rows), dtype=bool)
        validation[order[:cut]] = True
    else:
        total = len(rows)
        sides = _side_of_groups(
            groups[rows], np.array([fraction * total, (1 - fraction) * total]), seed
        )
        validation = sides == 0
    if not validation.any() or validation.all():
        raise ValueError("the validation split is empty or takes everything")
    return rows[~validation], rows[validation]
