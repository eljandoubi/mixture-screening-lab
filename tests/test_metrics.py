import numpy as np
import pytest
from scipy import stats

from mixture_screening.metrics import (
    Ranker,
    drug_spearman,
    group_sums,
    mae,
    rmse,
    spearman,
    weighted_spearman,
)


def test_rmse_and_mae_by_hand():
    y = np.zeros(3)
    pred = np.array([1.0, -1.0, 2.0])
    assert mae(y, pred) == pytest.approx(4 / 3)
    assert rmse(y, pred) == pytest.approx(np.sqrt(2.0))


def test_spearman_with_a_tie_by_hand():
    # Average ranks of y are 1, 2.5, 2.5, 4 and of pred 1, 2, 3, 4, so
    # cov = 1.125, var(y) = 1.125, var(pred) = 1.25 and rho = 3 / sqrt(10).
    y = np.array([1.0, 2.0, 2.0, 3.0])
    pred = np.array([1.0, 2.0, 3.0, 4.0])
    assert spearman(y, pred) == pytest.approx(3 / np.sqrt(10))


def test_spearman_of_a_constant_prediction_is_zero():
    assert spearman(np.array([1.0, 2.0, 3.0]), np.full(3, 5.0)) == 0.0


def test_ranker_with_unit_weights_gives_average_ranks():
    x = np.array([3.0, 1.0, 2.0, 2.0, 5.0, 1.0])
    assert np.allclose(Ranker(x).ranks(np.ones(6)), stats.rankdata(x))


def test_weighted_spearman_equals_spearman_of_the_repeated_sample():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, size=60).astype(float)
    pred = y + rng.integers(-2, 3, size=60)
    weights = rng.integers(0, 4, size=60)
    expected = stats.spearmanr(np.repeat(y, weights), np.repeat(pred, weights))[0]
    got = weighted_spearman(Ranker(y), Ranker(pred), weights)
    assert got == pytest.approx(expected)


def test_weighted_spearman_is_zero_for_constant_input():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert weighted_spearman(Ranker(y), Ranker(np.ones(4)), np.ones(4)) == 0.0


def test_drug_spearman_is_computed_inside_each_group():
    y = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
    pred = np.array([3.0, 2.0, 1.0, 1.0, 2.0, 3.0])
    groups = np.array([0, 0, 0, 1, 1, 1])
    assert drug_spearman(y, pred, groups, 2).tolist() == [-1.0, 1.0]


def test_group_sums_count_rows_and_errors_per_group():
    y = np.array([0.0, 0.0, 0.0, 1.0])
    pred = np.array([1.0, -1.0, 2.0, 1.0])
    groups = np.array([0, 0, 1, 1])
    n, sse, sae = group_sums(y, pred, groups, 2)
    assert n.tolist() == [2, 2]
    assert sse.tolist() == [2.0, 4.0]
    assert sae.tolist() == [2.0, 2.0]
