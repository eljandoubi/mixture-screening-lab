import numpy as np
import pytest
from scipy import stats

from mixture_screening.bootstrap import (
    error_replicates,
    interval,
    pooled_spearman_replicates,
    resample_counts,
    within_group_replicates,
)
from mixture_screening.metrics import group_sums


def test_resample_counts_keep_the_number_of_groups_and_the_first_row():
    counts = resample_counts(8, 50, seed=0)
    assert counts.shape == (51, 8)
    assert counts[0].tolist() == [1] * 8
    assert (counts[1:].sum(axis=1) == 8).all()
    assert np.array_equal(counts, resample_counts(8, 50, seed=0))
    assert not np.array_equal(counts, resample_counts(8, 50, seed=1))


def test_resampling_groups_reproduces_the_standard_error_of_a_mean():
    # 200 groups with unit spread: the standard error of the mean is 1/sqrt(200).
    values = np.random.default_rng(5).standard_normal(200)
    values = (values - values.mean()) / values.std()
    counts = resample_counts(200, 2000, seed=3)
    means = counts @ values / counts.sum(axis=1)
    assert means[1:].std() == pytest.approx(1 / np.sqrt(200), rel=0.1)


def test_interval_uses_the_percentiles_of_the_replicates_only():
    values = np.arange(1.0, 1002.0)  # the first entry is the point estimate
    low, high = interval(values, 0.95)
    # Replicates are 2 to 1001: percentile p is 2 + p / 100 * 999.
    assert low == pytest.approx(2 + 0.025 * 999)
    assert high == pytest.approx(2 + 0.975 * 999)


def test_error_replicates_weight_each_group_by_its_count():
    # Group 0 has two rows with squared errors 1 and 1; group 1 has one row with 9.
    y = np.array([0.0, 0.0, 0.0])
    pred = np.array([1.0, -1.0, 3.0])
    groups = np.array([0, 0, 1])
    n, sse, sae = group_sums(y, pred, groups, 2)
    counts = np.array([[1, 1], [2, 0], [0, 3]])
    rmse, mae = error_replicates(n, sse, sae, counts)
    assert rmse.tolist() == pytest.approx([np.sqrt(11 / 3), 1.0, 3.0])
    assert mae.tolist() == pytest.approx([5 / 3, 1.0, 3.0])


def test_within_group_replicates_average_the_group_values():
    rho = np.array([1.0, 0.0, -1.0])
    counts = np.array([[1, 1, 1], [3, 0, 0], [0, 1, 2]])
    assert within_group_replicates(rho, counts).tolist() == pytest.approx(
        [0.0, 1.0, -2 / 3]
    )


def test_pooled_spearman_replicates_match_scipy_on_the_repeated_sample():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(6), 8)
    y = rng.integers(0, 10, size=48).astype(float)
    pred = y + rng.standard_normal(48)
    counts = np.array([[1] * 6, [2, 0, 1, 1, 0, 2]])
    got = pooled_spearman_replicates(y, {"m": pred}, groups, counts)["m"]
    weights = counts[1][groups]
    expected = stats.spearmanr(np.repeat(y, weights), np.repeat(pred, weights))[0]
    assert got[0] == pytest.approx(stats.spearmanr(y, pred)[0])
    assert got[1] == pytest.approx(expected)
