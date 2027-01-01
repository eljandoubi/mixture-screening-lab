import numpy as np
import pytest

from mixture_screening.splits import group_folds, inner_split, random_folds


def test_random_folds_have_sizes_that_differ_by_at_most_one():
    folds = random_folds(103, 5, seed=0)
    sizes = np.bincount(folds, minlength=5)
    assert sizes.sum() == 103
    assert sizes.max() - sizes.min() <= 1


def test_random_folds_depend_on_the_seed_only():
    assert np.array_equal(random_folds(50, 5, 3), random_folds(50, 5, 3))
    assert not np.array_equal(random_folds(50, 5, 3), random_folds(50, 5, 4))


def test_group_folds_never_put_a_group_on_both_sides():
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 40, size=500)
    folds = group_folds(groups, 5, seed=1)
    for fold in range(5):
        test_groups = set(groups[folds == fold])
        train_groups = set(groups[folds != fold])
        assert test_groups.isdisjoint(train_groups)


def test_group_folds_balance_rows_for_equal_groups():
    # Ten groups of ten rows, five folds: two groups per fold, twenty rows each.
    groups = np.repeat(np.arange(10), 10)
    folds = group_folds(groups, 5, seed=2)
    assert np.bincount(folds, minlength=5).tolist() == [20] * 5


def test_group_folds_change_with_the_seed():
    groups = np.repeat(np.arange(30), 7)
    assert not np.array_equal(group_folds(groups, 5, 0), group_folds(groups, 5, 1))


def test_group_folds_refuse_to_leave_a_fold_empty():
    with pytest.raises(ValueError, match="empty"):
        group_folds(np.array([0, 0, 0, 1, 1, 2]), 5, seed=0)


def test_inner_split_by_rows_partitions_the_rows():
    rows = np.arange(100, 200)
    fit, val = inner_split(rows, None, 0.2, seed=0)
    assert len(val) == 20 and len(fit) == 80
    assert sorted(np.concatenate([fit, val])) == rows.tolist()


def test_inner_split_by_groups_keeps_groups_whole():
    groups = np.repeat(np.arange(100), 10)
    rows = np.arange(len(groups))
    fit, val = inner_split(rows, groups, 0.2, seed=3)
    assert set(groups[fit]).isdisjoint(set(groups[val]))
    # 100 equal groups: the midpoint rule puts exactly 20 groups, 200 rows, aside.
    assert len(val) == 200
    assert sorted(np.concatenate([fit, val])) == rows.tolist()


def test_inner_split_uses_only_the_rows_it_is_given():
    groups = np.repeat(np.arange(20), 5)
    rows = np.flatnonzero(groups < 15)
    fit, val = inner_split(rows, groups, 0.2, seed=0)
    assert set(np.concatenate([fit, val])) == set(rows)
