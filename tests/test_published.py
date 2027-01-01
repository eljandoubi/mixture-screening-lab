import numpy as np
from toy import TOY_PROTOCOL, toy_problem

from mixture_screening import published


def indices(n, seed=0):
    order = np.random.default_rng(seed).permutation(n)
    return {
        "train": order[: int(0.7 * n)],
        "val": order[int(0.7 * n) : int(0.8 * n)],
        "test": order[int(0.8 * n) :],
    }


def test_coverage_accepts_a_partition_and_rejects_an_overlap():
    parts = {
        "train": np.array([0, 1, 2]),
        "val": np.array([3]),
        "test": np.array([4, 5]),
    }
    assert published.coverage(parts, 6)["disjoint_and_complete"] is True
    overlap = {**parts, "test": np.array([3, 4])}
    assert published.coverage(overlap, 6)["disjoint_and_complete"] is False
    assert published.coverage(parts, 7)["disjoint_and_complete"] is False


def test_check_reports_the_twin_share_and_the_error_on_the_test_rows():
    table, compounds = toy_problem(rows=300)
    parts = indices(len(table))
    report = published.published_fold_check(table, compounds, parts, TOY_PROTOCOL)
    assert report["disjoint_and_complete"] is True
    assert report["test"] == len(parts["test"])
    assert 0.0 <= report["test_rows_with_training_twin"] <= 1.0
    truth = table.y[parts["test"]]
    assert 0 < report["hgb"]["mae"] < np.ptp(truth)
    assert report["hgb"]["rmse"] >= report["hgb"]["mae"]
