import json

import numpy as np
import pytest
from toy import TOY_PROTOCOL as PROTOCOL
from toy import toy_problem

from mixture_screening import e1
from mixture_screening.data import system_keys


def test_split_groups_follow_the_definition_of_each_split():
    table, _ = toy_problem()
    assert e1.split_groups(table, "random") is None
    assert len(np.unique(e1.split_groups(table, "drug"))) == 6
    systems = e1.split_groups(table, "system")
    assert len(np.unique(systems)) == len(set(system_keys(table)))
    pairs = set(zip(table.drug.tolist(), system_keys(table), strict=True))
    assert len(np.unique(e1.split_groups(table, "check"))) == len(pairs)
    with pytest.raises(ValueError):
        e1.split_groups(table, "other")


@pytest.mark.parametrize("split", e1.SPLITS)
def test_every_row_has_a_fold_and_groups_are_never_split(split):
    table, _ = toy_problem()
    folds = e1.fold_assignment(table, split, seed=0, n_folds=3)
    assert sorted(set(folds.tolist())) == [0, 1, 2]
    groups = e1.split_groups(table, split)
    if groups is not None:
        assert all(len(set(folds[groups == g])) == 1 for g in np.unique(groups))


def test_folds_are_reproducible_for_a_seed_and_change_with_it():
    table, _ = toy_problem()
    a = e1.fold_assignment(table, "drug", seed=0, n_folds=3)
    b = e1.fold_assignment(table, "drug", seed=0, n_folds=3)
    c = e1.fold_assignment(table, "drug", seed=1, n_folds=3)
    assert (a == b).all()
    assert not (a == c).all()


def test_a_task_predicts_every_test_row_with_every_model(tmp_path):
    table, compounds = toy_problem()
    task = e1.Task("drug", 0, 1)
    record = e1.run_task(table, compounds, task, PROTOCOL, tmp_path)
    folds = e1.fold_assignment(table, "drug", 0, 3)
    with np.load(tmp_path / f"{task.name}.npz") as saved:
        assert saved["test"].tolist() == np.nonzero(folds == 1)[0].tolist()
        assert sorted(k for k in saved.files if k != "test") == sorted(
            f"pred_{m}" for m in e1.MODELS
        )
        assert all(np.isfinite(saved[k]).all() for k in saved.files)
    assert json.loads((tmp_path / f"{task.name}.json").read_text())["task"] == task.name
    assert set(record["seconds"]) == {"means", "ridge", "hgb", "deepsets"}
    assert record["info"]["ridge"]["alpha"] in (1, 100)
    assert record["peak_rss_mb"] > 0


def test_the_check_split_runs_boosted_trees_only(tmp_path):
    table, compounds = toy_problem()
    record = e1.run_task(table, compounds, e1.Task("check", 0, 0), PROTOCOL, tmp_path)
    assert set(record["info"]) == {"hgb"}
    with np.load(tmp_path / "check_s0_f0.npz") as saved:
        assert sorted(saved.files) == ["pred_hgb", "test"]


def test_a_finished_task_is_not_run_again(tmp_path, monkeypatch):
    table, compounds = toy_problem()
    task = e1.Task("random", 0, 0)
    first = e1.run_task(table, compounds, task, PROTOCOL, tmp_path)

    def fail(*args, **kwargs):
        raise AssertionError("the task ran again")

    monkeypatch.setattr(e1, "fit_predict_hgb", fail)
    assert e1.run_task(table, compounds, task, PROTOCOL, tmp_path) == first


def test_a_task_whose_record_was_cut_short_runs_again(tmp_path):
    table, compounds = toy_problem()
    task = e1.Task("random", 0, 0)
    first = e1.run_task(table, compounds, task, PROTOCOL, tmp_path)
    (tmp_path / f"{task.name}.json").write_text('{"task": "random_s0_f0"')
    again = e1.run_task(table, compounds, task, PROTOCOL, tmp_path)
    assert again["task"] == first["task"]
    assert again["rows"] == first["rows"]
    assert again["info"] == first["info"]


def test_a_task_whose_predictions_are_gone_runs_again(tmp_path):
    table, compounds = toy_problem()
    task = e1.Task("random", 0, 0)
    e1.run_task(table, compounds, task, PROTOCOL, tmp_path)
    assert e1.cached_task(tmp_path, task) is not None
    (tmp_path / f"{task.name}.npz").unlink()
    assert e1.cached_task(tmp_path, task) is None
    e1.run_task(table, compounds, task, PROTOCOL, tmp_path)
    assert (tmp_path / f"{task.name}.npz").exists()


def test_test_labels_are_hidden_from_the_models(tmp_path, monkeypatch):
    table, compounds = toy_problem()
    task = e1.Task("random", 0, 2)
    seen = {}
    original = e1.fit_predict_ridge

    def spy(x, y, rows, alphas):
        seen["test_labels"] = y[rows.test].copy()
        return original(x, y, rows, alphas)

    monkeypatch.setattr(e1, "fit_predict_ridge", spy)
    e1.run_task(table, compounds, task, PROTOCOL, tmp_path)
    assert np.isnan(seen["test_labels"]).all()


def test_out_of_fold_predictions_cover_every_row_once(tmp_path):
    table, compounds = toy_problem(rows=240)
    for fold in range(3):
        e1.run_task(table, compounds, e1.Task("random", 0, fold), PROTOCOL, tmp_path)
    result = e1.load_out_of_fold(tmp_path, "random", 0, len(table), 3)
    assert sorted(set(result.folds.tolist())) == [0, 1, 2]
    assert set(result.predictions) == set(e1.MODELS)
    assert all(np.isfinite(p).all() for p in result.predictions.values())
    with pytest.raises(FileNotFoundError):
        e1.load_out_of_fold(tmp_path, "random", 1, len(table), 3)
