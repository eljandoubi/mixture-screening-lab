import json

import numpy as np
import pytest
from test_features import tiny_compounds, tiny_table
from toy import E2_TOY_PROTOCOL as E2_PROTOCOL
from toy import toy_problem

from mixture_screening import e2, store
from mixture_screening.data import Table
from mixture_screening.features import DESCRIPTORS


def test_eligible_drugs_need_the_minimum_number_of_measurements():
    drug = np.array([5] * 30 + [7] * 29 + [9] * 31)
    table = Table(
        np.zeros(90), np.zeros(90), drug, np.zeros((90, 1), int), np.ones((90, 1)), None
    )
    assert e2.eligible_drugs(table, 30).tolist() == [5, 9]


def test_leave_one_out_folds_hold_out_each_drug_once():
    folds = e2.drug_folds(np.array([9, 3, 5]), per_fold=1, seed=0)
    assert [f.tolist() for f in folds] == [[3], [5], [9]]


def test_grouped_folds_partition_the_drugs_reproducibly():
    drugs = np.arange(10)
    a = e2.drug_folds(drugs, per_fold=4, seed=3)
    b = e2.drug_folds(drugs, per_fold=4, seed=3)
    assert [len(f) for f in a] == [4, 4, 2]
    assert sorted(np.concatenate(a).tolist()) == list(range(10))
    assert [f.tolist() for f in a] == [f.tolist() for f in b]


def test_validation_drugs_are_a_tenth_of_the_training_drugs_and_at_least_one():
    train = np.arange(20)
    picked = e2.validation_drugs(train, 0.1, seed=0)
    assert len(picked) == 2
    assert set(picked) <= set(train)
    assert len(e2.validation_drugs(np.arange(3), 0.1, seed=0)) == 1


def test_correction_features_are_temperature_and_mean_solvent_descriptors():
    # Mixture 0.25 * compound 1 + 0.75 * compound 2: MolLogP 0.25 * 10 + 0.75 * 0
    # = 2.5 and TPSA 0.25 * 20 + 0.75 * 0 = 5.0.
    table = tiny_table([[1, 2]], [[0.25, 0.75]])
    out = e2.correction_features(table, tiny_compounds())
    assert DESCRIPTORS[:2] == ("MolLogP", "TPSA")
    assert out.tolist() == [[300.0, 2.5, 5.0]]


def test_epochs_are_chosen_by_rmse_and_by_ranking_inside_drugs_by_hand():
    # Two drugs with labels 1 to 4 and 11 to 14. Epoch 1 predicts the level of
    # each drug: squared errors 2.25, 0.25, 0.25, 2.25 so RMSE sqrt(1.25), and a
    # constant prediction ranks nothing (rho 0). Epoch 2 ranks both drugs
    # perfectly (rho 1) with levels shifted by 10 (RMSE 10).
    y = np.array([1.0, 2, 3, 4, 11, 12, 13, 14])
    drug = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    level = np.array([2.5] * 4 + [12.5] * 4)
    ranked = np.array([11.0, 12, 13, 14, 1, 2, 3, 4])
    first = np.stack([level, ranked])
    second = np.stack([ranked, level])
    # Seed 0 (members 0 and 1) sees epochs in this order, seed 1 in the other.
    predicted = np.stack([first, first, second, second], axis=1)
    out = e2.choose_epochs(predicted, y, drug, per_seed=2)
    assert out["rmse_epochs"].tolist() == [1, 2]
    assert out["rank_epochs"].tolist() == [2, 1]
    assert out["val_rmse"][:, 0].tolist() == pytest.approx([np.sqrt(1.25), 10.0])
    assert out["val_rho"][:, 0].tolist() == pytest.approx([0.0, 1.0])
    assert out["val_rho"][:, 1].tolist() == pytest.approx([1.0, 0.0])


def test_seed_summaries_take_each_seed_at_its_own_epoch():
    # Epoch 1: seed 0 members predict 1 and 3, seed 1 members 10 and 10.
    # Epoch 2: seed 0 members predict 5 and 5, seed 1 members 20 and 30.
    epoch1 = np.array([[1.0], [3.0], [10.0], [10.0]])
    epoch2 = np.array([[5.0], [5.0], [20.0], [30.0]])
    predicted = np.stack([epoch1, epoch2])
    means, spreads = e2.seed_summaries(predicted, [1, 2], per_seed=2)
    assert means.ravel().tolist() == [2.0, 25.0]
    assert spreads.ravel().tolist() == [1.0, 5.0]  # spread with divisor n


def test_a_base_fold_predicts_held_out_drugs_it_never_trained_on(tmp_path, monkeypatch):
    table, compounds = toy_problem(rows=360)
    seen = []
    original = e2.train_ensemble

    def spy(drug_table, solvent_table, data, y, **kwargs):
        seen.append(np.unique(data.drug_index))
        return original(drug_table, solvent_table, data, y, **kwargs)

    monkeypatch.setattr(e2, "train_ensemble", spy)
    record = e2.run_base_fold(
        table, compounds, E2_PROTOCOL, 0, np.array([1, 4]), tmp_path
    )
    held = np.nonzero(np.isin(table.drug, [1, 4]))[0]
    assert len(seen) == 2
    for used in seen:
        assert 1 not in used and 4 not in used  # drug ids 0 to 5 are table rows
    with np.load(tmp_path / "base_f0.npz") as saved:
        assert saved["rows"].tolist() == held.tolist()
        assert saved["mean"].shape == (2, len(held))
        assert saved["std"].shape == (2, len(held))
        assert np.isfinite(saved["mean"]).all() and (saved["std"] >= 0).all()
        assert saved["epochs"].shape == (2,)
        assert ((saved["epochs"] >= 1) & (saved["epochs"] <= 4)).all()
        assert saved["mean_rank"].shape == (2, len(held))
        assert np.isfinite(saved["std_rank"]).all()
        assert ((saved["epochs_rank"] >= 1) & (saved["epochs_rank"] <= 4)).all()
        assert saved["val_rho"].shape == (2,)
    assert json.loads((tmp_path / "base_f0.json").read_text())["fold"] == 0
    assert record["held_drugs"] == [1, 4]


def test_a_finished_base_fold_is_not_trained_again(tmp_path, monkeypatch):
    table, compounds = toy_problem(rows=360)
    first = e2.run_base_fold(
        table, compounds, E2_PROTOCOL, 1, np.array([0, 2]), tmp_path
    )
    monkeypatch.setattr(e2, "train_ensemble", lambda *a, **k: 1 / 0)
    assert (
        e2.run_base_fold(table, compounds, E2_PROTOCOL, 1, np.array([0, 2]), tmp_path)
        == first
    )


def test_a_base_fold_with_an_incomplete_cache_is_trained_again(tmp_path):
    table, compounds = toy_problem(rows=360)
    first = e2.run_base_fold(
        table, compounds, E2_PROTOCOL, 1, np.array([0, 2]), tmp_path
    )
    (tmp_path / "base_f1.json").write_text('{"fold": 1')  # killed during the write
    assert e2.cached_base_fold(tmp_path, 1) is None
    again = e2.run_base_fold(
        table, compounds, E2_PROTOCOL, 1, np.array([0, 2]), tmp_path
    )
    assert again["epochs"] == first["epochs"]
    assert again["rows"] == first["rows"]
    (tmp_path / "base_f1.npz").unlink()
    assert e2.cached_base_fold(tmp_path, 1) is None


def test_load_base_puts_the_folds_together_row_by_row(tmp_path):
    table, compounds = toy_problem(rows=360)
    folds = e2.drug_folds(np.arange(6), 2, 0)
    for number, held in enumerate(folds):
        e2.run_base_fold(table, compounds, E2_PROTOCOL, number, held, tmp_path)
    base = e2.load_base(tmp_path, len(table), len(folds))
    assert base.mean.shape == (2, len(table))
    assert np.isfinite(base.mean).all()
    assert sorted(base.fold_of_drug) == list(range(6))
    ranked = e2.load_base(tmp_path, len(table), len(folds), rule="rank")
    assert ranked.mean.shape == base.mean.shape
    assert np.isfinite(ranked.std).all()
    assert sorted(ranked.epochs) == sorted(base.epochs)


def test_saved_base_predictions_read_back_to_float32_precision(tmp_path):
    table, compounds = toy_problem(rows=360)
    folds = e2.drug_folds(np.arange(6), 2, 0)
    for number, held in enumerate(folds):
        e2.run_base_fold(table, compounds, E2_PROTOCOL, number, held, tmp_path)
    base = e2.load_base(tmp_path, len(table), len(folds))
    again = e2.read_base(e2.save_base(tmp_path / "base.npz", base))
    assert again.fold_of_drug == base.fold_of_drug
    assert again.epochs == base.epochs
    assert np.allclose(again.mean, base.mean, rtol=1e-6)
    assert np.allclose(again.std, base.std, rtol=1e-6, atol=1e-7)


def test_the_base_predictions_reach_their_path_in_one_step(tmp_path, monkeypatch):
    base = e2.Base(np.zeros((1, 2)), np.ones((1, 2)), {3: 0}, {0: [2]})
    path = e2.save_base(tmp_path / "e2_base.npz", base)

    def killed(source, target):
        raise OSError("the run stopped during the move")

    monkeypatch.setattr(store.os, "replace", killed)
    with pytest.raises(OSError):
        e2.save_base(path, e2.Base(np.ones((1, 2)), np.ones((1, 2)), {4: 1}, {1: [3]}))
    assert e2.read_base(path).fold_of_drug == {3: 0}
    assert [p.name for p in tmp_path.iterdir()] == ["e2_base.npz"]
