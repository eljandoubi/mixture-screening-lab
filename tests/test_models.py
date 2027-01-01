import numpy as np
import pytest
from toy import toy_problem

from mixture_screening.data import PAD
from mixture_screening.features import fit_feature_space
from mixture_screening.models import (
    Rows,
    deepsets_inputs,
    fit_predict_deepsets,
    fit_predict_hgb,
    fit_predict_ridge,
    mean_predictions,
)

HGB = {
    "learning_rate": 0.1,
    "max_iter": 30,
    "max_leaf_nodes": [4, 8],
    "l2_regularization": 1.0,
    "min_samples_leaf": 5,
}
DEEP = {
    "hidden": 8,
    "embedding": 4,
    "members": 2,
    "max_epochs": 6,
    "batch_size": 64,
    "learning_rate": 0.01,
    "weight_decays": [1e-5, 1e-3],
}


def split(n_fit=180, n_val=60, n_test=60):
    fit = np.arange(n_fit)
    val = np.arange(n_fit, n_fit + n_val)
    test = np.arange(n_fit + n_val, n_fit + n_val + n_test)
    return Rows(fit, val, test)


def test_rows_train_is_fit_and_validation_together():
    rows = split(3, 2, 1)
    assert rows.train.tolist() == [0, 1, 2, 3, 4]


def test_drug_mean_is_computed_by_hand_and_unseen_drugs_get_the_global_mean():
    drug = np.array([0, 0, 1, 1, 2])
    y = np.array([1.0, 3.0, 10.0, 20.0, 100.0])
    out = mean_predictions(drug, y, np.array([0, 1, 2, 3]), np.array([1, 4]))
    assert out["drug_mean"].tolist() == [2.0, 8.5]  # mean(1, 3); global mean 34 / 4
    assert out["global_mean"].tolist() == [8.5, 8.5]


def test_ridge_recovers_a_linear_rule_without_reading_test_labels():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 4)).astype(np.float32)
    y = x @ np.array([1.0, -2.0, 0.5, 0.0]) + 3.0
    rows = split()
    hidden = y.copy()
    hidden[rows.test] = np.nan
    pred, info = fit_predict_ridge(x, hidden, rows, [1, 10, 100])
    assert np.isfinite(pred).all()
    assert np.sqrt(np.mean((pred - y[rows.test]) ** 2)) < 0.05
    assert info["alpha"] == info["alphas"][int(np.argmin(info["val_rmse"]))]
    assert info["alpha"] in (1, 10, 100)


def test_hgb_learns_a_step_rule_and_uses_only_training_rows():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((300, 3)).astype(np.float32)
    y = 2.0 * (x[:, 0] > 0)
    rows = split()
    hidden = y.copy()
    hidden[rows.test] = np.nan
    pred, info = fit_predict_hgb(x, hidden, rows, HGB, seed=0)
    assert np.isfinite(pred).all()
    assert np.corrcoef(pred, y[rows.test])[0, 1] > 0.95
    assert info["max_leaf_nodes"] in (4, 8)
    assert 1 <= info["iterations"] <= 30


def test_deepsets_inputs_standardize_with_training_compounds_and_rows_only():
    table, compounds = toy_problem()
    train = np.arange(0, 300)
    space = fit_feature_space(table, compounds, train, min_support=1)
    inputs = deepsets_inputs(table, space, train)
    assert inputs.drug_table.shape[0] == len(np.unique(table.drug))
    assert inputs.solvent_table.shape[0] == 4
    assert len(inputs.data) == len(table)
    train_drugs = np.isin(np.unique(table.drug), np.unique(table.drug[train]))
    descriptors = inputs.drug_table[train_drugs][:, -5:]
    assert np.allclose(descriptors.mean(axis=0), 0, atol=1e-5)
    assert np.allclose(descriptors.std(axis=0), 1, atol=1e-4)
    extra = inputs.data.extra[train]
    assert np.allclose(extra.mean(axis=0), 0, atol=1e-4)
    assert np.allclose(extra.std(axis=0), 1, atol=1e-4)
    padded = table.solvent == PAD
    assert (inputs.data.weight[padded] == 0).all()
    assert (inputs.data.solvent_index[padded] == 0).all()


def test_deepsets_model_returns_finite_predictions_and_choices_from_the_grid():
    table, compounds = toy_problem()
    rows = split(240, 80, 80)
    space = fit_feature_space(table, compounds, rows.train, min_support=1)
    inputs = deepsets_inputs(table, space, rows.train)
    hidden = table.y.copy()
    hidden[rows.test] = np.nan
    pred, info = fit_predict_deepsets(inputs, hidden, rows, DEEP, seed=0)
    assert pred.shape == (80,)
    assert np.isfinite(pred).all()
    assert info["weight_decay"] in (1e-5, 1e-3)
    assert 1 <= info["epochs"] <= 6
    assert np.sqrt(np.mean((pred - table.y[rows.test]) ** 2)) < table.y.std()


def test_deepsets_model_is_reproducible_for_a_seed():
    table, compounds = toy_problem(rows=200)
    rows = split(120, 40, 40)
    space = fit_feature_space(table, compounds, rows.train, min_support=1)
    inputs = deepsets_inputs(table, space, rows.train)
    a, _ = fit_predict_deepsets(inputs, table.y, rows, DEEP, seed=3)
    b, _ = fit_predict_deepsets(inputs, table.y, rows, DEEP, seed=3)
    assert a == pytest.approx(b, abs=1e-5)
