"""The predictors of E1: two mean baselines, ridge, boosted trees, Deep Sets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from mixture_screening.data import PAD, Table
from mixture_screening.deepsets import SetData, train_ensemble
from mixture_screening.features import (
    DESCRIPTORS,
    FeatureSpace,
    component_matrix,
    used_solvents,
)
from mixture_screening.metrics import rmse

STD_FLOOR = 1e-6


@dataclass(frozen=True)
class Rows:
    """Row numbers of one outer fold: inner fit and validation parts, and test rows."""

    fit: np.ndarray
    val: np.ndarray
    test: np.ndarray

    @property
    def train(self) -> np.ndarray:
        return np.sort(np.concatenate([self.fit, self.val]))


def mean_predictions(
    drug: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray
) -> dict[str, np.ndarray]:
    """Global and drug mean of the training labels; unseen drugs get the global one."""
    mean = float(y[train].mean())
    labels, inverse = np.unique(drug[train], return_inverse=True)
    means = np.bincount(inverse, weights=y[train]) / np.bincount(inverse)
    position = np.searchsorted(labels, drug[test]).clip(0, len(labels) - 1)
    known = labels[position] == drug[test]
    return {
        "global_mean": np.full(len(test), mean),
        "drug_mean": np.where(known, means[position], mean),
    }


def _standardizer(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0, dtype=np.float64)
    std = x.std(axis=0, dtype=np.float64)
    std[std < STD_FLOOR] = 1.0
    return mean, std


def _ridge(x: np.ndarray, y: np.ndarray, rows: np.ndarray, alpha: float):
    mean, std = _standardizer(x[rows])
    model = Ridge(alpha=alpha).fit((x[rows] - mean) / std, y[rows])
    return lambda target: model.predict((x[target] - mean) / std)


def fit_predict_ridge(
    x: np.ndarray, y: np.ndarray, rows: Rows, alphas: list[float]
) -> tuple[np.ndarray, dict]:
    """Ridge on standardized features with alpha chosen on the validation rows."""
    scores = [rmse(y[rows.val], _ridge(x, y, rows.fit, a)(rows.val)) for a in alphas]
    alpha = alphas[int(np.argmin(scores))]
    prediction = _ridge(x, y, rows.train, alpha)(rows.test)
    return prediction, {"alpha": alpha, "alphas": list(alphas), "val_rmse": scores}


def fit_predict_hgb(
    x: np.ndarray, y: np.ndarray, rows: Rows, settings: dict, seed: int
) -> tuple[np.ndarray, dict]:
    """Boosted trees; leaf limit and iteration count are chosen on validation."""

    def model(leaves: int, iterations: int) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            learning_rate=settings["learning_rate"],
            max_iter=iterations,
            max_leaf_nodes=leaves,
            l2_regularization=settings["l2_regularization"],
            min_samples_leaf=settings["min_samples_leaf"],
            early_stopping=False,
            random_state=seed,
        )

    best = None
    for leaves in settings["max_leaf_nodes"]:
        fitted = model(leaves, settings["max_iter"]).fit(x[rows.fit], y[rows.fit])
        errors = [rmse(y[rows.val], p) for p in fitted.staged_predict(x[rows.val])]
        iterations = int(np.argmin(errors)) + 1
        if best is None or errors[iterations - 1] < best[0]:
            best = (errors[iterations - 1], leaves, iterations)
    score, leaves, iterations = best
    final = model(leaves, iterations).fit(x[rows.train], y[rows.train])
    info = {"max_leaf_nodes": leaves, "iterations": iterations, "val_rmse": score}
    return final.predict(x[rows.test]), info


@dataclass(frozen=True)
class DeepSetsInputs:
    """Standardized compound tables and the index form of every row."""

    drug_table: np.ndarray
    solvent_table: np.ndarray
    data: SetData


def _standardized_table(
    matrix: np.ndarray, reference: np.ndarray, rows: np.ndarray
) -> np.ndarray:
    """Rows of the matrix with the descriptor columns standardized on reference rows."""
    n = len(DESCRIPTORS)
    mean, std = _standardizer(matrix[reference][:, -n:])
    table = matrix[rows].copy()
    table[:, -n:] = (table[:, -n:] - mean) / std
    return table.astype(np.float32)


def deepsets_inputs(
    table: Table, space: FeatureSpace, train_rows: np.ndarray
) -> DeepSetsInputs:
    """Compound tables for every drug and solvent, scaled with training compounds."""
    compounds = space.compounds
    drug_ids = np.unique(table.drug)
    solvent_ids = np.unique(table.solvent[table.solvent != PAD])
    train_drugs = compounds.position(np.unique(table.drug[train_rows]))
    train_solvents = compounds.position(used_solvents(table, train_rows))
    drug_table = _standardized_table(
        component_matrix(space, "drug"), train_drugs, compounds.position(drug_ids)
    )
    solvent_table = _standardized_table(
        component_matrix(space, "solvent"),
        train_solvents,
        compounds.position(solvent_ids),
    )
    solvent_index = np.searchsorted(solvent_ids, table.solvent)
    solvent_index[table.solvent == PAD] = 0
    count = (table.fraction > 0).sum(axis=1)
    extra = np.stack([table.temperature, count], axis=1).astype(np.float64)
    mean, std = _standardizer(extra[train_rows])
    data = SetData(
        np.searchsorted(drug_ids, table.drug),
        solvent_index,
        table.fraction.astype(np.float32),
        ((extra - mean) / std).astype(np.float32),
    )
    return DeepSetsInputs(drug_table, solvent_table, data)


def scaled_labels(y: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Labels of the rows scaled to mean 0 and standard deviation 1, with the scale."""
    mean, std = float(y[rows].mean()), float(y[rows].std())
    return ((y[rows] - mean) / std).astype(np.float32), mean, std


def fit_predict_deepsets(
    inputs: DeepSetsInputs, y: np.ndarray, rows: Rows, settings: dict, seed: int
) -> tuple[np.ndarray, dict]:
    """Deep Sets ensemble; weight decay and epoch count are chosen on validation."""
    common = {
        "members": settings["members"],
        "hidden": settings["hidden"],
        "embedding": settings["embedding"],
        "batch_size": settings["batch_size"],
        "learning_rate": settings["learning_rate"],
        "seed": seed,
    }
    tables = (inputs.drug_table, inputs.solvent_table)
    fit_target, mean, std = scaled_labels(y, rows.fit)
    curves, best = [], None
    for decay in settings["weight_decays"]:
        history = train_ensemble(
            *tables,
            inputs.data.take(rows.fit),
            fit_target,
            epochs=settings["max_epochs"],
            weight_decay=decay,
            watch={"val": inputs.data.take(rows.val)},
            **common,
        )
        predicted = history.predictions["val"].mean(axis=1) * std + mean
        errors = np.sqrt(((predicted - y[rows.val]) ** 2).mean(axis=1))
        curves.append(errors.tolist())
        if best is None or errors.min() < best[0]:
            best = (float(errors.min()), decay, int(errors.argmin()) + 1)
    score, decay, epochs = best
    train_target, mean, std = scaled_labels(y, rows.train)
    history = train_ensemble(
        *tables,
        inputs.data.take(rows.train),
        train_target,
        epochs=epochs,
        weight_decay=decay,
        watch={"test": inputs.data.take(rows.test)},
        **common,
    )
    prediction = history.predictions["test"][-1].mean(axis=0) * std + mean
    info = {
        "weight_decay": decay,
        "epochs": epochs,
        "val_rmse": score,
        "val_curves": curves,
    }
    return prediction, info
