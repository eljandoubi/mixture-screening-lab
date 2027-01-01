"""E2 base models: Deep Sets ensembles trained without the held-out drugs."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from mixture_screening.data import Table
from mixture_screening.deepsets import train_ensemble
from mixture_screening.e1 import _peak_memory_mb
from mixture_screening.features import (
    DESCRIPTORS,
    Compounds,
    fit_feature_space,
    mixture_weights,
)
from mixture_screening.metrics import spearman
from mixture_screening.models import deepsets_inputs, scaled_labels
from mixture_screening.store import read_record, write_json, write_npz


@dataclass(frozen=True)
class Base:
    """Out-of-drug predictions, one column per table row, NaN if never held out."""

    mean: np.ndarray
    std: np.ndarray
    fold_of_drug: dict[int, int]
    epochs: dict[int, list[int]]


def eligible_drugs(table: Table, minimum: int) -> np.ndarray:
    """Drugs with at least minimum measurements, sorted."""
    drugs, counts = np.unique(table.drug, return_counts=True)
    return drugs[counts >= minimum]


def drug_folds(drugs: np.ndarray, per_fold: int, seed: int) -> list[np.ndarray]:
    """Partition the drugs into folds of per_fold drugs; 1 means leave one out."""
    drugs = np.sort(np.asarray(drugs))
    if per_fold > 1:
        drugs = np.random.default_rng(seed).permutation(drugs)
    return [drugs[i : i + per_fold] for i in range(0, len(drugs), per_fold)]


def validation_drugs(train_drugs: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """A random share of the training drugs, at least one, kept out of the fit."""
    drugs = np.sort(np.asarray(train_drugs))
    count = max(1, round(fraction * len(drugs)))
    return np.random.default_rng(seed).permutation(drugs)[:count]


def correction_features(table: Table, compounds: Compounds) -> np.ndarray:
    """Temperature, mean solvent MolLogP and mean solvent TPSA of every row."""
    weights = mixture_weights(table, compounds, np.arange(len(table)))
    columns = [DESCRIPTORS.index("MolLogP"), DESCRIPTORS.index("TPSA")]
    descriptors = weights @ compounds.descriptor[:, columns].astype(np.float64)
    return np.column_stack([table.temperature, descriptors])


def choose_epochs(
    predicted: np.ndarray, y: np.ndarray, drug: np.ndarray, per_seed: int
) -> dict:
    """Per seed, the epoch of lowest RMSE and the epoch of best ranking inside drugs."""
    n_epochs, members, n_rows = predicted.shape
    n_seeds = members // per_seed
    blocks = predicted.reshape(n_epochs, n_seeds, per_seed, n_rows).mean(axis=2)
    rmse = np.sqrt(((blocks - y) ** 2).mean(axis=2))
    drugs = np.unique(drug)
    rho = np.zeros((n_epochs, n_seeds))
    for epoch in range(n_epochs):
        for seed in range(n_seeds):
            rho[epoch, seed] = np.mean(
                [spearman(y[drug == d], blocks[epoch, seed, drug == d]) for d in drugs]
            )
    return {
        "rmse_epochs": rmse.argmin(axis=0) + 1,
        "rank_epochs": rho.argmax(axis=0) + 1,
        "val_rmse": rmse,
        "val_rho": rho,
    }


def seed_summaries(
    predicted: np.ndarray, epochs: list[int], per_seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and spread of the members of each seed at the epoch chosen for it."""
    means, spreads = [], []
    for seed, epoch in enumerate(epochs):
        members = predicted[epoch - 1, seed * per_seed : (seed + 1) * per_seed, :]
        means.append(members.mean(axis=0))
        spreads.append(members.std(axis=0))
    return np.array(means), np.array(spreads)


def cached_base_fold(cache_dir: Path, fold: int) -> dict | None:
    """The record of a finished base fold, or None when the fold has to run again."""
    cache_dir = Path(cache_dir)
    return read_record(
        cache_dir / f"base_f{fold}.json", cache_dir / f"base_f{fold}.npz"
    )


def run_base_fold(
    table: Table,
    compounds: Compounds,
    protocol: dict,
    fold: int,
    held_drugs: np.ndarray,
    cache_dir: Path,
) -> dict:
    """Train without the held-out drugs and predict their rows; cached when done."""
    cache_dir = Path(cache_dir)
    finished = cache_dir / f"base_f{fold}.json"
    cached = cached_base_fold(cache_dir, fold)
    if cached is not None:
        return cached
    cache_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    load_start = os.getloadavg()[0]
    settings, e2 = protocol["models"]["deep_sets"], protocol["e2"]
    per_seed, n_seeds = settings["members"], len(e2["seeds"])
    held = np.isin(table.drug, held_drugs)
    held_rows = np.nonzero(held)[0]
    train = np.nonzero(~held)[0]
    chosen_val = validation_drugs(
        np.unique(table.drug[train]), e2["validation_fraction"], seed=1000 + fold
    )
    in_val = np.isin(table.drug, chosen_val)
    fit, val = train[~in_val[train]], train[in_val[train]]
    y = table.y.copy()
    y[held_rows] = np.nan
    space = fit_feature_space(
        table, compounds, train, protocol["features"]["min_bit_support"]
    )
    inputs = deepsets_inputs(table, space, train)
    tables = (inputs.drug_table, inputs.solvent_table)
    common = {
        "members": per_seed * n_seeds,
        "hidden": settings["hidden"],
        "embedding": settings["embedding"],
        "batch_size": settings["batch_size"],
        "learning_rate": settings["learning_rate"],
        "weight_decay": e2["weight_decay"],
        "seed": fold,
    }
    target, mean, std = scaled_labels(y, fit)
    history = train_ensemble(
        *tables,
        inputs.data.take(fit),
        target,
        epochs=settings["max_epochs"],
        watch={"val": inputs.data.take(val)},
        **common,
    )
    picked = choose_epochs(
        history.predictions["val"] * std + mean, y[val], table.drug[val], per_seed
    )
    chosen = picked["rmse_epochs"].tolist()
    ranked = picked["rank_epochs"].tolist()
    seeds = np.arange(n_seeds)
    val_rmse = picked["val_rmse"][np.array(chosen) - 1, seeds]
    val_rho = picked["val_rho"][np.array(ranked) - 1, seeds]
    target, mean, std = scaled_labels(y, train)
    history = train_ensemble(
        *tables,
        inputs.data.take(train),
        target,
        epochs=max(chosen + ranked),
        watch={"held": inputs.data.take(held_rows)},
        **common,
    )
    predicted = history.predictions["held"] * std + mean
    means, spreads = seed_summaries(predicted, chosen, per_seed)
    means_rank, spreads_rank = seed_summaries(predicted, ranked, per_seed)
    write_npz(
        cache_dir / f"base_f{fold}.npz",
        rows=held_rows,
        mean=means,
        std=spreads,
        epochs=np.array(chosen),
        val_rmse=val_rmse,
        mean_rank=means_rank,
        std_rank=spreads_rank,
        epochs_rank=np.array(ranked),
        val_rho=val_rho,
    )
    write_json(
        finished,
        {
            "fold": fold,
            "held_drugs": [int(d) for d in held_drugs],
            "validation_drugs": [int(d) for d in chosen_val],
            "epochs": chosen,
            "val_rmse": val_rmse.tolist(),
            "epochs_rank": ranked,
            "val_rho": val_rho.tolist(),
            "rows": {
                "fit": len(fit),
                "val": len(val),
                "train": len(train),
                "held": len(held_rows),
            },
            "seconds": time.perf_counter() - started,
            "load_start": load_start,
            "load_end": os.getloadavg()[0],
            "peak_rss_mb": _peak_memory_mb(),
            "torch_threads": torch.get_num_threads(),
        },
    )
    return json.loads(finished.read_text())


def load_base(cache_dir: Path, n_rows: int, n_folds: int, rule: str = "rmse") -> Base:
    """Fold predictions aligned with the table rows; rule is rmse or rank."""
    suffix = "" if rule == "rmse" else "_rank"
    cache_dir = Path(cache_dir)
    mean = std = None
    fold_of_drug: dict[int, int] = {}
    epochs: dict[int, list[int]] = {}
    for fold in range(n_folds):
        record = json.loads((cache_dir / f"base_f{fold}.json").read_text())
        with np.load(cache_dir / f"base_f{fold}.npz") as saved:
            if mean is None:
                mean = np.full((saved["mean"].shape[0], n_rows), np.nan)
                std = np.full_like(mean, np.nan)
            mean[:, saved["rows"]] = saved[f"mean{suffix}"]
            std[:, saved["rows"]] = saved[f"std{suffix}"]
        for drug in record["held_drugs"]:
            fold_of_drug[int(drug)] = fold
        epochs[fold] = record[f"epochs{suffix}"]
    return Base(mean, std, fold_of_drug, epochs)


def save_base(path: Path, base: Base) -> Path:
    """Write the base predictions so that the campaigns can run without retraining."""
    drugs = np.array(sorted(base.fold_of_drug))
    folds = np.array([base.fold_of_drug[d] for d in drugs])
    epochs = np.array([base.epochs[f] for f in sorted(base.epochs)])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        mean=base.mean.astype(np.float32),
        std=base.std.astype(np.float32),
        drugs=drugs,
        folds=folds,
        epochs=epochs,
    )
    return path


def read_base(path: Path) -> Base:
    with np.load(path) as saved:
        fold_of_drug = dict(
            zip(saved["drugs"].tolist(), saved["folds"].tolist(), strict=True)
        )
        epochs = {f: row.tolist() for f, row in enumerate(saved["epochs"])}
        return Base(
            saved["mean"].astype(np.float64),
            saved["std"].astype(np.float64),
            fold_of_drug,
            epochs,
        )
