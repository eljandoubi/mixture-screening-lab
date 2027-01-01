"""E1: the split definitions and one cached task per (split, seed, fold)."""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from mixture_screening.data import Table, group_ids, system_keys
from mixture_screening.features import Compounds, fit_feature_space, row_features
from mixture_screening.models import (
    Rows,
    deepsets_inputs,
    fit_predict_deepsets,
    fit_predict_hgb,
    fit_predict_ridge,
    mean_predictions,
)
from mixture_screening.splits import group_folds, inner_split, random_folds
from mixture_screening.store import read_record, write_json, write_npz

SPLITS = ("random", "drug", "system", "check")
MODELS = ("global_mean", "drug_mean", "ridge", "hgb", "deepsets")
CHECK_MODELS = ("hgb",)


@dataclass(frozen=True)
class Task:
    split: str
    seed: int
    fold: int

    @property
    def name(self) -> str:
        return f"{self.split}_s{self.seed}_f{self.fold}"


@dataclass(frozen=True)
class OutOfFold:
    """Test fold of every row and the out-of-fold prediction of each model."""

    folds: np.ndarray
    predictions: dict[str, np.ndarray]


def split_groups(table: Table, split: str) -> np.ndarray | None:
    """Group number of every row, or None when rows are split at random."""
    if split == "random":
        return None
    drug = group_ids(table.drug.tolist())
    system = group_ids(system_keys(table))
    if split == "drug":
        return drug
    if split == "system":
        return system
    if split == "check":
        return group_ids(list(zip(drug.tolist(), system.tolist(), strict=True)))
    raise ValueError(f"unknown split {split!r}")


def fold_assignment(table: Table, split: str, seed: int, n_folds: int) -> np.ndarray:
    groups = split_groups(table, split)
    if groups is None:
        return random_folds(len(table), n_folds, seed)
    return group_folds(groups, n_folds, seed)


def _peak_memory_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == "darwin" else 1024)


def cached_task(cache_dir: Path, task: Task) -> dict | None:
    """The record of a finished task, or None when the task has to run again."""
    cache_dir = Path(cache_dir)
    return read_record(cache_dir / f"{task.name}.json", cache_dir / f"{task.name}.npz")


def run_task(
    table: Table,
    compounds: Compounds,
    task: Task,
    protocol: dict,
    cache_dir: Path,
) -> dict:
    """Fit the models of one fold and cache their test predictions and settings."""
    cache_dir = Path(cache_dir)
    finished = cache_dir / f"{task.name}.json"
    cached = cached_task(cache_dir, task)
    if cached is not None:
        return cached
    cache_dir.mkdir(parents=True, exist_ok=True)
    load_start = os.getloadavg()[0]
    settings = protocol["models"]
    folds = fold_assignment(table, task.split, task.seed, protocol["splits"]["n_folds"])
    test = np.nonzero(folds == task.fold)[0]
    train = np.nonzero(folds != task.fold)[0]
    fit, val = inner_split(
        train,
        split_groups(table, task.split),
        protocol["splits"]["inner_fraction"],
        seed=1000 * task.seed + task.fold,
    )
    rows = Rows(fit, val, test)
    y = table.y.copy()
    y[test] = np.nan
    seed = 100 * task.seed + task.fold
    space = fit_feature_space(
        table, compounds, train, protocol["features"]["min_bit_support"]
    )
    x = row_features(table, space, np.arange(len(table)))
    predictions: dict[str, np.ndarray] = {}
    info: dict[str, dict] = {}
    seconds: dict[str, float] = {}

    def timed(name: str, fit_predict):
        started = time.perf_counter()
        prediction, chosen = fit_predict()
        seconds[name] = time.perf_counter() - started
        predictions[name], info[name] = prediction, chosen

    if task.split != "check":
        started = time.perf_counter()
        predictions.update(mean_predictions(table.drug, y, train, test))
        seconds["means"] = time.perf_counter() - started
        timed("ridge", lambda: fit_predict_ridge(x, y, rows, settings["ridge_alphas"]))
    timed("hgb", lambda: fit_predict_hgb(x, y, rows, settings["hgb"], seed))
    if task.split != "check":
        inputs = deepsets_inputs(table, space, train)
        timed(
            "deepsets",
            lambda: fit_predict_deepsets(inputs, y, rows, settings["deep_sets"], seed),
        )
    write_npz(
        cache_dir / f"{task.name}.npz",
        test=test,
        **{f"pred_{m}": p for m, p in predictions.items()},
    )
    record = {
        "task": task.name,
        "rows": {"fit": len(fit), "val": len(val), "test": len(test)},
        "features": x.shape[1],
        "info": info,
        "seconds": seconds,
        "load_start": load_start,
        "load_end": os.getloadavg()[0],
        "peak_rss_mb": _peak_memory_mb(),
        "torch_threads": torch.get_num_threads(),
    }
    write_json(finished, record)
    return json.loads(finished.read_text())


def load_out_of_fold(
    cache_dir: Path, split: str, seed: int, n_rows: int, n_folds: int
) -> OutOfFold:
    """Put the cached fold predictions together; every row is tested once."""
    folds = np.full(n_rows, -1, dtype=np.int64)
    predictions: dict[str, np.ndarray] = {}
    for fold in range(n_folds):
        path = Path(cache_dir) / f"{Task(split, seed, fold).name}.npz"
        with np.load(path) as saved:
            test = saved["test"]
            folds[test] = fold
            for key in saved.files:
                if key.startswith("pred_"):
                    column = predictions.setdefault(
                        key[5:], np.full(n_rows, np.nan, dtype=np.float64)
                    )
                    column[test] = saved[key]
    if (folds < 0).any():
        raise ValueError("some rows are in no test fold")
    return OutOfFold(folds, predictions)
