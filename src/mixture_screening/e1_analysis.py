"""E1 analysis: metrics, paired differences over drugs, twin diagnostics, claims."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mixture_screening.bootstrap import (
    error_replicates,
    interval,
    pooled_spearman_replicates,
    resample_counts,
    within_group_replicates,
)
from mixture_screening.data import Table, group_ids, mixture_keys
from mixture_screening.e1 import MODELS, SPLITS, OutOfFold, load_out_of_fold
from mixture_screening.metrics import drug_spearman, group_sums, mae

CONSTANT_MODELS = ("global_mean", "drug_mean")
METRICS = ("rmse", "mae", "spearman", "drug_spearman")
MODEL_PAIRS = (
    ("ridge", "drug_mean"),
    ("hgb", "drug_mean"),
    ("deepsets", "drug_mean"),
    ("hgb", "ridge"),
    ("deepsets", "ridge"),
    ("deepsets", "hgb"),
)


def summarize(values) -> dict:
    """Mean and sample standard deviation (divisor n - 1) of a few values."""
    values = np.asarray(values, dtype=float)
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return {"mean": float(values.mean()), "sd": sd}


def twin_rows(table: Table, folds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows with a twin in another fold and the label error of the nearest one."""
    mixture = group_ids(mixture_keys(table))
    has_twin = np.zeros(len(table), dtype=bool)
    error = np.full(len(table), np.nan)
    for fold in np.unique(folds):
        training: dict[int, list[int]] = defaultdict(list)
        for row in np.nonzero(folds != fold)[0]:
            training[mixture[row]].append(int(row))
        for row in np.nonzero(folds == fold)[0]:
            twins = training.get(mixture[row])
            if twins:
                gap = np.abs(table.temperature[twins] - table.temperature[row])
                nearest = twins[int(np.argmin(gap))]
                has_twin[row] = True
                error[row] = abs(table.y[row] - table.y[nearest])
    return has_twin, error


def twin_summary(has_twin: np.ndarray, error: np.ndarray) -> dict:
    return {
        "share": float(has_twin.mean()),
        "nearest_mae": float(np.nanmean(error)) if has_twin.any() else float("nan"),
    }


def run_replicates(
    y: np.ndarray,
    predictions: dict[str, np.ndarray],
    drug_index: np.ndarray,
    counts: np.ndarray,
) -> dict[str, dict[str, np.ndarray]]:
    """Every metric of every model for the sample (row 0) and each drug resample."""
    n_drugs = counts.shape[1]
    out: dict[str, dict[str, np.ndarray]] = {m: {} for m in METRICS}
    pooled = pooled_spearman_replicates(y, predictions, drug_index, counts)
    for model, pred in predictions.items():
        count, sse, sae = group_sums(y, pred, drug_index, n_drugs)
        out["rmse"][model], out["mae"][model] = error_replicates(
            count, sse, sae, counts
        )
        out["spearman"][model] = pooled[model]
        rho = drug_spearman(y, pred, drug_index, n_drugs)
        out["drug_spearman"][model] = within_group_replicates(rho, counts)
    return out


def _paired(a: list[np.ndarray], b: list[np.ndarray], level: float) -> dict:
    """Difference of two seed-averaged metrics with its interval over drugs."""
    difference = np.mean(a, axis=0) - np.mean(b, axis=0)
    low, high = interval(difference, level)
    return {"estimate": float(difference[0]), "low": low, "high": high}


def _metric_entry(arrays: list[np.ndarray], level: float) -> dict:
    per_seed = [float(a[0]) for a in arrays]
    low, high = interval(np.mean(arrays, axis=0), level)
    return {**summarize(per_seed), "per_seed": per_seed, "low": low, "high": high}


def _split_records(
    table: Table, oof: OutOfFold, has_twin: np.ndarray
) -> tuple[dict, dict, dict]:
    """Per-fold MAE and the MAE with and without a twin, for every model."""
    y = table.y
    folds, with_twin, without_twin = {}, {}, {}
    for model, pred in oof.predictions.items():
        folds[model] = [
            mae(y[oof.folds == f], pred[oof.folds == f]) for f in np.unique(oof.folds)
        ]
        with_twin[model] = mae(y[has_twin], pred[has_twin]) if has_twin.any() else None
        without_twin[model] = (
            mae(y[~has_twin], pred[~has_twin]) if not has_twin.all() else None
        )
    return folds, with_twin, without_twin


def e1_metrics(
    table: Table,
    cache_dir: Path,
    protocol: dict,
    splits: tuple[str, ...] = SPLITS,
    seeds: list[int] | None = None,
) -> dict:
    """All E1 numbers from the cached fold predictions."""
    seeds = protocol["splits"]["seeds"] if seeds is None else seeds
    n_folds = protocol["splits"]["n_folds"]
    level = protocol["bootstrap"]["level"]
    drug_index = group_ids(table.drug.tolist())
    counts = resample_counts(
        int(drug_index.max()) + 1,
        protocol["bootstrap"]["replicates"],
        protocol["bootstrap"]["seed"],
    )
    reps: dict = {s: {m: defaultdict(list) for m in METRICS} for s in splits}
    fold_mae: dict = {s: defaultdict(list) for s in splits}
    twin_parts: dict = {s: defaultdict(list) for s in splits}
    for split in splits:
        for seed in seeds:
            oof = load_out_of_fold(cache_dir, split, seed, len(table), n_folds)
            by_metric = run_replicates(table.y, oof.predictions, drug_index, counts)
            for metric, by_model in by_metric.items():
                for model, array in by_model.items():
                    reps[split][metric][model].append(array)
            has_twin, error = twin_rows(table, oof.folds)
            folds, with_twin, without_twin = _split_records(table, oof, has_twin)
            for model in oof.predictions:
                fold_mae[split][model].extend(folds[model])
                twin_parts[split][f"with:{model}"].append(with_twin[model])
                twin_parts[split][f"without:{model}"].append(without_twin[model])
            summary = twin_summary(has_twin, error)
            twin_parts[split]["share"].append(summary["share"])
            twin_parts[split]["nearest_mae"].append(summary["nearest_mae"])
    result: dict = {"splits": {}, "differences": {}, "twins": {}}
    for split in splits:
        result["splits"][split] = {
            model: {
                **{m: _metric_entry(reps[split][m][model], level) for m in METRICS},
                "fold_mae": {
                    **summarize(fold_mae[split][model]),
                    "values": fold_mae[split][model],
                },
            }
            for model in reps[split]["rmse"]
        }
        parts = twin_parts[split]
        result["twins"][split] = {
            "share": summarize(parts["share"]),
            "nearest_mae": summarize(parts["nearest_mae"]),
            "model_mae_with_twin": {
                m: summarize(parts[f"with:{m}"])
                for m in reps[split]["rmse"]
                if None not in parts[f"with:{m}"]
            },
            "model_mae_without_twin": {
                m: summarize(parts[f"without:{m}"])
                for m in reps[split]["rmse"]
                if None not in parts[f"without:{m}"]
            },
        }
    for other in ("drug", "system"):
        if other in splits and "random" in splits:
            result["differences"][f"{other}_minus_random"] = {
                model: {
                    m: _paired(reps[other][m][model], reps["random"][m][model], level)
                    for m in METRICS
                }
                for model in reps["random"]["rmse"]
            }
    result["differences"]["models"] = {
        split: {
            f"{a}_minus_{b}": {
                m: _paired(reps[split][m][a], reps[split][m][b], level) for m in METRICS
            }
            for a, b in MODEL_PAIRS
            if a in reps[split]["rmse"] and b in reps[split]["rmse"]
        }
        for split in splits
        if split != "check"
    }
    return result


def e1_claims(metrics: dict, settings: dict) -> dict:
    """The verdicts of claims 1 to 3 with the thresholds fixed in the protocol."""
    claims: dict = {}
    shift = metrics["differences"]["drug_minus_random"]
    models = [m for m in MODELS if m not in CONSTANT_MODELS and m in shift]
    drug_rmse = {m: metrics["splits"]["drug"][m]["rmse"]["mean"] for m in models}
    best = min(drug_rmse, key=drug_rmse.get)
    per_model = {
        m: {
            "estimate": shift[m]["rmse"]["estimate"],
            "low": shift[m]["rmse"]["low"],
            "holds": shift[m]["rmse"]["low"] > 0,
        }
        for m in models
    }
    share = metrics["twins"]["random"]["share"]["mean"]
    claims["random_split_is_optimistic"] = {
        "per_model": per_model,
        "best_model_on_drug_split": best,
        "holds_for_every_model": all(v["holds"] for v in per_model.values()),
        "fails": not per_model[best]["holds"],
        "share_with_twin": share,
        "mechanism_supported": share > settings["twin_share"],
    }
    random_mae = {m: metrics["splits"]["random"][m]["fold_mae"]["mean"] for m in models}
    best_random = min(random_mae, key=random_mae.get)
    claims["published_random_level"] = {
        "best_model": best_random,
        "fold_mae_mean": random_mae[best_random],
        "limit": settings["random_mae_limit"],
        "reproduced": random_mae[best_random] <= settings["random_mae_limit"],
    }
    check = metrics["splits"]["check"]["hgb"]["mae"]["mean"]
    claims["published_holdout_level"] = {
        "hgb_mae": check,
        "published": settings["holdout_mae"],
        "tolerance": settings["holdout_tolerance"],
        "compatible": abs(check - settings["holdout_mae"])
        <= settings["holdout_tolerance"],
    }
    return claims


def task_records(cache_dir: Path) -> list[dict]:
    """The records written next to the cached predictions of every finished task."""
    return [json.loads(p.read_text()) for p in sorted(Path(cache_dir).glob("*.json"))]


def compute_summary(records: list[dict]) -> dict:
    """Seconds per fold and model, peak memory and the load average of the runs."""
    seconds: dict[str, list[float]] = defaultdict(list)
    for record in records:
        for model, value in record["seconds"].items():
            seconds[model].append(value)
    loads = [r["load_end"] for r in records]
    return {
        "tasks": len(records),
        "seconds_per_fold": {
            m: {"mean": float(np.mean(v)), "max": float(np.max(v))}
            for m, v in sorted(seconds.items())
        },
        "total_seconds": float(sum(sum(v) for v in seconds.values())),
        "peak_rss_mb": max(r["peak_rss_mb"] for r in records),
        "load_average": {
            "min": min(loads),
            "mean": float(np.mean(loads)),
            "max": max(loads),
        },
        "torch_threads": sorted({r["torch_threads"] for r in records}),
    }


def chosen_settings(records: list[dict]) -> dict:
    """How often each hyper-parameter value was chosen, per split and model."""
    keys = ("alpha", "max_leaf_nodes", "iterations", "weight_decay", "epochs")
    values: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for record in records:
        split = record["task"].split("_")[0]
        for model, info in record["info"].items():
            for key in keys:
                if key in info:
                    values[split][model][key].append(info[key])
    return {
        split: {
            model: {
                key: {
                    "counts": {str(v): n for v, n in sorted(Counter(found).items())},
                    "mean": float(np.mean(found)),
                }
                for key, found in by_key.items()
            }
            for model, by_key in by_model.items()
        }
        for split, by_model in values.items()
    }


def e1_results(
    table: Table,
    cache_dir: Path,
    protocol: dict,
    splits: tuple[str, ...] = SPLITS,
    seeds: list[int] | None = None,
) -> dict:
    """The complete E1 result file: metrics, claims, compute and chosen settings."""
    result = e1_metrics(table, cache_dir, protocol, splits, seeds)
    result["claims"] = e1_claims(result, protocol["claims"])
    records = task_records(cache_dir)
    result["compute"] = compute_summary(records)
    result["chosen"] = chosen_settings(records)
    result["settings"] = {
        "seeds": protocol["splits"]["seeds"] if seeds is None else seeds,
        "n_folds": protocol["splits"]["n_folds"],
        "bootstrap": protocol["bootstrap"],
        "rows": len(table),
        "caps": {
            "hgb_iterations": protocol["models"]["hgb"]["max_iter"],
            "deepsets_epochs": protocol["models"]["deep_sets"]["max_epochs"],
        },
    }
    return result
