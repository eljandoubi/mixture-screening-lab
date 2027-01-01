"""E2 campaigns: run every strategy on each held-out drug, then summarize."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mixture_screening.bootstrap import interval, resample_counts
from mixture_screening.campaigns import (
    STRATEGIES,
    Candidates,
    campaign_metrics,
    equivalent_budget,
    exact_random,
    run_campaign,
    scale_labels,
    top_set,
)
from mixture_screening.data import Table, formulation_keys, group_ids
from mixture_screening.e2 import Base, correction_features
from mixture_screening.features import Compounds
from mixture_screening.metrics import spearman

METRIC_NAMES = ("best", "hit", "recall")
STD_FLOOR = 1e-6


@dataclass(frozen=True)
class DrugRecord:
    """All campaign numbers of one held-out drug, before any averaging."""

    drug: int
    n_candidates: int
    n_top: int
    budgets: tuple[int, ...]
    spearman: np.ndarray
    metrics: dict[str, np.ndarray]
    exact: np.ndarray
    epochs: np.ndarray
    temperature_rho: float


def fold_statistics(
    table: Table, raw: np.ndarray, base: Base
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Mean and deviation of the correction features over each fold's training rows."""
    stats = {}
    for fold in sorted(set(base.fold_of_drug.values())):
        held = [d for d, f in base.fold_of_drug.items() if f == fold]
        train = ~np.isin(table.drug, held)
        stats[fold] = (
            raw[train].mean(axis=0),
            np.maximum(raw[train].std(axis=0), STD_FLOOR),
        )
    return stats


def drug_record(
    table: Table,
    drug: int,
    base: Base,
    key_ids: np.ndarray,
    raw: np.ndarray,
    stats: dict[int, tuple[np.ndarray, np.ndarray]],
    settings: dict,
) -> DrugRecord | None:
    """Campaigns of one drug; None when it has too few candidates for any budget."""
    rows = np.nonzero(table.drug == drug)[0]
    _, first, inverse = np.unique(key_ids[rows], return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    n = len(first)
    budgets = tuple(
        b for b in settings["budgets"] if n >= settings["min_candidates_factor"] * b
    )
    if not budgets:
        return None
    label = np.bincount(inverse, weights=table.y[rows]) / np.bincount(inverse)
    representative = rows[first]
    center, spread = stats[base.fold_of_drug[drug]]
    z = (raw[representative] - center) / spread
    scaled, top = scale_labels(label), top_set(label, settings["top_fraction"])
    n_seeds = base.mean.shape[0]
    metrics = {}
    for number, strategy in enumerate(STRATEGIES):
        per_seed = []
        for seed in range(n_seeds):
            cand = Candidates(
                label,
                base.mean[seed, representative],
                base.std[seed, representative],
                z,
                table.temperature[representative],
            )
            rng = np.random.default_rng([2027, int(drug), seed, number])
            picks = run_campaign(
                strategy,
                cand,
                max(budgets),
                settings["batch"],
                settings["kappa"],
                settings["ridge_penalty"],
                rng,
            )
            result = campaign_metrics(picks, scaled, top, budgets)
            per_seed.append([[result[b][m] for m in METRIC_NAMES] for b in budgets])
        metrics[strategy] = np.array(per_seed)
    exact = np.array(
        [[exact_random(scaled, top, b)[m] for m in METRIC_NAMES] for b in budgets]
    )
    rho = np.array(
        [spearman(label, base.mean[s, representative]) for s in range(n_seeds)]
    )
    epochs = np.array(base.epochs[base.fold_of_drug[drug]])
    temperature_rho = spearman(label, table.temperature[representative])
    return DrugRecord(
        int(drug),
        n,
        int(top.sum()),
        budgets,
        rho,
        metrics,
        exact,
        epochs,
        temperature_rho,
    )


def run_campaigns(
    table: Table, compounds: Compounds, base: Base, protocol: dict
) -> list[DrugRecord]:
    """Every strategy on every held-out drug that has enough candidates."""
    key_ids = group_ids(formulation_keys(table))
    raw = correction_features(table, compounds)
    stats = fold_statistics(table, raw, base)
    records = []
    for drug in sorted(base.fold_of_drug):
        record = drug_record(table, drug, base, key_ids, raw, stats, protocol["e2"])
        if record is not None:
            records.append(record)
    return records


def _mean_interval(values: np.ndarray, counts: np.ndarray, level: float) -> dict:
    """Mean over drugs and its percentile interval over drug resamples."""
    replicates = (counts @ values) / counts.sum(axis=1)
    low, high = interval(replicates, level)
    return {"mean": float(replicates[0]), "low": low, "high": high}


def _median_interval(values: np.ndarray, counts: np.ndarray, level: float) -> dict:
    replicates = np.array([np.median(np.repeat(values, c)) for c in counts])
    low, high = interval(replicates, level)
    return {"median": float(replicates[0]), "low": low, "high": high}


def _by_epochs(records: list[DrugRecord], rho: np.ndarray) -> dict:
    """Median rho of the drugs whose base models trained for few and for many epochs."""
    epochs = np.array([r.epochs.mean() for r in records])
    cut = np.median(epochs)
    few, many = epochs <= cut, epochs > cut
    return {
        "median_epochs": float(cut),
        "median_rho_few": float(np.median(rho[few])),
        "median_rho_many": float(np.median(rho[many])) if many.any() else None,
        "spearman_epochs_rho": spearman(epochs, rho),
    }


def summarize_campaigns(records: list[DrugRecord], protocol: dict) -> dict:
    """Means over drugs with intervals, paired differences to the exact baseline."""
    e2, boot = protocol["e2"], protocol["bootstrap"]
    level = boot["level"]
    out: dict = {"drugs": len(records), "budgets": {}}
    sizes = np.array([r.n_candidates for r in records])
    out["candidates"] = {
        "min": int(sizes.min()),
        "median": float(np.median(sizes)),
        "max": int(sizes.max()),
        "top_median": float(np.median([r.n_top for r in records])),
    }
    rho = np.array([r.spearman.mean() for r in records])
    by_temperature = np.array([r.temperature_rho for r in records])
    threshold = protocol["claims"]["usable_spearman"]
    counts = resample_counts(len(records), boot["replicates"], boot["seed"])
    out["ranking"] = {
        **_median_interval(rho, counts, level),
        "mean": float(rho.mean()),
        "share_at_least_threshold": float((rho >= threshold).mean()),
        "temperature": {
            **_median_interval(by_temperature, counts, level),
            "share_at_least_threshold": float((by_temperature >= threshold).mean()),
        },
        "per_seed_median": [
            float(np.median([r.spearman[s] for r in records]))
            for s in range(len(records[0].spearman))
        ],
        "drugs": [r.drug for r in records],
        "per_drug": rho.tolist(),
        "by_epochs": _by_epochs(records, rho),
    }
    for budget in e2["budgets"]:
        used = [r for r in records if budget in r.budgets]
        if not used:
            continue
        place = [r.budgets.index(budget) for r in used]
        sizes = np.array([r.n_candidates for r in used], dtype=float)
        counts = resample_counts(len(used), boot["replicates"], boot["seed"])
        exact = np.array([r.exact[p] for r, p in zip(used, place, strict=True)])
        block: dict = {
            "n_drugs": len(used),
            "random_exact": {
                name: _mean_interval(exact[:, i], counts, level)
                for i, name in enumerate(METRIC_NAMES)
            },
            "strategies": {},
        }
        recall_of = {}
        for strategy in used[0].metrics:
            values = np.array(
                [
                    r.metrics[strategy][:, p, :].mean(axis=0)
                    for r, p in zip(used, place, strict=True)
                ]
            )
            recall_of[strategy] = values[:, METRIC_NAMES.index("recall")]
            equal = np.array(
                [
                    equivalent_budget(v, n)
                    for v, n in zip(values[:, 2], sizes, strict=True)
                ]
            )
            block["strategies"][strategy] = {
                **{
                    name: _mean_interval(values[:, i], counts, level)
                    for i, name in enumerate(METRIC_NAMES)
                },
                "paired": {
                    name: _mean_interval(values[:, i] - exact[:, i], counts, level)
                    for i, name in enumerate(METRIC_NAMES)
                },
                "equivalent_budget": _mean_interval(equal, counts, level),
                "measurements_saved": _mean_interval(equal - budget, counts, level),
            }
        block["greedy_minus_ucb"] = {
            "recall": _mean_interval(
                recall_of["greedy"] - recall_of["ucb"], counts, level
            )
        }
        out["budgets"][str(budget)] = block
    return out


def e2_claims(summary: dict, settings: dict) -> dict:
    """The verdicts of claims 4 and 5 with the thresholds fixed in the protocol."""
    ranking = summary["ranking"]
    claims: dict = {
        "ranking_usable": {
            "median_spearman": ranking["median"],
            "low": ranking["low"],
            "high": ranking["high"],
            "threshold": settings["usable_spearman"],
            "usable": ranking["median"] >= settings["usable_spearman"],
        },
        "search_saves_measurements": {},
    }
    for strategy in ("greedy", "ucb"):
        per_budget = {}
        for budget in ("10", "20", "40"):
            block = summary["budgets"].get(budget)
            if block is None:
                continue
            entry = block["strategies"][strategy]
            paired = entry["paired"]["recall"]
            per_budget[budget] = {
                "recall_minus_random": paired["mean"],
                "low": paired["low"],
                "high": paired["high"],
                "saves": paired["low"] > 0,
                "equivalent_budget": entry["equivalent_budget"]["mean"],
                "n_drugs": block["n_drugs"],
            }
        late = [per_budget[b]["saves"] for b in ("20", "40") if b in per_budget]
        claims["search_saves_measurements"][strategy] = {
            "per_budget": per_budget,
            "fails": not any(late),
        }
    return claims


def _epoch_stats(values: np.ndarray, cap: int) -> dict:
    return {
        "mean": float(values.mean()),
        "min": int(values.min()),
        "max": int(values.max()),
        "at_cap": int((values == cap).sum()),
        "count": len(values),
    }


def base_summary(cache_dir: Path, max_epochs: int) -> dict:
    """Time, memory, load and the epochs chosen over the cached base folds."""
    records = [
        json.loads(p.read_text()) for p in sorted(Path(cache_dir).glob("base_f*.json"))
    ]
    epochs = np.array([e for r in records for e in r["epochs"]])
    ranked = np.array([e for r in records for e in r["epochs_rank"]])
    seconds = np.array([r["seconds"] for r in records])
    loads = np.array([r["load_end"] for r in records])
    return {
        "folds": len(records),
        "total_seconds": float(seconds.sum()),
        "seconds_per_fold": {
            "mean": float(seconds.mean()),
            "max": float(seconds.max()),
        },
        "peak_rss_mb": max(r["peak_rss_mb"] for r in records),
        "load_average": {
            "min": float(loads.min()),
            "mean": float(loads.mean()),
            "max": float(loads.max()),
        },
        "epochs": _epoch_stats(epochs, max_epochs),
        "epochs_rank": _epoch_stats(ranked, max_epochs),
        "validation_rmse_mean": float(
            np.mean([v for r in records for v in r["val_rmse"]])
        ),
        "validation_rho_mean": float(
            np.mean([v for r in records for v in r["val_rho"]])
        ),
    }


def e2_results(records: list[DrugRecord], protocol: dict) -> dict:
    """The complete E2 result file: campaigns, claims and settings."""
    result = summarize_campaigns(records, protocol)
    result["claims"] = e2_claims(result, protocol["claims"])
    max_epochs = protocol["models"]["deep_sets"]["max_epochs"]
    result["settings"] = {**protocol["e2"], "max_epochs": max_epochs}
    return result
