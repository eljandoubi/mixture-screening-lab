"""The README tables, rendered from the result files."""

from __future__ import annotations

import json
import re
from pathlib import Path

MODEL_NAMES = {
    "global_mean": "global mean",
    "drug_mean": "drug mean",
    "ridge": "ridge",
    "hgb": "HGB",
    "deepsets": "Deep Sets",
}
SPLIT_NAMES = {
    "random": "random",
    "drug": "by drug",
    "system": "by solvent system",
    "check": "by drug and system",
}
STRATEGY_NAMES = {
    "random": "random (simulated)",
    "greedy": "greedy",
    "ucb": "UCB",
    "greedy_base": "greedy, base model only",
    "correction_only": "correction only",
    "hot": "highest temperature",
}
MODELS = tuple(MODEL_NAMES)
NON_CONSTANT = ("ridge", "hgb", "deepsets")
TABLES = (
    "headline",
    "e0",
    "e1_metrics",
    "e1_shift",
    "e1_pairs",
    "e1_twins",
    "e1_published",
    "e2_ranking",
    "e2_budgets",
    "e2_greedy_ucb",
    "e2_rules",
    "e3_labels",
    "compute",
    "chosen",
    "claims",
)


def markdown(header: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def pm(entry: dict, digits: int = 3) -> str:
    if entry["mean"] is None:
        return "none"
    return f"{entry['mean']:.{digits}f} ± {entry['sd']:.{digits}f}"


def interval(entry: dict, estimate: str, digits: int = 3, signed: bool = True) -> str:
    sign = "+" if signed else ""
    return (
        f"{entry[estimate]:{sign}.{digits}f} "
        f"[{entry['low']:{sign}.{digits}f}, {entry['high']:{sign}.{digits}f}]"
    )


def table_e0(e0: dict) -> str:
    rows = [
        ["between drugs", f"{e0['fraction_between_drugs']:.3f}"],
        [
            "between solvent systems of one drug",
            f"{e0['fraction_between_systems']:.3f}",
        ],
        [
            "between compositions of one drug and solvent system",
            f"{e0['fraction_between_compositions']:.3f}",
        ],
        [
            "within a mixture (temperature, repeated entries)",
            f"{e0['fraction_within_mixture']:.3f}",
        ],
    ]
    return markdown(["Part of the label variance", "Share"], rows)


def table_e1_metrics(e1: dict) -> str:
    rows = []
    for split in SPLIT_NAMES:
        for model in MODELS:
            entry = e1["splits"].get(split, {}).get(model)
            if entry is None:
                continue
            rows.append(
                [
                    SPLIT_NAMES[split],
                    MODEL_NAMES[model],
                    pm(entry["rmse"]),
                    pm(entry["mae"]),
                    pm(entry["spearman"]),
                    pm(entry["drug_spearman"]),
                ]
            )
    header = ["Split", "Model", "RMSE", "MAE", "Spearman", "Spearman within drug"]
    return markdown(header, rows)


def table_e1_shift(e1: dict) -> str:
    rows = []
    for model in NON_CONSTANT:
        cells = [MODEL_NAMES[model]]
        for other in ("drug", "system"):
            shift = e1["differences"][f"{other}_minus_random"][model]
            cells.append(interval(shift["rmse"], "estimate"))
            cells.append(interval(shift["drug_spearman"], "estimate"))
        rows.append(cells)
    header = [
        "Model",
        "RMSE, drug split minus random",
        "Spearman within drug, drug split minus random",
        "RMSE, system split minus random",
        "Spearman within drug, system split minus random",
    ]
    return markdown(header, rows)


def table_e1_pairs(e1: dict) -> str:
    names = list(e1["differences"]["models"]["random"])
    rows = []
    for name in names:
        a, b = name.split("_minus_")
        cells = [f"{MODEL_NAMES[a]} minus {MODEL_NAMES[b]}"]
        for split in ("random", "drug", "system"):
            cells.append(
                interval(e1["differences"]["models"][split][name]["rmse"], "estimate")
            )
        rows.append(cells)
    header = [
        "RMSE difference",
        "Random split",
        "Split by drug",
        "Split by solvent system",
    ]
    return markdown(header, rows)


def table_e1_twins(e1: dict) -> str:
    rows = []
    for split in SPLIT_NAMES:
        twin = e1["twins"].get(split)
        if twin is None:
            continue
        rows.append(
            [
                SPLIT_NAMES[split],
                pm(twin["share"]),
                pm(twin["nearest_mae"]),
            ]
        )
    head = markdown(
        [
            "Split",
            "Test rows with a training twin",
            "MAE of the nearest-temperature twin",
        ],
        rows,
    )
    random = e1["twins"]["random"]
    rows = [
        [
            MODEL_NAMES[m],
            pm(random["model_mae_with_twin"][m]),
            pm(random["model_mae_without_twin"][m]),
        ]
        for m in MODELS
        if m in random["model_mae_with_twin"] and m in random["model_mae_without_twin"]
    ]
    tail = markdown(
        ["Model, random split", "MAE with a twin", "MAE without a twin"], rows
    )
    return head + "\n\n" + tail


def table_e1_published(e1: dict, bench: dict) -> str:
    rows = []
    for model in MODELS:
        entry = e1["splits"]["random"].get(model)
        if entry is not None:
            rows.append(
                [
                    f"{MODEL_NAMES[model]}, random split, per-fold MAE",
                    pm(entry["fold_mae"]),
                ]
            )
    check = e1["splits"]["check"]["hgb"]["mae"]
    rows.append(["HGB, split by drug and solvent system, MAE over seeds", pm(check)])
    rows.append(
        [
            "HGB, published fold 0 of the benchmark, MAE",
            f"{bench['hgb']['mae']:.3f}",
        ]
    )
    return markdown(["Setting", "Value"], rows)


def _optional(value: float | None) -> str:
    return "none" if value is None else f"{value:.3f}"


def table_e2_ranking(e2: dict) -> str:
    r = e2["ranking"]
    threshold = e2["claims"]["ranking_usable"]["threshold"]
    c = e2["candidates"]
    rows = [
        ["drugs", str(e2["drugs"])],
        [
            "candidates per drug: minimum, median, maximum",
            f"{c['min']}, {c['median']:.0f}, {c['max']}",
        ],
        [
            "candidates in the top 10 percent of a drug: median",
            f"{c['top_median']:.0f}",
        ],
        ["median Spearman rho inside a drug", interval(r, "median", signed=False)],
        ["mean Spearman rho inside a drug", f"{r['mean']:.3f}"],
        [
            f"share of drugs with rho at least {threshold}",
            f"{r['share_at_least_threshold']:.3f}",
        ],
        [
            "median per seed",
            ", ".join(f"{v:.3f}" for v in r["per_seed_median"]),
        ],
        [
            f"median rho of the drugs whose base models trained at most "
            f"{r['by_epochs']['median_epochs']:.0f} epochs on average, "
            "and of the others",
            f"{r['by_epochs']['median_rho_few']:.3f}, "
            f"{_optional(r['by_epochs']['median_rho_many'])}",
        ],
        [
            "control: median Spearman rho inside a drug of the temperature alone",
            interval(r["temperature"], "median", signed=False),
        ],
        [
            f"control: share of drugs with rho at least {threshold}, temperature alone",
            f"{r['temperature']['share_at_least_threshold']:.3f}",
        ],
    ]
    return markdown(["Ranking of all candidates by the base ensemble", "Value"], rows)


def table_e2_budgets(e2: dict) -> str:
    rows = []
    for budget in sorted(e2["budgets"], key=int):
        block = e2["budgets"][budget]
        exact = block["random_exact"]
        rows.append(
            [
                budget,
                f"{block['n_drugs']}",
                "random (exact)",
                f"{exact['recall']['mean']:.3f}",
                "0",
                f"{float(budget):.1f}",
                f"{exact['best']['mean']:.3f}",
                f"{exact['hit']['mean']:.3f}",
            ]
        )
        for strategy, name in STRATEGY_NAMES.items():
            entry = block["strategies"].get(strategy)
            if entry is None:
                continue
            rows.append(
                [
                    budget,
                    f"{block['n_drugs']}",
                    name,
                    interval(entry["recall"], "mean", signed=False),
                    interval(entry["paired"]["recall"], "mean"),
                    f"{entry['equivalent_budget']['mean']:.1f}",
                    f"{entry['best']['mean']:.3f}",
                    f"{entry['hit']['mean']:.3f}",
                ]
            )
    header = [
        "Budget",
        "Drugs",
        "Strategy",
        "Recall of the top 10 percent",
        "Recall minus exact random",
        "Equivalent random budget",
        "Best value found",
        "Hit",
    ]
    return markdown(header, rows)


def table_e2_greedy_ucb(e2: dict) -> str:
    rows = [
        [
            budget,
            f"{e2['budgets'][budget]['n_drugs']}",
            interval(e2["budgets"][budget]["greedy_minus_ucb"]["recall"], "mean"),
        ]
        for budget in sorted(e2["budgets"], key=int)
    ]
    header = ["Budget", "Drugs", "Recall, greedy minus UCB"]
    return markdown(header, rows)


def table_e2_rules(e2: dict, e2_rank: dict, e2_base: dict) -> str:
    rules = [
        ("RMSE on validation drugs (protocol)", e2, e2_base["epochs"]),
        (
            "ranking inside validation drugs (exploratory)",
            e2_rank,
            e2_base["epochs_rank"],
        ),
    ]
    threshold = e2["claims"]["ranking_usable"]["threshold"]
    rows = []
    for name, result, epochs in rules:
        r = result["ranking"]
        rows.append(
            [
                name,
                f"{epochs['mean']:.1f}",
                interval(r, "median", signed=False),
                f"{r['share_at_least_threshold']:.3f}",
            ]
        )
    head = markdown(
        [
            "Epochs chosen by",
            "Mean epochs",
            "Median Spearman rho inside a drug",
            f"Share of drugs with rho at least {threshold}",
        ],
        rows,
    )
    rows = []
    for name, result, _ in rules:
        for strategy in ("greedy", "ucb"):
            cells = [name, STRATEGY_NAMES[strategy]]
            for budget in ("10", "20", "40"):
                block = result["budgets"].get(budget)
                if block is None:
                    cells.append("not evaluated")
                    continue
                paired = block["strategies"][strategy]["paired"]["recall"]
                cells.append(interval(paired, "mean"))
            rows.append(cells)
    tail = markdown(
        ["Epochs chosen by", "Strategy", "Recall minus random, B=10", "B=20", "B=40"],
        rows,
    )
    return head + "\n\n" + tail


def table_e3_labels(e3: dict) -> str:
    fixed, raw = e3["duplicates"]["repaired"], e3["duplicates"]["not_repaired"]
    noise = e3["noise"]
    rows = [
        ["rows", str(fixed["rows"])],
        ["rows that repeat another formulation", str(fixed["extra_rows"])],
        [
            "repeated formulations with different labels",
            str(fixed["groups_with_different_labels"]),
        ],
        [
            "same count if the short fraction lists are not repaired",
            str(raw["groups_with_different_labels"]),
        ],
        [
            "pooled standard deviation inside repeated formulations",
            f"{fixed['pooled_sd']:.3f}",
        ],
    ]
    s = e3["stereo"]["flat"]
    rows.append(
        [
            "drugs with stereo marks in the structure, and drugs with counter-ions",
            f"{s['drugs_with_stereo_marks']} and {s['drugs_with_counter_ions']}"
            f" of {e3['drugs']}",
        ]
    )
    for name, label in (
        ("flat", "stereo marks removed"),
        ("parent", "stereo marks and counter-ions removed"),
    ):
        s = e3["stereo"][name]
        rows.append(
            [
                f"drug pairs with one structure, {label}",
                f"{s['pairs']} pairs, {s['rows']} rows",
            ]
        )
        rows.append(
            [
                f"drug-split rows with such a twin in another fold, {label}",
                pm(s["drug_split_leak"]),
            ]
        )
    q = noise["quadratic"]
    rows.append(
        [
            "scatter around a quadratic curve in temperature (SD)",
            f"{q['sd']:.3f} ({q['mixtures']} mixtures, {q['rows']} rows)",
        ]
    )
    for split in ("random", "drug"):
        share = noise["shares"][split]
        model, where = MODEL_NAMES[share["model"]], SPLIT_NAMES[split]
        rows.append(
            [
                f"share of the {model} squared error, {where} split, "
                "that the quadratic scatter could explain",
                f"{share['quadratic']:.3f}",
            ]
        )
    return markdown(["Label quality", "Value"], rows)


def _load(entry: dict) -> str:
    return f"{entry['min']:.1f}, {entry['mean']:.1f}, {entry['max']:.1f}"


def table_compute(e1: dict, e2_base: dict) -> str:
    c1 = e1["compute"]
    per_model = c1["seconds_per_fold"]
    rows = [
        [
            "E1, one fold with all models",
            str(c1["tasks"]),
            f"{c1['total_seconds']:.0f}",
            f"{c1['peak_rss_mb']:.0f}",
            _load(c1["load_average"]),
        ],
        [
            "E2, one base ensemble (leave one drug out)",
            str(e2_base["folds"]),
            f"{e2_base['total_seconds']:.0f}",
            f"{e2_base['peak_rss_mb']:.0f}",
            _load(e2_base["load_average"]),
        ],
    ]
    head = markdown(
        ["Run", "Fits", "Seconds", "Peak memory (MB)", "Load average (min, mean, max)"],
        rows,
    )
    rows = [
        [MODEL_NAMES.get(m, m), f"{v['mean']:.1f}", f"{v['max']:.1f}"]
        for m, v in per_model.items()
        if m in ("ridge", "hgb", "deepsets")
    ]
    rows.append(
        [
            "E2 base ensemble",
            f"{e2_base['seconds_per_fold']['mean']:.1f}",
            f"{e2_base['seconds_per_fold']['max']:.1f}",
        ]
    )
    tail = markdown(["Seconds per fold", "Mean", "Maximum"], rows)
    return head + "\n\n" + tail


def _counts(entry: dict | None) -> str:
    if entry is None:
        return "not used"
    return ", ".join(f"{k}: {n}" for k, n in entry["counts"].items())


def _at_cap(entry: dict | None, cap: int) -> str:
    if entry is None:
        return "not used"
    folds = sum(entry["counts"].values())
    return f"{entry['mean']:.1f}, cap in {entry['counts'].get(str(cap), 0)} of {folds}"


def table_chosen(e1: dict, e2_base: dict) -> str:
    caps = e1["settings"]["caps"]
    rows = []
    for split in SPLIT_NAMES:
        chosen = e1["chosen"].get(split)
        if chosen is None:
            continue
        ridge, hgb, deep = (
            chosen.get("ridge", {}),
            chosen["hgb"],
            chosen.get("deepsets", {}),
        )
        rows.append(
            [
                SPLIT_NAMES[split],
                _counts(ridge.get("alpha")),
                _counts(hgb["max_leaf_nodes"]),
                _at_cap(hgb["iterations"], caps["hgb_iterations"]),
                _counts(deep.get("weight_decay")),
                _at_cap(deep.get("epochs"), caps["deepsets_epochs"]),
            ]
        )
    epochs = e2_base["epochs"]
    rows.append(
        [
            "E2 base ensembles",
            "not used",
            "not used",
            "not used",
            "1e-4 fixed",
            f"{epochs['mean']:.1f}, cap in {epochs['at_cap']} of {epochs['count']}",
        ]
    )
    header = [
        "Split",
        "Ridge alpha: folds",
        "HGB leaf limit: folds",
        "HGB iterations: mean, folds at the cap",
        "Deep Sets weight decay: folds",
        "Deep Sets epochs: mean, folds at the cap",
    ]
    return markdown(header, rows)


def _saves(entry: dict) -> str:
    return "saves" if entry["saves"] else "no evidence of saving"


def table_claims(e1: dict, e2: dict) -> str:
    c1 = e1["claims"]["random_split_is_optimistic"]
    c2 = e1["claims"]["published_random_level"]
    c3 = e1["claims"]["published_holdout_level"]
    c4 = e2["claims"]["ranking_usable"]
    c5 = e2["claims"]["search_saves_measurements"]
    best = c1["best_model_on_drug_split"]
    shift = c1["per_model"][best]
    holding = sum(v["holds"] for v in c1["per_model"].values())
    models = len(c1["per_model"])
    evidence_1 = (
        f"RMSE shift {shift['estimate']:+.3f}, interval starts at {shift['low']:+.3f}, "
        f"for {MODEL_NAMES[best]}, the best model on the drug split; the interval is "
        f"above 0 for {holding} of {models} models; {c1['share_with_twin']:.3f} of the "
        "random test rows have a twin"
    )
    evidence_2 = (
        f"best per-fold MAE {c2['fold_mae_mean']:.3f} "
        f"({MODEL_NAMES[c2['best_model']]}), limit {c2['limit']}"
    )
    evidence_3 = (
        f"HGB MAE {c3['hgb_mae']:.3f}, published {c3['published']}, "
        f"tolerance {c3['tolerance']}"
    )
    evidence_4 = (
        f"median Spearman rho {c4['median_spearman']:.3f}, threshold {c4['threshold']}"
    )
    rows = [
        [
            "1. Random splits look better than what a new compound gets",
            evidence_1,
            "fails" if c1["fails"] else "holds",
        ],
        [
            "2. Published level on the random split reproduced",
            evidence_2,
            "reproduced" if c2["reproduced"] else "not reproduced",
        ],
        [
            "3. Published holdout level compatible",
            evidence_3,
            "compatible" if c3["compatible"] else "not compatible",
        ],
        [
            "4. Ranking on a new drug is usable",
            evidence_4,
            "usable" if c4["usable"] else "not usable",
        ],
    ]
    for strategy in ("greedy", "ucb"):
        entry = c5[strategy]
        parts = []
        for budget, v in entry["per_budget"].items():
            low, high = v["low"], v["high"]
            parts.append(
                f"B={budget}: {v['recall_minus_random']:+.3f} "
                f"[{low:+.3f}, {high:+.3f}] {_saves(v)}"
            )
        rows.append(
            [
                f"5. {STRATEGY_NAMES[strategy]} saves measurements",
                "; ".join(parts),
                "fails" if entry["fails"] else "holds",
            ]
        )
    return markdown(["Claim", "Evidence", "Verdict"], rows)


def _range(entry: dict, digits: int = 3, signed: bool = False) -> str:
    sign = "+" if signed else ""
    return f"[{entry['low']:{sign}.{digits}f}, {entry['high']:{sign}.{digits}f}]"


def headline(e1: dict, e2: dict) -> str:
    """Three bullets with the numbers to quote, worded so that any sign reads true."""
    random = e1["splits"]["random"]
    drug = e1["splits"]["drug"]
    claim = e1["claims"]["random_split_is_optimistic"]
    best_drug = claim["best_model_on_drug_split"]
    best_random = min(NON_CONSTANT, key=lambda m: random[m]["rmse"]["mean"])
    shift = e1["differences"]["drug_minus_random"][best_drug]["rmse"]
    rmse_random = random[best_random]["rmse"]["mean"]
    rmse_drug = drug[best_drug]["rmse"]["mean"]
    rmse_mean = drug["global_mean"]["rmse"]["mean"]
    first = (
        f"- RMSE on the label: {rmse_random:.3f} for the best model "
        f"({MODEL_NAMES[best_random]}) on a random split by measurement, "
        f"{rmse_drug:.3f} for the best model ({MODEL_NAMES[best_drug]}) on drugs "
        f"that are not in the training rows, and {rmse_mean:.3f} for the mean of "
        f"the training labels. The shift of {MODEL_NAMES[best_drug]} from random "
        f"to new drugs is {shift['estimate']:+.3f} with a 95 percent interval of "
        f"{_range(shift, signed=True)}."
    )
    ranking = e2["ranking"]
    second = (
        "- Inside a drug that the model has not seen, the ensemble ranks the "
        f"formulations of that drug with a median Spearman rho of "
        f"{ranking['median']:.3f} (95 percent interval {_range(ranking)}, "
        f"{e2['drugs']} drugs); ranking by the temperature alone gives a median "
        f"of {ranking['temperature']['median']:.3f}."
    )
    budgets = sorted(e2["budgets"], key=int)
    budget = budgets[-2] if len(budgets) > 1 else budgets[-1]
    at_budget = e2["budgets"][budget]
    random_recall = at_budget["random_exact"]["recall"]["mean"]
    found = []
    for strategy, name in (("greedy", "Greedy"), ("ucb", "UCB")):
        entry = at_budget["strategies"][strategy]
        paired = entry["paired"]["recall"]
        found.append(
            f"{name} picks find {entry['recall']['mean']:.3f} (difference "
            f"{paired['mean']:+.3f}, 95 percent interval "
            f"{_range(paired, signed=True)}), the share that random picks reach "
            f"with {entry['equivalent_budget']['mean']:.1f} measurements."
        )
    third = (
        f"- With {budget} measurements on a new drug ({at_budget['n_drugs']} "
        f"drugs), random picks find {random_recall:.3f} of its top 10 percent of "
        f"formulations on average (exact). {' '.join(found)}"
    )
    return "\n".join([first, second, third])


def load_results(results_dir: Path) -> dict:
    names = {
        "e0": "e0_variance.json",
        "e1": "e1_metrics.json",
        "e2": "e2_campaigns.json",
        "e3": "e3_labels.json",
        "bench": "benchmark_fold.json",
        "e2_base": "e2_base.json",
        "e2_rank": "e2_campaigns_rank.json",
    }
    return {
        k: json.loads((Path(results_dir) / v).read_text()) for k, v in names.items()
    }


def render_all(results: dict) -> dict[str, str]:
    return {
        "headline": headline(results["e1"], results["e2"]),
        "e0": table_e0(results["e0"]),
        "e1_metrics": table_e1_metrics(results["e1"]),
        "e1_shift": table_e1_shift(results["e1"]),
        "e1_pairs": table_e1_pairs(results["e1"]),
        "e1_twins": table_e1_twins(results["e1"]),
        "e1_published": table_e1_published(results["e1"], results["bench"]),
        "e2_ranking": table_e2_ranking(results["e2"]),
        "e2_budgets": table_e2_budgets(results["e2"]),
        "e2_greedy_ucb": table_e2_greedy_ucb(results["e2"]),
        "e2_rules": table_e2_rules(
            results["e2"], results["e2_rank"], results["e2_base"]
        ),
        "e3_labels": table_e3_labels(results["e3"]),
        "compute": table_compute(results["e1"], results["e2_base"]),
        "chosen": table_chosen(results["e1"], results["e2_base"]),
        "claims": table_claims(results["e1"], results["e2"]),
    }


def block(name: str, text: str) -> str:
    return f"[//]: # (table:{name})\n\n{text}\n\n[//]: # (/table:{name})"


def readme_tables(readme: str) -> dict[str, str]:
    """The text between the table markers of the README, by table name."""
    pattern = re.compile(
        r"\[//\]: # \(table:(\w+)\)\n\n(.*?)\n\n\[//\]: # \(/table:\1\)", re.DOTALL
    )
    return {m.group(1): m.group(2) for m in pattern.finditer(readme)}


def update_readme(readme: str, tables: dict[str, str]) -> str:
    """Replace the marked tables of the README with freshly rendered ones."""
    for name, text in tables.items():
        pattern = re.compile(
            rf"\[//\]: # \(table:{name}\)\n\n.*?\n\n\[//\]: # \(/table:{name}\)",
            re.DOTALL,
        )
        found = pattern.search(readme)
        if found is None:
            raise ValueError(f"the README has no marker for table {name}")
        readme = readme[: found.start()] + block(name, text) + readme[found.end() :]
    return readme
