"""E3: label quality: duplicates, stereochemical twins and noise floors."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from mixture_screening.data import Table, formulation_keys, group_ids, mixture_keys
from mixture_screening.e1 import fold_assignment
from mixture_screening.e1_analysis import CONSTANT_MODELS, summarize

LABEL_TOLERANCE = 1e-9
TEMPERATURE_SCALE = 10.0


def duplicate_summary(table: Table) -> dict:
    """Rows that share a formulation key, and how far their labels differ."""
    keys = group_ids(formulation_keys(table))
    frame = pd.DataFrame({"key": keys, "y": table.y})
    groups = frame.groupby("key")["y"]
    count = groups.count()
    spread = groups.max() - groups.min()
    deviation = frame["y"] - groups.transform("mean")
    dof = int((count - 1).sum())
    return {
        "rows": len(table),
        "distinct_formulations": len(count),
        "extra_rows": len(table) - len(count),
        "groups": int((count > 1).sum()),
        "rows_in_groups": int(count[count > 1].sum()),
        "groups_with_different_labels": int((spread > LABEL_TOLERANCE).sum()),
        "largest_label_range": float(spread.max()),
        "pooled_sd": float(np.sqrt((deviation**2).sum() / dof)) if dof else 0.0,
    }


def flat_smiles(smiles: str, strip_counter_ions: bool) -> str:
    """Canonical SMILES without stereo marks, optionally of the largest fragment."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"RDKit cannot read {smiles!r}")
    if strip_counter_ions:
        molecule = rdMolStandardize.LargestFragmentChooser().choose(molecule)
    return Chem.MolToSmiles(molecule, isomericSmiles=False)


def stereo_twins(
    frame: pd.DataFrame,
    drugs: list[int],
    rows_per_drug: dict[int, int],
    strip_counter_ions: bool,
) -> dict:
    """Drugs that share a structure once stereo marks (and counter-ions) are removed."""
    smiles = dict(zip(frame["compound_id"].tolist(), frame["smiles"], strict=True))
    groups: dict[str, list[int]] = defaultdict(list)
    marked = fragmented = 0
    for drug in drugs:
        groups[flat_smiles(smiles[drug], strip_counter_ions)].append(int(drug))
        molecule = Chem.MolFromSmiles(smiles[drug])
        flat = Chem.MolToSmiles(molecule, isomericSmiles=False)
        marked += Chem.MolToSmiles(molecule) != flat
        fragmented += len(Chem.GetMolFrags(molecule)) > 1
    twins = [sorted(g) for g in groups.values() if len(g) > 1]
    return {
        "drugs_with_stereo_marks": marked,
        "drugs_with_counter_ions": fragmented,
        "groups": len(twins),
        "pairs": sum(len(g) * (len(g) - 1) // 2 for g in twins),
        "drugs": sum(len(g) for g in twins),
        "rows": sum(rows_per_drug[d] for g in twins for d in g),
        "members": sorted(twins),
    }


def twin_leak(table: Table, folds: np.ndarray, twin_groups: list[list[int]]) -> float:
    """Share of rows whose drug has a twin drug in another fold."""
    leaking = np.zeros(len(table), dtype=bool)
    for group in twin_groups:
        fold_of = {d: folds[table.drug == d][0] for d in group}
        for drug in group:
            others = {f for d, f in fold_of.items() if d != drug}
            if others - {fold_of[drug]}:
                leaking |= table.drug == drug
    return float(leaking.mean())


def quadratic_floor(table: Table, min_temperatures: int) -> dict:
    """Pooled scatter of each mixture around a quadratic curve in the temperature."""
    mixture = group_ids(mixture_keys(table))
    sse, dof, used, rows = 0.0, 0, 0, 0
    for number in np.unique(mixture):
        index = np.nonzero(mixture == number)[0]
        temperature = table.temperature[index]
        if len(np.unique(np.round(temperature, 2))) < min_temperatures:
            continue
        scaled = (temperature - temperature.mean()) / TEMPERATURE_SCALE
        design = np.column_stack([np.ones(len(index)), scaled, scaled**2])
        coef = np.linalg.lstsq(design, table.y[index], rcond=None)[0]
        sse += float(((table.y[index] - design @ coef) ** 2).sum())
        dof += len(index) - 3
        used += 1
        rows += len(index)
    variance = sse / dof if dof else float("nan")
    return {
        "mixtures": used,
        "rows": rows,
        "variance": variance,
        "sd": float(np.sqrt(variance)) if dof else float("nan"),
    }


def noise_share(variance: float, mse: float) -> float:
    """Share of a model's squared error that a noise floor could explain."""
    return variance / mse


def best_model_mse(e1_metrics: dict, split: str) -> tuple[str, float]:
    """The model with the lowest RMSE on a split and its mean squared error."""
    rmse = {
        model: entry["rmse"]
        for model, entry in e1_metrics["splits"][split].items()
        if model not in CONSTANT_MODELS
    }
    best = min(rmse, key=lambda m: rmse[m]["mean"])
    return best, float(np.mean(np.square(rmse[best]["per_seed"])))


def e3_labels(
    table: Table,
    frame: pd.DataFrame,
    unrepaired: dict,
    e1_metrics: dict,
    protocol: dict,
) -> dict:
    """Duplicates, stereochemical twins and the share of error that noise explains."""
    drugs, counts = np.unique(table.drug, return_counts=True)
    rows_per_drug = dict(zip(drugs.tolist(), counts.tolist(), strict=True))
    duplicates = duplicate_summary(table)
    seeds, n_folds = protocol["splits"]["seeds"], protocol["splits"]["n_folds"]
    stereo = {}
    for name, strip in (("flat", False), ("parent", True)):
        found = stereo_twins(frame, drugs.tolist(), rows_per_drug, strip)
        leaks = [
            twin_leak(
                table, fold_assignment(table, "drug", s, n_folds), found["members"]
            )
            for s in seeds
        ]
        stereo[name] = {**found, "drug_split_leak": summarize(leaks)}
    quadratic = quadratic_floor(table, protocol["noise"]["min_temperatures"])
    floors = {
        "duplicate": duplicates["pooled_sd"] ** 2,
        "quadratic": quadratic["variance"],
    }
    shares = {}
    for split in ("random", "drug"):
        model, mse = best_model_mse(e1_metrics, split)
        shares[split] = {
            "model": model,
            "mse": mse,
            **{name: noise_share(v, mse) for name, v in floors.items()},
        }
    return {
        "drugs": len(drugs),
        "duplicates": {"repaired": duplicates, "not_repaired": unrepaired},
        "stereo": stereo,
        "noise": {"quadratic": quadratic, "floor_variance": floors, "shares": shares},
    }
