"""Read the CheMixHub drug solubility table, repair it, check it and key its rows."""

from __future__ import annotations

import ast
from dataclasses import dataclass

import numpy as np
import pandas as pd

PAD = -1
SUM_TOLERANCE = 1e-6


@dataclass(frozen=True)
class Table:
    """One row per formulation; unused solvent slots hold PAD and weight zero."""

    y: np.ndarray
    temperature: np.ndarray
    drug: np.ndarray
    solvent: np.ndarray
    fraction: np.ndarray
    compounds: pd.DataFrame

    def __len__(self) -> int:
        return len(self.y)


def _parse_lists(series: pd.Series) -> list[list]:
    return [list(ast.literal_eval(text)) for text in series]


def _raw_fractions(raw: pd.DataFrame) -> np.ndarray:
    """Solvent mole fractions of the raw table (columns comp_1, comp_2), not percent."""
    columns = sorted(c for c in raw.columns if c.startswith("comp_") and c != "comp_0")
    return raw[columns].to_numpy(dtype=float) / 100.0


def _read_rows(processed: pd.DataFrame, raw: pd.DataFrame):
    if len(raw) != len(processed):
        raise ValueError("the raw and the processed table differ in length")
    ids = [[int(v) for v in row] for row in _parse_lists(processed["cmp_ids_solvent"])]
    listed = [
        [float(v) for v in row]
        for row in _parse_lists(processed["cmp_mole_fractions_solvent"])
    ]
    drugs = [int(row[0]) for row in _parse_lists(processed["cmp_ids_drug"])]
    return ids, listed, drugs, _raw_fractions(raw)


def build_table(
    processed: pd.DataFrame,
    compounds: pd.DataFrame,
    raw: pd.DataFrame,
    repair: bool = True,
) -> Table:
    """Build the table; repair=True completes short fraction lists from raw."""
    ids, listed, drugs, raw_fr = _read_rows(processed, raw)
    slots = max(len(row) for row in ids)
    solvent = np.full((len(ids), slots), PAD, dtype=np.int64)
    fraction = np.zeros((len(ids), slots), dtype=np.float64)
    for r, (row_ids, row_fr) in enumerate(zip(ids, listed, strict=True)):
        if repair and len(row_fr) < len(row_ids):
            row_fr = list(raw_fr[r, : len(row_ids)])
        solvent[r, : len(row_ids)] = row_ids
        fraction[r, : len(row_fr)] = row_fr
    return Table(
        y=processed["value"].to_numpy(dtype=np.float64),
        temperature=processed["Temperature, K"].to_numpy(dtype=np.float64),
        drug=np.asarray(drugs, dtype=np.int64),
        solvent=solvent,
        fraction=fraction,
        compounds=compounds.reset_index(drop=True),
    )


def system_keys(table: Table) -> list[tuple[int, ...]]:
    """Sorted tuple of the listed solvent ids of every row."""
    return [tuple(sorted(int(i) for i in row if i != PAD)) for row in table.solvent]


def mixture_keys(table: Table) -> list[tuple]:
    """Drug and the solvents with a positive fraction, without the temperature."""
    keys = []
    rows = zip(table.drug, table.solvent, table.fraction, strict=True)
    for drug, ids, fractions in rows:
        pairs = sorted(
            (int(i), round(float(f), 6))
            for i, f in zip(ids, fractions, strict=True)
            if i != PAD and f > 0
        )
        keys.append((int(drug), tuple(pairs)))
    return keys


def formulation_keys(table: Table) -> list[tuple]:
    """Mixture key plus the temperature rounded to two decimals."""
    return [
        (drug, pairs, round(float(t), 2))
        for (drug, pairs), t in zip(mixture_keys(table), table.temperature, strict=True)
    ]


def group_ids(keys: list) -> np.ndarray:
    """Number the distinct keys 0, 1, 2, ... in order of first appearance."""
    numbers: dict = {}
    return np.array(
        [numbers.setdefault(key, len(numbers)) for key in keys], dtype=np.int64
    )


def data_check(
    processed: pd.DataFrame,
    compounds: pd.DataFrame,
    raw: pd.DataFrame,
    min_measurements: int = 30,
) -> dict:
    """Counts and consistency checks of the table, as plain numbers."""
    ids, listed, drugs, raw_fr = _read_rows(processed, raw)
    table = build_table(processed, compounds, raw)
    short = [
        r for r, (i, f) in enumerate(zip(ids, listed, strict=True)) if len(f) < len(i)
    ]
    short_rows = set(short)
    sums = table.fraction.sum(axis=1)
    repeated = sum(
        len(set(row + [d])) != len(row) + 1 for row, d in zip(ids, drugs, strict=True)
    )
    mismatched = 0
    for r, row_fr in enumerate(listed):
        if r in short_rows:
            continue
        theirs = raw_fr[r]
        if len(row_fr) < len(theirs):
            theirs = theirs[theirs > 0]  # a shorter list leaves the zero entries out
        if len(row_fr) != len(theirs) or not np.allclose(row_fr, theirs, atol=1e-9):
            mismatched += 1
    per_drug = pd.Series(table.drug).value_counts()
    systems = system_keys(table)
    return {
        "rows": len(table),
        "compounds": len(compounds),
        "drugs": int(len(set(drugs))),
        "solvents": int(len({i for row in ids for i in row})),
        "short_fraction_lists": len(short),
        "restored_first_solvent_zero": int(sum(raw_fr[r, 0] == 0 for r in short)),
        "restored_second_solvent_zero": int(sum(raw_fr[r, 1] == 0 for r in short)),
        "fraction_sum_off": int((np.abs(sums - 1.0) > SUM_TOLERANCE).sum()),
        "repeated_compound": int(repeated),
        "fractions_differing_from_raw": int(mismatched),
        "raw_labels_equal": bool(np.allclose(raw["LogS"], processed["value"])),
        "drug_fraction_always_one": all(
            set(row) == {1.0}
            for row in _parse_lists(processed["cmp_mole_fractions_drug"])
        ),
        "mixtures": len(set(mixture_keys(table))),
        "mixtures_as_listed": len(
            {
                (d, tuple(i), tuple(round(v, 6) for v in f))
                for d, i, f in zip(drugs, ids, listed, strict=True)
            }
        ),
        "formulations": len(set(formulation_keys(table))),
        "solvent_systems": len(set(systems)),
        "drug_solvent_systems": len(set(zip(drugs, systems, strict=True))),
        "min_measurements": min_measurements,
        "drugs_with_min_measurements": int((per_drug >= min_measurements).sum()),
        "rows_of_those_drugs": int(per_drug[per_drug >= min_measurements].sum()),
        "drug_rows_min": int(per_drug.min()),
        "drug_rows_median": float(per_drug.median()),
        "drug_rows_max": int(per_drug.max()),
    }
