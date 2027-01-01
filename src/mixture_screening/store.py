"""Read the data files and write result files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mixture_screening.data import Table, build_table

PROCESSED = "processed_DrugSolubilityData.csv"
COMPOUNDS = "compounds.csv"
RAW = "raw_DrugSolubilityData.csv"


def load_frames(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The processed table, the compounds and the raw table."""
    data_dir = Path(data_dir)
    return (
        pd.read_csv(data_dir / PROCESSED),
        pd.read_csv(data_dir / COMPOUNDS),
        pd.read_csv(data_dir / RAW),
    )


def load_table(data_dir: Path) -> Table:
    return build_table(*load_frames(data_dir))


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot write {type(value).__name__} to json")


def write_json(path: Path, payload: dict) -> Path:
    """Write payload with sorted keys so that reruns give identical files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=1, sort_keys=True, default=_plain)
    path.write_text(text + "\n")
    return path
