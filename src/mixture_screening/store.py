"""Read the data files and write result files."""

from __future__ import annotations

import json
import math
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
    """Plain Python form of a result: numpy types become lists and numbers."""
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (bool, int, str)):
        return value
    raise TypeError(f"cannot write {type(value).__name__} to json")


def write_json(path: Path, payload: dict) -> Path:
    """Write payload with sorted keys; NaN and infinity become null."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_plain(payload), indent=1, sort_keys=True, allow_nan=False)
    path.write_text(text + "\n")
    return path
