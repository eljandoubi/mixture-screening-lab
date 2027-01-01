"""Read the data files and write result files."""

from __future__ import annotations

import json
import math
import os
import uuid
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


def _temporary_name(path: Path, suffix: str) -> Path:
    """A free name next to path, unique so that two runs cannot write the same one."""
    return path.with_name(f"{path.name}.{os.getpid()}-{uuid.uuid4().hex}{suffix}")


def write_json(path: Path, payload: dict) -> Path:
    """Write payload with sorted keys; NaN and infinity become null."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_plain(payload), indent=1, sort_keys=True, allow_nan=False)
    temporary = _temporary_name(path, ".partial.json")
    try:
        with temporary.open("x") as handle:
            handle.write(text + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def write_npz(path: Path, **arrays: np.ndarray) -> Path:
    """Write the arrays compressed, and only move them onto path when complete."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_name(path, ".partial.npz")
    try:
        with temporary.open("xb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def read_json(path: Path) -> dict | None:
    """The file as a dict, or None when it is missing or was not written fully."""
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def read_record(json_path: Path, npz_path: Path) -> dict | None:
    """The record of a finished step, or None when either of its files is missing."""
    record = read_json(json_path)
    if record is None or not Path(npz_path).exists():
        return None
    return record
