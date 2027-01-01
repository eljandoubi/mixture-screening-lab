"""Check the published random fold of the source benchmark against this study."""

from __future__ import annotations

import numpy as np

from mixture_screening.data import Table
from mixture_screening.e1_analysis import twin_rows, twin_summary
from mixture_screening.features import Compounds, fit_feature_space, row_features
from mixture_screening.metrics import mae, rmse
from mixture_screening.models import Rows, fit_predict_hgb


def coverage(indices: dict[str, np.ndarray], n_rows: int) -> dict:
    """Whether the three parts are disjoint and together cover the whole table."""
    everything = np.concatenate([indices[k] for k in ("train", "val", "test")])
    return {
        "rows": n_rows,
        "train": len(indices["train"]),
        "val": len(indices["val"]),
        "test": len(indices["test"]),
        "disjoint_and_complete": bool(
            len(everything) == n_rows
            and np.array_equal(np.sort(everything), np.arange(n_rows))
        ),
    }


def published_fold_check(
    table: Table,
    compounds: Compounds,
    indices: dict[str, np.ndarray],
    protocol: dict,
    seed: int = 0,
) -> dict:
    """Twin share of the published test rows and the boosted-tree error on that fold."""
    report = coverage(indices, len(table))
    folds = np.ones(len(table), dtype=np.int64)
    folds[indices["test"]] = 0
    has_twin, error = twin_rows(table, folds)
    twins = twin_summary(has_twin[indices["test"]], error[indices["test"]])
    report["test_rows_with_training_twin"] = twins["share"]
    report["nearest_temperature_mae"] = twins["nearest_mae"]
    rows = Rows(indices["train"], indices["val"], indices["test"])
    y = table.y.copy()
    y[rows.test] = np.nan
    space = fit_feature_space(
        table, compounds, rows.train, protocol["features"]["min_bit_support"]
    )
    x = row_features(table, space, np.arange(len(table)))
    prediction, info = fit_predict_hgb(x, y, rows, protocol["models"]["hgb"], seed)
    report["hgb"] = {
        "mae": mae(table.y[rows.test], prediction),
        "rmse": rmse(table.y[rows.test], prediction),
        "chosen": info,
    }
    return report
