"""A small table with drugs 0 to 5, solvents 6 to 9 and an additive label."""

import numpy as np
import pandas as pd

from mixture_screening.data import PAD, Table
from mixture_screening.features import Compounds


def toy_problem(rows=400, seed=0):
    rng = np.random.default_rng(seed)
    n_compounds = 10
    fingerprint = rng.integers(0, 3, (n_compounds, 8)).astype(np.float32)
    descriptor = rng.standard_normal((n_compounds, 5)).astype(np.float32) * 5 + 10
    compounds = Compounds(np.arange(n_compounds), fingerprint, descriptor)
    drug = rng.integers(0, 6, rows)
    solvent = np.stack([rng.integers(6, 10, rows), rng.integers(6, 10, rows)], axis=1)
    solvent[rng.random(rows) < 0.3, 1] = PAD
    first = rng.uniform(0.1, 0.9, rows)
    fraction = np.stack([first, 1 - first], axis=1)
    fraction[solvent[:, 1] == PAD] = [1.0, 0.0]
    effect = rng.standard_normal(n_compounds)
    y = effect[drug] + (fraction * effect[np.where(solvent == PAD, 0, solvent)]).sum(1)
    table = Table(
        y=y,
        temperature=rng.uniform(290, 320, rows),
        drug=drug.astype(np.int64),
        solvent=solvent.astype(np.int64),
        fraction=fraction,
        compounds=pd.DataFrame({"compound_id": np.arange(n_compounds)}),
    )
    return table, compounds


TOY_PROTOCOL = {
    "features": {"min_bit_support": 1},
    "splits": {"n_folds": 3, "inner_fraction": 0.2, "seeds": [0]},
    "bootstrap": {"replicates": 40, "level": 0.95, "seed": 1},
    "models": {
        "ridge_alphas": [1, 100],
        "hgb": {
            "learning_rate": 0.1,
            "max_iter": 10,
            "max_leaf_nodes": [4],
            "l2_regularization": 1.0,
            "min_samples_leaf": 5,
        },
        "deep_sets": {
            "hidden": 8,
            "embedding": 4,
            "members": 2,
            "max_epochs": 3,
            "batch_size": 64,
            "learning_rate": 0.01,
            "weight_decays": [1e-5, 1e-3],
        },
    },
}

E2_TOY_PROTOCOL = {
    **TOY_PROTOCOL,
    "data": {"min_measurements": 30},
    "claims": {
        "twin_share": 0.5,
        "random_mae_limit": 0.13,
        "holdout_mae": 0.33,
        "holdout_tolerance": 0.15,
        "usable_spearman": 0.5,
    },
    "noise": {"min_temperatures": 5},
    "e2": {
        "seeds": [0, 1],
        "weight_decay": 1e-4,
        "validation_fraction": 0.2,
        "drugs_per_fold": 2,
        "fold_seed": 0,
        "budgets": [5, 10, 20, 40],
        "batch": 5,
        "top_fraction": 0.1,
        "kappa": 1.0,
        "ridge_penalty": 1.0,
        "min_candidates_factor": 2,
    },
    "models": {
        **TOY_PROTOCOL["models"],
        "deep_sets": {
            **TOY_PROTOCOL["models"]["deep_sets"],
            "members": 2,
            "max_epochs": 4,
        },
    },
}
