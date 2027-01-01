import numpy as np
import pandas as pd
import pytest
from toy import E2_TOY_PROTOCOL, toy_problem

from mixture_screening import e1, e1_analysis, e2, e2_analysis, e3, published
from mixture_screening.data import group_ids, mixture_keys, system_keys
from mixture_screening.variance import variance_parts


@pytest.fixture(scope="session")
def results(tmp_path_factory):
    protocol = E2_TOY_PROTOCOL
    table, compounds = toy_problem(rows=360)
    cache = tmp_path_factory.mktemp("e1")
    for split in e1.SPLITS:
        for fold in range(3):
            e1.run_task(table, compounds, e1.Task(split, 0, fold), protocol, cache)
    metrics = e1_analysis.e1_results(table, cache, protocol)
    base_cache = tmp_path_factory.mktemp("e2")
    folds = e2.drug_folds(np.arange(6), 2, 0)
    for number, held in enumerate(folds):
        e2.run_base_fold(table, compounds, protocol, number, held, base_cache)
    base = e2.load_base(base_cache, len(table), len(folds))
    records = e2_analysis.run_campaigns(table, compounds, base, protocol)
    summary = e2_analysis.e2_results(records, protocol)
    ranked = e2.load_base(base_cache, len(table), len(folds), rule="rank")
    records = e2_analysis.run_campaigns(table, compounds, ranked, protocol)
    summary_rank = e2_analysis.e2_results(records, protocol)
    frame = pd.DataFrame({"compound_id": np.arange(10), "smiles": ["CCO"] * 10})
    labels = e3.e3_labels(table, frame, e3.duplicate_summary(table), metrics, protocol)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(table))
    parts = {"train": order[:250], "val": order[250:300], "test": order[300:]}
    drug = table.drug.tolist()
    system = list(zip(drug, system_keys(table), strict=True))
    composition = [
        (s, p) for s, (_, p) in zip(system, mixture_keys(table), strict=True)
    ]
    variance = variance_parts(
        table.y, group_ids(drug), group_ids(system), group_ids(composition)
    )
    return {
        "e0": variance,
        "e1": metrics,
        "e2": summary,
        "e2_rank": summary_rank,
        "e3": labels,
        "e2_base": e2_analysis.base_summary(base_cache, 4),
        "bench": published.published_fold_check(table, compounds, parts, protocol),
    }
