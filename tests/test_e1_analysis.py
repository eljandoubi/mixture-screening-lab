import numpy as np
import pandas as pd
import pytest
from toy import TOY_PROTOCOL, toy_problem

from mixture_screening import e1, e1_analysis
from mixture_screening.data import Table
from mixture_screening.e1 import load_out_of_fold
from mixture_screening.metrics import mae, rmse, spearman
from mixture_screening.store import temporary_name, write_json


def test_summary_is_the_mean_and_the_sample_standard_deviation():
    out = e1_analysis.summarize([1.0, 2.0, 3.0])
    assert out["mean"] == 2.0
    assert out["sd"] == 1.0
    assert e1_analysis.summarize([4.0])["sd"] == 0.0


def twin_table():
    # Mixture A: rows 0, 1, 5. Mixture B: rows 2, 3. Mixture C: row 4.
    drug = np.array([0, 0, 1, 1, 2, 0])
    solvent = np.array([[5, -1], [5, -1], [6, 7], [6, 7], [5, -1], [5, -1]])
    fraction = np.array([[1, 0], [1, 0], [0.5, 0.5], [0.5, 0.5], [1, 0], [1, 0]], float)
    return Table(
        y=np.array([1.0, 1.5, 2.0, 3.0, 5.0, 1.9]),
        temperature=np.array([300.0, 310.0, 300.0, 320.0, 300.0, 330.0]),
        drug=drug,
        solvent=solvent,
        fraction=fraction,
        compounds=pd.DataFrame({"compound_id": [0, 1, 2, 5, 6, 7]}),
    )


def test_twin_rows_and_nearest_temperature_error_by_hand():
    # Folds 0: rows 0, 2, 4 and 1: rows 1, 3, 5. Row 4 has no twin. Errors of
    # the nearest training row in temperature: row 0 vs row 1 = 0.5, row 2 vs
    # row 3 = 1.0, row 1 vs row 0 = 0.5, row 3 vs row 2 = 1.0, row 5 vs row 0 =
    # 0.9 (its nearest is the row at 300 K, the only one of mixture A left).
    folds = np.array([0, 1, 0, 1, 0, 1])
    has_twin, error = e1_analysis.twin_rows(twin_table(), folds)
    assert has_twin.tolist() == [True, True, True, True, False, True]
    assert error[has_twin].tolist() == pytest.approx([0.5, 0.5, 1.0, 1.0, 0.9])
    assert np.isnan(error[4])
    summary = e1_analysis.twin_summary(has_twin, error)
    assert summary["share"] == pytest.approx(5 / 6)
    assert summary["nearest_mae"] == pytest.approx(3.9 / 5)


def fake_metrics(drug_rmse, random_rmse, low, share=0.6, random_mae=0.1, check_mae=0.4):
    models = ("ridge", "hgb", "deepsets")
    return {
        "splits": {
            "random": {
                m: {"rmse": {"mean": random_rmse[m]}, "fold_mae": {"mean": random_mae}}
                for m in models
            },
            "drug": {m: {"rmse": {"mean": drug_rmse[m]}} for m in models},
            "check": {"hgb": {"mae": {"mean": check_mae}}},
        },
        "differences": {
            "drug_minus_random": {
                m: {"rmse": {"estimate": drug_rmse[m] - random_rmse[m], "low": low[m]}}
                for m in models
            }
        },
        "twins": {"random": {"share": {"mean": share}}},
    }


def test_claims_follow_the_thresholds_of_the_protocol():
    random_rmse = {"ridge": 0.5, "hgb": 0.3, "deepsets": 0.35}
    drug_rmse = {"ridge": 0.9, "hgb": 0.7, "deepsets": 0.8}
    low = {"ridge": 0.2, "hgb": 0.1, "deepsets": 0.2}
    out = e1_analysis.e1_claims(fake_metrics(drug_rmse, random_rmse, low), TOY_CLAIMS)
    assert out["random_split_is_optimistic"]["best_model_on_drug_split"] == "hgb"
    assert out["random_split_is_optimistic"]["holds_for_every_model"] is True
    assert out["random_split_is_optimistic"]["fails"] is False
    assert out["random_split_is_optimistic"]["mechanism_supported"] is True
    assert out["published_random_level"]["reproduced"] is True
    assert out["published_holdout_level"]["compatible"] is True

    low["hgb"] = -0.05
    out = e1_analysis.e1_claims(
        fake_metrics(
            drug_rmse, random_rmse, low, share=0.4, random_mae=0.2, check_mae=0.6
        ),
        TOY_CLAIMS,
    )
    assert out["random_split_is_optimistic"]["fails"] is True
    assert out["random_split_is_optimistic"]["holds_for_every_model"] is False
    assert out["random_split_is_optimistic"]["mechanism_supported"] is False
    assert out["published_random_level"]["reproduced"] is False
    assert out["published_holdout_level"]["compatible"] is False


TOY_CLAIMS = {
    "random_mae_limit": 0.13,
    "holdout_mae": 0.33,
    "holdout_tolerance": 0.15,
    "twin_share": 0.5,
    "usable_spearman": 0.5,
}


@pytest.fixture(scope="module")
def cached(tmp_path_factory):
    table, compounds = toy_problem()
    cache = tmp_path_factory.mktemp("cache")
    for split in ("random", "drug", "check"):
        for fold in range(3):
            e1.run_task(table, compounds, e1.Task(split, 0, fold), TOY_PROTOCOL, cache)
    return table, cache


def test_metrics_match_direct_computation_and_differences_are_paired(cached):
    table, cache = cached
    metrics = e1_analysis.e1_metrics(
        table, cache, TOY_PROTOCOL, splits=("random", "drug", "check"), seeds=[0]
    )
    y = table.y
    random = load_out_of_fold(cache, "random", 0, len(table), 3)
    pred = random.predictions["ridge"]
    ridge = metrics["splits"]["random"]["ridge"]
    assert ridge["rmse"]["per_seed"][0] == pytest.approx(rmse(y, pred))
    assert ridge["mae"]["per_seed"][0] == pytest.approx(mae(y, pred))
    assert ridge["spearman"]["per_seed"][0] == pytest.approx(spearman(y, pred))
    per_drug = [spearman(y[table.drug == d], pred[table.drug == d]) for d in range(6)]
    assert ridge["drug_spearman"]["per_seed"][0] == pytest.approx(np.mean(per_drug))
    folds = [mae(y[random.folds == f], pred[random.folds == f]) for f in range(3)]
    assert ridge["fold_mae"]["mean"] == pytest.approx(np.mean(folds))
    drug = load_out_of_fold(cache, "drug", 0, len(table), 3)
    expected = rmse(y, drug.predictions["ridge"]) - rmse(y, pred)
    shift = metrics["differences"]["drug_minus_random"]["ridge"]["rmse"]
    assert shift["estimate"] == pytest.approx(expected)
    assert shift["low"] <= shift["high"]
    assert set(metrics["splits"]["check"]) == {"hgb"}
    assert "system_minus_random" not in metrics["differences"]
    assert 0 <= metrics["twins"]["random"]["share"]["mean"] <= 1
    assert metrics["twins"]["drug"]["share"]["mean"] == 0.0
    assert "hgb_minus_drug_mean" in metrics["differences"]["models"]["random"]


def record(task, seconds, load, info):
    return {
        "task": task,
        "seconds": seconds,
        "load_end": load,
        "peak_rss_mb": 500.0 + load,
        "torch_threads": 4,
        "info": info,
    }


def test_compute_summary_and_chosen_settings_from_records():
    records = [
        record(
            "drug_s0_f0",
            {"hgb": 10.0, "ridge": 1.0},
            12.0,
            {"hgb": {"max_leaf_nodes": 15, "iterations": 100}, "ridge": {"alpha": 100}},
        ),
        record(
            "drug_s0_f1",
            {"hgb": 30.0, "ridge": 3.0},
            20.0,
            {
                "hgb": {"max_leaf_nodes": 15, "iterations": 140},
                "ridge": {"alpha": 1000},
            },
        ),
        record(
            "random_s0_f0",
            {"hgb": 20.0},
            16.0,
            {"hgb": {"max_leaf_nodes": 63, "iterations": 150}},
        ),
    ]
    summary = e1_analysis.compute_summary(records)
    assert summary["tasks"] == 3
    assert summary["seconds_per_fold"]["hgb"] == {"mean": 20.0, "max": 30.0}
    assert summary["total_seconds"] == 64.0
    assert summary["peak_rss_mb"] == 520.0
    assert summary["load_average"] == {"min": 12.0, "mean": 16.0, "max": 20.0}
    chosen = e1_analysis.chosen_settings(records)
    assert chosen["drug"]["hgb"]["max_leaf_nodes"] == {
        "counts": {"15": 2},
        "mean": 15.0,
    }
    assert chosen["drug"]["hgb"]["iterations"]["mean"] == 120.0
    assert chosen["drug"]["ridge"]["alpha"]["counts"] == {"100": 1, "1000": 1}
    assert chosen["random"]["hgb"]["max_leaf_nodes"]["counts"] == {"63": 1}


def test_a_file_left_by_a_killed_write_is_no_task(tmp_path):
    write_json(tmp_path / "random_s0_f0.json", record("random_s0_f0", {}, 1.0, {}))
    killed = temporary_name(tmp_path / "random_s0_f1.json")
    killed.write_text('{"task": "random_s0_f1"')
    assert [r["task"] for r in e1_analysis.task_records(tmp_path)] == ["random_s0_f0"]
