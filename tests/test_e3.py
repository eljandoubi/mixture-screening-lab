import numpy as np
import pandas as pd
import pytest
from toy import E2_TOY_PROTOCOL, toy_problem

from mixture_screening import e3
from mixture_screening.data import Table


def table_of(drug, solvent, temperature, y):
    n = len(y)
    return Table(
        y=np.asarray(y, dtype=float),
        temperature=np.asarray(temperature, dtype=float),
        drug=np.asarray(drug, dtype=np.int64),
        solvent=np.asarray(solvent, dtype=np.int64).reshape(n, 1),
        fraction=np.ones((n, 1)),
        compounds=pd.DataFrame({"compound_id": [0]}),
    )


def test_duplicate_summary_by_hand():
    # Formulation A (rows 0, 1) repeats a label; formulation B (rows 2, 3, 4)
    # has labels 1, 2, 3: mean 2, squared deviations 2, two degrees of freedom.
    # Pooled variance = (0 + 2) / (1 + 2) = 2 / 3 over both groups.
    table = table_of(
        [0, 0, 0, 0, 0, 0],
        [5, 5, 6, 6, 6, 7],
        [300.0] * 6,
        [4.0, 4.0, 1.0, 2.0, 3.0, 9.0],
    )
    out = e3.duplicate_summary(table)
    assert out["rows"] == 6
    assert out["distinct_formulations"] == 3
    assert out["extra_rows"] == 3
    assert out["groups"] == 2
    assert out["rows_in_groups"] == 5
    assert out["groups_with_different_labels"] == 1
    assert out["largest_label_range"] == 2.0
    assert out["pooled_sd"] == pytest.approx(np.sqrt(2 / 3))


def test_table_without_duplicates_has_no_groups_and_zero_spread():
    table = table_of([0, 0], [5, 6], [300.0, 300.0], [1.0, 2.0])
    out = e3.duplicate_summary(table)
    assert (out["groups"], out["extra_rows"], out["pooled_sd"]) == (0, 0, 0.0)
    assert out["largest_label_range"] == 0.0


L_ALANINE, D_ALANINE = "C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"
ALANINE_SALT, GLYCINE = "CC(N)C(=O)O.Cl", "NCC(=O)O"


def test_flat_smiles_drops_stereo_marks_and_optionally_counter_ions():
    assert e3.flat_smiles(L_ALANINE, False) == e3.flat_smiles(D_ALANINE, False)
    assert "@" not in e3.flat_smiles(L_ALANINE, False)
    assert e3.flat_smiles(ALANINE_SALT, False) != e3.flat_smiles(L_ALANINE, False)
    assert e3.flat_smiles(ALANINE_SALT, True) == e3.flat_smiles(L_ALANINE, False)


def test_stereo_twins_count_pairs_and_rows_touched():
    frame = pd.DataFrame(
        {
            "compound_id": [10, 11, 12, 13],
            "smiles": [L_ALANINE, D_ALANINE, ALANINE_SALT, GLYCINE],
        }
    )
    rows = {10: 100, 11: 50, 12: 30, 13: 7}
    flat = e3.stereo_twins(frame, [10, 11, 12, 13], rows, strip_counter_ions=False)
    assert (flat["groups"], flat["pairs"], flat["drugs"], flat["rows"]) == (
        1,
        1,
        2,
        150,
    )
    parent = e3.stereo_twins(frame, [10, 11, 12, 13], rows, strip_counter_ions=True)
    # Three drugs share one parent structure: 3 pairs, 180 rows.
    assert (parent["groups"], parent["pairs"], parent["drugs"], parent["rows"]) == (
        1,
        3,
        3,
        180,
    )
    assert parent["members"] == [[10, 11, 12]]
    # Two alanines carry stereo marks and one drug is a salt.
    assert flat["drugs_with_stereo_marks"] == 2
    assert flat["drugs_with_counter_ions"] == 1


def test_twin_leak_counts_rows_whose_drug_has_a_twin_in_another_fold():
    drug = np.array([10, 10, 11, 11, 13, 13])
    folds = np.array([0, 0, 1, 1, 1, 1])
    table = table_of(drug, [5] * 6, [300.0] * 6, [0.0] * 6)
    # Drugs 10 and 11 are twins in different folds: their 4 rows of 6 leak.
    assert e3.twin_leak(table, folds, [[10, 11]]) == pytest.approx(4 / 6)
    # Twins inside one fold do not leak.
    assert e3.twin_leak(table, np.array([0, 0, 0, 0, 1, 1]), [[10, 11]]) == 0.0


def test_quadratic_scatter_of_a_curve_plus_orthogonal_noise_by_hand():
    # Temperatures 290 to 310 in steps of 5 and the noise [1, -4, 6, -4, 1]
    # (a fourth difference, orthogonal to 1, T and T squared): the residuals of
    # the quadratic fit are the noise, SSE = 0.01 * 70 = 0.7, 2 dof, variance 0.35.
    temperature = np.array([290.0, 295.0, 300.0, 305.0, 310.0])
    curve = 1.0 + 0.1 * (temperature - 300) + 0.001 * (temperature - 300) ** 2
    y = curve + 0.1 * np.array([1, -4, 6, -4, 1])
    table = table_of([0] * 5, [5] * 5, temperature, y)
    out = e3.quadratic_floor(table, min_temperatures=5)
    assert out["mixtures"] == 1
    assert out["rows"] == 5
    assert out["variance"] == pytest.approx(0.35)
    assert out["sd"] == pytest.approx(np.sqrt(0.35))


def test_mixtures_with_fewer_temperatures_are_left_out_of_the_scatter():
    table = table_of([0] * 4, [5] * 4, [290, 295, 300, 305], [1.0, 2.0, 3.0, 4.0])
    out = e3.quadratic_floor(table, min_temperatures=5)
    assert (out["mixtures"], out["rows"]) == (0, 0)
    assert np.isnan(out["variance"])


def test_noise_share_is_the_floor_variance_over_the_model_mse():
    assert e3.noise_share(0.01, 0.04) == pytest.approx(0.25)
    assert e3.noise_share(0.0, 0.04) == 0.0


def test_label_report_combines_the_parts_with_the_best_model_error():
    table, _ = toy_problem(rows=240)
    frame = pd.DataFrame(
        {
            "compound_id": np.arange(10),
            "smiles": [
                "CCO",
                "CCN",
                "CCC",
                "CCCl",
                "CCBr",
                "CCF",
                "CC=O",
                "CC#N",
                "C1CC1",
                "C1CCC1",
            ],
        }
    )
    e1 = {
        "splits": {
            split: {
                "drug_mean": {"rmse": {"mean": 0.9, "per_seed": [0.9]}},
                "hgb": {"rmse": {"mean": 0.5, "per_seed": [0.4, 0.6]}},
                "ridge": {"rmse": {"mean": 0.7, "per_seed": [0.7, 0.7]}},
            }
            for split in ("random", "drug")
        }
    }
    report = e3.e3_labels(table, frame, {"groups": 0}, e1, E2_TOY_PROTOCOL)
    assert report["duplicates"]["not_repaired"] == {"groups": 0}
    assert report["stereo"]["flat"]["groups"] == 0
    assert report["stereo"]["flat"]["drug_split_leak"]["mean"] == 0.0
    shares = report["noise"]["shares"]["drug"]
    assert shares["model"] == "hgb"
    assert shares["mse"] == pytest.approx((0.16 + 0.36) / 2)
    assert shares["duplicate"] == pytest.approx(
        report["duplicates"]["repaired"]["pooled_sd"] ** 2 / shares["mse"]
    )
