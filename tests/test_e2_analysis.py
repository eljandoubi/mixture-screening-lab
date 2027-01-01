import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from toy import E2_TOY_PROTOCOL, toy_problem

from mixture_screening import e2, e2_analysis
from mixture_screening.campaigns import STRATEGIES
from mixture_screening.data import formulation_keys, group_ids
from mixture_screening.e2_analysis import DrugRecord
from mixture_screening.store import temporary_name

PROTOCOL = {
    "bootstrap": {"replicates": 200, "level": 0.95, "seed": 1},
    "claims": {"usable_spearman": 0.5},
    "e2": {"budgets": [5, 10]},
}


def record(drug, n, budgets, seeds, exact, rho, epochs, temperature_rho, ucb=None):
    """Numbers of one drug as [seeds, budgets, (best, hit, recall)] per strategy."""
    block = np.array(seeds, dtype=float)
    return DrugRecord(
        drug,
        n,
        2,
        tuple(budgets),
        np.array(rho),
        {"greedy": block, "ucb": block if ucb is None else np.array(ucb, dtype=float)},
        np.array(exact),
        np.array(epochs),
        temperature_rho,
    )


def hand_records():
    # Drug 1: 20 candidates, budgets 5 and 10. Drug 2: 12 candidates, budget 5.
    # UCB recalls 0.2 below greedy for drug 1 and equal to it for drug 2.
    a = record(
        1,
        20,
        (5, 10),
        [[[0.8, 1, 0.4], [0.9, 1, 0.6]], [[0.9, 1, 0.6], [1.0, 1, 0.8]]],
        [[0.6, 0.7, 0.25], [0.7, 0.9, 0.5]],
        [0.4, 0.6],
        [2, 4],
        0.3,
        ucb=[[[0.8, 1, 0.2], [0.9, 1, 0.5]], [[0.9, 1, 0.4], [1.0, 1, 0.7]]],
    )
    b = record(
        2,
        12,
        (5,),
        [[[0.5, 0, 0.1]], [[0.7, 1, 0.3]]],
        [[0.5, 0.5, 0.125]],
        [0.8, 0.9],
        [30, 40],
        0.7,
    )
    return [a, b]


def test_summary_averages_seeds_then_drugs_and_pairs_with_the_exact_baseline():
    out = e2_analysis.summarize_campaigns(hand_records(), PROTOCOL)
    five = out["budgets"]["5"]
    assert five["n_drugs"] == 2
    greedy = five["strategies"]["greedy"]
    # Recall at 5: drug 1 (0.4 + 0.6) / 2 = 0.5, drug 2 (0.1 + 0.3) / 2 = 0.2.
    assert greedy["recall"]["mean"] == pytest.approx(0.35)
    assert greedy["best"]["mean"] == pytest.approx((0.85 + 0.6) / 2)
    assert greedy["hit"]["mean"] == pytest.approx((1.0 + 0.5) / 2)
    # Paired with the exact recall 0.25 and 0.125.
    assert greedy["paired"]["recall"]["mean"] == pytest.approx(
        ((0.5 - 0.25) + (0.2 - 0.125)) / 2
    )
    assert five["random_exact"]["recall"]["mean"] == pytest.approx((0.25 + 0.125) / 2)
    # Equivalent budget: recall times candidates = 0.5 * 20 = 10 and
    # 0.2 * 12 = 2.4; measurements saved = 10 - 5 = 5 and 2.4 - 5 = -2.6.
    assert greedy["equivalent_budget"]["mean"] == pytest.approx(6.2)
    assert greedy["measurements_saved"]["mean"] == pytest.approx(1.2)
    assert greedy["recall"]["low"] <= greedy["recall"]["high"]
    # UCB recall: drug 1 (0.2 + 0.4) / 2 = 0.3, drug 2 as greedy; the paired
    # difference over the two drugs is (0.5 - 0.3 + 0) / 2 = 0.1.
    assert five["strategies"]["ucb"]["recall"]["mean"] == pytest.approx(0.25)
    assert five["greedy_minus_ucb"]["recall"]["mean"] == pytest.approx(0.1)
    ten = out["budgets"]["10"]
    assert ten["n_drugs"] == 1
    # Drug 1 only: recall at 10 is (0.6 + 0.8) / 2 = 0.7, equivalent budget 14.
    assert ten["strategies"]["greedy"]["recall"]["mean"] == pytest.approx(0.7)
    # Drug 1 only: UCB (0.5 + 0.7) / 2 = 0.6, so greedy minus UCB is 0.1.
    assert ten["greedy_minus_ucb"]["recall"]["mean"] == pytest.approx(0.1)
    assert ten["strategies"]["greedy"]["equivalent_budget"]["mean"] == pytest.approx(
        14.0
    )


def test_candidate_counts_are_taken_over_the_drugs():
    out = e2_analysis.summarize_campaigns(hand_records(), PROTOCOL)
    # 20 and 12 candidates with 2 in the top set each.
    assert out["candidates"] == {
        "min": 12,
        "median": 16.0,
        "max": 20,
        "top_median": 2.0,
    }


def test_ranking_trust_is_the_median_over_drugs_of_the_seed_mean_spearman():
    out = e2_analysis.summarize_campaigns(hand_records(), PROTOCOL)
    # Seed means 0.5 and 0.85: median 0.675; one of the two drugs reaches 0.5.
    assert out["ranking"]["median"] == pytest.approx(0.675)
    assert out["ranking"]["share_at_least_threshold"] == 1.0
    assert out["ranking"]["per_seed_median"] == pytest.approx([0.6, 0.75])
    assert out["ranking"]["drugs"] == [1, 2]
    assert out["ranking"]["per_drug"] == pytest.approx([0.5, 0.85])
    # Mean epochs 3 and 35: the median is 19, so one drug is in each half.
    epochs = out["ranking"]["by_epochs"]
    assert epochs["median_epochs"] == 19.0
    assert epochs["median_rho_few"] == pytest.approx(0.5)
    assert epochs["median_rho_many"] == pytest.approx(0.85)
    assert epochs["spearman_epochs_rho"] == pytest.approx(1.0)
    # Temperature alone: rho 0.3 and 0.7, median 0.5, one drug at or above 0.5.
    assert out["ranking"]["temperature"]["median"] == pytest.approx(0.5)
    assert out["ranking"]["temperature"]["share_at_least_threshold"] == 0.5


def fake_summary(low, saves_at=(20, 40), median=0.6):
    def strategy(budget):
        return {
            "paired": {"recall": {"mean": 0.1, "low": low[budget], "high": 0.3}},
            "equivalent_budget": {"mean": budget * 1.5},
        }

    budgets = {
        str(b): {
            "n_drugs": 100,
            "strategies": {s: strategy(b) for s in ("greedy", "ucb")},
        }
        for b in (10, 20, 40)
    }
    ranking = {"median": median, "low": median - 0.1, "high": median + 0.1}
    return {"ranking": ranking, "budgets": budgets}


def test_claims_save_when_the_paired_interval_is_above_zero():
    settings = {"usable_spearman": 0.5}
    good = e2_analysis.e2_claims(
        fake_summary({10: -0.01, 20: 0.02, 40: 0.03}), settings
    )
    assert good["ranking_usable"]["usable"] is True
    greedy = good["search_saves_measurements"]["greedy"]
    assert [greedy["per_budget"][b]["saves"] for b in ("10", "20", "40")] == [
        False,
        True,
        True,
    ]
    assert greedy["fails"] is False
    bad = e2_analysis.e2_claims(
        fake_summary({10: 0.01, 20: -0.02, 40: 0.0}, median=0.4), settings
    )
    assert bad["ranking_usable"]["usable"] is False
    assert bad["search_saves_measurements"]["ucb"]["fails"] is True


def test_campaigns_run_on_a_toy_base_and_keep_the_exact_baseline(tmp_path):
    table, compounds = toy_problem(rows=360)
    folds = e2.drug_folds(np.arange(6), 2, 0)
    for number, held in enumerate(folds):
        e2.run_base_fold(table, compounds, E2_TOY_PROTOCOL, number, held, tmp_path)
    base = e2.load_base(tmp_path, len(table), len(folds))
    records = e2_analysis.run_campaigns(table, compounds, base, E2_TOY_PROTOCOL)
    assert [r.drug for r in records] == list(range(6))
    for r in records:
        assert r.budgets == (5, 10, 20)  # 60 candidates allow budgets up to 30
        assert set(r.metrics) == set(STRATEGIES)
        assert r.metrics["greedy"].shape == (2, 3, 3)
        expected = [b / r.n_candidates for b in r.budgets]
        assert r.exact[:, 2].tolist() == pytest.approx(expected)
        assert np.isfinite(r.spearman).all()
    frame = pd.DataFrame(
        {
            "drug": table.drug,
            "key": group_ids(formulation_keys(table)),
            "y": table.y,
            "t": table.temperature,
        }
    )
    for r in records:
        own = frame[frame.drug == r.drug].groupby("key")
        own = own.agg(y=("y", "mean"), t=("t", "first"))
        assert len(own) == r.n_candidates
        assert r.temperature_rho == pytest.approx(stats.spearmanr(own.y, own.t)[0])
    summary = e2_analysis.summarize_campaigns(records, E2_TOY_PROTOCOL)
    assert summary["budgets"]["5"]["n_drugs"] == 6
    assert "40" not in summary["budgets"]
    for strategy in STRATEGIES:
        assert strategy in summary["budgets"]["10"]["strategies"]


def test_base_summary_reads_the_fold_records(tmp_path):
    for fold, (epochs, seconds, load) in enumerate(
        [([20, 40, 25], 30.0, 10.0), ([30, 40, 35], 50.0, 20.0)]
    ):
        (tmp_path / f"base_f{fold}.json").write_text(
            json.dumps(
                {
                    "epochs": epochs,
                    "epochs_rank": [e + 1 for e in epochs],
                    "val_rho": [0.2, 0.3, 0.4],
                    "val_rmse": [0.5, 0.6, 0.7],
                    "seconds": seconds,
                    "load_end": load,
                    "peak_rss_mb": 400.0 + fold,
                }
            )
        )
    out = e2_analysis.base_summary(tmp_path, max_epochs=40)
    assert out["folds"] == 2
    assert out["total_seconds"] == 80.0
    assert out["seconds_per_fold"] == {"mean": 40.0, "max": 50.0}
    assert out["peak_rss_mb"] == 401.0
    assert out["load_average"] == {"min": 10.0, "mean": 15.0, "max": 20.0}
    assert out["epochs"] == {
        "mean": 31.666666666666668,
        "min": 20,
        "max": 40,
        "at_cap": 2,
        "count": 6,
    }
    assert out["validation_rmse_mean"] == pytest.approx(0.6)
    assert out["validation_rho_mean"] == pytest.approx(0.3)
    assert out["epochs_rank"]["mean"] == pytest.approx(196 / 6)
    assert out["epochs_rank"]["max"] == 41
    killed = temporary_name(tmp_path / "base_f2.json")
    killed.write_text('{"fold": 2')
    assert e2_analysis.base_summary(tmp_path, max_epochs=40) == out
