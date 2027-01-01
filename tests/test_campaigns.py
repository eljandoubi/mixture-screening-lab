import itertools

import numpy as np
import pytest

from mixture_screening import campaigns
from mixture_screening.campaigns import Candidates


def test_scaled_labels_run_from_zero_to_one():
    assert campaigns.scale_labels(np.array([2.0, 4.0, 6.0])).tolist() == [0.0, 0.5, 1.0]
    assert campaigns.scale_labels(np.array([3.0, 3.0])).tolist() == [0.0, 0.0]


def test_top_set_takes_the_best_by_label_and_breaks_ties_by_row_order():
    y = np.array([1.0, 5.0, 5.0, 3.0, 5.0, 0.0, 2.0, 4.0, 1.0, 0.5])
    assert np.nonzero(campaigns.top_set(y, 0.1))[0].tolist() == [1]  # K = 1
    mask = campaigns.top_set(y, 0.25)  # K = ceil(2.5) = 3: rows 1, 2 and 4 tie at 5
    assert np.nonzero(mask)[0].tolist() == [1, 2, 4]
    assert np.nonzero(campaigns.top_set(y, 0.31))[0].tolist() == [1, 2, 4, 7]


def test_exact_random_baseline_matches_brute_force_enumeration():
    y = np.array([0.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 4.0, 5.0, 5.0, 6.0, 7.0])
    scaled = campaigns.scale_labels(y)
    top = campaigns.top_set(y, 0.1)  # N = 12, K = ceil(1.2) = 2
    for budget in (1, 4, 7, 11, 12):
        subsets = list(itertools.combinations(range(len(y)), budget))
        hit = np.mean([top[list(s)].any() for s in subsets])
        recall = np.mean([top[list(s)].sum() / top.sum() for s in subsets])
        best = np.mean([scaled[list(s)].max() for s in subsets])
        exact = campaigns.exact_random(scaled, top, budget)
        assert exact["hit"] == pytest.approx(hit)
        assert exact["recall"] == pytest.approx(recall)
        assert exact["recall"] == pytest.approx(budget / len(y))
        assert exact["best"] == pytest.approx(best)


def test_exact_random_baseline_of_a_two_candidate_pool_by_hand():
    # Labels 0 and 1, K = 1, one pick: hit 1/2, recall 1/2, expected best 1/2.
    scaled = np.array([0.0, 1.0])
    top = np.array([False, True])
    exact = campaigns.exact_random(scaled, top, 1)
    assert exact["hit"] == pytest.approx(0.5)
    assert exact["recall"] == pytest.approx(0.5)
    assert exact["best"] == pytest.approx(0.5)


def test_correction_is_computed_by_hand():
    # One feature with values 1 and -1 (mean 0), residuals 3 and 1 (mean 2):
    # slope = (1 * 1 + (-1) * (-1)) / (2 + penalty 1) = 2 / 3 and intercept 2.
    z = np.array([[1.0], [-1.0]])
    intercept, slope = campaigns.fit_correction(z, np.array([3.0, 1.0]), penalty=1.0)
    assert intercept == pytest.approx(2.0)
    assert slope.tolist() == pytest.approx([2 / 3])


def test_correction_without_signal_is_the_mean_residual():
    z = np.zeros((4, 3))
    intercept, slope = campaigns.fit_correction(z, np.array([1.0, 2.0, 3.0, 6.0]), 1.0)
    assert intercept == pytest.approx(3.0)
    assert slope.tolist() == [0.0, 0.0, 0.0]


def test_the_fit_at_the_mean_feature_is_the_mean_residual():
    # One feature with values 3 and 5 (mean 4), residuals 3 and 1 (mean 2):
    # centered feature -1 and 1, slope = -2 / (2 + penalty 1) = -2 / 3, and
    # intercept = 2 - 4 * (-2 / 3) = 14 / 3, which is not the mean residual.
    z = np.array([[3.0], [5.0]])
    intercept, slope = campaigns.fit_correction(z, np.array([3.0, 1.0]), penalty=1.0)
    assert intercept == pytest.approx(14 / 3)
    assert slope.tolist() == pytest.approx([-2 / 3])
    assert intercept + z.mean(axis=0) @ slope == pytest.approx(2.0)


def pool(n=8):
    """Eight candidates: the last feature column (0 or 1) adds 10 to the label."""
    mu = np.array([6.0, 5.0, 4.0, 3.0, 2.5, 2.9, 2.8, 2.7])
    z = np.array([[0.0], [0.0], [0.0], [1.0], [1.0], [0.0], [0.0], [0.0]])
    y = mu + 10.0 * z[:, 0]
    return Candidates(
        y=y,
        mu=mu,
        sigma=np.zeros(n),
        z=z,
        temperature=np.array([300.0, 310.0, 320.0, 330.0, 330.0, 305.0, 300.0, 340.0]),
    )


def run(strategy, cand, budget=6, batch=2, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    return campaigns.run_campaign(strategy, cand, budget, batch, 1.0, 1.0, rng).tolist()


def test_greedy_learns_the_correction_after_each_batch_by_hand():
    # Batches 1 and 2 are the top of mu (0, 1 then 2, 3). Candidate 3 has a
    # residual of 10 at feature 1, the others 0, so the fit on rows 0 to 3 has
    # slope 7.5 / 1.75 = 30 / 7 and intercept 2.5 - 0.25 * 30 / 7 = 10 / 7.
    # Corrected scores of the rest: candidate 4 = 2.5 + 10 / 7 + 30 / 7 = 8.21,
    # candidate 5 = 2.9 + 10 / 7 = 4.33. The uncorrected model takes 5 and 6.
    cand = pool()
    assert run("greedy", cand) == [0, 1, 2, 3, 4, 5]
    assert run("greedy_base", cand) == [0, 1, 2, 3, 5, 6]


def test_ucb_adds_the_ensemble_spread_to_the_score():
    cand = pool()
    cand = Candidates(
        cand.y, cand.mu, np.array([0, 0, 0, 0, 0, 0, 0, 4.0]), cand.z, cand.temperature
    )
    assert run("ucb", cand, budget=2, batch=2) == [7, 0]
    assert run("greedy", cand, budget=2, batch=2) == [0, 1]


def test_hot_takes_the_highest_temperature_first_and_ties_by_row_order():
    assert run("hot", pool(), budget=4, batch=2) == [7, 3, 4, 2]


def test_random_campaign_is_a_seeded_permutation_without_repeats():
    a = run("random", pool(), budget=8, rng=np.random.default_rng(5))
    b = run("random", pool(), budget=8, rng=np.random.default_rng(5))
    assert a == b
    assert sorted(a) == list(range(8))


def test_correction_only_starts_random_then_follows_the_fit_on_labels():
    cand = pool()
    picks = run(
        "correction_only", cand, budget=6, batch=2, rng=np.random.default_rng(2)
    )
    assert len(set(picks)) == 6
    first, second = picks[:2], picks[2:4]
    intercept, slope = campaigns.fit_correction(cand.z[first], cand.y[first], 1.0)
    score = intercept + cand.z @ slope
    score[first] = -np.inf
    assert second == np.argsort(-score, kind="stable")[:2].tolist()


def test_metrics_count_best_hit_and_recall_after_each_budget():
    y = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    scaled = campaigns.scale_labels(y)
    top = campaigns.top_set(y, 0.3)  # K = 3: candidates 7, 8, 9
    out = campaigns.campaign_metrics(np.array([0, 8, 1, 9, 2, 3]), scaled, top, (2, 4))
    assert out[2] == {
        "best": pytest.approx(8 / 9),
        "hit": 1.0,
        "recall": pytest.approx(1 / 3),
    }
    assert out[4] == {"best": 1.0, "hit": 1.0, "recall": pytest.approx(2 / 3)}


def test_equivalent_random_budget_is_recall_times_the_pool_size():
    assert campaigns.equivalent_budget(recall=0.5, n_candidates=60) == 30.0


def test_simulated_random_picks_agree_with_the_exact_baseline():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(30)
    scaled = campaigns.scale_labels(y)
    top = campaigns.top_set(y, 0.1)  # K = 3
    exact = campaigns.exact_random(scaled, top, 5)
    draws = np.array([rng.permutation(30)[:5] for _ in range(20000)])
    assert top[draws].any(axis=1).mean() == pytest.approx(exact["hit"], abs=0.015)
    recall = top[draws].sum(axis=1).mean() / top.sum()
    assert recall == pytest.approx(exact["recall"], abs=0.01)
    assert scaled[draws].max(axis=1).mean() == pytest.approx(exact["best"], abs=0.01)
