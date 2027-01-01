"""Screening campaigns: the exact random baseline, online correction and strategies."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln

STRATEGIES = ("random", "greedy", "ucb", "greedy_base", "correction_only", "hot")


@dataclass(frozen=True)
class Candidates:
    """Candidates of one drug: labels, base model mean and spread, correction inputs."""

    y: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    z: np.ndarray
    temperature: np.ndarray


def scale_labels(y: np.ndarray) -> np.ndarray:
    """Min-max scaling to [0, 1]; a constant vector becomes zeros."""
    spread = y.max() - y.min()
    return (y - y.min()) / spread if spread > 0 else np.zeros(len(y))


def top_set(y: np.ndarray, fraction: float) -> np.ndarray:
    """Mask of the ceil(fraction * N) best candidates; ties go to the earlier row."""
    k = math.ceil(round(fraction * len(y), 9))
    mask = np.zeros(len(y), dtype=bool)
    mask[np.argsort(-y, kind="stable")[:k]] = True
    return mask


def _log_comb(n: np.ndarray, k: int) -> np.ndarray:
    """Logarithm of the binomial coefficient; minus infinity when k exceeds n."""
    n = np.asarray(n, dtype=float)
    with np.errstate(all="ignore"):
        value = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    return np.where(n >= k, value, -np.inf)


def exact_random(scaled: np.ndarray, top: np.ndarray, budget: int) -> dict:
    """Expected hit, recall and scaled best of budget random picks without repeats."""
    n, k = len(scaled), int(top.sum())
    total = _log_comb(np.array(n), budget)
    hit = 1.0 - float(np.exp(_log_comb(np.array(n - k), budget) - total))
    rank = np.arange(1, n + 1)
    weights = np.exp(_log_comb(n - rank, budget - 1) - total)
    best = float(np.sort(scaled)[::-1] @ weights)
    return {"hit": hit, "recall": budget / n, "best": best}


def equivalent_budget(recall: float, n_candidates: int) -> float:
    """Random measurements that reach the same expected recall."""
    return recall * n_candidates


def fit_correction(
    z: np.ndarray, target: np.ndarray, penalty: float
) -> tuple[float, np.ndarray]:
    """Ridge with an unpenalized intercept: the target against the features z."""
    z_mean = z.mean(axis=0)
    centered = z - z_mean
    slope = np.linalg.solve(
        centered.T @ centered + penalty * np.eye(z.shape[1]),
        centered.T @ (target - target.mean()),
    )
    return float(target.mean() - z_mean @ slope), slope


def _scores(
    strategy: str,
    cand: Candidates,
    revealed: np.ndarray,
    kappa: float,
    penalty: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if strategy == "hot":
        return cand.temperature
    if strategy == "greedy_base":
        return cand.mu
    if strategy == "correction_only":
        if not revealed.any():
            return rng.random(len(cand.y))
        intercept, slope = fit_correction(cand.z[revealed], cand.y[revealed], penalty)
        return intercept + cand.z @ slope
    mean = cand.mu
    if revealed.any():
        residual = (cand.y - cand.mu)[revealed]
        intercept, slope = fit_correction(cand.z[revealed], residual, penalty)
        mean = cand.mu + intercept + cand.z @ slope
    if strategy == "greedy":
        return mean
    if strategy == "ucb":
        return mean + kappa * cand.sigma
    raise ValueError(f"unknown strategy {strategy!r}")


def run_campaign(
    strategy: str,
    cand: Candidates,
    budget: int,
    batch: int,
    kappa: float,
    penalty: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Indices of the picks in order; the correction is refit after every batch."""
    n = len(cand.y)
    budget = min(budget, n)
    if strategy == "random":
        return rng.permutation(n)[:budget]
    revealed = np.zeros(n, dtype=bool)
    picks: list[int] = []
    while len(picks) < budget:
        score = _scores(strategy, cand, revealed, kappa, penalty, rng)
        score = np.where(revealed, -np.inf, score)
        chosen = np.argsort(-score, kind="stable")[: min(batch, budget - len(picks))]
        picks.extend(chosen.tolist())
        revealed[chosen] = True
    return np.array(picks)


def campaign_metrics(
    picks: np.ndarray, scaled: np.ndarray, top: np.ndarray, budgets: tuple[int, ...]
) -> dict[int, dict[str, float]]:
    """Best scaled value, hit and recall of the first b picks for every budget b."""
    out = {}
    for budget in budgets:
        chosen = picks[:budget]
        found = int(top[chosen].sum())
        out[budget] = {
            "best": float(scaled[chosen].max()),
            "hit": float(found > 0),
            "recall": found / int(top.sum()),
        }
    return out
