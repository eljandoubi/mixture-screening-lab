"""The three figures of the README, drawn from the result files."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from mixture_screening.report import MODEL_NAMES, SPLIT_NAMES, STRATEGY_NAMES  # noqa: E402

SPLIT_FIGURE = "fig_splits.png"
CAMPAIGN_FIGURE = "fig_campaigns.png"
RANKING_FIGURE = "fig_ranking.png"
DPI = 110


def figure_splits(e1: dict, path: Path) -> Path:
    """RMSE of each model on the random split, the drug split and the system split."""
    splits = ("random", "drug", "system")
    models = ("drug_mean", "ridge", "hgb", "deepsets")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    width = 0.2
    for i, model in enumerate(models):
        means = [e1["splits"][s][model]["rmse"]["mean"] for s in splits]
        spreads = [e1["splits"][s][model]["rmse"]["sd"] for s in splits]
        offset = (i - (len(models) - 1) / 2) * width
        ax.bar(
            np.arange(3) + offset, means, width, yerr=spreads, label=MODEL_NAMES[model]
        )
    constant = np.mean([e1["splits"][s]["global_mean"]["rmse"]["mean"] for s in splits])
    ax.axhline(
        constant, color="black", linestyle="--", linewidth=1, label="global mean"
    )
    ax.set_xticks(np.arange(3), [SPLIT_NAMES[s] for s in splits])
    ax.set_ylabel("RMSE of the label")
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    ax.set_ylim(0, constant * 1.35)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def figure_campaigns(e2: dict, path: Path) -> Path:
    """Recall of the top 10 percent against the budget, with the exact random recall."""
    budgets = sorted(int(b) for b in e2["budgets"])
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    exact = [e2["budgets"][str(b)]["random_exact"]["recall"]["mean"] for b in budgets]
    ax.plot(budgets, exact, "k--", label="random (exact)")
    for strategy in ("greedy", "ucb"):
        rows = [
            e2["budgets"][str(b)]["strategies"][strategy]["recall"] for b in budgets
        ]
        ax.plot(
            budgets,
            [r["mean"] for r in rows],
            marker="o",
            label=STRATEGY_NAMES[strategy],
        )
        ax.fill_between(
            budgets, [r["low"] for r in rows], [r["high"] for r in rows], alpha=0.2
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets, [str(b) for b in budgets])
    ax.set_xlabel("measurements on the new drug")
    ax.set_ylabel("recall of the top 10 percent")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def figure_ranking(e2: dict, path: Path) -> Path:
    """Spearman rho inside each held-out drug, base ensemble against the labels."""
    rho = np.array(e2["ranking"]["per_drug"])
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.hist(rho, bins=np.linspace(-1, 1, 25), color="#4c72b0")
    ax.axvline(e2["ranking"]["median"], color="black", label="median")
    ax.axvline(
        e2["ranking"]["temperature"]["median"],
        color="black",
        linestyle=":",
        label="median, temperature alone",
    )
    ax.axvline(
        e2["claims"]["ranking_usable"]["threshold"],
        color="black",
        linestyle="--",
        label="threshold",
    )
    ax.set_xlabel("Spearman rho inside a drug")
    ax.set_ylabel("drugs")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def make_figures(e1: dict, e2: dict, out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        figure_splits(e1, out_dir / SPLIT_FIGURE),
        figure_campaigns(e2, out_dir / CAMPAIGN_FIGURE),
        figure_ranking(e2, out_dir / RANKING_FIGURE),
    ]
