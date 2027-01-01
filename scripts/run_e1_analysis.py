"""E1: write results/e1_metrics.json from the cached fold predictions."""

import argparse
from pathlib import Path

from mixture_screening.e1_analysis import (
    chosen_settings,
    compute_summary,
    e1_claims,
    e1_metrics,
    task_records,
)
from mixture_screening.protocol import load_protocol
from mixture_screening.store import load_table, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", type=Path)
    parser.add_argument("--cache-dir", default="data/cache/e1", type=Path)
    parser.add_argument("--out", default="results/e1_metrics.json", type=Path)
    args = parser.parse_args()
    protocol = load_protocol()
    table = load_table(args.data_dir)
    metrics = e1_metrics(table, args.cache_dir, protocol)
    metrics["claims"] = e1_claims(metrics, protocol["claims"])
    records = task_records(args.cache_dir)
    metrics["compute"] = compute_summary(records)
    metrics["chosen"] = chosen_settings(records)
    metrics["settings"] = {
        "seeds": protocol["splits"]["seeds"],
        "n_folds": protocol["splits"]["n_folds"],
        "bootstrap": protocol["bootstrap"],
        "rows": len(table),
    }
    print(write_json(args.out, metrics))


if __name__ == "__main__":
    main()
