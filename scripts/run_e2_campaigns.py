"""E2: write the base predictions and the campaign results for both epoch rules."""

import argparse
from pathlib import Path

from mixture_screening.e2 import (
    drug_folds,
    eligible_drugs,
    load_base,
    read_base,
    save_base,
)
from mixture_screening.e2_analysis import base_summary, e2_results, run_campaigns
from mixture_screening.features import Compounds
from mixture_screening.protocol import load_protocol
from mixture_screening.store import load_table, write_json

RULES = {"rmse": "", "rank": "_rank"}


def main() -> None:
    protocol = load_protocol()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", type=Path)
    parser.add_argument("--cache-dir", default="data/cache/e2", type=Path)
    parser.add_argument("--results", default="results", type=Path)
    parser.add_argument(
        "--from-results",
        action="store_true",
        help="read the committed base predictions instead of the fold cache",
    )
    args = parser.parse_args()
    table = load_table(args.data_dir)
    features, e2 = protocol["features"], protocol["e2"]
    compounds = Compounds.from_frame(
        table.compounds, features["radius"], features["n_bits"]
    )
    max_epochs = protocol["models"]["deep_sets"]["max_epochs"]
    if not args.from_results:
        drugs = eligible_drugs(table, protocol["data"]["min_measurements"])
        n_folds = len(drug_folds(drugs, e2["drugs_per_fold"], e2["fold_seed"]))
        for rule, suffix in RULES.items():
            base = load_base(args.cache_dir, len(table), n_folds, rule)
            print(save_base(args.results / f"e2_base{suffix}.npz", base))
        summary = base_summary(args.cache_dir, max_epochs)
        print(write_json(args.results / "e2_base.json", summary))
    for suffix in RULES.values():
        base = read_base(args.results / f"e2_base{suffix}.npz")
        records = run_campaigns(table, compounds, base, protocol)
        out = args.results / f"e2_campaigns{suffix}.json"
        print(write_json(out, e2_results(records, protocol)))


if __name__ == "__main__":
    main()
