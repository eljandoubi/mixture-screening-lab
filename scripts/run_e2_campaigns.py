"""E2: write results/e2_base.npz and results/e2_campaigns.json from the base folds."""

import argparse
from pathlib import Path

from mixture_screening.e2 import (
    drug_folds,
    eligible_drugs,
    load_base,
    read_base,
    save_base,
)
from mixture_screening.e2_analysis import (
    base_summary,
    e2_claims,
    run_campaigns,
    summarize_campaigns,
)
from mixture_screening.features import Compounds
from mixture_screening.protocol import load_protocol
from mixture_screening.store import load_table, write_json


def main() -> None:
    protocol = load_protocol()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", type=Path)
    parser.add_argument("--cache-dir", default="data/cache/e2", type=Path)
    parser.add_argument("--base", default="results/e2_base.npz", type=Path)
    parser.add_argument("--out", default="results/e2_campaigns.json", type=Path)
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
    if not args.from_results:
        drugs = eligible_drugs(table, protocol["data"]["min_measurements"])
        n_folds = len(drug_folds(drugs, e2["drugs_per_fold"], e2["fold_seed"]))
        save_base(args.base, load_base(args.cache_dir, len(table), n_folds))
    base = read_base(args.base)
    records = run_campaigns(table, compounds, base, protocol)
    summary = summarize_campaigns(records, protocol)
    summary["claims"] = e2_claims(summary, protocol["claims"])
    summary["settings"] = {
        **e2,
        "max_epochs": protocol["models"]["deep_sets"]["max_epochs"],
    }
    if not args.from_results:
        summary["base"] = base_summary(
            args.cache_dir, protocol["models"]["deep_sets"]["max_epochs"]
        )
    print(write_json(args.out, summary))


if __name__ == "__main__":
    main()
