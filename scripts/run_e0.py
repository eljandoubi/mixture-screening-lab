"""E0: write results/e0_variance.json, the split of the label variance."""

import argparse
from pathlib import Path

from mixture_screening.data import group_ids, mixture_keys, system_keys
from mixture_screening.store import load_table, write_json
from mixture_screening.variance import variance_parts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", type=Path)
    parser.add_argument("--out", default="results/e0_variance.json", type=Path)
    args = parser.parse_args()
    table = load_table(args.data_dir)
    drug = table.drug.tolist()
    system = list(zip(drug, system_keys(table), strict=True))
    composition = [
        (s, pairs) for s, (_, pairs) in zip(system, mixture_keys(table), strict=True)
    ]
    parts = variance_parts(
        table.y, group_ids(drug), group_ids(system), group_ids(composition)
    )
    parts["groups"] = {
        "drugs": len(set(drug)),
        "drug_solvent_systems": len(set(system)),
        "compositions": len(set(composition)),
        "rows": len(table),
    }
    print(write_json(args.out, parts))


if __name__ == "__main__":
    main()
