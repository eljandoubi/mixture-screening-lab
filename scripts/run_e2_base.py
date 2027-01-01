"""E2: train the base ensembles without the held-out drugs; folds are cached."""

import argparse
import time
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from mixture_screening.e2 import (
    cached_base_fold,
    drug_folds,
    eligible_drugs,
    run_base_fold,
)
from mixture_screening.features import Compounds
from mixture_screening.protocol import load_protocol
from mixture_screening.store import load_table


def main() -> None:
    protocol = load_protocol()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", type=Path)
    parser.add_argument("--cache-dir", default="data/cache/e2", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-folds", type=int, default=0, help="0 means no limit")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    table = load_table(args.data_dir)
    features, e2 = protocol["features"], protocol["e2"]
    compounds = Compounds.from_frame(
        table.compounds, features["radius"], features["n_bits"]
    )
    drugs = eligible_drugs(table, protocol["data"]["min_measurements"])
    folds = drug_folds(drugs, e2["drugs_per_fold"], e2["fold_seed"])
    ran = 0
    with threadpool_limits(args.threads):
        for number, held in enumerate(folds):
            if cached_base_fold(args.cache_dir, number) is not None:
                continue
            if args.max_folds and ran >= args.max_folds:
                break
            started = time.perf_counter()
            record = run_base_fold(
                table, compounds, protocol, number, held, args.cache_dir
            )
            ran += 1
            print(
                f"fold {number}/{len(folds)} {time.perf_counter() - started:.0f} s "
                f"epochs {record['epochs']} ranked {record['epochs_rank']} "
                f"load {record['load_end']:.1f} "
                f"peak {record['peak_rss_mb']:.0f} MB",
                flush=True,
            )
    print(f"ran {ran} folds of {len(folds)}", flush=True)


if __name__ == "__main__":
    main()
