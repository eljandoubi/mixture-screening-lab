"""E1: fit the models fold by fold; finished folds are cached and skipped."""

import argparse
import time
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from mixture_screening.e1 import SPLITS, Task, cached_task, run_task
from mixture_screening.features import Compounds
from mixture_screening.protocol import load_protocol
from mixture_screening.store import load_table


def main() -> None:
    protocol = load_protocol()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", type=Path)
    parser.add_argument("--cache-dir", default="data/cache/e1", type=Path)
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=protocol["splits"]["seeds"]
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-tasks", type=int, default=0, help="0 means no limit")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    table = load_table(args.data_dir)
    features = protocol["features"]
    compounds = Compounds.from_frame(
        table.compounds, features["radius"], features["n_bits"]
    )
    ran = 0
    with threadpool_limits(args.threads):
        for seed in args.seeds:
            for split in args.splits:
                for fold in range(protocol["splits"]["n_folds"]):
                    task = Task(split, seed, fold)
                    if cached_task(args.cache_dir, task) is not None:
                        continue
                    if args.max_tasks and ran >= args.max_tasks:
                        return
                    started = time.perf_counter()
                    record = run_task(table, compounds, task, protocol, args.cache_dir)
                    ran += 1
                    seconds = time.perf_counter() - started
                    print(
                        f"{task.name} {seconds:.0f} s load {record['load_end']:.1f} "
                        f"peak {record['peak_rss_mb']:.0f} MB",
                        flush=True,
                    )
    print(f"ran {ran} tasks", flush=True)


if __name__ == "__main__":
    main()
