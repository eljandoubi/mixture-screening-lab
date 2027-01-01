"""Write results/benchmark_fold.json: a check of the published fold 0."""

import argparse
from pathlib import Path

from safetensors.numpy import load_file
from threadpoolctl import threadpool_limits

from mixture_screening.features import Compounds
from mixture_screening.protocol import load_protocol
from mixture_screening.published import published_fold_check
from mixture_screening.store import load_table, write_json


def main() -> None:
    protocol = load_protocol()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", type=Path)
    parser.add_argument("--out", default="results/benchmark_fold.json", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    table = load_table(args.data_dir)
    saved = load_file(str(args.data_dir / "kfold_split_0.safetensors"))
    indices = {
        "train": saved["train_indices"],
        "val": saved["val_indices"],
        "test": saved["test_indices"],
    }
    features = protocol["features"]
    compounds = Compounds.from_frame(
        table.compounds, features["radius"], features["n_bits"]
    )
    with threadpool_limits(args.threads):
        report = published_fold_check(table, compounds, indices, protocol)
    print(write_json(args.out, report))


if __name__ == "__main__":
    main()
