"""Write results/data_check.json: counts and consistency checks of the table."""

import argparse
from pathlib import Path

from mixture_screening.data import data_check
from mixture_screening.protocol import load_protocol
from mixture_screening.store import load_frames, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", type=Path)
    parser.add_argument("--out", default="results/data_check.json", type=Path)
    args = parser.parse_args()
    threshold = load_protocol()["data"]["min_measurements"]
    report = data_check(*load_frames(args.data_dir), min_measurements=threshold)
    print(write_json(args.out, report))


if __name__ == "__main__":
    main()
