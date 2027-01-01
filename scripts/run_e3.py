"""E3: write results/e3_labels.json (needs results/e1_metrics.json)."""

import argparse
import json
from pathlib import Path

from mixture_screening.data import build_table
from mixture_screening.e3 import duplicate_summary, e3_labels
from mixture_screening.protocol import load_protocol
from mixture_screening.store import load_frames, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", type=Path)
    parser.add_argument("--e1", default="results/e1_metrics.json", type=Path)
    parser.add_argument("--out", default="results/e3_labels.json", type=Path)
    args = parser.parse_args()
    processed, compounds, raw = load_frames(args.data_dir)
    table = build_table(processed, compounds, raw)
    unrepaired = duplicate_summary(build_table(processed, compounds, raw, repair=False))
    e1_metrics = json.loads(args.e1.read_text())
    report = e3_labels(table, compounds, unrepaired, e1_metrics, load_protocol())
    print(write_json(args.out, report))


if __name__ == "__main__":
    main()
