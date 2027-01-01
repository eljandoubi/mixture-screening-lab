"""Draw the three README figures from results/*.json into results/."""

import argparse
from pathlib import Path

from mixture_screening.figures import make_figures
from mixture_screening.report import load_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results", type=Path)
    args = parser.parse_args()
    results = load_results(args.results)
    for path in make_figures(results["e1"], results["e2"], args.results):
        print(path)


if __name__ == "__main__":
    main()
