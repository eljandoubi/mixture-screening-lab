"""Print the README tables from results/*.json, or rewrite them in the README."""

import argparse
from pathlib import Path

from mixture_screening.report import load_results, render_all, update_readme


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results", type=Path)
    parser.add_argument("--readme", default="README.md", type=Path)
    parser.add_argument(
        "--update", action="store_true", help="rewrite the README tables"
    )
    args = parser.parse_args()
    tables = render_all(load_results(args.results))
    if args.update:
        args.readme.write_text(update_readme(args.readme.read_text(), tables))
        print(args.readme)
        return
    for name, text in tables.items():
        print(f"{name}\n{text}\n")


if __name__ == "__main__":
    main()
