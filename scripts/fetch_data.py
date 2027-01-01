"""Download the pinned CheMixHub drug solubility files and check their sha256."""

import argparse
from pathlib import Path

from mixture_screening.download import ensure_file

COMMIT = "356c16b99e38b56a91b5219d33db410fc372d538"
BASE = (
    "https://raw.githubusercontent.com/chemcognition-lab/chemixhub/"
    f"{COMMIT}/datasets/drug-solubility"
)

# name -> (url, sha256, size in bytes)
FILES = {
    "processed_DrugSolubilityData.csv": (
        f"{BASE}/processed_data/processed_DrugSolubilityData.csv",
        "3f1a1a9d9b9a296fed8b1dc288f4f644535a76f3c4a5a486ad52d44d20ad669a",
        2245420,
    ),
    "compounds.csv": (
        f"{BASE}/processed_data/compounds.csv",
        "ee74a0fb288f4c402dce14fce0b2fb8ffbc51a5e343b7121df0d2fe215a5db50",
        8703,
    ),
    "raw_DrugSolubilityData.csv": (
        f"{BASE}/raw_data/DrugSolubilityData.csv",
        "ec99a242d5706ead81ddec753cef27a4d3835eab59a02afad5f29ff99ce621e3",
        3780995,
    ),
}
OPTIONAL = {
    "kfold_split_0.safetensors": (
        f"{BASE}/processed_data/log_solubility_splits/kfold_split_0.safetensors",
        "ac286fb62a094b96f65b5483035129d4724959a40123c7888bcb927de26af4f3",
        217568,
    ),
}


def check_size(path: Path, size: int) -> Path:
    """Raise unless the file has the size pinned next to its hash."""
    found = path.stat().st_size
    if found != size:
        raise ValueError(f"{path.name}: {found} bytes, not the pinned {size}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", type=Path)
    parser.add_argument(
        "--with-fold",
        action="store_true",
        help="also fetch fold 0 of the benchmark splits",
    )
    args = parser.parse_args()
    wanted = dict(FILES)
    if args.with_fold:
        wanted.update(OPTIONAL)
    for name, (url, sha256, size) in wanted.items():
        print(check_size(ensure_file(url, args.data_dir / name, sha256), size))


if __name__ == "__main__":
    main()
