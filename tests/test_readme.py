import json
import re
from pathlib import Path

import pytest

from mixture_screening import report

ROOT = Path(__file__).resolve().parents[1]
NUMBER = re.compile(r"\d+\.\d+")


def refuse(name):
    raise AssertionError(f"non-finite number {name} in a result file")


@pytest.fixture(scope="module")
def readme():
    return (ROOT / "README.md").read_text()


@pytest.fixture(scope="module")
def tables():
    return report.render_all(report.load_results(ROOT / "results"))


def test_readme_tables_match_the_result_files(readme, tables):
    shown = report.readme_tables(readme)
    assert set(shown) == set(report.TABLES)
    for name in report.TABLES:
        assert shown[name] == tables[name], name


def test_decimals_in_the_results_text_come_from_the_tables(readme, tables):
    text = readme.split("## Results")[1].split("## What is in the repo")[0]
    allowed = {n for table in tables.values() for n in NUMBER.findall(table)}
    unknown = sorted(set(NUMBER.findall(text)) - allowed)
    assert unknown == []


def test_result_files_hold_finite_numbers_only():
    files = sorted((ROOT / "results").glob("*.json"))
    assert len(files) >= 8
    for path in files:
        json.loads(path.read_text(), parse_constant=refuse)


def test_results_folder_respects_the_size_limits():
    folder = ROOT / "results"
    assert sum(p.stat().st_size for p in folder.iterdir()) < 3_000_000
    figures = sorted(folder.glob("*.png"))
    assert 1 <= len(figures) <= 3
    assert all(p.stat().st_size < 300_000 for p in figures)
