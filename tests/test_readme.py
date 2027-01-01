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


def test_counts_of_the_protocol_and_the_limits_come_from_the_results(readme):
    text = readme.split("## Protocol")[1].split("## Licence and sources")[0]
    results = {
        name: json.loads((ROOT / "results" / f"{name}.json").read_text())
        for name in ("data_check", "e2_campaigns")
    }
    check, e2 = results["data_check"], results["e2_campaigns"]
    pool, settings = e2["candidates"], e2["settings"]
    budgets = ", ".join(str(b) for b in settings["budgets"][:-1])
    sentences = [
        f"Drugs with at least {check['min_measurements']} measurements take part",
        f"Budgets {budgets} and {settings['budgets'][-1]} measurements, "
        f"picked in batches of {settings['batch']}",
        f"{check['drugs']} drugs take part in E1",
        f"the {check['drugs_with_min_measurements']} of them with at least "
        f"{check['min_measurements']} measurements",
        f"the pool has {pool['min']} to {pool['max']} candidates",
        f"{check['mixtures']:,} mixtures and {check['formulations']:,} formulations",
        f"more than {check['formulations'] // check['mixtures']} temperatures",
    ]
    assert [s for s in sentences if s not in text] == []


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
