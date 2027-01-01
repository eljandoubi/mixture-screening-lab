import json
import re
from pathlib import Path

import pytest

from mixture_screening import report
from mixture_screening.protocol import load_protocol

ROOT = Path(__file__).resolve().parents[1]
NUMBER = re.compile(r"\d+\.\d+")
WORDS = ("no", "one", "two", "three", "four", "five")


def refuse(name):
    raise AssertionError(f"non-finite number {name} in a result file")


@pytest.fixture(scope="module")
def readme():
    return (ROOT / "README.md").read_text()


@pytest.fixture(scope="module")
def tables():
    return report.render_all(report.load_results(ROOT / "results"))


@pytest.fixture(scope="module")
def results():
    names = ("data_check", "e1_metrics", "e2_base", "e2_campaigns", "e3_labels")
    return {
        name: json.loads((ROOT / "results" / f"{name}.json").read_text())
        for name in names
    }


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


def counted_facts(protocol, results):
    """Phrases of the README that state a count, built from protocol and results."""
    e1 = results["e1_metrics"]
    base, e2, e3 = results["e2_base"], results["e2_campaigns"], results["e3_labels"]
    features, splits = protocol["features"], protocol["splits"]
    deep_sets, hgb = protocol["models"]["deep_sets"], protocol["models"]["hgb"]
    alphas, replicates = protocol["models"]["ridge_alphas"], protocol["bootstrap"]
    seeds, folds = len(splits["seeds"]), splits["n_folds"]
    tasks = seeds * folds
    settings = e2["settings"]
    e2_seeds, ranked = len(settings["seeds"]), len(e2["ranking"]["drugs"])
    chosen = e1["chosen"]["random"]
    iterations = chosen["hgb"]["iterations"]["counts"][str(hgb["max_iter"])]
    full = chosen["deepsets"]["epochs"]["counts"][str(deep_sets["max_epochs"])]
    largest = e1["chosen"]["drug"]["ridge"]["alpha"]["counts"][str(max(alphas))]
    stereo, duplicates = e3["stereo"]["flat"], e3["duplicates"]
    repeated = duplicates["not_repaired"]["groups_with_different_labels"]
    (threads,) = e1["compute"]["torch_threads"]
    return [
        f"E1 has {seeds} repetitions of {folds}-fold splits; E2 has {ranked} "
        f"held-out drugs, each with {e2_seeds} seeds of the base ensemble",
        f"Mean and standard deviation over the {seeds} repetitions",
        f"inside a drug is {e2['ranking']['median']:.3f} over {ranked} drugs",
        f"the simulation has only {e2_seeds} draws per drug",
        f"{duplicates['repaired']['extra_rows']} rows repeat another formulation",
        f"Without the repair, {repeated} repeated formulations would carry",
        f"stereo marks in its structure ({stereo['drugs_with_stereo_marks']} of "
        f"{e3['drugs']}) and {stereo['drugs_with_counter_ions']} have counter-ions",
        f"HGB used all {hgb['max_iter']} iterations in {iterations} of {tasks} folds",
        f"the full {deep_sets['max_epochs']} epochs in {full} of {tasks}",
        f"the largest of its grid in all {largest} folds",
        f"reached the cap in {base['epochs']['at_cap']} of {base['epochs']['count']}",
        f"mean load average {e1['compute']['load_average']['mean']:.1f} in E1 "
        f"and {base['load_average']['mean']:.1f} in E2",
        f"peak at {e1['compute']['peak_rss_mb']:.0f} MB (E1) and "
        f"{base['peak_rss_mb']:.0f} MB (E2)",
        f"(radius {features['radius']}, {features['n_bits']} bits, RDKit)",
        f"set in fewer than {features['min_bit_support']} of the training compounds",
        "alpha in " + ", ".join(str(a) for a in alphas),
        f"number of iterations up to {hgb['max_iter']}",
        f"number of epochs up to {deep_sets['max_epochs']}",
        f"ensemble of {deep_sets['members']} networks",
        f"{round(100 * splits['inner_fraction'])} percent of the rows for the random",
        f"Random split by measurement, {folds} folds",
        f"Every split is repeated {seeds} times with seeds 0, 1 and 2",
        f"cut into {folds} parts",
        f"from {replicates['replicates']} bootstrap resamples of the drugs",
        f"Base model: {e2_seeds} seeds of a {deep_sets['members']}-member Deep Sets",
        f"({round(100 * settings['validation_fraction'])} percent of the training",
        f"plus {settings['kappa']} times the ensemble standard deviation",
        f"at least ${settings['min_candidates_factor']}B$ candidates",
        f"simulated with the {e2_seeds} seeds",
        f"{threads} torch threads",
        f"The {WORDS[e2_seeds]} seeds of the base ensemble share the validation drugs",
    ]


def test_the_counts_in_the_text_come_from_the_protocol_and_the_results(readme, results):
    facts = counted_facts(load_protocol(), results)
    assert [fact for fact in facts if fact not in readme] == []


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
