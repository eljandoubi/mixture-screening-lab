import copy
import json

import pytest

from mixture_screening import report


def test_mean_with_spread_and_signed_interval_are_rounded_to_three_decimals():
    assert report.pm({"mean": 0.12345, "sd": 0.0049}) == "0.123 ± 0.005"
    entry = {"estimate": 0.0123, "low": -0.0051, "high": 0.0306}
    assert report.interval(entry, "estimate") == "+0.012 [-0.005, +0.031]"
    assert report.interval(entry, "estimate", signed=False) == "0.012 [-0.005, 0.031]"


def test_markdown_table_has_a_header_a_rule_and_one_line_per_row():
    text = report.markdown(["a", "b"], [["1", "2"], ["3", "4"]])
    assert text.splitlines() == ["| a | b |", "| --- | --- |", "| 1 | 2 |", "| 3 | 4 |"]


def test_readme_tables_are_found_and_replaced_between_their_markers():
    readme = (
        "intro\n" + report.block("e0", "old") + "\ntext\n" + report.block("claims", "x")
    )
    assert report.readme_tables(readme) == {"e0": "old", "claims": "x"}
    updated = report.update_readme(readme, {"e0": "new\nlines"})
    assert report.readme_tables(updated) == {"e0": "new\nlines", "claims": "x"}
    assert updated.startswith("intro\n") and "\ntext\n" in updated
    with pytest.raises(ValueError):
        report.update_readme(readme, {"e1_metrics": "y"})


def table_rows(text):
    return [line for line in text.splitlines() if line.startswith("|")][2:]


def test_every_table_is_rendered_from_the_results(results):
    tables = report.render_all(results)
    assert list(tables) == list(report.TABLES)
    for name, text in tables.items():
        if name == "headline":
            continue
        for part in text.split("\n\n"):
            lines = part.splitlines()
            assert set(lines[1]) <= set("| -")
            assert len({line.count(" | ") for line in lines}) == 1


def test_headline_repeats_the_numbers_of_the_result_files(results):
    bullets = report.render_all(results)["headline"].splitlines()
    assert len(bullets) == 3
    assert all(line.startswith("- ") for line in bullets)
    e1, e2 = results["e1"], results["e2"]
    claim = e1["claims"]["random_split_is_optimistic"]
    best = claim["best_model_on_drug_split"]
    shift = e1["differences"]["drug_minus_random"][best]["rmse"]
    assert f"{e1['splits']['drug'][best]['rmse']['mean']:.3f}" in bullets[0]
    assert f"{shift['estimate']:+.3f}" in bullets[0]
    assert f"{shift['high']:+.3f}]" in bullets[0]
    assert f"{e2['ranking']['median']:.3f}" in bullets[1]
    assert f"{e2['drugs']} drugs" in bullets[1]
    assert f"of {e2['ranking']['temperature']['median']:.3f}." in bullets[1]
    budget = sorted(e2["budgets"], key=int)[-2]
    at_budget = e2["budgets"][budget]
    greedy = at_budget["strategies"]["greedy"]
    assert f"With {budget} measurements" in bullets[2]
    assert f"{greedy['paired']['recall']['mean']:+.3f}" in bullets[2]
    assert f"with {greedy['equivalent_budget']['mean']:.1f} measurements" in bullets[2]
    assert f"({at_budget['n_drugs']} drugs)" in bullets[2]


def test_the_headline_names_the_model_of_the_shift_it_quotes(results):
    changed = copy.deepcopy(results)
    best_drug = changed["e1"]["claims"]["random_split_is_optimistic"][
        "best_model_on_drug_split"
    ]
    other = "ridge" if best_drug == "deepsets" else "deepsets"
    changed["e1"]["splits"]["random"][other]["rmse"]["mean"] = 0.001
    shift = changed["e1"]["differences"]["drug_minus_random"][best_drug]["rmse"]
    bullet = report.headline(changed["e1"], changed["e2"]).splitlines()[0]
    assert f"0.001 for the best model ({report.MODEL_NAMES[other]})" in bullet
    assert f"The shift of {report.MODEL_NAMES[best_drug]} from random" in bullet
    assert f"drugs is {shift['estimate']:+.3f} with" in bullet


def test_budgets_are_listed_in_numeric_order_whatever_the_key_order(results):
    reread = json.loads(json.dumps(results, sort_keys=True))
    assert list(reread["e2"]["budgets"]) != sorted(reread["e2"]["budgets"], key=int)
    tables, original = report.render_all(reread), report.render_all(results)
    assert tables["headline"] == original["headline"]
    assert tables["e2_budgets"] == original["e2_budgets"]
    first_column = [row.split(" | ")[0] for row in table_rows(tables["e2_budgets"])]
    numbers = [int(cell.strip("| ")) for cell in first_column]
    assert numbers == sorted(numbers)


def test_rows_of_the_tables_match_the_design(results):
    tables = report.render_all(results)
    assert len(table_rows(tables["e0"])) == 4
    assert len(table_rows(tables["e1_metrics"])) == 16  # 3 splits x 5 models + check
    assert len(table_rows(tables["e1_shift"])) == 3
    assert len(table_rows(tables["e1_pairs"])) == 6
    assert len(table_rows(tables["claims"])) == 6
    rules, strategies = tables["e2_rules"].split("\n\n")
    assert len(table_rows(rules)) == 2
    assert len(table_rows(strategies)) == 4  # two rules times two strategies
    budgets = results["e2"]["budgets"]
    assert len(table_rows(tables["e2_budgets"])) == len(budgets) * 7
    assert len(table_rows(tables["chosen"])) == 5  # four splits and the E2 base
