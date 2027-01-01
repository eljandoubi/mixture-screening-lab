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
    for text in tables.values():
        for part in text.split("\n\n"):
            lines = part.splitlines()
            assert set(lines[1]) <= set("| -")
            assert len({line.count(" | ") for line in lines}) == 1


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
