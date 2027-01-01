import numpy as np
import pandas as pd

from mixture_screening.data import (
    PAD,
    build_table,
    data_check,
    formulation_keys,
    group_ids,
    mixture_keys,
    system_keys,
)

PROCESSED_ROWS = [
    # value, T, solvent ids, solvent fractions, drug id
    (0.5, 298.15, "[10.0, 11.0]", "[0.25, 0.75]", "[0]"),
    (0.7, 303.15, "[10.0, 11.0]", "[1.0]", "[0]"),
    (0.9, 303.15, "[10.0, 11.0]", "[1.0]", "[0]"),
    (-1.0, 298.15, "[12.0]", "[1.0]", "[1]"),
    (1.5, 310.0, "[11.0, 10.0]", "[0.4, 0.6]", "[1]"),
]
# comp_1 and comp_2 of the raw table in percent, in the same row order.
RAW_COMPS = [(25, 75), (0, 100), (100, 0), (100, 0), (40, 60)]


def make_frames(rows=PROCESSED_ROWS, raw_comps=RAW_COMPS):
    processed = pd.DataFrame(
        {
            "value": [r[0] for r in rows],
            "Temperature, K": [r[1] for r in rows],
            "property": "Log solubility",
            "unit": "g/L",
            "cmp_ids_solvent": [r[2] for r in rows],
            "cmp_mole_fractions_solvent": [r[3] for r in rows],
            "cmp_ids_drug": [r[4] for r in rows],
            "cmp_mole_fractions_drug": "[1.0]",
        }
    )
    compounds = pd.DataFrame(
        {
            "compound_id": [0, 1, 10, 11, 12],
            "name": ["a", "b", "s1", "s2", "s3"],
            "smiles": ["CC", "CCC", "O", "CO", "CCO"],
            "salt": [0, 0, 0, 0, 0],
        }
    )
    raw = pd.DataFrame(
        {
            "LogS": [r[0] for r in rows],
            "comp_0": 100,
            "comp_1": [c[0] for c in raw_comps],
            "comp_2": [c[1] for c in raw_comps],
        }
    )
    return processed, compounds, raw


def test_build_table_reads_lists_and_restores_short_fraction_lists():
    processed, compounds, raw = make_frames()
    table = build_table(processed, compounds, raw)
    assert table.y.tolist() == [0.5, 0.7, 0.9, -1.0, 1.5]
    assert table.drug.tolist() == [0, 0, 0, 1, 1]
    assert table.solvent.tolist() == [[10, 11], [10, 11], [10, 11], [12, PAD], [11, 10]]
    # Row 1 is pure second solvent, row 2 pure first solvent (raw comp_1 and comp_2).
    assert table.fraction.tolist() == [
        [0.25, 0.75],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 0.0],
        [0.4, 0.6],
    ]


def test_build_table_without_repair_only_pads_the_short_list():
    processed, compounds, raw = make_frames()
    table = build_table(processed, compounds, raw, repair=False)
    # The list [1.0] cannot say which solvent is pure: both rows read as the first.
    assert table.fraction[1].tolist() == [1.0, 0.0]
    assert table.fraction[2].tolist() == [1.0, 0.0]


def test_keys_ignore_solvent_order_and_zero_fractions():
    processed, compounds, raw = make_frames()
    table = build_table(processed, compounds, raw)
    assert system_keys(table) == [(10, 11), (10, 11), (10, 11), (12,), (10, 11)]
    mixtures = mixture_keys(table)
    assert mixtures[1] == (0, ((11, 1.0),))
    assert mixtures[2] == (0, ((10, 1.0),))
    formulations = formulation_keys(table)
    assert formulations[4] == (1, ((10, 0.6), (11, 0.4)), 310.0)
    assert len(set(formulations)) == 5


def test_group_ids_number_groups_in_order_of_first_appearance():
    keys = [("b",), ("a",), ("b",), ("c",), ("a",)]
    assert group_ids(keys).tolist() == [0, 1, 0, 2, 1]


def test_data_check_counts_the_repairs():
    processed, compounds, raw = make_frames()
    report = data_check(processed, compounds, raw)
    assert report["rows"] == 5
    assert report["drugs"] == 2
    assert report["solvents"] == 3
    assert report["short_fraction_lists"] == 2
    assert report["restored_first_solvent_zero"] == 1
    assert report["restored_second_solvent_zero"] == 1
    assert report["fraction_sum_off"] == 0
    assert report["repeated_compound"] == 0
    assert report["fractions_differing_from_raw"] == 0
    assert report["drug_fraction_always_one"] is True
    # Rows 1 and 2 are different pure solvents but list the same ids and fractions.
    assert report["mixtures"] == 5
    assert report["mixtures_as_listed"] == 4


def test_data_check_flags_bad_sums_repeated_compounds_and_raw_mismatch():
    rows = list(PROCESSED_ROWS)
    rows[0] = (0.5, 298.15, "[10.0, 11.0]", "[0.5, 0.6]", "[0]")  # sums to 1.1
    rows[4] = (1.5, 310.0, "[11.0, 11.0]", "[0.4, 0.6]", "[1]")  # repeated solvent
    processed, compounds, raw = make_frames(rows)
    report = data_check(processed, compounds, raw)
    assert report["fraction_sum_off"] == 1
    assert report["repeated_compound"] == 1
    # Row 0 now disagrees with the raw table (0.5 and 0.6 against 0.25 and 0.75).
    assert report["fractions_differing_from_raw"] >= 1


def test_data_check_flags_fractions_swapped_against_the_raw_table():
    rows = list(PROCESSED_ROWS)
    # The two values of the raw row (40 and 60 percent) in the other order.
    rows[4] = (1.5, 310.0, "[11.0, 10.0]", "[0.6, 0.4]", "[1]")
    processed, compounds, raw = make_frames(rows)
    report = data_check(processed, compounds, raw)
    assert report["fractions_differing_from_raw"] == 1
    assert report["fraction_sum_off"] == 0


def test_table_arrays_have_the_expected_dtypes():
    processed, compounds, raw = make_frames()
    table = build_table(processed, compounds, raw)
    assert table.y.dtype == np.float64
    assert table.solvent.dtype == np.int64
    assert len(table) == 5
