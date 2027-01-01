import json

import numpy as np
import pytest

from mixture_screening.protocol import load_protocol
from mixture_screening.store import write_json


def test_write_json_converts_numpy_and_sorts_keys(tmp_path):
    path = write_json(
        tmp_path / "out" / "a.json",
        {"b": np.float64(0.5), "a": np.arange(3), "c": np.int64(2)},
    )
    text = path.read_text()
    assert json.loads(text) == {"a": [0, 1, 2], "b": 0.5, "c": 2}
    assert text.index('"a"') < text.index('"b"') < text.index('"c"')


def test_write_json_turns_non_finite_numbers_into_null_and_stays_strict(tmp_path):
    payload = {"a": float("nan"), "b": [np.float64("inf"), 1.5], "c": {"d": np.nan}}
    path = write_json(tmp_path / "n.json", payload)

    def refuse(constant):
        raise ValueError(constant)

    assert json.loads(path.read_text(), parse_constant=refuse) == {
        "a": None,
        "b": [None, 1.5],
        "c": {"d": None},
    }


def test_write_json_rejects_values_it_cannot_write(tmp_path):
    with pytest.raises(TypeError):
        write_json(tmp_path / "x.json", {"a": object()})


def test_protocol_holds_the_settings_written_in_the_readme():
    protocol = load_protocol()
    assert protocol["data"]["min_measurements"] == 30
    assert protocol["splits"]["seeds"] == [0, 1, 2]
    assert protocol["splits"]["n_folds"] == 5
    assert protocol["e2"]["budgets"] == [5, 10, 20, 40]
    assert protocol["e2"]["kappa"] == 1.0
    assert protocol["bootstrap"]["replicates"] == 1000
    assert protocol["models"]["deep_sets"]["members"] == 5
    assert protocol["models"]["hgb"]["max_leaf_nodes"] == [15, 63]
    # Mutating the returned copy must not change the next call.
    protocol["e2"]["budgets"].append(99)
    assert load_protocol()["e2"]["budgets"] == [5, 10, 20, 40]
