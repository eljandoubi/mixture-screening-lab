import json
from fnmatch import fnmatch

import numpy as np
import pytest

from mixture_screening.protocol import load_protocol
from mixture_screening.store import (
    read_json,
    read_record,
    temporary_name,
    write_json,
    write_npz,
)


def test_write_json_converts_numpy_and_sorts_keys(tmp_path):
    path = write_json(
        tmp_path / "out" / "a.json",
        {"b": np.float64(0.5), "a": np.arange(3), "c": np.int64(2)},
    )
    text = path.read_text()
    assert json.loads(text) == {"a": [0, 1, 2], "b": 0.5, "c": 2}
    assert text.index('"a"') < text.index('"b"') < text.index('"c"')
    assert [p.name for p in path.parent.iterdir()] == ["a.json"]


def test_write_npz_writes_the_arrays_and_keeps_the_folder_clean(tmp_path):
    path = write_npz(tmp_path / "x.npz", a=np.arange(3), b=np.zeros(2))
    with np.load(path) as saved:
        assert saved["a"].tolist() == [0, 1, 2]
        assert saved["b"].tolist() == [0.0, 0.0]
    assert [p.name for p in tmp_path.iterdir()] == ["x.npz"]


def test_read_json_refuses_a_file_that_was_cut_short(tmp_path):
    assert read_json(write_json(tmp_path / "a.json", {"a": 1})) == {"a": 1}
    cut = tmp_path / "b.json"
    cut.write_text('{"task": "random_s0_f0"')  # killed during the write
    assert read_json(cut) is None
    assert read_json(tmp_path / "gone.json") is None


def test_a_record_counts_as_finished_only_with_its_arrays(tmp_path):
    record, arrays = tmp_path / "a.json", tmp_path / "a.npz"
    write_json(record, {"a": 1})
    assert read_record(record, arrays) is None
    write_npz(arrays, b=np.arange(2))
    assert read_record(record, arrays) == {"a": 1}
    record.write_text('{"a": 1')  # killed during the write
    assert read_record(record, arrays) is None
    assert read_record(tmp_path / "gone.json", arrays) is None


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
    assert list(tmp_path.iterdir()) == []


def test_a_temporary_name_is_outside_the_globs_that_read_a_cache(tmp_path):
    # The analysis reads cache_dir/*.json and cache_dir/base_f*.json, so a file
    # that a kill leaves behind must match neither.
    for name in ("random_s0_f0.json", "base_f0.json", "e2_base.npz"):
        temporary = temporary_name(tmp_path / name)
        assert temporary.parent == tmp_path
        assert temporary.name.endswith(".part")
        assert not fnmatch(temporary.name, "*.json")
        assert not fnmatch(temporary.name, "base_f*.json")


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
