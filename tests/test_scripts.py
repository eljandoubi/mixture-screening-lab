import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from toy import toy_problem

from mixture_screening.store import write_json, write_npz

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def finished(cache_dir: Path, name: str, record: dict) -> None:
    """The two files that a finished task or fold leaves in the cache."""
    write_npz(cache_dir / f"{name}.npz", test=np.zeros(1))
    write_json(cache_dir / f"{name}.json", record)


def toy_inputs(module, monkeypatch):
    table, compounds = toy_problem()
    monkeypatch.setattr(module, "load_table", lambda data_dir: table)
    monkeypatch.setattr(
        module, "Compounds", SimpleNamespace(from_frame=lambda *args: compounds)
    )


def test_the_e1_runner_runs_a_task_again_when_its_cache_is_incomplete(
    tmp_path, monkeypatch
):
    module = load_script("run_e1")
    toy_inputs(module, monkeypatch)
    cache = tmp_path / "e1"
    cache.mkdir()
    (cache / "random_s0_f0.json").write_text('{"task": "random_s0_f0"')  # killed
    finished(cache, "random_s0_f1", {"task": "random_s0_f1"})
    write_json(cache / "random_s0_f2.json", {"task": "random_s0_f2"})  # no arrays
    ran = []

    def fake_run_task(table, compounds, task, protocol, cache_dir):
        ran.append(task.name)
        record = {"task": task.name, "load_end": 1.0, "peak_rss_mb": 2.0}
        finished(Path(cache_dir), task.name, record)
        return record

    monkeypatch.setattr(module, "run_task", fake_run_task)
    argv = "--cache-dir", str(cache), "--splits", "random", "--seeds", "0"
    monkeypatch.setattr(sys, "argv", ["run_e1.py", *argv, "--max-tasks", "3"])
    module.main()
    assert ran == ["random_s0_f0", "random_s0_f2", "random_s0_f3"]


def test_the_e2_runner_trains_a_fold_again_when_its_cache_is_incomplete(
    tmp_path, monkeypatch
):
    module = load_script("run_e2_base")
    toy_inputs(module, monkeypatch)
    cache = tmp_path / "e2"
    cache.mkdir()
    (cache / "base_f0.json").write_text('{"fold": 0')  # killed during the write
    finished(cache, "base_f1", {"fold": 1})
    write_json(cache / "base_f2.json", {"fold": 2})  # no arrays next to it
    ran = []

    def fake_run_base_fold(table, compounds, protocol, fold, held, cache_dir):
        ran.append(fold)
        record = {
            "fold": fold,
            "epochs": [1],
            "epochs_rank": [2],
            "load_end": 1.0,
            "peak_rss_mb": 2.0,
        }
        finished(Path(cache_dir), f"base_f{fold}", record)
        return record

    monkeypatch.setattr(module, "run_base_fold", fake_run_base_fold)
    argv = ["run_e2_base.py", "--cache-dir", str(cache), "--max-folds", "3"]
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    assert ran == [0, 2, 3]
