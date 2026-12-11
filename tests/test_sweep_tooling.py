"""Focused tests for resumable sweep and verification tooling."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from rlbot.agents import sweep
from experiments import verify_stageb


def test_default_workers_leaves_one_cpu_free(monkeypatch):
    monkeypatch.setattr(sweep.os, "cpu_count", lambda: 16)
    assert sweep.resolve_workers(None) == 15
    monkeypatch.setattr(sweep.os, "cpu_count", lambda: 1)
    assert sweep.resolve_workers(None) == 1


def test_run_jobs_prints_one_progress_line_per_completed_run(capsys):
    def square(value: int) -> int:
        return value * value

    results, remains = sweep.run_jobs(
        square, [1, 2, 3], workers=1, label="probe"
    )
    assert results == [1, 4, 9]
    assert remains is False
    output = capsys.readouterr().out
    assert output.count("[   1/3]") == 1
    assert output.count("[   2/3]") == 1
    assert output.count("[   3/3]") == 1


def test_chunk_runs_only_requested_missing_jobs(tmp_path: Path):
    done = tmp_path / "2.done"

    def is_done(value: int) -> bool:
        return (tmp_path / f"{value}.done").exists()

    done.write_text("done", encoding="utf-8")
    results, remains = sweep.run_jobs(
        lambda value: value,
        [1, 2, 3, 4],
        workers=1,
        chunk=2,
        is_done=is_done,
        progress=False,
    )
    assert results == [1, 3]
    assert remains is True


def test_verify_md5_excludes_timing_csvs(tmp_path: Path, monkeypatch):
    tables = tmp_path / "tables"
    tables.mkdir()
    (tables / "deterministic.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (tables / "experiment_timing.csv").write_text("seconds\n1.2\n", encoding="utf-8")
    monkeypatch.setattr(verify_stageb, "TABLES", tables)
    monkeypatch.setattr(verify_stageb, "ROOT", tmp_path)
    paths = verify_stageb.deterministic_csvs()
    assert [path.name for path in paths] == ["deterministic.csv"]
    listing = verify_stageb.md5_listing(paths)
    assert "*tables/deterministic.csv" in listing
    assert "timing" not in listing


def test_verify_has_the_required_ordered_chunks():
    assert verify_stageb.STEPS == (
        "fast",
        "slow",
        "gates",
        "md5-1",
        "md5-2",
        "diff",
    )


def test_gate_script_imports_local_test_helpers_when_launched_by_path():
    """Regression: a site-package named tests must not shadow this repository."""
    root = Path(__file__).resolve().parents[1]
    probe = (
        "import runpy; "
        "runpy.run_path(r'experiments/gates_phase2.py', run_name='gate_import_probe')"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
