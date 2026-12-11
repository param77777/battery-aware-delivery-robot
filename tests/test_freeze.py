"""Freeze command, hashed-set membership, and the eval-seed guard."""

from __future__ import annotations

import json

import pytest

from rlbot.agents.runner import run_learning
from rlbot.freeze import (
    EVAL_SEED_MAX,
    FREEZE_E_NAME,
    FreezeGuardError,
    check_eval_seed,
    freeze_sources,
    hashed_paths,
    sha256_file,
    verify_freeze,
)


def test_hashed_set_includes_preregistration_and_skips_pycache(tmp_path):
    (tmp_path / "rlbot").mkdir()
    (tmp_path / "rlbot" / "a.py").write_bytes(b"abc")
    cache = tmp_path / "rlbot" / "__pycache__"
    cache.mkdir()
    (cache / "a.cpython-313.pyc").write_bytes(b"nope")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "default.yaml").write_bytes(b"x: 1\n")
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "e.py").write_bytes(b"print(1)\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "PREREGISTRATION.md").write_bytes(b"# pre\n")
    (tmp_path / "docs" / "MDP.md").write_bytes(b"not hashed\n")
    rels = [p.relative_to(tmp_path).as_posix() for p in hashed_paths(tmp_path)]
    assert "docs/PREREGISTRATION.md" in rels
    assert "rlbot/a.py" in rels
    assert "configs/default.yaml" in rels
    assert "experiments/e.py" in rels
    assert "docs/MDP.md" not in rels
    assert not any("__pycache__" in r for r in rels)


def test_freeze_json_and_zip_and_manifest(tmp_path):
    (tmp_path / "rlbot").mkdir()
    (tmp_path / "rlbot" / "a.py").write_bytes(b"hello")
    (tmp_path / "configs").mkdir()
    (tmp_path / "experiments").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "PREREGISTRATION.md").write_bytes(b"pre")
    payload = freeze_sources("probe", root=tmp_path)
    freeze_json = tmp_path / "docs" / "FREEZE_probe.json"
    assert freeze_json.is_file()
    data = json.loads(freeze_json.read_text(encoding="utf-8"))
    assert data["manifest_sha256"] == payload["manifest_sha256"]
    assert data["files"]["rlbot/a.py"] == sha256_file(tmp_path / "rlbot" / "a.py")
    assert (tmp_path / "freeze_snapshots").is_dir()
    zips = list((tmp_path / "freeze_snapshots").glob("probe_*.zip"))
    assert len(zips) == 1


def test_guard_refuses_eval_seed_without_freeze_e(tmp_path):
    (tmp_path / "docs").mkdir()
    with pytest.raises(FreezeGuardError, match="missing freeze file"):
        check_eval_seed(0, root=tmp_path)


def test_guard_allows_tuning_seed_without_freeze(tmp_path):
    status = check_eval_seed(100, root=tmp_path)
    assert status.ok


def test_guard_refuses_changed_bytes_allows_new_files(tmp_path):
    (tmp_path / "rlbot").mkdir()
    target = tmp_path / "rlbot" / "a.py"
    target.write_bytes(b"hello")
    (tmp_path / "configs").mkdir()
    (tmp_path / "experiments").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "PREREGISTRATION.md").write_bytes(b"pre")
    freeze_sources(FREEZE_E_NAME, root=tmp_path)
    (tmp_path / "rlbot" / "new_after.py").write_bytes(b"added")
    status = verify_freeze(FREEZE_E_NAME, root=tmp_path)
    assert status.ok
    assert "rlbot/new_after.py" in status.added
    target.write_bytes(b"hellp")
    with pytest.raises(FreezeGuardError, match="changed"):
        check_eval_seed(3, root=tmp_path)


def test_run_learning_eval_seed_refused_without_freeze(monkeypatch, tmp_path):
    (tmp_path / "docs").mkdir()
    monkeypatch.setattr("rlbot.freeze.PROJECT_ROOT", tmp_path)
    with pytest.raises(FreezeGuardError):
        run_learning("qlearn", {"epsilon": 0.0}, "S0", 0, 1, 1)
