"""Source freeze without git: SHA-256 of raw bytes, snapshot zip, eval-seed guard.

Hashed set: every file under ``rlbot/``, ``configs/`` and ``experiments/``
(skipping ``__pycache__``) plus ``docs/PREREGISTRATION.md``. The snapshot zip
and ``docs/FREEZE_*.json`` live outside that set.

A run whose seed is in 0..29 is refused unless ``docs/FREEZE_e.json`` still
matches those files. New files after the freeze are allowed and logged; changed
or deleted frozen files are not, unless ``--allow-modified`` is set.
"""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from rlbot.paths import PROJECT_ROOT

__all__ = [
    "EVAL_SEED_MAX",
    "FREEZE_E_NAME",
    "FreezeGuardError",
    "FreezeStatus",
    "MODIFIED_STAMP",
    "check_eval_seed",
    "freeze_sources",
    "hashed_paths",
    "live_manifest_sha256",
    "load_freeze",
    "manifest_sha256",
    "sha256_file",
    "verify_freeze",
]

HASHED_DIRS = ("rlbot", "configs", "experiments")
HASHED_FILES = ("docs/PREREGISTRATION.md",)
FREEZE_E_NAME = "e"
EVAL_SEED_MAX = 29
MODIFIED_STAMP = "MODIFIED SINCE PREREGISTRATION"
SKIP_DIR_NAMES = {"__pycache__", ".git"}


class FreezeGuardError(RuntimeError):
    """Raised when an evaluation-seed run is refused by the freeze guard."""


@dataclass
class FreezeStatus:
    ok: bool
    freeze_path: Path
    timestamp: str = ""
    manifest_sha256: str = ""
    cfg_fingerprint: str = ""
    changed: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    missing_freeze: bool = False
    allow_modified: bool = False
    issues_ok: bool = True
    message: str = ""


def _root(root: Path | None) -> Path:
    return Path(root) if root is not None else PROJECT_ROOT


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def hashed_paths(root: Path | None = None) -> list[Path]:
    """Source files whose raw bytes enter the freeze, in posix-path order."""
    base = _root(root)
    found: list[Path] = []
    for dirname in HASHED_DIRS:
        directory = base / dirname
        if not directory.is_dir():
            continue
        for path in directory.rglob("*"):
            if not path.is_file():
                continue
            if any(part in SKIP_DIR_NAMES for part in path.relative_to(base).parts):
                continue
            found.append(path)
    for rel in HASHED_FILES:
        path = base / rel
        if path.is_file():
            found.append(path)
    found = list({path.resolve(): path for path in found}.values())
    found.sort(key=lambda path: path.relative_to(base).as_posix())
    return found


def file_hashes(root: Path | None = None) -> dict[str, str]:
    base = _root(root)
    return {
        path.relative_to(base).as_posix(): sha256_file(path)
        for path in hashed_paths(base)
    }


def manifest_lines(files: Mapping[str, str]) -> list[str]:
    return [f"{path}:{files[path]}" for path in sorted(files)]


def manifest_sha256(files: Mapping[str, str]) -> str:
    blob = "\n".join(manifest_lines(files)) + ("\n" if files else "")
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def live_manifest_sha256(root: Path | None = None) -> str:
    """SHA-256 of the current hashed source set (cached per process)."""
    global _LIVE_MANIFEST
    key = str(_root(root).resolve())
    cached = _LIVE_MANIFEST.get(key)
    if cached is None:
        cached = manifest_sha256(file_hashes(_root(root)))
        _LIVE_MANIFEST[key] = cached
    return cached


_LIVE_MANIFEST: dict[str, str] = {}


def freeze_path(name: str, root: Path | None = None) -> Path:
    return _root(root) / "docs" / f"FREEZE_{name}.json"


def load_freeze(name: str = FREEZE_E_NAME, root: Path | None = None) -> dict[str, Any]:
    path = freeze_path(name, root)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def verify_freeze(name: str = FREEZE_E_NAME, root: Path | None = None) -> FreezeStatus:
    base = _root(root)
    path = freeze_path(name, base)
    if not path.is_file():
        return FreezeStatus(ok=False, freeze_path=path, missing_freeze=True,
                            message=f"missing freeze file {path.relative_to(base).as_posix()}")
    data = json.loads(path.read_text(encoding="utf-8"))
    recorded = {str(k): str(v) for k, v in dict(data.get("files", {})).items()}
    current = file_hashes(base)
    changed = [p for p in sorted(recorded) if p in current and current[p] != recorded[p]]
    deleted = [p for p in sorted(recorded) if p not in current]
    added = [p for p in sorted(current) if p not in recorded]
    ok = not changed and not deleted
    return FreezeStatus(
        ok=ok,
        freeze_path=path,
        timestamp=str(data.get("timestamp", "")),
        manifest_sha256=str(data.get("manifest_sha256", "")),
        cfg_fingerprint=str(data.get("cfg_fingerprint", "")),
        changed=changed,
        deleted=deleted,
        added=added,
        message="ok" if ok else "frozen files changed or deleted",
    )


def _issues_lists_changes(changed: Iterable[str], root: Path) -> bool:
    issues = root / "ISSUES.md"
    if not issues.is_file():
        return False
    text = issues.read_text(encoding="utf-8")
    if MODIFIED_STAMP not in text:
        return False
    return all(item in text for item in changed)


def check_eval_seed(
    seed: int,
    *,
    allow_modified: bool = False,
    root: Path | None = None,
    name: str = FREEZE_E_NAME,
) -> FreezeStatus:
    """Refuse seeds 0..29 unless freeze ``e`` is intact (or explicitly overridden)."""
    seed = int(seed)
    if seed < 0 or seed > EVAL_SEED_MAX:
        return FreezeStatus(ok=True, freeze_path=freeze_path(name, root), message="tuning/other seed")
    base = _root(root)
    status = verify_freeze(name, base)
    status.allow_modified = bool(allow_modified)
    if status.missing_freeze:
        raise FreezeGuardError(
            f"seed {seed} is an evaluation seed (0-{EVAL_SEED_MAX}); "
            f"{status.message}. Run: python run.py freeze --name {name}"
        )
    if status.added:
        print("added after freeze:", flush=True)
        for path in status.added:
            print(f"  added after freeze: {path}", flush=True)
    if status.ok:
        return status
    if allow_modified:
        listed = _issues_lists_changes(status.changed + status.deleted, base)
        status.issues_ok = listed
        if not listed:
            raise FreezeGuardError(
                f"seed {seed}: {MODIFIED_STAMP} requires an ISSUES.md entry listing "
                f"changed/deleted files: {status.changed + status.deleted}"
            )
        print(MODIFIED_STAMP, flush=True)
        print(f"changed: {status.changed}", flush=True)
        print(f"deleted: {status.deleted}", flush=True)
        status.ok = True
        status.message = MODIFIED_STAMP
        return status
    raise FreezeGuardError(
        f"seed {seed} refused: freeze {name} mismatch. "
        f"changed={status.changed} deleted={status.deleted}. "
        f"New files are allowed; changed or deleted frozen files are not. "
        f"Re-saving a frozen file in an editor can change its bytes (line endings, "
        f"trailing newline) and trip this guard; that is a real signal, not a bug. "
        f"Pass --allow-modified only with an ISSUES.md entry."
    )


def freeze_sources(name: str, *, root: Path | None = None) -> dict[str, Any]:
    """Hash the source set, write ``docs/FREEZE_<name>.json`` and a zip snapshot."""
    from rlbot.config import load_config

    base = _root(root)
    files = file_hashes(base)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cfg_fp = load_config().fingerprint()
    man = manifest_sha256(files)
    payload = {
        "name": str(name),
        "timestamp": timestamp,
        "files": files,
        "cfg_fingerprint": cfg_fp,
        "manifest_sha256": man,
        "n_files": len(files),
    }
    dest = freeze_path(name, base)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    snap_dir = base / "freeze_snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    stamp = timestamp.replace(":", "").replace("-", "")
    zip_path = snap_dir / f"{name}_{stamp}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for rel in sorted(files):
            archive.write(base / rel, arcname=rel)
    print(f"manifest_sha256 {man}", flush=True)
    print(f"timestamp {timestamp}", flush=True)
    print(f"zip {zip_path}", flush=True)
    print(f"freeze {dest.relative_to(base).as_posix()} n_files={len(files)}", flush=True)
    return {**payload, "zip": str(zip_path), "freeze_json": str(dest)}
