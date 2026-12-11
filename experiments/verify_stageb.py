#!/usr/bin/env python
"""Ordered Stage-B verification with resumable PowerShell-friendly chunks.

    python run.py verify
    python run.py verify --chunk fast
    python run.py verify --chunk slow
    python run.py verify --chunk gates
    python run.py verify --chunk md5-1
    python run.py verify --chunk md5-2
    python run.py verify --chunk diff

The full order is fast tests, slow tests, Phase-2 gates, two independent
generator+md5 passes, then a byte-for-byte diff of the listings. Every pytest
command includes ``--timeout=120``. Long-running environments can execute one
``--chunk`` command at a time; each appends raw stdout/stderr to
``results/verify_log.txt``. The ``fast`` chunk starts a new log.

Each md5 pass reruns the cheap deterministic generators:

* ``python run.py dp``
* cached ``python run.py b-feasibility``
* ``python run.py b-evalres``
* ``python run.py b-compute``
* cached ``python run.py b-mc-sanity``

It then hashes every CSV under ``results/tables`` except files whose names
contain ``timing``. Timing CSVs are deliberately non-deterministic.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
LOG = RESULTS / "verify_log.txt"
MD5_FILES = {
    "md5-1": RESULTS / "verify_md5_run1.txt",
    "md5-2": RESULTS / "verify_md5_run2.txt",
}
STEPS = ("fast", "slow", "gates", "md5-1", "md5-2", "diff")


def deterministic_csvs() -> list[Path]:
    """All committed/generated deterministic CSVs, in stable path order."""
    return sorted(
        (
            path
            for path in TABLES.rglob("*.csv")
            if "timing" not in path.name.lower()
        ),
        key=lambda path: path.relative_to(ROOT).as_posix(),
    )


def md5_listing(paths: Iterable[Path]) -> str:
    lines: list[str] = []
    for path in paths:
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        lines.append(f"{digest} *{path.relative_to(ROOT).as_posix()}")
    return "\n".join(lines) + "\n"


def _write_log(text: str, *, mode: str = "a") -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open(mode, encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()


def _run(command: list[str], label: str) -> int:
    header = f"\n=== {label} ===\n$ {' '.join(command)}\n"
    print(header, end="", flush=True)
    _write_log(header)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        _write_log(line)
    code = int(process.wait())
    footer = f"--- {label}: exit {code}\n"
    print(footer, end="", flush=True)
    _write_log(footer)
    return code


def _generators_and_md5(which: str) -> int:
    commands = [
        ([sys.executable, "run.py", "dp"], "deterministic generator: dp"),
        (
            [sys.executable, "run.py", "b-feasibility"],
            "deterministic generator: cached feasibility aggregation",
        ),
        (
            [sys.executable, "run.py", "b-evalres"],
            "deterministic generator: eval resolution",
        ),
        (
            [sys.executable, "run.py", "b-compute"],
            "deterministic generator: compute plan",
        ),
        (
            [sys.executable, "run.py", "b-mc-sanity"],
            "deterministic generator: cached MC sanity aggregation",
        ),
    ]
    for command, label in commands:
        if _run(command, label) != 0:
            return 1
    listing = md5_listing(deterministic_csvs())
    MD5_FILES[which].write_text(listing, encoding="utf-8", newline="\n")
    block = f"\n=== {which} deterministic CSV listing ===\n{listing}"
    print(block, end="", flush=True)
    _write_log(block)
    return 0


def _diff_listings() -> int:
    left_path = MD5_FILES["md5-1"]
    right_path = MD5_FILES["md5-2"]
    if not left_path.exists() or not right_path.exists():
        message = (
            f"missing listing(s): {left_path.relative_to(ROOT)}, "
            f"{right_path.relative_to(ROOT)}\n"
        )
        print(message, end="")
        _write_log(message)
        return 1
    left = left_path.read_text(encoding="utf-8").splitlines(keepends=True)
    right = right_path.read_text(encoding="utf-8").splitlines(keepends=True)
    differences = list(
        difflib.unified_diff(
            left,
            right,
            fromfile=left_path.name,
            tofile=right_path.name,
        )
    )
    if differences:
        text = "".join(differences)
        print(text, end="", flush=True)
        _write_log(text)
        return 1
    final = f"MD5 LISTINGS IDENTICAL: {len(left)} deterministic CSVs\n"
    print(final, end="", flush=True)
    _write_log(final)
    return 0


def _step(name: str) -> int:
    if name == "fast":
        return _run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--timeout=120",
                "-m",
                "not slow",
            ],
            "fast suite",
        )
    if name == "slow":
        return _run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--timeout=120",
                "-m",
                "slow",
            ],
            "slow suite",
        )
    if name == "gates":
        return _run([sys.executable, "run.py", "gates"], "Phase-2 gates")
    if name in MD5_FILES:
        return _generators_and_md5(name)
    if name == "diff":
        return _diff_listings()
    raise ValueError(name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--chunk",
        choices=STEPS,
        default=None,
        help="run one resumable verification part instead of the full sequence",
    )
    args = parser.parse_args(argv)
    selected = [args.chunk] if args.chunk else list(STEPS)
    if selected[0] == "fast":
        LOG.parent.mkdir(parents=True, exist_ok=True)
        LOG.write_text(
            "Stage B verification log (raw subprocess output)\n",
            encoding="utf-8",
            newline="\n",
        )
    for name in selected:
        marker = f"\n##### VERIFY STEP: {name} #####\n"
        print(marker, end="", flush=True)
        _write_log(marker)
        if _step(name) != 0:
            message = f"VERIFY STOPPED: {name} failed\n"
            print(message, end="", flush=True)
            _write_log(message)
            return 1
    message = (
        "VERIFY COMPLETE: all six ordered parts finished\n"
        if args.chunk is None
        else f"VERIFY CHUNK COMPLETE: {args.chunk}\n"
    )
    print(message, end="", flush=True)
    _write_log(message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
