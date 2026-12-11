#!/usr/bin/env python
"""Stage B, G3: run the Stage-B regression tests against the OLD code and store the output.

    python experiments/b_g3_old_code.py
    python run.py b-g3

Every Stage-B bug fix has a test that fails on the pre-Stage-B implementation
(ISSUES.md #16). The evidence used to live only in gitignored ``scratch/``; this
script regenerates it on demand and writes it to a committed file:

    results/tables/b_g3_old_code_failures.txt

It runs ``tests/test_agents_stageb.py`` with
:mod:`rlbot.agents.legacy_g3_plugin`, which rebinds the agent classes, the
factory and the episode runner to :mod:`rlbot.agents.legacy` before the tests
import them. The expected outcome is **35 failed, 1 passed** (the one that
passes checks that termination does not bootstrap, which the old code already
got right). The script exits non-zero if the counts change, so the claim in
ISSUES.md cannot silently rot.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.paths import TABLES_DIR, ensure_dirs  # noqa: E402

TARGET = "tests/test_agents_stageb.py"
PLUGIN = "rlbot.agents.legacy_g3_plugin"
OUT = "b_g3_old_code_failures.txt"
EXPECTED_FAILED = 35
EXPECTED_PASSED = 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-check", action="store_true", help="store the output without asserting the counts")
    args = parser.parse_args(argv)
    ensure_dirs()

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    # NOTE: pyproject's addopts already contains -q; a second -q is -qq, which
    # suppresses the final "N failed, M passed" line this script has to parse.
    cmd = [sys.executable, "-m", "pytest", TARGET, "-m", "not slow", "-p", PLUGIN,
           "--timeout=120", "-rf", "--tb=line"]
    print("$ " + " ".join(cmd), flush=True)
    started = time.perf_counter()
    done = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    elapsed = time.perf_counter() - started
    body = done.stdout + ("\n" + done.stderr if done.stderr.strip() else "")
    lines = [line for line in body.splitlines() if line.strip()]
    final = lines[-1] if lines else "(no output)"
    counts = {key: int(value) for value, key in re.findall(r"(\d+) (passed|failed|error|errors)", final)}
    failed = counts.get("failed", 0) + counts.get("error", 0) + counts.get("errors", 0)
    passed = counts.get("passed", 0)

    header = [
        "Stage B, G3: the Stage-B regression tests run against the PRE-STAGE-B code.",
        "",
        f"command : python -m pytest {TARGET} -m 'not slow' -p {PLUGIN} --timeout=120 -rf --tb=line",
        f"produced: python experiments/b_g3_old_code.py   (wall clock {elapsed:.1f} s)",
        f"old code: rlbot/agents/legacy.py (frozen copy of rlbot/agents/tabular.py at 56c6cab)",
        f"result  : {failed} failed, {passed} passed (expected {EXPECTED_FAILED} failed, {EXPECTED_PASSED} passed)",
        "",
        "The single passing test is test_b_runner_does_not_bootstrap_on_termination:",
        "the old code already got the no-bootstrap-on-termination case right.",
        "",
        "=" * 78,
        "",
    ]
    path = TABLES_DIR / OUT
    path.write_text("\n".join(header) + body.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    print(body)
    print(f"wrote {path.relative_to(ROOT)}  ({failed} failed, {passed} passed)")

    if args.no_check:
        return 0
    if failed != EXPECTED_FAILED or passed != EXPECTED_PASSED:
        print(f"MISMATCH: expected {EXPECTED_FAILED} failed / {EXPECTED_PASSED} passed, "
              f"got {failed} / {passed}; update ISSUES.md #16 and the constants in this script")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
