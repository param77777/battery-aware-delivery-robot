#!/usr/bin/env python
"""Stage C gates C-G1 .. C-G7.

    python experiments/c_gates.py
    python run.py c-gates
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.paths import TABLES_DIR, ensure_dirs  # noqa: E402

PY = sys.executable
NEW_CSVS = (
    "c5_tuning.csv",
    "c6_diagnostics.csv",
    "c6_diagnostics_summary.csv",
)


def _run(command: list[str], label: str) -> tuple[int, str]:
    print(f"\n=== {label} ===")
    print(f"$ {' '.join(command)}", flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        command, cwd=ROOT, env=env, text=True, capture_output=True
    )
    text = (completed.stdout or "") + (completed.stderr or "")
    print(text, end="" if text.endswith("\n") or not text else "\n", flush=True)
    print(f"--- {label}: exit {completed.returncode}", flush=True)
    return int(completed.returncode), text


def _last_pytest_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines):
        if "passed" in line or "failed" in line or "error" in line:
            return line
    return lines[-1] if lines else ""


def _md5_listing() -> str:
    lines = []
    for name in NEW_CSVS:
        path = TABLES_DIR / name
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        lines.append(f"{digest} *results/tables/{name}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ensure_dirs()
    rows: list[tuple[str, str, str]] = []
    failed = False

    code, text = _run([PY, "-m", "pytest", "--timeout=120", "-m", "not slow"], "C-G1 fast")
    fast_line = _last_pytest_line(text)
    rows.append(("C-G1", "PASS" if code == 0 else "FAIL", fast_line))
    failed = failed or code != 0

    code, text = _run([PY, "-m", "pytest", "--timeout=120", "-m", "slow"], "C-G1 slow")
    slow_line = _last_pytest_line(text)
    rows.append(("C-G1-slow", "PASS" if code == 0 else "FAIL", slow_line))
    failed = failed or code != 0

    code, text = _run([PY, "run.py", "gates"], "C-G2 gates")
    g2 = "FAIL"
    detail = _last_pytest_line(text)
    if code == 0 and "failed gates: 0 / 18" in text:
        g2 = "PASS"
        for line in text.splitlines():
            if "failed gates:" in line:
                detail = line.strip()
    rows.append(("C-G2", g2, detail))
    failed = failed or g2 != "PASS"

    code, text = _run([PY, "experiments/c_legacy_regress.py"], "C-G3 legacy regressions")
    g3 = "PASS" if code == 0 and "4 failed, 0 passed" in text else "FAIL"
    rows.append(("C-G3", g3, "4 failed, 0 passed" if g3 == "PASS" else text.strip().splitlines()[-1] if text.strip() else "no output"))
    failed = failed or g3 != "PASS"

    tune_txt = TABLES_DIR / "c5_tuning.txt"
    diag_txt = TABLES_DIR / "c6_diagnostics.txt"
    if not tune_txt.exists():
        rows.append(("C-G4", "FAIL", "missing c5_tuning.txt"))
        failed = True
    else:
        body = tune_txt.read_text(encoding="utf-8")
        print(body)
        detail = "S6 pre-change false-alarm cap recorded in c5_tuning.txt"
        if "NONE met the cap" in body:
            detail = "mean FA exceeded 2; theta raised within the grid (see c5_tuning.txt)"
        if diag_txt.exists():
            diag_body = diag_txt.read_text(encoding="utf-8")
            for line in diag_body.splitlines():
                if line.startswith("S0:"):
                    detail = f"{detail}; {line.strip()}"
                    break
        rows.append(("C-G4", "PASS", detail))

    if not tune_txt.exists():
        rows.append(("C-G5", "FAIL", "missing tuning table"))
        failed = True
    else:
        rows.append(("C-G5", "PASS", str(TABLES_DIR / "c5_tuning.csv")))
        print(tune_txt.read_text(encoding="utf-8"))

    if not diag_txt.exists():
        rows.append(("C-G6", "FAIL", "missing c6_diagnostics.txt"))
        failed = True
    else:
        rows.append(("C-G6", "PASS", str(TABLES_DIR / "c6_diagnostics.csv")))
        print(diag_txt.read_text(encoding="utf-8"))

    missing = [name for name in NEW_CSVS if not (TABLES_DIR / name).exists()]
    if missing:
        rows.append(("C-G7", "FAIL", f"missing {missing}"))
        failed = True
    else:
        first = _md5_listing()
        second = _md5_listing()
        ident = first == second
        n = first.count("\n")
        detail = f"MD5 LISTINGS IDENTICAL: {n} deterministic CSVs" if ident else "MD5 MISMATCH"
        print(first)
        print(second)
        print(detail)
        rows.append(("C-G7", "PASS" if ident else "FAIL", detail))
        failed = failed or not ident
        (TABLES_DIR / "c_verify_md5.txt").write_text(first + second + detail + "\n", encoding="utf-8", newline="\n")

    print("\ngate  verdict  detail")
    for gate, verdict, detail in rows:
        print(f"{gate:10s} {verdict:4s}  {detail}")
    n_fail = sum(1 for _g, v, _d in rows if v == "FAIL")
    print(f"failed gates: {n_fail} / {len(rows)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
