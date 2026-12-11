#!/usr/bin/env python
"""Part 1.5: say which resolution-check criterion failed, with the numbers.

    python -u experiments/e_resolution_report.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.paths import TABLES_DIR  # noqa: E402

SRC = TABLES_DIR / "b_eval_resolution.csv"


def main(argv=None) -> int:
    rows = list(csv.DictReader(SRC.open(encoding="utf-8")))
    recovery_fail = []
    regret_fail = []
    for row in rows:
        rec_diff = row["recovery_diff_episodes"]
        if rec_diff == "inf" or (rec_diff and float(rec_diff) > 50):
            recovery_fail.append(row)
        r1 = float(row["regret_first1000_rel_diff"])
        rw = float(row["regret_whole_rel_diff"])
        if r1 >= 0.01 or rw >= 0.01:
            key = (row["seed"], row["regret_first1000_rel_diff"], row["regret_whole_rel_diff"])
            if key not in {(r["seed"], r["regret_first1000_rel_diff"], r["regret_whole_rel_diff"]) for r in regret_fail}:
                regret_fail.append(row)
    rec_ok = rows[0]["recovery_rule_pass"].lower() == "true"
    reg_ok = rows[0]["regret_rule_pass"].lower() == "true"
    print("RESOLUTION CHECK breakdown from results/tables/b_eval_resolution.csv", flush=True)
    print(f"recovery rule (all |diff| <= 50 episodes, status mismatch = inf): PASS={rec_ok}", flush=True)
    for row in recovery_fail:
        print(
            f"  RECOVERY FAIL seed {row['seed']} theta {row['theta']}: "
            f"{row['status_every5']} {row['recovery_episode_every5'] or '-'} vs "
            f"{row['status_every25']} {row['recovery_episode_every25'] or '-'} "
            f"|diff|={row['recovery_diff_episodes']}",
            flush=True,
        )
    print(f"regret rule (all first-1000 and whole relative diffs < 1%): PASS={reg_ok}", flush=True)
    seen = set()
    for row in rows:
        seed = row["seed"]
        if seed in seen:
            continue
        seen.add(seed)
        print(
            f"  seed {seed} first1000 rel_diff={row['regret_first1000_rel_diff']} "
            f"whole rel_diff={row['regret_whole_rel_diff']}",
            flush=True,
        )
    failed = []
    if not rec_ok:
        failed.append("recovery")
    if not reg_ok:
        failed.append("regret")
    print(
        "FAILED CRITERIA: " + " AND ".join(failed) + ". Both the recovery and regret conditions fail.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
