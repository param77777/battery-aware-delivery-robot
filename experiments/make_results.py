#!/usr/bin/env python
"""Write docs/RESULTS.md from final-stage CSVs only. No hand-typed metrics."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.paths import TABLES_DIR  # noqa: E402

OUT = ROOT / "docs" / "RESULTS.md"
REQUIRED = (
    "final_h1.csv",
    "final_h2.csv",
    "final_h3.csv",
    "final_e2.csv",
    "final_e2_pairwise.csv",
    "final_e3.csv",
    "final_e4.csv",
    "final_e4_tests.csv",
    "final_e5.csv",
    "final_co1.csv",
)


def read_csv(name: str) -> list[dict]:
    path = TABLES_DIR / name
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def md_table(rows: list[dict], columns: list[str] | None = None) -> str:
    if not rows:
        return "_empty_\n"
    columns = columns or list(rows[0].keys())
    head = "| " + " | ".join(columns) + " |"
    bar = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(str(row.get(col, "")) for col in columns) + " |"
        for row in rows
    ]
    return "\n".join([head, bar, *body]) + "\n"


def co1_paragraph(rows: list[dict]) -> str:
    rl = ("qlearn", "dyna", "dynaplus", "stdyna")
    sentences = []
    for scenario in ("S1", "S2", "S3", "S4"):
        replan = float(next(row["rho"] for row in rows if row["scenario"] == scenario and row["method"] == "astar_replan"))
        higher = []
        not_higher = []
        for method in rl:
            rho = float(next(row["rho"] for row in rows if row["scenario"] == scenario and row["method"] == method))
            text = f"{method} {rho:.6f}"
            if replan > rho:
                higher.append(text)
            else:
                not_higher.append(text)
        sentences.append(
            f"{scenario}: A*-replan rho {replan:.6f} is higher than "
            f"{', '.join(higher) if higher else 'none'} and is not higher than "
            f"{', '.join(not_higher) if not_higher else 'none'}."
        )
    return " ".join(sentences)


def e2_update_sentence(rows: list[dict]) -> str:
    dyna = next(row for row in rows if row["algo"] == "dyna")
    others = [row for row in rows if row["algo"] != "dyna"]
    plan = float(dyna["planning_per_real"])
    other = float(others[0]["planning_per_real"])
    return (
        f"CSV planning_per_real for Dyna-Q is {dyna['planning_per_real']} "
        f"(std {dyna['std_planning_per_real']}). The other algorithms are "
        + ", ".join(f"{row['algo']} {row['planning_per_real']}" for row in others)
        + f". Adding the one real learning update gives Dyna-Q {plan + 1:.6f} updates "
        f"per real step and the others {other + 1:.6f}."
    )


def alert_sentence(rows: list[dict]) -> str:
    bits = []
    for scenario in ("S2", "S3"):
        row = next(item for item in rows if item["scenario"] == scenario and item["algo"] == "stdyna")
        bits.append(
            f"{scenario} n_alerts_mean {row['n_alerts_mean']} n_alerts_max {row['n_alerts_max']}"
        )
    return "E4 ST-Dyna alert counts: " + "; ".join(bits) + "."


def main() -> int:
    missing = [name for name in REQUIRED if not (TABLES_DIR / name).is_file()]
    if missing:
        print("missing " + ", ".join(missing))
        return 1
    h1 = read_csv("final_h1.csv")
    h2 = read_csv("final_h2.csv")
    h3 = read_csv("final_h3.csv")
    e2 = read_csv("final_e2.csv")
    e2_pairs = read_csv("final_e2_pairwise.csv")
    e3 = read_csv("final_e3.csv")
    e4 = read_csv("final_e4.csv")
    e4_tests = read_csv("final_e4_tests.csv")
    e5 = read_csv("final_e5.csv")
    co1 = read_csv("final_co1.csv")
    overall_h1 = next(row["scenario_verdict"] for row in h1 if row["scenario"] == "OVERALL")
    overall_h2 = next(row["metric_verdict"] for row in h2 if row["metric"] == "OVERALL")
    overall_h3 = next(row["window_verdict"] for row in h3 if row["metric"] == "OVERALL")
    lines = [
        "# Results",
        "",
        "Every number below is copied from a CSV under `results/tables/`. Seeds are 0-9.",
        "",
        "## Hypotheses",
        "",
        f"H1 verdict: **{overall_h1}**.",
        "",
        md_table(h1),
        f"H2 verdict: **{overall_h2}**.",
        "",
        md_table(h2),
        f"H3 verdict: **{overall_h3}**.",
        "",
        md_table(h3),
        "## E2 (CO3, CO4)",
        "",
        "Untuned shared base: alpha 0.1, fixed epsilon 0.1, Q0 0, Dyna n_planning 20. S0, 10,000 episodes, exact rho every 100.",
        "",
        e2_update_sentence(e2),
        "",
        md_table(e2),
        "Pairwise paired Wilcoxon on rho at episode 10000, Holm across the pairs.",
        "",
        md_table(e2_pairs),
        "CO coverage: E2 is the stationary comparison of MC, SARSA, Q-learning, n-step SARSA and Dyna-Q (CO3, CO4).",
        "",
        "## E3-lite (CO5)",
        "",
        "Base learner Dyna-Q on S0. Only the exploration mechanism changes. `visit_frac` is `eval_visit_frac` (visited env state-action counts over `n_q_values`).",
        "",
        md_table(e3),
        "CO coverage: E3-lite plus the existing E1 bandit table `results/tables/e1_summary.csv` is the CO5 exploration evidence.",
        "",
        "## E4 (CO4, CO5)",
        "",
        "Change at episode 5000. Primary metric is mean(1-rho) over the first 1000 post-change evaluations. S3 is reported and is not part of H1. Holm for ST-Dyna versus Dyna-Q and versus Dyna-Q+ is across S1, S2 and S4 only.",
        "",
        md_table(e4),
        md_table(e4_tests),
        "CO coverage: E4 is the adaptation comparison (CO4, CO5).",
        "",
        "## E5 (CO5)",
        "",
        "S0, Dyna-Q and ST-Dyna. Alerts are the post-warmup count stored as `n_alerts`.",
        "",
        md_table(e5),
        "CO coverage: E5 is the no-change control (CO5).",
        "",
        "## Part 6, RL versus non-RL (CO1)",
        "",
        "RL columns are the median exact rho at episode 10000 across seeds 0-9. Baseline columns are exact policies from `e8_baselines_exact.csv`, not learning checkpoints. `imitation_unrestricted` is the imitation tree.",
        "",
        md_table(co1),
        co1_paragraph(co1),
        "",
        "CO coverage: Part 6 places the learned policies next to A*-static, A*-replan, the imitation tree and battery-blind (CO1).",
        "",
        "## Honest limitations",
        "",
        "Results use 10 seeds. E2 and E3 baselines are untuned. ST-Dyna and Dyna-Q+ were tuned on S6 only (S6 comparisons are optimistic; the evaluation-seed results are the fair test). ST-Dyna did not detect S2 or S3, so there it behaves as Dyna-Q. "
        + alert_sentence(e4)
        + " The locality claim is not supported (the earlier test was flawed and not re-done). No ablations, domain randomisation, curriculum or UCB-style selection were run. The analysis plan was written before the final runs but was not hash-frozen. Hardware code is untested on a board.",
        "",
    ]
    if (TABLES_DIR / "final_hardware_check.csv").is_file():
        hw = read_csv("final_hardware_check.csv")
        lines.extend(["## Hardware check", "", md_table(hw)])
    OUT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
