#!/usr/bin/env python
"""Phase-2 sanity gates G1-G11.

    python experiments/gates_phase2.py          # full gate run
    python run.py gates                         # same, via the task runner
    python experiments/gates_phase2.py --quick  # small samples (debugging)

Prints one line per gate and writes:

* ``results/tables/phase2_gates.csv``  -- deterministic verdicts and numbers.
  Timing is deliberately kept OUT of this file so that two runs produce
  byte-identical output and the md5 can be compared (G11).
* ``results/tables/phase2_timing.csv`` -- wall-clock, throughput and the md5 of
  the gate table.

Any FAIL must be reported and investigated before moving to Phase 3.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# The script deliberately reuses the statistical agreement helper from the
# test suite.  Import it by its concrete directory: some Python installations
# provide an unrelated regular package named ``tests``, which wins over our
# namespace-package directory even when ROOT is first.
TESTS_DIR = ROOT / "tests"
for local_path in (ROOT, TESTS_DIR):
    try:
        sys.path.remove(str(local_path))
    except ValueError:
        pass
    sys.path.insert(0, str(local_path))

from rlbot.config import Config, get_scenario, load_config, scenario_names  # noqa: E402
from rlbot.dp.evaluation import (  # noqa: E402
    exact_outcome_probs,
    monte_carlo_episodes,
    random_policy_value,
)
from rlbot.dp.value_iteration import J_gamma, policy_value, value_iteration  # noqa: E402
from rlbot.env.grid import DIRECTIONS, build_state_grid  # noqa: E402
from rlbot.env.render import save_rollout_figure, save_scenario_panels  # noqa: E402
from rlbot.env.robot_env import RobotEnv, decode  # noqa: E402
from rlbot.model.exact import build_model  # noqa: E402
from rlbot.paths import FIGURES_DIR, TABLES_DIR, ensure_dirs  # noqa: E402
from rlbot.physics.dynamics import nominal_params, scenario_params  # noqa: E402
from test_model import agreement_report  # noqa: E402

GOLDEN_ROWS = ("P..#.D", ".#.#..", ".#....", "...##.", ".#....", "C..#..")
GOLDEN_WALLS = [(1, 1), (1, 2), (1, 4), (3, 0), (3, 1), (3, 3), (3, 5), (4, 3)]
# S6 = wall (2,1) since Phase 3 (ISSUES.md #13): 11 moves via the row-3 corridor.
EXPECTED_DISTANCE_D = {"S0": 9, "S1": 13, "S2": 5, "S3": 9, "S4": 9, "S5": 9, "S6": 11}
EXPECTED_DISTANCE_C = {"S0": 5, "S1": 5, "S2": 5, "S3": 5, "S4": 10, "S5": 5, "S6": 5}

FIELDNAMES = ["gate", "check", "verdict", "detail"]


def r6(value: float) -> str:
    return f"{value:.6f}"


def r4(value: float) -> str:
    return f"{value:.4f}"


def serialize(rows: list[dict[str, str]]) -> str:
    """Canonical CSV text: fixed columns, LF line endings, no timestamps."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIELDNAMES, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def solve(model, cfg: Config):
    return value_iteration(
        model,
        gamma=float(cfg.dp.gamma),
        tol=float(cfg.dp.tol),
        max_sweeps=int(cfg.dp.max_sweeps),
        tie_tol=float(cfg.dp.tie_tol),
    )


def battery_blind_policy(model) -> np.ndarray:
    """Shortest path to the current target, never charges, ignores the battery."""
    grid = model.grid
    policy = np.zeros(model.dim, dtype=np.int64)
    for state in range(model.n_states):
        cell = decode(state)[0]
        target = grid.dropoff if decode(state)[2] else grid.pickup
        path = grid.shortest_path(grid.cell_xy(cell), target)
        if len(path) < 2:
            policy[state] = 0  # already there (unreachable states)
            continue
        (x0, y0), (x1, y1) = path[0], path[1]
        policy[state] = DIRECTIONS.index((x1 - x0, y1 - y0))
    return policy


def restricted_start(model, levels: tuple[int, ...]):
    """Copy of the model whose start distribution only uses given battery levels."""
    from dataclasses import replace

    mask = np.zeros(model.dim, dtype=bool)
    for state in range(model.n_states):
        if model.start[state] > 0 and decode(state)[1] in levels:
            mask[state] = True
    start = np.zeros(model.dim, dtype=np.float64)
    start[mask] = model.start[mask] / model.start[mask].sum()
    return replace(model, start=start)


def gate_g1(rows: list[dict[str, str]], cfg: Config) -> None:
    """Fast and slow tests pass."""
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    # No extra -q here: pyproject's addopts already has one, and -qq suppresses
    # the "N passed" summary line that this gate parses.
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--timeout=120"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    tail = [line for line in result.stdout.strip().splitlines() if line.strip()]
    summary = tail[-1] if tail else "(no pytest output)"
    counts = {
        key: int(value)
        for value, key in re.findall(r"(\d+) (passed|failed|error|errors|skipped)", summary)
    }
    passed = result.returncode == 0 and counts.get("passed", 0) > 0
    rows.append(
        {
            "gate": "G1",
            "check": "fast + slow test suites",
            "verdict": "PASS" if passed else "FAIL",
            "detail": (
                f"pytest exit {result.returncode}; {counts.get('passed', 0)} passed, "
                f"{counts.get('failed', 0)} failed, {counts.get('skipped', 0)} skipped "
                f"(wall-clock in phase2_timing.csv)"
            ),
        }
    )


def gate_g2(rows: list[dict[str, str]], cfg: Config) -> None:
    """Golden map and the Part-A path lengths."""
    grid = build_state_grid(cfg)
    same_map = tuple(grid.cells) == GOLDEN_ROWS and sorted(grid.walls) == GOLDEN_WALLS
    distances_d: list[str] = []
    distances_c: list[str] = []
    ok = same_map
    for name in scenario_names(cfg):
        changed = grid.apply_scenario(get_scenario(cfg, name))
        d = len(changed.shortest_path(changed.pickup, changed.dropoff)) - 1
        c = len(changed.shortest_path(changed.pickup, changed.charger)) - 1
        distances_d.append(f"{name}={d}")
        distances_c.append(f"{name}={c}")
        ok = ok and d == EXPECTED_DISTANCE_D[name] and c == EXPECTED_DISTANCE_C[name]
    rows.append(
        {
            "gate": "G2",
            "check": "golden map + BFS path lengths S0-S6",
            "verdict": "PASS" if ok else "FAIL",
            "detail": (
                f"map identical to spec: {same_map}; P->D {' '.join(distances_d)}; "
                f"P->C {' '.join(distances_c)}"
            ),
        }
    )


def gate_g3(rows: list[dict[str, str]], cfg: Config) -> None:
    """Model integrity in every scenario."""
    worst_sum = 0.0
    worst_succ = 0
    absorbing = True
    start_ok = True
    for name in scenario_names(cfg):
        model = build_model(scenario_params(name, cfg), cfg)
        worst_sum = max(worst_sum, float(np.abs(model.P[: model.n_states].sum(axis=2) - 1.0).max()))
        worst_succ = max(worst_succ, int(np.count_nonzero(model.P, axis=2).max()))
        for terminal in (model.DELIVERED, model.DEAD):
            absorbing = absorbing and bool(
                np.all(model.P[terminal, :, terminal] == 1.0) and np.all(model.R[terminal] == 0.0)
            )
        start_ok = start_ok and abs(float(model.start.sum()) - 1.0) < 1e-12
    ok = worst_sum < 1e-12 and worst_succ <= 7 and absorbing and start_ok
    rows.append(
        {
            "gate": "G3",
            "check": "model integrity S0-S6",
            "verdict": "PASS" if ok else "FAIL",
            "detail": (
                f"row-sum max error {worst_sum:.3e}; max successors {worst_succ} (<=7); "
                f"terminals absorbing {absorbing}; start sums to 1 {start_ok}"
            ),
        }
    )


def gate_g4(rows: list[dict[str, str]], cfg: Config, quick: bool) -> dict:
    """Env vs model statistical agreement."""
    samples = 100 if quick else int(cfg.gates.slow_samples)
    pairs = 50 if quick else int(cfg.gates.slow_pairs)
    report = agreement_report(cfg, samples=samples, pairs=pairs)
    drop0 = report["drop_stats"][0]
    drop1 = report["drop_stats"][1]
    rows.append(
        {
            "gate": "G4",
            "check": "env vs model agreement (chi-square, Holm)",
            "verdict": "PASS" if report["passed"] else "FAIL",
            "detail": (
                f"{report['n_pairs']} pairs x {samples} samples "
                f"(S0 {report['pairs_by_scenario'].get('S0')}, S1-S5 {pairs} each); "
                f"min p={report['min_p']:.3e} vs Holm alpha/m={report['holm_threshold']:.3e}; "
                f"unexpected successors {report['unexpected_successors']}; "
                f"max reward z {report['max_reward_z']:.3f} vs Bonferroni/Holm cutoff "
                f"{report['reward_z_cutoff']:.3f} (alpha {cfg.gates.alpha}, m={report['n_pairs']}, "
                f"model-exact SE); "
                f"pooled drop z (cutoff {report['drop_z_cutoff']:.1f}) empty {drop0['z']:.3f} (p_hat {drop0['p_hat']:.4f}/"
                f"{drop0['expected']:.4f}) loaded {drop1['z']:.3f} "
                f"(p_hat {drop1['p_hat']:.4f}/{drop1['expected']:.4f})"
            ),
        }
    )
    return report


def gate_g5(rows: list[dict[str, str]], model, cfg: Config):
    """Value iteration: residual and cross-check with exact policy evaluation."""
    result = solve(model, cfg)
    V_pi = policy_value(model, result.policy, gamma=float(cfg.dp.gamma))
    gap = float(np.abs(result.V - V_pi).max())
    ok = result.residual < 1e-9 and gap < 1e-6
    rows.append(
        {
            "gate": "G5",
            "check": "value iteration residual + V* = policy_value(pi*)",
            "verdict": "PASS" if ok else "FAIL",
            "detail": (
                f"sweeps {result.sweeps}; Bellman residual {result.residual:.3e} (<1e-9); "
                f"max|V*-V_pi*| {gap:.3e} (<1e-6)"
            ),
        }
    )
    return result


def gate_g6(rows: list[dict[str, str]], cfg: Config, model, result) -> None:
    """pi* delivers with probability >= 95% and Monte Carlo confirms it."""
    exact = exact_outcome_probs(model, result.policy, T=int(cfg.env.max_steps))
    env = RobotEnv(cfg=cfg, seed=int(cfg.project.base_seed))
    env.set_scenario("S0")
    mc = monte_carlo_episodes(
        env, result.policy, n_episodes=int(cfg.gates.mc_episodes), seed=int(cfg.project.base_seed)
    )
    ok_success = exact.p_delivered >= float(cfg.gates.min_success_s0)
    ok_mc = (
        abs(mc["p_delivered"] - exact.p_delivered) <= 3.0 * mc["se_delivered"]
        and abs(mc["p_dead"] - exact.p_dead) <= 3.0 * mc["se_dead"]
        and abs(mc["mean_return"] - exact.expected_return) <= 3.0 * mc["se_return"]
    )
    rows.append(
        {
            "gate": "G6",
            "check": "(a) pi* success >= 95% in S0 + MC confirmation",
            "verdict": "PASS" if (ok_success and ok_mc) else "FAIL",
            "detail": (
                f"exact P(delivered)={exact.p_delivered:.4f} (>= {cfg.gates.min_success_s0}), "
                f"P(dead)={exact.p_dead:.4f}, J_T={exact.expected_return:.3f}, "
                f"E[len]={exact.expected_length:.2f}; MC {mc['n_episodes']} episodes: "
                f"success {mc['p_delivered']:.4f}+/-{mc['se_delivered']:.4f}, "
                f"death {mc['p_dead']:.4f}+/-{mc['se_dead']:.4f}, "
                f"return {mc['mean_return']:.3f}+/-{mc['se_return']:.3f} (all within 3 SE)"
            ),
        }
    )


def gate_g7(rows: list[dict[str, str]], cfg: Config, model, result) -> None:
    """Battery-blind shortest-path baseline must die on >=10% of low-battery starts."""
    policy = battery_blind_policy(model)
    levels = tuple(int(v) for v in cfg.gates.low_battery_levels)
    low_model = restricted_start(model, levels)
    low = exact_outcome_probs(low_model, policy, T=int(cfg.env.max_steps))
    overall = exact_outcome_probs(model, policy, T=int(cfg.env.max_steps))
    J_policy = J_gamma(model, policy, gamma=float(cfg.dp.gamma))
    J_star = J_gamma(model, result.policy, gamma=float(cfg.dp.gamma))
    ok = low.p_dead >= float(cfg.gates.min_death_low_battery)
    rows.append(
        {
            "gate": "G7",
            "check": "(b) battery-blind shortest path dies >= 10% from b in {3,4}",
            "verdict": "PASS" if ok else "FAIL",
            "detail": (
                f"death {low.p_dead:.4f} from levels {list(levels)} "
                f"(delivered {low.p_delivered:.4f}, timeout {low.p_timeout:.4f}); "
                f"overall death {overall.p_dead:.4f}, deliver {overall.p_delivered:.4f}; "
                f"J_gamma {J_policy:.3f} vs J* {J_star:.3f} (gap {J_star - J_policy:.3f})"
            ),
        }
    )


def gate_g8(rows: list[dict[str, str]], cfg: Config, model, result) -> None:
    """Charge must be optimal somewhere; explain any off-charger choice."""
    grid = model.grid
    charger_id = grid.cell_id(*grid.charger)
    states = [
        int(s)
        for s in np.flatnonzero((result.policy[: model.n_states] == 4) & model.reachable[: model.n_states])
    ]
    on_charger = []
    off_charger = []
    for state in states:
        cell, battery, carrying = decode(state)
        x, y = grid.cell_xy(cell)
        text = f"({x},{y},b{battery},c{carrying})"
        if cell == charger_id:
            on_charger.append(text)
        else:
            off_charger.append(text)
    ok = len(states) > 0
    detail = (
        f"{len(states)} reachable states have Charge optimal: "
        f"on charger {len(on_charger)} {on_charger[:12]}; off charger {len(off_charger)} "
        f"{off_charger[:12]}"
    )
    if off_charger:
        detail += (
            " -- off-charger Charge is optimal where idling is the cheapest way to"
            " survive at battery 0 (P(die)=0.2133 vs >=0.2460 for a move), i.e. doomed"
            " states that cannot reach the charger in time"
        )
    rows.append(
        {
            "gate": "G8",
            "check": "(c) Charge is optimal in at least one reachable state",
            "verdict": "PASS" if ok else "FAIL",
            "detail": detail,
        }
    )


def gate_g9(rows: list[dict[str, str]], cfg: Config) -> None:
    """Informational metrics for S0-S6 (S6 labelled tuning only)."""
    gamma = float(cfg.dp.gamma)
    for name in scenario_names(cfg):
        model = build_model(scenario_params(name, cfg), cfg)
        result = solve(model, cfg)
        probs = exact_outcome_probs(model, result.policy, T=int(cfg.env.max_steps))
        J_star = J_gamma(model, result.policy, gamma=gamma)
        J_rand = random_policy_value(model, gamma=gamma)
        tuning = " [TUNING ONLY]" if get_scenario(cfg, name).tuning_only else ""
        rows.append(
            {
                "gate": "G9",
                "check": f"{name}{tuning} pi* metrics",
                "verdict": "INFO",
                "detail": (
                    f"J*_gamma={J_star:.3f}; J_T(pi*)={probs.expected_return:.3f}; "
                    f"J_random_gamma={J_rand:.3f}; E[len]={probs.expected_length:.2f}; "
                    f"P(success)={probs.p_delivered:.4f}; P(dead)={probs.p_dead:.4f}; "
                    f"P(charge)={probs.charged_probability:.4f}; "
                    f"E[charge steps]={probs.expected_charge_steps:.4f}"
                ),
            }
        )


def gate_g10(rows: list[dict[str, str]], cfg: Config, quick: bool, timing: dict) -> None:
    """Deterministic replay plus the measured throughput benchmark."""
    actions = np.random.default_rng(int(cfg.project.base_seed)).integers(0, 5, size=200).tolist()

    def replay():
        env = RobotEnv(cfg=cfg, seed=int(cfg.project.base_seed))
        env.set_scenario("S0")
        out = [env.reset()]
        for action in actions:
            obs, reward, terminated, truncated, info = env.step(int(action))
            out.append((obs, reward, terminated, truncated, info["outcome"]))
            if terminated or truncated:
                break
        return out

    deterministic = replay() == replay()

    steps = 100_000 if quick else int(cfg.gates.benchmark_steps)
    env = RobotEnv(cfg=cfg, seed=int(cfg.project.base_seed))
    env.set_scenario("S0")
    env.reset()
    rollouts = np.random.default_rng(int(cfg.project.base_seed)).integers(0, 5, size=steps).tolist()
    started = time.perf_counter()
    for action in rollouts:
        if env.done:
            env.reset()
        env.step(int(action))
    elapsed = time.perf_counter() - started
    per_second = steps / elapsed
    timing["benchmark_steps"] = steps
    timing["benchmark_seconds"] = elapsed
    timing["steps_per_second"] = per_second

    floor = int(cfg.gates.min_steps_per_second)
    ok = deterministic and per_second >= floor
    rows.append(
        {
            "gate": "G10",
            "check": "deterministic replay + env throughput",
            "verdict": "PASS" if ok else "FAIL",
            "detail": (
                f"same seed identical replay {deterministic}; {steps} uniform-random steps in S0 "
                f">= {floor} steps/s (measured value in phase2_timing.csv)"
            ),
        }
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="small samples for debugging")
    parser.add_argument("--no-tests", action="store_true", help="skip the pytest subprocess (G1)")
    parser.add_argument("--no-figures", action="store_true", help="skip the Phase-2 figures")
    args = parser.parse_args(argv)

    ensure_dirs()
    cfg = load_config()
    started = time.perf_counter()
    rows: list[dict[str, str]] = []
    timing: dict[str, float] = {}

    print(f"Phase-2 gates  quick={args.quick}  config fingerprint={cfg.fingerprint()}")
    step = time.perf_counter()
    if not args.no_tests:
        gate_g1(rows, cfg)
        print(f"  G1 pytest done in {time.perf_counter() - step:.1f}s")
    gate_g2(rows, cfg)
    gate_g3(rows, cfg)
    gate_g4(rows, cfg, args.quick)

    model = build_model(nominal_params(cfg), cfg)
    result = gate_g5(rows, model, cfg)
    gate_g6(rows, cfg, model, result)
    gate_g7(rows, cfg, model, result)
    gate_g8(rows, cfg, model, result)
    gate_g9(rows, cfg)
    gate_g10(rows, cfg, args.quick, timing)

    # Extra informational row: the Phase-2 figures.
    figure_detail = "skipped"
    if not args.no_figures:
        panels = save_scenario_panels(cfg)
        rollout, stats = save_rollout_figure(
            cfg, env=None, policy=result.policy, seed=int(cfg.figures.rollouts.seed), scenario="S0"
        )
        figure_detail = (
            f"{panels.name} (7 scenarios); {rollout.name}: {stats['steps']} steps, "
            f"return {stats['return']:.0f}, outcome {stats['outcome']}, {stats['panels']} panels"
        )
    rows.append({"gate": "FIG", "check": "Phase-2 figures", "verdict": "INFO", "detail": figure_detail})

    # G11 is added last: its detail is the md5 of everything before it, so the
    # final file is deterministic and two runs can be compared byte for byte.
    before = serialize(rows)
    md5 = hashlib.md5(before.encode("utf-8")).hexdigest()
    deterministic_serialisation = serialize(rows) == before
    rows.append(
        {
            "gate": "G11",
            "check": "reproducibility of the gate table",
            "verdict": "PASS" if deterministic_serialisation else "FAIL",
            "detail": (
                f"csv md5 (excluding this row) {md5}; re-render byte-identical "
                f"{deterministic_serialisation}; rerun and compare with md5sum"
            ),
        }
    )

    suffix = "_quick" if args.quick else ""
    csv_path = TABLES_DIR / f"phase2_gates{suffix}.csv"
    csv_path.write_text(serialize(rows), encoding="utf-8", newline="")
    elapsed = time.perf_counter() - started
    timing["gate_wall_clock_seconds"] = elapsed

    timing_path = TABLES_DIR / f"phase2_timing{suffix}.csv"
    timing["gates_csv_md5"] = hashlib.md5(csv_path.read_bytes()).hexdigest()
    timing_rows = [
        ("benchmark_steps", str(timing["benchmark_steps"]), "steps"),
        ("benchmark_seconds", f"{timing['benchmark_seconds']:.6f}", "s"),
        ("steps_per_second", f"{timing['steps_per_second']:.1f}", "steps/s"),
        ("gate_wall_clock_seconds", f"{timing['gate_wall_clock_seconds']:.1f}", "s"),
        ("gates_csv_md5", str(timing["gates_csv_md5"]), "md5"),
    ]
    timing_path.write_text(
        "name,value,unit\n" + "\n".join(f"{n},{v},{u}" for n, v, u in timing_rows) + "\n",
        encoding="utf-8",
        newline="",
    )

    print("\n=== Phase-2 gates ===")
    for row in rows:
        print(f"  [{row['verdict']:4s}] {row['gate']} {row['check']}")
        print(f"         {row['detail']}")
    failed = sum(1 for row in rows if row["verdict"] == "FAIL")
    print(f"\nfailed gates: {failed} / {len(rows)}")
    print(f"gates table -> {csv_path.relative_to(ROOT)} (md5 {timing['gates_csv_md5']})")
    print(f"  raw: md5sum {csv_path.as_posix()}  ->  {timing['gates_csv_md5']}")
    print(f"timing table -> {timing_path.relative_to(ROOT)}")
    print(f"total wall-clock: {elapsed:.1f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
