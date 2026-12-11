"""Paired comparison of planning, Dyna-Q and ST-Dyna on randomized delivery missions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.env.grid import is_connected
from rlbot.mission import CONTROLLERS, Mission, SHOW_FOLDER, nominal_action_values

PROFILES = ("nominal", "wall", "double_drain")
CHANGE_AFTER = 1
RECOVERY_HORIZON = 50
BENCHMARK = SHOW_FOLDER / "Benchmark"


def choose_wall(mission):
    """Make a connected detour, prioritizing walls on a shortest delivery route."""
    grid = mission.env.grid
    sensors = mission.sense()
    position = sensors["position"]
    pickup, dropoff, _ = mission.stations
    legs = [(position, dropoff)] if sensors["carrying"] else [(position, pickup), (pickup, dropoff)]
    reference = [(grid.distances(a), grid.distances(b), grid.cell_id(*b)) for a, b in legs]
    skip = {position, *mission.stations}
    candidates = []
    for cell in grid.state_cells:
        if cell in skip or not grid.is_free(*cell):
            continue
        changed = grid.with_changes(add_walls=(cell,))
        if not is_connected(changed):
            continue
        cell_id = grid.cell_id(*cell)
        on_route = any(a_dist[cell_id] + b_dist[cell_id] == a_dist[end] for a_dist, b_dist, end in reference)
        extra = sum(int(changed.distances(a)[end] - original[end])
                    for (a, _), (original, _, end) in zip(legs, reference))
        candidates.append((extra, bool(on_route), cell))
    if not candidates:
        raise RuntimeError("Could not place a wall while keeping the mission connected")
    best = max((extra, on_route) for extra, on_route, _ in candidates)
    tied = [cell for extra, on_route, cell in candidates if (extra, on_route) == best]
    cell = tied[int(np.random.default_rng([mission.seed, 3]).integers(len(tied)))]
    return cell, *best


def run_seed(seed):
    cached_values = {}

    def shared_values(params, cfg):
        if params not in cached_values:
            cached_values[params] = nominal_action_values(params, cfg)
        return cached_values[params]

    benchmark_rows, failures = [], []
    for profile in PROFILES:
        wall, detour, on_shortest = None, None, None
        prefix = None
        for controller in CONTROLLERS:
            mission = Mission(seed, controller=controller, action_values=shared_values)
            draws = np.random.default_rng([seed, 2]).random((mission.env.max_steps, 3))
            for uniforms in draws[:CHANGE_AFTER]:
                mission.step(uniforms=uniforms)
            state = (mission.stations, mission.frames[0]["sensors"], mission.frames[-1]["sensors"])
            if prefix is None:
                prefix = state
            elif state != prefix:
                raise RuntimeError(f"Paired runs diverged before the change for seed {seed}")
            if mission.outcome is not None:
                raise RuntimeError("An episode ended before the first disruption could be applied")
            if profile == "wall":
                if wall is None:
                    wall, detour, on_shortest = choose_wall(mission)
                if not mission.block_cell(wall):
                    raise RuntimeError(f"Could not apply the paired wall at {wall}")
            if profile == "double_drain" and not mission.double_drain():
                raise RuntimeError("Could not apply the paired battery change")

            for uniforms in draws[CHANGE_AFTER:]:
                if mission.outcome:
                    break
                mission.step(uniforms=uniforms)
            record = mission.record()
            delivered = mission.outcome == "delivered"
            detection = next((e["before_step"] for e in mission.events if e["event"] == "obstacle_detected"), None)
            post_change = record["steps"] - (CHANGE_AFTER if profile != "nominal" else 0)
            benchmark_rows.append({
                "seed": seed, "scenario": profile, "controller": controller,
                "pickup": mission.stations[0], "dropoff": mission.stations[1], "charger": mission.stations[2],
                "start_cell": record["start"]["position"], "start_battery": record["start"]["battery"],
                "intervention_after_step": CHANGE_AFTER if profile != "nominal" else None,
                "blocked_cell": wall, "extra_shortest_path_steps": detour, "wall_on_shortest_route": on_shortest,
                "first_wall_detection_step": detection, "outcome": mission.outcome, "steps": record["steps"],
                "steps_to_deliver_after_change": post_change if delivered and profile != "nominal" else None,
                "delivery_within_25": int(delivered and post_change <= 25),
                "time_to_delivery_capped_50": min(post_change, RECOVERY_HORIZON) if delivered else RECOVERY_HORIZON,
                "return": record["total_reward"], "planning_updates": record["planning_updates"],
                "alerts": len(getattr(mission.agent, "alert_log", ())),
                "surprise_observations": sum(f.get("surprise") is not None for f in mission.frames),
            })
            if not delivered:
                failures.append((f"{profile}/{controller}/seed_{seed}.json", {**record, "scenario": profile}))
    return benchmark_rows, failures


def summarize(rows):
    """Resample matched seeds so each bootstrap draw preserves the pair."""
    summary = {}
    rng = np.random.default_rng(271828)
    for profile in PROFILES:
        current = {name: sorted([r for r in rows if r["scenario"] == profile and r["controller"] == name],
                                key=lambda r: r["seed"]) for name in CONTROLLERS}
        n = len(current["planner"])
        samples = rng.integers(n, size=(20_000, n))
        metrics = {}
        for name, runs in current.items():
            delivery_steps = [r["steps"] - (CHANGE_AFTER if profile != "nominal" else 0)
                              for r in runs if r["outcome"] == "delivered"]
            metrics[name] = {
                "delivered": len(delivery_steps), "dead": sum(r["outcome"] == "dead" for r in runs),
                "timeout": sum(r["outcome"] == "timeout" for r in runs),
                "delivered_within_25": sum(r["delivery_within_25"] for r in runs),
                "median_steps_if_delivered": float(np.median(delivery_steps)) if delivery_steps else None,
                "mean_steps_capped_50": float(np.mean([r["time_to_delivery_capped_50"] for r in runs])),
                "mean_planning_updates": float(np.mean([r["planning_updates"] for r in runs])),
                "missions_with_alert": sum(r["alerts"] > 0 for r in runs),
                "alerts": sum(r["alerts"] for r in runs),
                "missions_with_surprise_samples": sum(r["surprise_observations"] > 0 for r in runs),
                "wall_detected": sum(r["first_wall_detection_step"] is not None for r in runs),
            }

        comparisons = {}
        for other in ("planner", "planner_dyna"):
            other_runs = current[other]
            hybrid_runs = current["planner_stdyna"]
            outcomes = np.array([int(h["outcome"] == "delivered") - int(b["outcome"] == "delivered")
                                 for h, b in zip(hybrid_runs, other_runs)])
            death = np.array([int(h["outcome"] == "dead") - int(b["outcome"] == "dead")
                              for h, b in zip(hybrid_runs, other_runs)])
            recovery = np.array([h["time_to_delivery_capped_50"] - b["time_to_delivery_capped_50"]
                                 for h, b in zip(hybrid_runs, other_runs)])
            stats = {}
            for name, values in (("delivery_rate_difference", outcomes), ("battery_failure_rate_difference", death),
                                 ("capped_steps_difference", recovery)):
                stats[name] = {"mean": float(values.mean()),
                               "ci95": np.quantile(values[samples].mean(axis=1), [0.025, 0.975]).tolist()}
            wins, losses = int(np.sum(outcomes == 1)), int(np.sum(outcomes == -1))
            stats.update(hybrid_only_delivered=wins, other_only_delivered=losses,
                         delivery_exact_p=float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0)
            comparisons[other] = stats
        summary[profile] = {"n": n, "controllers": metrics, "hybrid_minus": comparisons}
    return summary


def run(start_seed, n, workers, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool, ZipFile(
            output / "failure_replays.zip", "w", compression=ZIP_DEFLATED) as archive:
        for index, (result, failures) in enumerate(pool.map(run_seed, range(start_seed, start_seed + n)), 1):
            rows.extend(result)
            for name, record in failures:
                archive.writestr(name, json.dumps(record, separators=(",", ":")))
            if index % 32 == 0 or index == n:
                print(f"{index}/{n} paired seeds complete", flush=True)
    with (output / "missions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    results = {
        "seed_start": start_seed, "seeds_per_scenario": n, "total_runs": len(rows),
        "change_after_step": CHANGE_AFTER, "recovery_step_cap": RECOVERY_HORIZON,
        "failure_archive_members": sum(row["outcome"] != "delivered" for row in rows),
        "scenarios": summarize(rows),
    }
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results["scenarios"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-seed", type=int, default=1000)
    parser.add_argument("--seeds", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=BENCHMARK)
    opts = parser.parse_args()
    if opts.start_seed < 0 or opts.seeds <= 0 or opts.workers <= 0:
        parser.error("Use a non-negative start seed and positive seed and worker counts")
    run(opts.start_seed, opts.seeds, opts.workers, opts.output)
