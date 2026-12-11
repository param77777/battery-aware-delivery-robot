import json

import pytest

from rlbot.mission import Mission


def run_to_completion(mission):
    while mission.outcome is None:
        mission.step()


def test_mission_relocates_all_stations_and_delivers():
    first = Mission(0)
    second = Mission(1, previous_stations=first.stations)
    assert all(a != b for a, b in zip(first.stations, second.stations))
    for mission in (first, second):
        run_to_completion(mission)
        assert mission.outcome == "delivered"
        assert mission.frames[-1]["sensors"]["position"] == mission.stations[1]
        assert any(frame["sensors"]["carrying"] and frame["sensors"]["position"] == mission.stations[0]
                   for frame in mission.frames)
        assert mission.agent.planning_updates > 0
    assert any(frame.get("action") == "Charge" and frame["before"]["position"] == first.stations[2]
               for frame in first.frames)


def test_proximity_sensor_detects_new_wall_and_excludes_move():
    mission = Mission(0)
    x, y = mission.sense()["position"]
    cell = (x + 1, y)
    assert mission.block_cell(cell)
    frame = mission.step()
    assert frame["before"]["blocked"][3]
    assert "Right" not in frame["allowed"]
    assert mission.events[1] == {"before_step": 1, "event": "obstacle_detected", "cells": [cell]}


def test_paired_benchmark_uses_common_prefix_and_frozen_planner():
    from experiments.mission_benchmark import PROFILES, run_seed

    rows, failures = run_seed(1000)
    assert len(rows) == 9
    assert len(failures) == sum(row["outcome"] != "delivered" for row in rows)
    for profile in PROFILES:
        paired = [row for row in rows if row["scenario"] == profile]
        for field in ("pickup", "dropoff", "charger", "start_cell", "start_battery", "blocked_cell"):
            assert len({row[field] for row in paired}) == 1
        assert paired[0]["controller"] == "planner"
        assert paired[0]["planning_updates"] == 0
        assert paired[1]["planning_updates"] > 0
        assert paired[2]["planning_updates"] > 0


@pytest.mark.parametrize(("seed", "profile", "outcome"), [
    (25, "standard", "dead"),
    (0, "battery_stress", "dead"),
    (0, "short_deadline", "timeout"),
])
def test_failures_save_complete_replay(tmp_path, seed, profile, outcome):
    mission = Mission(seed, profile)
    run_to_completion(mission)
    log = mission.save(tmp_path)
    assert log.parent.parent == tmp_path / "Failed Cases" / outcome
    assert mission.save(tmp_path) == log
    record = json.loads(log.read_text(encoding="utf-8"))
    assert record["outcome"] == outcome
    assert record["seed"] == seed
    assert len(record["frames"]) == record["steps"] + 1
    assert record["frames"][-1]["outcome"] == outcome
