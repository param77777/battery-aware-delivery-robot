"""Autonomous software missions with simulated sensors and replayable logs."""

from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.sparse import csr_matrix

from rlbot.agents.evaluation import make_agent
from rlbot.config import load_config
from rlbot.env.robot_env import MOVE_DIRS, RobotEnv, encode
from rlbot.model.exact import build_model
from rlbot.physics.dynamics import nominal_params


ACTIONS = ("Up", "Down", "Left", "Right", "Charge")
CONTROLLERS = ("planner", "planner_dyna", "planner_stdyna")
PROFILES = {
    "standard": "Standard delivery",
    "battery_stress": "Battery stress · low initial charge and doubled drain",
    "short_deadline": "Deadline stress · four-step limit",
}
SHOW_FOLDER = Path(__file__).resolve().parents[1] / "outputs" / "missions"


def nominal_action_values(params, cfg):
    model = build_model(params, cfg)
    # The warehouse has at most six successors per move. Sparse Bellman backups
    # avoid repeatedly multiplying all the zero probabilities in the model.
    transitions = csr_matrix(model.P.reshape(-1, model.dim))
    values = np.zeros(model.dim)
    gamma = float(cfg.rl.gamma)
    for _ in range(10_000):
        q = model.R + gamma * (transitions @ values).reshape(model.R.shape)
        updated = q.max(axis=1)
        if np.max(np.abs(updated - values)) < 1e-8:
            return q
        values = updated
    raise RuntimeError("The mission's initial action values did not converge")


class Mission:
    """One job. Planning is conditioned on the advertised station coordinates."""

    def __init__(self, seed, profile="standard", previous_stations=None, *,
                 controller="planner_stdyna", action_values=nominal_action_values):
        if profile not in PROFILES:
            raise ValueError(f"Unknown mission profile: {profile}")
        if controller not in CONTROLLERS:
            raise ValueError(f"Unknown controller: {controller}")
        self.seed = int(seed)
        self.profile = profile
        self.controller = controller
        self.action_values = action_values
        self.previous_stations = previous_stations
        self.cfg = load_config()
        self.env = RobotEnv(cfg=self.cfg, seed=self.seed)
        rng = np.random.default_rng(self.seed)
        grid = self.env.base_grid
        floor = [cell for cell in grid.state_cells if not grid.is_wall(*cell)]
        stations = grid.pickup, grid.dropoff, grid.charger
        while True:
            sample = tuple(floor[i] for i in rng.choice(len(floor), 3, replace=False))
            if all(a != b for a, b in zip(sample, stations)) and (
                previous_stations is None or all(a != b for a, b in zip(sample, previous_stations))
            ):
                self.stations = sample
                break

        self.nominal = replace(nominal_params(self.cfg), name="mission", mission_stations=self.stations)
        self.env.set_params(self.nominal)
        algorithm = {"planner": "qlearn", "planner_dyna": "dyna", "planner_stdyna": "stdyna"}[controller]
        self.agent = make_agent(algorithm, self.cfg, np.random.default_rng([self.seed, 1]), {
            "epsilon": 0.0, "epsilon_schedule": "fixed", "local_radius": 0, "warmup_episodes": 0,
        })
        self.prior = self.action_values(self.nominal, self.cfg)
        self.agent.Q[:] = self.prior
        self.agent.begin_episode()
        self.known_walls = set(self.env.walls)
        self.wall_changes = []
        self.events = []
        if profile == "battery_stress":
            self.env.set_params(replace(self.env.params, energy_factor=2.0))
            distances = self.env.grid.distances(self.stations[2])
            position = max((cell for cell in floor if cell not in self.stations),
                           key=lambda cell: distances[grid.cell_id(*cell)])
            state = encode(grid.cell_id(*position), 0, 0, n_levels=self.env.n_levels)
            self.env.reset(options={"state": state})
        else:
            self.env.reset()
        if profile == "short_deadline":
            self.env.max_steps = 4
        self.outcome = None
        self.frames = [{"step": 0, "grid": self.env.grid.cells, "sensors": self.sense(),
                        "energy_factor": self.env.params.energy_factor}]
        self.saved_path = None

    def sense(self):
        x, y, battery, carrying = self.env.decoded()
        return {
            "position": (x, y), "battery": battery, "carrying": bool(carrying),
            "dock_contact": (x, y) == self.stations[2],
            "blocked": [not self.env.grid.is_free(x + dx, y + dy) for dx, dy in MOVE_DIRS],
        }

    def double_drain(self):
        if self.outcome or self.env.params.energy_factor == 2.0:
            return False
        self.env.set_params(replace(self.env.params, energy_factor=2.0))
        self.events.append({"before_step": len(self.frames), "event": "double_drain"})
        return True

    def block_cell(self, cell):
        if (self.outcome or cell in self.stations or cell == self.sense()["position"]
                or not self.env.grid.is_free(*cell)):
            return False
        self.wall_changes.append(cell)
        self.env.set_params(replace(self.env.params, add_walls=tuple(self.wall_changes)))
        self.events.append({"before_step": len(self.frames), "event": "block_cell", "cell": cell})
        return True

    def _update_map(self, sensors):
        x, y = sensors["position"]
        detected = {(x + dx, y + dy) for blocked, (dx, dy) in zip(sensors["blocked"], MOVE_DIRS)
                    if blocked and self.env.grid.is_inside(x + dx, y + dy)} - self.known_walls
        if detected:
            self.known_walls.update(detected)
            updated = self.action_values(replace(
                self.nominal, add_walls=tuple(sorted(self.known_walls - self.env.base_grid.walls)),
            ), self.cfg)
            # Incorporate the observed map change while keeping learned corrections.
            self.agent.Q += updated - self.prior
            self.prior = updated
            self.events.append({"before_step": len(self.frames), "event": "obstacle_detected",
                                "cells": sorted(detected)})

    def step(self, *, uniforms=None):
        if self.outcome:
            raise RuntimeError("The mission has ended")
        before = self.sense()
        self._update_map(before)
        available = [i for i, blocked in enumerate(before["blocked"]) if not blocked]
        if before["dock_contact"] or not available:
            available.append(4)
        state = self.env.state
        q = self.agent.Q[state].tolist()
        exploring = self.agent.rng.random() < self.agent.epsilon
        action = int(self.agent.rng.choice(available)) if exploring else max(available, key=q.__getitem__)
        next_state, reward, terminated, truncated, info = self.env.step(action, uniforms=uniforms)
        if self.controller != "planner":
            self.agent.update(state, action, reward, next_state, terminated=terminated, truncated=truncated)
        self.outcome = info["outcome"] or ("timeout" if truncated else None)
        frame = {
            "step": info["t"], "grid": self.env.grid.cells, "before": before, "sensors": self.sense(),
            "action": ACTIONS[action], "exploring": exploring, "allowed": [ACTIONS[i] for i in available],
            "q": dict(zip(ACTIONS, q)), "reward": reward, "energy_factor": self.env.params.energy_factor,
            "slipped": info["slipped"], "bumped": info["bumped"], "battery_dropped": info["battery_dropped"],
            "surprise": getattr(self.agent, "last_z", None),
            "alert": bool(getattr(self.agent, "alert", False)), "outcome": self.outcome,
        }
        self.frames.append(frame)
        if self.outcome:
            self.agent.end_episode()
        return frame

    def save(self, directory=SHOW_FOLDER):
        if self.saved_path is not None:
            return self.saved_path
        if self.outcome is None:
            raise RuntimeError("Finish the mission before saving its outcome")
        category = "Mission Logs" if self.outcome == "delivered" else "Failed Cases"
        now = datetime.now(timezone.utc)
        run_id = f"{now:%Y%m%d-%H%M%S}-seed{self.seed}-{uuid4().hex[:6]}"
        folder = directory / category / self.outcome / run_id
        folder.mkdir(parents=True)
        path = folder / "mission.json"
        path.write_text(json.dumps(self.record(now), indent=2) + "\n", encoding="utf-8")
        self.saved_path = path
        return path

    def record(self, now=None):
        return {
            "format_version": 1, "recorded_at_utc": (now or datetime.now(timezone.utc)).isoformat(), "seed": self.seed,
            "profile": self.profile, "outcome": self.outcome, "steps": len(self.frames) - 1,
            "controller": self.controller,
            "previous_stations": self.previous_stations,
            "stations": dict(zip(("pickup", "dropoff", "charger"), self.stations)),
            "start": self.frames[0]["sensors"], "finish": self.frames[-1]["sensors"],
            "total_reward": sum(frame["reward"] for frame in self.frames[1:]),
            "bump_count": sum(frame["bumped"] for frame in self.frames[1:]),
            "slip_count": sum(frame["slipped"] for frame in self.frames[1:]),
            "planning_updates": int(getattr(self.agent, "planning_updates", 0)), "step_limit": self.env.max_steps,
            "events": self.events, "frames": self.frames,
        }
