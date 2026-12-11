from __future__ import annotations

import numpy as np

from rlbot.env.grid import DIRECTIONS
from rlbot.env.robot_env import decode

__all__ = ["battery_blind_policy"]


def battery_blind_policy(model) -> np.ndarray:
    """Shortest-path policy that ignores battery and charging.

    The real environment uses the grid shortest-path logic. Small synthetic
    models used in DP tests do not carry a ``grid`` object, so we fall back to a
    generic "prefer an action that reaches a terminal immediately" rule for
    those compact models.
    """
    if hasattr(model, "grid"):
        grid = model.grid
        policy = np.zeros(int(model.dim), dtype=np.int64)
        n_levels = int(getattr(model, "n_levels", 10))
        for state in range(int(model.n_states)):
            cell, _battery, carrying = decode(state, n_levels=n_levels, n_carry=2)
            target = grid.dropoff if carrying else grid.pickup
            path = grid.shortest_path(grid.cell_xy(cell), target)
            if len(path) < 2:
                policy[state] = 0
                continue
            (x0, y0), (x1, y1) = path[0], path[1]
            dx, dy = x1 - x0, y1 - y0
            try:
                policy[state] = DIRECTIONS.index((dx, dy))
            except ValueError:
                policy[state] = 0
        return policy

    if hasattr(model, "P") and hasattr(model, "terminal_ids"):
        P = np.asarray(model.P, dtype=np.float64)
        terminal_ids = {int(s) for s in model.terminal_ids}
        dim = int(P.shape[0])
        policy = np.zeros(dim, dtype=np.int64)
        n_actions = int(P.shape[1])
        for state in range(dim):
            if state in terminal_ids:
                policy[state] = 0
                continue
            best_action = 0
            best_score = -np.inf
            for action in range(n_actions):
                succ = np.flatnonzero(P[state, action] > 0.0)
                if succ.size == 0:
                    continue
                if any(int(s) in terminal_ids for s in succ):
                    score = 1_000_000.0 + float(P[state, action, list(succ)].sum())
                else:
                    score = float(np.max(P[state, action, succ]))
                if score > best_score:
                    best_score = score
                    best_action = action
            policy[state] = int(best_action)
        return policy

    raise AttributeError(f"battery_blind_policy requires a grid-based model or a model with P/terminal_ids; got {type(model)!r}")
