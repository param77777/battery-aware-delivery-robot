"""Decision-tree imitation of the S0 optimal policy (Stage D, CO1).

Features are ``(x, y, battery, carrying)``. The tree is fit only on states
reachable in S0 under the exact model. It is not updated after a change.
Terminal ids and cells that are walls in the scenario being scored get action 0.
"""

from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from rlbot.env.robot_env import decode

__all__ = ["fit_imitation", "imitation_policy"]


def _n_levels(model) -> int:
    return int(model.n_states) // (int(model.grid.n_cells) * 2)


def _features(model, states: np.ndarray) -> np.ndarray:
    n_levels = _n_levels(model)
    rows = []
    for state in states.tolist():
        cell, battery, carrying = decode(int(state), n_levels=n_levels, n_carry=2)
        x, y = model.grid.cell_xy(cell)
        rows.append((x, y, battery, carrying))
    return np.asarray(rows, dtype=np.int64)


def fit_imitation(s0_model, s0_policy, *, max_depth: int | None, seed: int = 0):
    """Fit one tree. Returns ``(classifier, training_accuracy, n_leaves, n_train)``."""
    reachable = np.flatnonzero(np.asarray(s0_model.reachable[: s0_model.n_states], dtype=bool))
    features = _features(s0_model, reachable)
    labels = np.asarray(s0_policy, dtype=np.int64)[reachable]
    tree = DecisionTreeClassifier(max_depth=max_depth, random_state=int(seed))
    tree.fit(features, labels)
    accuracy = float(tree.score(features, labels))
    return tree, accuracy, int(tree.get_n_leaves()), int(reachable.size)


def imitation_policy(tree, eval_model) -> np.ndarray:
    """Apply a fitted tree. Walls and the two terminal ids stay action 0."""
    dim = int(eval_model.dim)
    policy = np.zeros(dim, dtype=np.int64)
    n_levels = _n_levels(eval_model)
    blocked_cells = set(eval_model.grid.blocked_ids)
    free = []
    for state in range(int(eval_model.n_states)):
        cell, _battery, _carrying = decode(state, n_levels=n_levels, n_carry=2)
        if cell not in blocked_cells:
            free.append(state)
    if not free:
        return policy
    predicted = tree.predict(_features(eval_model, np.asarray(free, dtype=np.int64)))
    for state, action in zip(free, predicted.tolist()):
        policy[int(state)] = int(action)
    return policy
