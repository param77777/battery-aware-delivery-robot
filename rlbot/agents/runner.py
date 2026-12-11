"""One learning run with EXACT evaluation of the greedy policy (Stage B; Stage E extends).

``run_learning(algo, overrides, scenario, seed, episodes, eval_every, ...)``
trains one agent and every ``eval_every`` episodes evaluates its greedy policy
exactly on the CURRENT scenario model: ``rho = J_gamma(greedy) / J*`` with the
cached J* (no sampling noise). The world is S0 until ``change_episode`` (if the
scenario is not S0), then the scenario's parameters.

Top-level function only, so it is safe to call from spawn-based multiprocessing.
"""

from __future__ import annotations

import time
from typing import Any, Mapping

import numpy as np

from rlbot.agents.evaluation import _run_episode, make_agent
from rlbot.config import Config, load_config
from rlbot.dp.value_iteration import J_gamma
from rlbot.env.robot_env import RobotEnv
from rlbot.metrics.reference import J_star, scenario_model
from rlbot.physics.dynamics import nominal_params, scenario_params
from rlbot.seeding import make_rngs

__all__ = ["run_learning", "OUTCOME_CODES"]

OUTCOME_CODES = {"timeout": 0, "delivered": 1, "dead": 2}


def run_learning(
    algo: str,
    overrides: Mapping[str, Any] | None,
    scenario: str,
    seed: int,
    episodes: int,
    eval_every: int,
    *,
    change_episode: int | None = None,
    stop_rule: Mapping[str, Any] | None = None,
    cfg: Config | None = None,
    visit_probe: bool = False,
    allow_modified: bool = False,
) -> dict[str, Any]:
    """Train and evaluate. ``stop_rule`` (optional): ``{"min_episodes": E, "threshold": t,
    "consecutive": k}`` stops once rho >= t on k consecutive evaluations AND the run
    is past E episodes (later evaluation points are then reported as missing)."""
    from rlbot.freeze import MODIFIED_STAMP, check_eval_seed, live_manifest_sha256

    cfg = cfg or load_config()
    guard = check_eval_seed(int(seed), allow_modified=bool(allow_modified))
    ov = dict(overrides or {})
    gamma = float(ov.get("gamma", cfg.rl.gamma))
    rngs = make_rngs(base_seed=int(cfg.project.base_seed), run_id=int(seed), cfg=cfg)
    env = RobotEnv(cfg=cfg, rng=rngs.env)
    env.set_params(nominal_params(cfg))
    if change_episode is None:
        change_episode = int(cfg.scenarios.change_episode)
    if ov.get("oracle_trigger") and "oracle_pairs" not in ov and scenario != "S0":
        from rlbot.analysis.changed import changed_pair_ids

        ov["oracle_pairs"] = changed_pair_ids(scenario, cfg)
        ov["oracle_episode"] = int(change_episode)
    ov.setdefault("change_episode", int(change_episode))
    agent = make_agent(algo, cfg, rngs.agent, ov)
    current = "S0"
    models = {"S0": scenario_model("S0", cfg)}
    jstars = {"S0": J_star("S0", gamma, cfg)}

    returns = np.zeros(episodes, dtype=np.float64)
    lengths = np.zeros(episodes, dtype=np.int32)
    outcomes = np.zeros(episodes, dtype=np.int8)
    planning = np.zeros(episodes, dtype=np.int64)
    eval_ep: list[int] = []
    eval_rho: list[float] = []
    eval_visit_frac: list[float] = []
    streak = 0
    stopped_at = None
    t_train = 0.0
    t_eval = 0.0
    probe = {"enter_30": 0, "try_right": 0, "first_enter_ep": -1, "first_try_ep": -1} if visit_probe else None
    window = int(cfg.metrics.regret_window_episodes)
    policy_at_change = None
    q_at_change = None
    for ep in range(episodes):
        if (ep + 1) == int(change_episode) and policy_at_change is None:
            policy_at_change = np.asarray(agent.greedy_policy(), dtype=np.int64)
            q_at_change = np.asarray(agent.Q, dtype=np.float64)
        if scenario != "S0" and ep == change_episode:
            env.set_params(scenario_params(scenario, cfg))
            current = scenario
            models[current] = scenario_model(current, cfg)
            jstars[current] = J_star(current, gamma, cfg)
        t0 = time.perf_counter()
        use_probe = probe if probe is not None and change_episode <= ep < change_episode + window else None
        total, length, delivered, dead, plan = _run_episode(
            agent, env, episode_index=ep, probe=use_probe,
        )
        t_train += time.perf_counter() - t0
        returns[ep] = total
        lengths[ep] = length
        outcomes[ep] = 1 if delivered else (2 if dead else 0)
        planning[ep] = plan
        if (ep + 1) % eval_every == 0:
            t0 = time.perf_counter()
            rho = J_gamma(models[current], agent.greedy_policy(), gamma=gamma) / jstars[current]
            t_eval += time.perf_counter() - t0
            eval_ep.append(ep + 1)
            eval_rho.append(float(rho))
            n_pairs = int(cfg.env.n_q_values)
            n_env = int(cfg.env.n_states)
            if hasattr(agent, "n_sa"):
                eval_visit_frac.append(float(np.sum(agent.n_sa[:n_env] > 0) / n_pairs))
            else:
                eval_visit_frac.append(float("nan"))
            if stop_rule is not None:
                streak = streak + 1 if rho >= float(stop_rule["threshold"]) else 0
                if streak >= int(stop_rule["consecutive"]) and ep + 1 >= int(stop_rule["min_episodes"]):
                    stopped_at = ep + 1
                    break
    n = stopped_at if stopped_at is not None else episodes
    out: dict[str, Any] = {
        "algo": algo,
        "overrides": dict(overrides or {}),
        "scenario": scenario,
        "seed": int(seed),
        "episodes_run": int(n),
        "returns": returns[:n],
        "lengths": lengths[:n],
        "outcomes": outcomes[:n],
        "planning": planning[:n],
        "eval_episode": np.asarray(eval_ep, dtype=np.int64),
        "eval_rho": np.asarray(eval_rho, dtype=np.float64),
        "eval_visit_frac": np.asarray(eval_visit_frac, dtype=np.float64),
        "real_steps": int(lengths[:n].sum()),
        "planning_updates": int(planning[:n].sum()),
        "train_seconds": t_train,
        "eval_seconds": t_eval,
        "memory_bytes": int(agent.memory_bytes()),
        "stopped_early": stopped_at is not None,
        "cfg_fingerprint": cfg.fingerprint(),
        "manifest_sha256": guard.manifest_sha256 or live_manifest_sha256(),
        "modified_since_preregistration": bool(allow_modified) and 0 <= int(seed) <= 29,
        "modified_stamp": MODIFIED_STAMP if (bool(allow_modified) and 0 <= int(seed) <= 29) else "",
        "policy_at_change": (
            policy_at_change if policy_at_change is not None
            else np.asarray(agent.greedy_policy(), dtype=np.int64)
        ),
        "policy_final": np.asarray(agent.greedy_policy(), dtype=np.int64),
        "Q": np.asarray(agent.Q, dtype=np.float64),
        "Q_at_change": (
            q_at_change if q_at_change is not None
            else np.asarray(agent.Q, dtype=np.float64)
        ),
    }
    if probe is not None:
        out["enter_30"] = int(probe["enter_30"])
        out["try_right"] = int(probe["try_right"])
        out["first_enter_ep"] = int(probe["first_enter_ep"])
        out["first_try_ep"] = int(probe["first_try_ep"])
    if hasattr(agent, "diagnostics"):
        out.update(agent.diagnostics())
    return out
