"""Stage F training conditions. New file after the evaluation freeze.

H4/H5 are Amendment 3 in docs/PREREGISTRATION.md. This module does not change
the default learning loop in runner.py.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from rlbot.agents.evaluation import _run_episode, make_agent
from rlbot.agents.jobs import atomic_savez
from rlbot.config import Config, load_config
from rlbot.dp.value_iteration import J_gamma
from rlbot.env.robot_env import RobotEnv, decode
from rlbot.metrics.reference import J_star, scenario_model
from rlbot.paths import RAW_DIR
from rlbot.physics.dynamics import nominal_params
from rlbot.physics.energy import build_energy_model
from rlbot.seeding import make_rng, make_rngs

__all__ = [
    "CURRICULUM_BFS_RADIUS",
    "DR_STREAM",
    "job_path",
    "mu_for_slip",
    "near_dropoff_starts",
    "slip_at",
    "train_job",
]

# Amendment 3. Not a config key and not tuned.
CURRICULUM_BFS_RADIUS = 2
# Not the env stream (0) and not the agent stream (1).
DR_STREAM = 6


def job_path(spec: dict[str, Any]):
    subdir = str(spec.get("subdir", "stagef/e7"))
    algo = str(spec["algo"])
    mode = str(spec["mode"])
    seed = int(spec["seed"])
    return RAW_DIR / subdir / f"{algo}__{mode}__S0__seed{seed}.npz"


def slip_at(episode: int, schedule) -> float:
    """Step function: latest knot with knot_episode <= episode."""
    chosen = None
    for knot in schedule:
        knot_ep = int(knot[0])
        knot_slip = float(knot[1])
        if int(episode) >= knot_ep:
            chosen = knot_slip
        else:
            break
    if chosen is None:
        raise ValueError("slip schedule has no knot at or before this episode")
    return float(chosen)


def mu_for_slip(cfg: Config, slip: float) -> float:
    """Invert p_slip(mu) = base + gain * (mu_ref - mu), then check the clip."""
    phys = cfg.physics
    base = float(phys.p_slip_base)
    gain = float(phys.p_slip_gain)
    mu_ref = float(phys.mu_ref)
    if gain == 0.0:
        raise ValueError("p_slip_gain is 0; slip cannot be inverted")
    mu = mu_ref + (base - float(slip)) / gain
    got = build_energy_model(cfg).slip_prob(mu)
    if abs(got - float(slip)) > 1e-9:
        raise ValueError(f"slip invert failed: asked {slip}, physics returned {got} at mu {mu}")
    return float(mu)


def near_dropoff_starts(env: RobotEnv, radius: int) -> np.ndarray:
    """Legal start states whose cell is within ``radius`` BFS moves of drop-off."""
    dist = env.grid.distances(env.grid.dropoff)
    n_levels = int(env.cfg.battery.n_levels)
    n_carry = int(env.cfg.env.n_carry)
    keep: list[int] = []
    for state in np.asarray(env.start_states, dtype=np.int64):
        cell, _battery, _carry = decode(int(state), n_levels=n_levels, n_carry=n_carry)
        distance = int(dist[int(cell)])
        if 0 <= distance <= int(radius):
            keep.append(int(state))
    if not keep:
        raise RuntimeError("curriculum start set is empty")
    return np.asarray(keep, dtype=np.int64)


def _apply_condition(env: RobotEnv, cfg: Config, mode: str, episode: int, dr_rng) -> None:
    if mode == "nominal":
        if episode == 0:
            env.set_params(nominal_params(cfg))
        return
    if mode == "dr":
        mu_lo, mu_hi = (float(v) for v in cfg.randomisation.mu_range)
        e_lo, e_hi = (float(v) for v in cfg.randomisation.energy_factor_range)
        env.set_params_fields(
            mu=float(dr_rng.uniform(mu_lo, mu_hi)),
            energy_factor=float(dr_rng.uniform(e_lo, e_hi)),
            name="dr",
            randomized=True,
        )
        return
    if mode == "curriculum":
        slip = slip_at(episode, cfg.curriculum.slip_schedule)
        env.set_params_fields(
            mu=mu_for_slip(cfg, slip),
            energy_factor=1.0,
            name="curriculum",
            randomized=False,
        )
        if episode < int(cfg.curriculum.start_radius_episodes):
            env.start_states = near_dropoff_starts(env, CURRICULUM_BFS_RADIUS)
            env.n_start_states = int(env.start_states.size)
        return
    raise ValueError(f"unknown Stage F mode {mode!r}")


def train_job(spec: dict[str, Any]) -> str:
    """One Stage F run. Spawn-safe."""
    from rlbot.freeze import MODIFIED_STAMP, check_eval_seed, live_manifest_sha256

    path = job_path(spec)
    if path.exists():
        return f"{path.name} (cached)"
    cfg = load_config()
    seed = int(spec["seed"])
    allow = bool(spec.get("allow_modified", False))
    guard = check_eval_seed(seed, allow_modified=allow)
    mode = str(spec["mode"])
    episodes = int(spec["episodes"])
    eval_every = int(spec["eval_every"])
    rngs = make_rngs(base_seed=int(cfg.project.base_seed), run_id=seed, cfg=cfg)
    dr_rng = make_rng(int(cfg.project.base_seed), seed, DR_STREAM, extra={"nominal": 0, "dr": 1, "curriculum": 2}[mode])
    env = RobotEnv(cfg=cfg, rng=rngs.env)
    agent = make_agent(str(spec["algo"]), cfg, rngs.agent, spec.get("overrides") or {})
    model = scenario_model("S0", cfg)
    gamma = float(cfg.rl.gamma)
    j_star = J_star("S0", gamma, cfg)
    returns = np.zeros(episodes, dtype=np.float64)
    eval_ep: list[int] = []
    eval_rho: list[float] = []
    t0 = time.perf_counter()
    for ep in range(episodes):
        _apply_condition(env, cfg, mode, ep, dr_rng)
        total, _length, _delivered, _dead, _plan = _run_episode(agent, env, episode_index=ep)
        returns[ep] = total
        if (ep + 1) % eval_every == 0:
            rho = J_gamma(model, agent.greedy_policy(), gamma=gamma) / j_star
            eval_ep.append(ep + 1)
            eval_rho.append(float(rho))
    wall = time.perf_counter() - t0
    policy = np.asarray(agent.greedy_policy(), dtype=np.int64)
    atomic_savez(
        path,
        policy_final=policy,
        eval_episode=np.asarray(eval_ep, dtype=np.int64),
        eval_rho=np.asarray(eval_rho, dtype=np.float64),
        returns=returns,
        wall=np.asarray(wall),
        mode=np.asarray(mode),
        algo=np.asarray(str(spec["algo"])),
        seed=np.asarray(seed),
        cfg_fingerprint=np.asarray(cfg.fingerprint()),
        manifest_sha256=np.asarray(guard.manifest_sha256 or live_manifest_sha256()),
        modified_since_preregistration=np.asarray(bool(allow) and 0 <= seed <= 29),
    )
    stamp = f" {MODIFIED_STAMP}" if bool(allow) and 0 <= seed <= 29 else ""
    return f"{path.name} {wall:7.1f}s{stamp}"
