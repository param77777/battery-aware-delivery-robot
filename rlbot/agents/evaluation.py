"""Agent factory and the episode runner (Stage B rewrite; ISSUES.md #16).

The runner passes ``terminated`` and ``truncated`` separately (bug 2): a true
terminal (delivery, death) ends the return; the 200-step time limit does not, so
the agents bootstrap from the last state. On truncation the runner still selects
the next action (without executing it) so on-policy agents can bootstrap from
``Q(s', a')``.

The factory builds every agent with Q0 = ``rl.initial_q`` (0) and an EXPLICIT
epsilon schedule (bug 1, bug 3); ``<name>_optimistic`` variants use
``rl.optimistic_q0``.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from rlbot.agents.tabular import (
    BaseTabularAgent,
    DynaQ,
    DynaQPlus,
    EpsilonSchedule,
    FirstVisitMonteCarlo,
    NStepSarsa,
    QLearning,
    Sarsa,
    STDyna,
    _parse_region_radius,
)
from rlbot.config import Config, load_config
from rlbot.env.robot_env import RobotEnv
from rlbot.paths import TABLES_DIR, ensure_dirs
from rlbot.physics.dynamics import nominal_params, scenario_params
from rlbot.seeding import make_rngs

__all__ = [
    "ALGORITHMS",
    "EpisodeSummary",
    "_agent_factory",
    "make_agent",
    "_run_episode",
    "train_agent_on_scenario",
    "run_agent_suite",
    "summarise_episodes",
    "write_csv",
]

ALGORITHMS = ("mc", "sarsa", "qlearn", "nstep", "dyna", "dynaplus", "stdyna")


@dataclass
class EpisodeSummary:
    algorithm: str
    scenario: str
    seed: int
    total_return: float
    length: int
    success: bool
    dead: bool
    delivery: bool
    planning_updates: int = 0
    episodes_to_90: float | None = None


def _region_override(ov: Mapping[str, Any], cfg: Config):
    """Explicit ``local_radius`` / ``region_mode`` wins; otherwise the config."""
    if "local_radius" in ov:
        return _parse_region_radius(ov["local_radius"])
    if "region_mode" in ov:
        return _parse_region_radius(ov["region_mode"])
    mode = getattr(cfg.st_dyna, "region_mode", None)
    if mode not in (None, ""):
        return _parse_region_radius(mode)
    return _parse_region_radius(cfg.st_dyna.local_radius)


def _global_bonus_override(ov: Mapping[str, Any], cfg: Config) -> bool | None:
    if "global_bonus_enabled" in ov:
        return bool(ov["global_bonus_enabled"])
    if "weak_global_bonus" in ov:
        return bool(ov["weak_global_bonus"])
    return None


def _agent_factory(
    name: str,
    n_states: int,
    n_actions: int,
    cfg: Config,
    rng: np.random.Generator,
    *,
    transition_baseline: np.ndarray | None = None,
    state_cells: tuple[tuple[int, int], ...] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> BaseTabularAgent:
    """Build an agent. ``overrides`` keys: gamma, alpha, epsilon, epsilon_schedule
    ("fixed" | "decay"), decay_episodes, initial_q, n_planning, n_step, kappa."""
    ov = dict(overrides or {})
    base = name
    optimistic = False
    if name.endswith("_optimistic"):
        base = name[: -len("_optimistic")]
        optimistic = True
    epsilon = float(ov.get("epsilon", cfg.rl.epsilon))
    schedule = EpsilonSchedule.from_config(
        cfg, kind=ov.get("epsilon_schedule", cfg.rl.epsilon_schedule), epsilon=epsilon,
        episodes=ov.get("decay_episodes"),
    )
    initial_q = float(ov.get("initial_q", cfg.rl.optimistic_q0 if optimistic else cfg.rl.initial_q))
    exploration = str(ov.get("exploration", cfg.rl.get("exploration", "epsilon") if "exploration" in cfg.rl else "epsilon"))
    ucb_c = float(ov.get("ucb_c", cfg.rl.ucb_c))
    common = dict(
        n_states=n_states, n_actions=n_actions, gamma=float(ov.get("gamma", cfg.rl.gamma)),
        alpha=float(ov.get("alpha", cfg.rl.alpha)), initial_q=initial_q, epsilon=epsilon,
        epsilon_schedule=schedule, rng=rng, cfg=cfg, exploration=exploration, ucb_c=ucb_c,
    )
    if base == "mc":
        agent: BaseTabularAgent = FirstVisitMonteCarlo(**common)
    elif base == "sarsa":
        agent = Sarsa(**common)
    elif base == "qlearn":
        agent = QLearning(**common)
    elif base == "nstep":
        agent = NStepSarsa(**common, n_steps=int(ov.get("n_step", cfg.rl.n_step)))
    elif base == "dyna":
        agent = DynaQ(**common, n_planning=int(ov.get("n_planning", cfg.rl.n_planning)))
    elif base == "dynaplus":
        agent = DynaQPlus(**common, n_planning=int(ov.get("n_planning", cfg.rl.n_planning)),
                          kappa=float(ov.get("kappa", cfg.rl.kappa)))
    elif base == "stdyna":
        from rlbot.env.grid import build_state_grid

        grid = build_state_grid(cfg)
        oracle_pairs = ov.get("oracle_pairs")
        oracle_region = None
        if oracle_pairs is not None:
            oracle_region = np.zeros((n_states, n_actions), dtype=bool)
            for pair in np.asarray(oracle_pairs, dtype=np.int64).ravel().tolist():
                state, action = divmod(int(pair), n_actions)
                if 0 <= state < n_states and 0 <= action < n_actions:
                    oracle_region[state, action] = True
        agent = STDyna(
            **common,
            n_planning=int(ov.get("n_planning", cfg.rl.n_planning)),
            kappa=float(ov.get("kappa", cfg.st_dyna.kappa)),
            surprise_threshold=float(ov.get("theta", cfg.st_dyna.theta)),
            local_radius=_region_override(ov, cfg),
            global_bonus_enabled=_global_bonus_override(ov, cfg),
            epsilon_boost=float(ov.get("epsilon_boost", cfg.st_dyna.epsilon_boost)),
            boost_decay_episodes=int(ov.get("boost_decay_episodes", cfg.st_dyna.boost_decay_episodes)),
            warmup_episodes=int(ov.get("warmup_episodes", cfg.st_dyna.warmup_episodes)),
            forget=bool(ov.get("forget", True)),
            local_bonus=bool(ov.get("local_bonus", cfg.st_dyna.local_bonus)),
            epsilon_boost_on=bool(ov.get("epsilon_boost_on", True)),
            weak_global_kappa=float(ov.get("weak_global_kappa", cfg.st_dyna.weak_global_kappa)),
            state_cells=grid.state_cells,
            n_levels=int(cfg.battery.n_levels),
            n_carry=int(cfg.env.n_carry),
            oracle_trigger=bool(ov.get("oracle_trigger", getattr(cfg.st_dyna, "oracle_trigger", False))),
            oracle_episode=ov.get("oracle_episode"),
            oracle_region=oracle_region,
            change_episode=ov.get("change_episode"),
        )
    else:
        raise ValueError(f"Unknown algorithm {name!r}")
    # Terminal model ids (580/581 when n_states = 582) are never visited: keep their
    # rows at 0 so that greedy_policy()/policy_value see the absorbing convention.
    if optimistic and n_states == int(cfg.env.n_states) + 2:
        agent.Q[int(cfg.env.n_states):] = 0.0
    return agent


def make_agent(name: str, cfg: Config, rng: np.random.Generator, overrides: Mapping[str, Any] | None = None):
    """Robot-task agent over the model's 582 state ids (580 + two terminal ids)."""
    return _agent_factory(name, int(cfg.env.n_states) + 2, int(cfg.env.n_actions), cfg, rng, overrides=overrides)


def _run_episode(agent: BaseTabularAgent, env, *, max_steps: int | None = None, state_override: int | None = None,
                 episode_index: int = 0, probe: dict | None = None) -> tuple[float, int, bool, bool, int]:
    """One learning episode. Returns (return, length, delivered, dead, planning updates)."""
    if state_override is not None:
        state, _ = env.reset(options={"state": int(state_override)})
    else:
        state, _ = env.reset()
    agent.begin_episode(episode_index)
    planning_before = int(getattr(agent, "planning_updates", 0))
    step_limit = int(env.max_steps if max_steps is None else max_steps)
    total = 0.0
    steps = 0
    info: dict = {}
    action = agent.choose_action(int(state))
    while True:
        if probe is not None:
            xy = env._xy[env._cell]
            if xy == (2, 0) and int(action) == 3:
                probe["try_right"] = int(probe.get("try_right", 0)) + 1
                if int(probe.get("first_try_ep", -1)) < 0:
                    probe["first_try_ep"] = int(episode_index)
            prev_xy = xy
        else:
            prev_xy = None
        next_state, reward, terminated, truncated, info = env.step(action)
        if probe is not None and prev_xy != (3, 0) and (info.get("x"), info.get("y")) == (3, 0):
            probe["enter_30"] = int(probe.get("enter_30", 0)) + 1
            if int(probe.get("first_enter_ep", -1)) < 0:
                probe["first_enter_ep"] = int(episode_index)
        total += float(reward)
        steps += 1
        terminated = bool(terminated)
        truncated = bool(truncated) or (not terminated and steps >= step_limit)
        # On truncation the next action is still selected (not executed) so that
        # on-policy targets can bootstrap from Q(s', a').
        next_action = None if terminated else agent.choose_action(int(next_state))
        agent.update(int(state), int(action), float(reward), int(next_state), terminated=terminated,
                     truncated=truncated, next_action=next_action)
        if terminated or truncated:
            break
        state = int(next_state)
        action = int(next_action)
    agent.end_episode()
    outcome = info.get("outcome")
    delivered = bool(info.get("delivered", False) or outcome == "delivered")
    dead = bool(info.get("dead", False) or outcome == "dead")
    return float(total), int(steps), delivered, dead, int(getattr(agent, "planning_updates", 0)) - planning_before


def _train_agent_with_context(name: str, algorithm: str, *, cfg: Config | None = None, seed: int = 0,
                              episodes: int = 50, start_state: int | None = None,
                              overrides: Mapping[str, Any] | None = None):
    cfg = cfg or load_config()
    rngs = make_rngs(base_seed=int(cfg.project.base_seed), run_id=int(seed), cfg=cfg)
    env = RobotEnv(cfg=cfg, rng=rngs.env)
    env.set_params(nominal_params(cfg))
    changed = scenario_params(name, cfg)
    agent = make_agent(algorithm, cfg, rngs.agent, overrides)
    summaries: list[EpisodeSummary] = []
    for episode in range(episodes):
        if name != "S0" and episode == int(cfg.scenarios.change_episode):
            env.set_params(changed)
        total, length, delivered, dead, planning = _run_episode(agent, env, state_override=start_state,
                                                                episode_index=episode)
        summaries.append(EpisodeSummary(algorithm, name, seed, total, length, delivered, dead, delivered, planning))
    return summaries, agent, env, rngs


def train_agent_on_scenario(name: str, algorithm: str, *, cfg: Config | None = None, seed: int = 0,
                            episodes: int = 50, start_state: int | None = None) -> list[EpisodeSummary]:
    return _train_agent_with_context(name, algorithm, cfg=cfg, seed=seed, episodes=episodes,
                                     start_state=start_state)[0]


def _evaluate_greedy(agent: BaseTabularAgent, env, *, episodes: int, rng: np.random.Generator) -> dict[str, float]:
    """Greedy rollouts without exploration or learning (sampled; prefer exact rho)."""
    env.set_rng(rng)
    returns, lengths, successes, deaths = [], [], [], []
    for _ in range(episodes):
        state, _ = env.reset()
        total = 0.0
        steps = 0
        while True:
            state, reward, terminated, truncated, info = env.step(int(np.argmax(agent.Q[int(state)])))
            total += float(reward)
            steps += 1
            if terminated or truncated:
                returns.append(total)
                lengths.append(steps)
                successes.append(float(info.get("delivered", False) or info.get("outcome") == "delivered"))
                deaths.append(float(info.get("dead", False) or info.get("outcome") == "dead"))
                break
    values = np.asarray(returns, dtype=float)
    return {
        "greedy_mean_return": float(np.mean(values)),
        "greedy_median_return": float(np.median(values)),
        "greedy_success_rate": float(np.mean(successes)),
        "greedy_death_rate": float(np.mean(deaths)),
        "greedy_mean_length": float(np.mean(lengths)),
    }


def summarise_episodes(summaries: list[EpisodeSummary]) -> dict[str, float | int]:
    returns = np.asarray([item.total_return for item in summaries], dtype=float)
    lengths = np.asarray([item.length for item in summaries], dtype=float)
    successes = np.asarray([1.0 if item.success else 0.0 for item in summaries])
    deaths = np.asarray([1.0 if item.dead else 0.0 for item in summaries])
    window = max(1, len(summaries) // 5)
    return {
        "mean_return": float(np.mean(returns)),
        "median_return": float(np.median(returns)),
        "std_return": float(np.std(returns)),
        "early_mean_return": float(np.mean(returns[:window])),
        "late_mean_return": float(np.mean(returns[-window:])),
        "return_improvement": float(np.mean(returns[-window:]) - np.mean(returns[:window])),
        "mean_length": float(np.mean(lengths)),
        "success_rate": float(np.mean(successes)),
        "early_success_rate": float(np.mean(successes[:window])),
        "late_success_rate": float(np.mean(successes[-window:])),
        "death_rate": float(np.mean(deaths)),
        "episodes": int(len(summaries)),
    }


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_agent_suite(algorithms: list[str], scenarios: list[str] | None = None, *, cfg: Config | None = None,
                    seeds: int = 5, episodes: int = 80, out_dir: str | None = None) -> list[dict[str, Any]]:
    """SMOKE TEST ONLY: a few short runs per algorithm. Not evidence (see docs/EVIDENCE.md)."""
    cfg = cfg or load_config()
    scenarios = scenarios or ["S0", "S1", "S2", "S3", "S4", "S5"]
    ensure_dirs()
    rows: list[dict[str, Any]] = []
    for alg in algorithms:
        for scenario in scenarios:
            for seed in range(seeds):
                summary, agent, env, rngs = _train_agent_with_context(scenario, alg, cfg=cfg, seed=seed,
                                                                      episodes=episodes)
                stats = summarise_episodes(summary)
                greedy = _evaluate_greedy(agent, env, episodes=int(cfg.rl.evaluation_episodes),
                                          rng=rngs.named("eval"))
                rows.append({"algorithm": alg, "scenario": scenario, "seed": seed, **stats, **greedy,
                             "smoke_test_only": True})
    target = Path(out_dir) if out_dir else TABLES_DIR / "smoke" / "robot_learning_smoke.csv"
    write_csv(rows, target)
    return rows
