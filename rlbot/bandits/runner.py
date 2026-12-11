"""Bandit experiment runner.

Memory rule (from the project spec): never store a ``(runs, steps)`` array.
Instead we keep per-step sums and sums of squares across runs -- enough for the
mean and its standard error at every step -- plus a handful of per-run scalars
(shape ``(runs,)``) that the bootstrap CIs are computed from.

RNG discipline: the testbed draws from the ``testbed`` stream and each method from
its own ``bandit`` stream slot (``extra=method_index``), so methods never share
random numbers and the same study seed reproduces exactly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from rlbot.bandits.agents import BanditAgent
from rlbot.bandits.testbed import BanditTestbed
from rlbot.config import Config, load_config
from rlbot.seeding import STREAMS, make_rng

__all__ = ["BanditResult", "run_bandit", "PER_RUN_KEYS"]

AgentFactory = Callable[[], BanditAgent]
TestbedFactory = Callable[[np.random.Generator], BanditTestbed]

PER_RUN_KEYS: tuple[str, ...] = (
    "reward_early",    # mean reward over the first `early_window` steps
    "reward_late",     # mean reward over the last `late_window` steps
    "reward_all",      # mean reward over all steps
    "optimal_late",    # fraction of optimal actions over the last window
    "optimal_all",     # fraction of optimal actions overall
    "regret_all",      # cumulative expected regret (sum of instantaneous)
)


@dataclass
class BanditResult:
    """One method on one study: stepwise accumulators + per-run scalars."""

    name: str
    steps: int
    runs: int
    k: int
    reward_sum: np.ndarray
    reward_sq_sum: np.ndarray
    optimal_count: np.ndarray
    regret_sum: np.ndarray
    per_run: dict[str, np.ndarray]
    meta: dict[str, Any] = field(default_factory=dict)

    # -- stepwise curves --------------------------------------------------
    def mean_reward(self) -> np.ndarray:
        """Average reward at each step across runs."""
        return self.reward_sum / self.runs

    def se_reward(self) -> np.ndarray:
        """Standard error of the average reward at each step (across runs)."""
        mean = self.mean_reward()
        var = np.maximum(self.reward_sq_sum / self.runs - mean**2, 0.0)
        return np.sqrt(var / self.runs)

    def pct_optimal(self) -> np.ndarray:
        """Fraction of runs that chose an optimal action at each step."""
        return self.optimal_count / self.runs

    def mean_regret(self) -> np.ndarray:
        """Expected instantaneous regret at each step (per run)."""
        return self.regret_sum / self.runs

    def cumulative_mean_reward(self) -> np.ndarray:
        """Running average reward over steps 1..t (the usual Ch. 2 curve)."""
        return np.cumsum(self.mean_reward()) / np.arange(1, self.steps + 1)

    def moving_average(self, window: int = 100) -> np.ndarray:
        """Moving average of the per-step average reward."""
        window = int(min(window, self.steps))
        kernel = np.ones(window) / window
        return np.convolve(self.mean_reward(), kernel, mode="valid")

    # -- scalars ----------------------------------------------------------
    def scalars(self) -> dict[str, float]:
        """Per-run means of the summary metrics (no CIs here)."""
        out = {key: float(np.mean(self.per_run[key])) for key in PER_RUN_KEYS}
        out["cum_regret_per_step"] = float(np.mean(self.per_run["regret_all"]) / self.steps)
        return out

    # -- persistence ------------------------------------------------------
    def to_npz(self, path: str | Path) -> Path:
        """Save accumulators + per-run scalars so reruns can skip the work."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "reward_sum": self.reward_sum,
            "reward_sq_sum": self.reward_sq_sum,
            "optimal_count": self.optimal_count,
            "regret_sum": self.regret_sum,
            "meta_json": np.array(json.dumps(self.meta)),
            "identity": np.array(json.dumps({"name": self.name, "steps": self.steps,
                                             "runs": self.runs, "k": self.k})),
        }
        for key in PER_RUN_KEYS:
            payload[f"per_run:{key}"] = self.per_run[key]
        np.savez_compressed(path, **payload)
        return path

    @classmethod
    def from_npz(cls, path: str | Path) -> "BanditResult":
        with np.load(Path(path), allow_pickle=False) as data:
            identity = json.loads(str(data["identity"]))
            per_run = {key: data[f"per_run:{key}"] for key in PER_RUN_KEYS}
            return cls(
                name=identity["name"],
                steps=int(identity["steps"]),
                runs=int(identity["runs"]),
                k=int(identity["k"]),
                reward_sum=data["reward_sum"],
                reward_sq_sum=data["reward_sq_sum"],
                optimal_count=data["optimal_count"],
                regret_sum=data["regret_sum"],
                per_run=per_run,
                meta=json.loads(str(data["meta_json"])),
            )

    def matches(self, name: str, steps: int, runs: int, k: int) -> bool:
        """True when a cached npz file describes exactly this run."""
        return (self.name, self.steps, self.runs, self.k) == (name, int(steps), int(runs), int(k))


def run_bandit(
    agent_factory: AgentFactory,
    testbed_factory: TestbedFactory,
    steps: int,
    runs: int,
    seed: int,
    *,
    name: str = "agent",
    method_index: int = 0,
    cfg: Config | None = None,
    base_seed: int | None = None,
    early_window: int = 100,
    late_window: int = 100,
) -> BanditResult:
    """Run one method on ``runs`` parallel bandit problems for ``steps`` steps.

    ``seed`` is the study index: the testbed stream is ``(base_seed, seed,
    testbed)`` and this method's agent stream is ``(base_seed, seed, bandit,
    extra=method_index)``. Two methods in the same study therefore see identical
    q* trajectories, which is what makes the comparison paired and fair.
    """
    if cfg is None:
        cfg = load_config()
    if base_seed is None:
        base_seed = int(cfg.project.base_seed)

    testbed = testbed_factory(make_rng(base_seed, seed, STREAMS["testbed"]))
    agent = agent_factory()
    agent_rng = make_rng(base_seed, seed, STREAMS["bandit"], extra=method_index)
    if agent.runs != runs:
        raise ValueError(f"agent has {agent.runs} runs, runner asked for {runs}")

    reward_sum = np.zeros(steps)
    reward_sq_sum = np.zeros(steps)
    optimal_count = np.zeros(steps)
    regret_sum = np.zeros(steps)
    per_run = {key: np.zeros(runs) for key in PER_RUN_KEYS}

    for t in range(steps):
        actions = agent.select(agent_rng)
        # Judge optimality and regret against the q* the agent acted on, i.e.
        # before the non-stationary drift inside pull().
        best = testbed.best_q()
        chosen = testbed.q_of(actions)
        optimal = testbed.is_optimal(actions)
        rewards = testbed.pull(actions)
        agent.update(actions, rewards)

        reward_sum[t] = float(rewards.sum())
        reward_sq_sum[t] = float((rewards**2).sum())
        optimal_count[t] = int(optimal.sum())
        regret_sum[t] = float((best - chosen).sum())
        per_run["reward_all"] += rewards
        per_run["optimal_all"] += optimal
        per_run["regret_all"] += best - chosen
        if t < early_window:
            per_run["reward_early"] += rewards
        if t >= steps - late_window:
            per_run["reward_late"] += rewards
            per_run["optimal_late"] += optimal

    per_run["reward_early"] /= float(min(early_window, steps))
    per_run["reward_late"] /= float(min(late_window, steps))
    per_run["reward_all"] /= float(steps)
    per_run["optimal_late"] /= float(min(late_window, steps))
    per_run["optimal_all"] /= float(steps)

    return BanditResult(
        name=name,
        steps=int(steps),
        runs=int(runs),
        k=int(agent.k),
        reward_sum=reward_sum,
        reward_sq_sum=reward_sq_sum,
        optimal_count=optimal_count,
        regret_sum=regret_sum,
        per_run=per_run,
        meta={
            "name": name,
            "steps": int(steps),
            "runs": int(runs),
            "k": int(agent.k),
            "study_seed": int(seed),
            "base_seed": int(base_seed),
            "method_index": int(method_index),
            "early_window": int(early_window),
            "late_window": int(late_window),
        },
    )


def cache_path(raw_dir: Path, study_key: str, label: str, runs: int, steps: int) -> Path:
    """File name for one cached (study, method) result.

    The size is part of the name, so a ``--quick`` run and a full run cache side
    by side instead of overwriting each other.
    """
    safe = "".join(ch if ch.isalnum() else "_" for ch in label)
    return raw_dir / f"{study_key}__{safe}__r{int(runs)}s{int(steps)}.npz"


def load_or_run(
    *,
    raw_dir: Path,
    key: str,
    label: str,
    agent_factory: AgentFactory,
    testbed_factory: TestbedFactory,
    steps: int,
    runs: int,
    seed: int,
    method_index: int,
    cfg: Config,
    force: bool = False,
    expected_k: int | None = None,
    extra_meta: Mapping[str, Any] | None = None,
) -> BanditResult:
    """Return the cached result if it exists and matches, else compute and save.

    The cache is invalidated when any of (label, steps, runs, k) changes, so a
    ``--quick`` run never poisons a full run (and vice versa).
    """
    path = cache_path(raw_dir, key, label, runs, steps)
    if path.exists() and not force:
        cached = BanditResult.from_npz(path)
        if cached.matches(label, steps, runs, expected_k if expected_k is not None else cached.k):
            return cached
    result = run_bandit(
        agent_factory,
        testbed_factory,
        steps,
        runs,
        seed,
        name=label,
        method_index=method_index,
        cfg=cfg,
        early_window=int(cfg.bandits.summary.early_window),
        late_window=int(cfg.bandits.summary.late_window),
    )
    if extra_meta:
        result.meta.update(dict(extra_meta))
    result.to_npz(path)
    return result
