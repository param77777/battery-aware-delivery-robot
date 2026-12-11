"""Typed, attribute-accessible access to ``configs/default.yaml``.

Design rules
------------
* ``configs/default.yaml`` is the ONLY place numeric constants live.
* Loading is cached, so repeated ``load_config()`` calls in a sweep are cheap.
* A :class:`Config` is read-only; experiment-specific changes go through
  :meth:`Config.override`, which returns a NEW config (deep merge). This keeps
  runs reproducible: the exact config used by a run can be hashed and stored.
* :func:`validate_config` fails fast on drift between derived constants, e.g.
  ``env.n_states`` must equal ``state_cells * battery levels * carry values``.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable, Iterator, Mapping

import yaml

from rlbot import paths

__all__ = [
    "Config",
    "Scenario",
    "load_config",
    "validate_config",
    "clear_config_cache",
    "scenario_names",
    "get_scenario",
]


class Config(Mapping[str, Any]):
    """Immutable nested mapping with attribute access (``cfg.env.max_steps``)."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any]) -> None:
        # Store a private deep copy: a Config can never be mutated from outside.
        object.__setattr__(self, "_data", copy.deepcopy(dict(data)))

    # -- mapping protocol -------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        return _wrap(self._data[key])

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __getattr__(self, name: str) -> Any:
        try:
            return _wrap(self._data[name])
        except KeyError as exc:  # pragma: no cover - programming error
            raise AttributeError(
                f"config key {name!r} not found; available: {sorted(self._data)}"
            ) from exc

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __repr__(self) -> str:
        return f"Config({sorted(self._data)})"

    # -- helpers ----------------------------------------------------------
    def get_path(self, dotted: str, default: Any = None) -> Any:
        """Fetch a nested value with a dotted path, e.g. ``"rl.alpha"``."""
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, Config) or part not in node:
                return default
            node = node[part]
        return node

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict copy (JSON/YAML serialisable)."""
        return copy.deepcopy(self._data)

    def override(self, overrides: Mapping[str, Any] | None = None) -> "Config":
        """Return a new Config with ``overrides`` deep-merged in."""
        if not overrides:
            return self
        merged = _deep_merge(self._data, dict(overrides))
        return Config(merged)

    def fingerprint(self, length: int = 12) -> str:
        """Stable hash of the config: used to tag result files."""
        blob = json.dumps(self._data, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:length]

    def dump_yaml(self, indent: int = 2) -> str:
        return yaml.safe_dump(self._data, sort_keys=False, indent=indent)


def _wrap(value: Any) -> Any:
    """Wrap nested dicts as Config, leave everything else untouched."""
    if isinstance(value, Config):
        return value
    if isinstance(value, Mapping):
        return Config(value)
    return value


def _deep_merge(base: dict[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``patch`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in patch.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, Mapping):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


@dataclass(frozen=True)
class Scenario:
    """One world-change scenario, parsed from the config.

    Absent fields mean "no change": the semantics are applied by ``RobotEnv``.
    """

    name: str
    description: str
    tuning_only: bool
    change_episode: int
    add_walls: tuple[tuple[int, int], ...] = ()
    remove_walls: tuple[tuple[int, int], ...] = ()
    energy_factor: float = 1.0
    charger_cell: tuple[int, int] | None = None
    mu: float | None = None

    @property
    def is_local_change(self) -> bool:
        """True when the change touches only a few cells (map/charger moves)."""
        return bool(self.add_walls or self.remove_walls or self.charger_cell)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "tuning_only": self.tuning_only,
            "change_episode": self.change_episode,
            "add_walls": [list(w) for w in self.add_walls],
            "remove_walls": [list(w) for w in self.remove_walls],
            "energy_factor": self.energy_factor,
            "charger_cell": list(self.charger_cell) if self.charger_cell else None,
            "mu": self.mu,
        }


def scenario_names(cfg: Config, include_tuning: bool = True) -> list[str]:
    """Scenario keys in a stable order (S0..S6)."""
    names = list(cfg.scenarios.list.keys())
    if include_tuning:
        return names
    return [n for n in names if not cfg.scenarios.list[n].get("tuning_only", False)]


def get_scenario(cfg: Config, name: str) -> Scenario:
    """Build a :class:`Scenario` from the config entry ``name``."""
    raw = cfg.scenarios.list.get(name)
    if raw is None:
        raise KeyError(f"unknown scenario {name!r}; known: {scenario_names(cfg)}")
    walls = tuple(tuple(int(v) for v in w) for w in raw.get("add_walls", ()))
    removed = tuple(tuple(int(v) for v in w) for w in raw.get("remove_walls", ()))
    charger = raw.get("charger_cell")
    return Scenario(
        name=name,
        description=str(raw.get("description", "")),
        tuning_only=bool(raw.get("tuning_only", False)),
        change_episode=int(cfg.scenarios.change_episode),
        add_walls=walls,
        remove_walls=removed,
        energy_factor=float(raw.get("energy_factor", 1.0)),
        charger_cell=(int(charger[0]), int(charger[1])) if charger else None,
        mu=float(raw["mu"]) if "mu" in raw else None,
    )


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------
@lru_cache(maxsize=32)
def _load_cached(path_str: str, overrides_json: str) -> Config:
    with open(path_str, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    cfg = Config(data)
    if overrides_json:
        cfg = cfg.override(json.loads(overrides_json))
    validate_config(cfg)
    return cfg


def load_config(
    path: str | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Config:
    """Load (and validate) the default config, optionally with overrides.

    Overrides are deep-merged, so ``{"rl": {"alpha": 0.2}}`` only changes alpha.
    """
    cfg_path = str(path) if path else str(paths.DEFAULT_CONFIG_PATH)
    overrides_json = json.dumps(overrides, sort_keys=True) if overrides else ""
    return _load_cached(cfg_path, overrides_json)


def clear_config_cache() -> None:
    """Drop the loaded-config cache after rewriting ``configs/default.yaml``."""
    _load_cached.cache_clear()


def validate_config(cfg: Config) -> None:
    """Fail fast on inconsistent constants.

    Structural and drift-only: physics/map invariants that need the grid or the
    energy formulas live in :mod:`rlbot.env.grid` and
    :mod:`rlbot.physics.energy`, and are checked by the test suite.
    """
    required = ("project", "env", "physics", "battery", "reward", "scenarios", "rl", "bandits")
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"config is missing required sections: {missing}")

    if cfg.project.base_seed < 0:
        raise ValueError("project.base_seed must be >= 0 (SeedSequence requirement)")

    lo, hi = cfg.env.start_battery_range
    n_levels = int(cfg.battery.n_levels)
    if not 0 <= lo <= hi <= n_levels - 1:
        raise ValueError(f"env.start_battery_range {lo, hi} outside 0..{n_levels - 1}")

    # Derived state-space constants must agree with each other.
    derived_states = int(cfg.env.state_cells) * n_levels * int(cfg.env.n_carry)
    if int(cfg.env.n_states) != derived_states:
        raise ValueError(
            f"env.n_states={cfg.env.n_states} but state_cells*n_levels*n_carry={derived_states}"
        )
    derived_q = derived_states * int(cfg.env.n_actions)
    if int(cfg.env.n_q_values) != derived_q:
        raise ValueError(
            f"env.n_q_values={cfg.env.n_q_values} but n_states*n_actions={derived_q}"
        )
    if int(cfg.hardware.policy_bytes) != derived_states:
        raise ValueError("hardware.policy_bytes must equal env.n_states (one int8 per state)")
    if int(cfg.env.start_cells) > int(cfg.env.base_free_cells):
        raise ValueError("env.start_cells cannot exceed env.base_free_cells")
    expected_starts = int(cfg.env.base_free_cells) - len(cfg.env.start_exclude_cells)
    if int(cfg.env.start_cells) != expected_starts:
        raise ValueError(
            f"env.start_cells={cfg.env.start_cells} but base_free_cells minus "
            f"start_exclude_cells={expected_starts}"
        )
    if int(cfg.env.state_cells) < int(cfg.env.base_free_cells):
        raise ValueError("the state space cannot be smaller than the base map's free cells")

    change_ep = int(cfg.scenarios.change_episode)
    total_ep = int(cfg.scenarios.total_episodes)
    if not 0 < change_ep < total_ep:
        raise ValueError(f"need 0 < change_episode < total_episodes, got {change_ep}/{total_ep}")

    tuning_seeds = set(cfg.seeds.tuning)
    eval_seeds = set(cfg.seeds.eval)
    overlap = tuning_seeds & eval_seeds
    if overlap:
        raise ValueError(f"tuning and evaluation seeds must be disjoint: {sorted(overlap)}")
    streams = list(cfg.seeds.rng_streams.values())
    if len(set(streams)) != len(streams):
        raise ValueError("two components share an RNG stream number")

    names: Iterable[str] = cfg.scenarios.list.keys()
    if not list(names)[0].startswith("S0"):
        raise ValueError("scenarios must start with S0 (the control condition)")

    if cfg.battery.taper_threshold > cfg.battery.full_level:
        raise ValueError("battery.taper_threshold must be <= battery.full_level")

    exploration = str(cfg.rl.get("exploration", "epsilon")) if "exploration" in cfg.rl else "epsilon"
    if exploration not in ("epsilon", "ucb"):
        raise ValueError("rl.exploration must be 'epsilon' or 'ucb'")

    if cfg.st_dyna.n_sa_min < 1:
        raise ValueError("st_dyna.n_sa_min must be >= 1")
    if not 0.0 < cfg.st_dyna.ema_slow < cfg.st_dyna.ema_fast < 1.0:
        raise ValueError("need 0 < ema_slow < ema_fast < 1 for a meaningful baseline")
    t_pre = int(cfg.scenarios.change_episode)
    if int(cfg.st_dyna.warmup_episodes) != t_pre // 10:
        raise ValueError("st_dyna.warmup_episodes must be 10% of T_pre")
    if int(cfg.st_dyna.boost_decay_episodes) < 1:
        raise ValueError("st_dyna.boost_decay_episodes must be >= 1")
    if int(cfg.st_dyna.max_false_alerts_s0) < 0:
        raise ValueError("st_dyna.max_false_alerts_s0 must be >= 0")

    if int(cfg.env.rng_block) < 1:
        raise ValueError("env.rng_block must be >= 1")

    _validate_bandits(cfg)
    _validate_dp_and_gates(cfg)


def _validate_dp_and_gates(cfg: Config) -> None:
    """DP tolerances and the Phase-2 gate thresholds."""
    dp = cfg.dp
    if not 0.0 < float(dp.gamma) < 1.0:
        raise ValueError("dp.gamma must be in (0, 1)")
    if float(dp.tol) <= 0.0 or float(dp.theta) <= 0.0:
        raise ValueError("dp.tol and dp.theta must be > 0")
    if float(dp.tie_tol) <= 0.0:
        raise ValueError("dp.tie_tol must be > 0")
    if int(dp.max_sweeps) < 1:
        raise ValueError("dp.max_sweeps must be >= 1")

    gates = cfg.gates
    if int(gates.slow_samples) < 30:
        raise ValueError("gates.slow_samples must be >= 30 for a usable chi-square")
    if int(gates.slow_pairs) < 1:
        raise ValueError("gates.slow_pairs must be >= 1")
    if int(gates.mc_episodes) < 100:
        raise ValueError("gates.mc_episodes must be >= 100")
    if not 0.0 < float(gates.alpha) < 1.0:
        raise ValueError("gates.alpha must be in (0, 1)")
    if not 0.0 < float(gates.min_success_s0) < 1.0:
        raise ValueError("gates.min_success_s0 must be in (0, 1)")
    if not 0.0 < float(gates.min_death_low_battery) < 1.0:
        raise ValueError("gates.min_death_low_battery must be in (0, 1)")
    levels = [int(v) for v in gates.low_battery_levels]
    if not levels or any(not 0 <= v <= int(cfg.battery.n_levels) - 1 for v in levels):
        raise ValueError("gates.low_battery_levels must be valid battery levels")
    if int(gates.benchmark_steps) < 1000:
        raise ValueError("gates.benchmark_steps must be >= 1000")
    if int(gates.min_steps_per_second) < 1:
        raise ValueError("gates.min_steps_per_second must be >= 1")

    if str(gates.reward_z_rule) != "bonferroni":
        raise ValueError("gates.reward_z_rule must be 'bonferroni' (Holm-equivalent for the max |z|)")

    _validate_metrics_and_analysis(cfg)

    if int(cfg.figures.filmstrip_panels) < 1:
        raise ValueError("figures.filmstrip_panels must be >= 1")
    if int(cfg.figures.rollouts.max_frames) < int(cfg.figures.filmstrip_panels):
        raise ValueError("figures.rollouts.max_frames must cover the filmstrip panels")


def _validate_metrics_and_analysis(cfg: Config) -> None:
    """The primary metric is rho; severity thresholds must be ordered."""
    met = cfg.metrics
    if str(met.primary) != "rho":
        raise ValueError("metrics.primary must be 'rho' (J / J*), see ISSUES.md #12")
    if str(met.secondary) != "blind_normalised" or str(met.reference_only) != "random_normalised":
        raise ValueError("metrics.secondary/reference_only must be blind_normalised/random_normalised")
    if not 0.0 < float(met.rho_threshold) <= 1.0:
        raise ValueError("metrics.rho_threshold must be in (0, 1]")
    if int(met.rho_consecutive) < 1:
        raise ValueError("metrics.rho_consecutive must be >= 1")
    if int(met.eval_every_episodes) < 1:
        raise ValueError("metrics.eval_every_episodes must be >= 1")
    if int(met.recovery_smooth_window_episodes) < int(met.eval_every_episodes):
        raise ValueError("metrics.recovery_smooth_window_episodes must cover at least one evaluation step")
    thresholds = [float(v) for v in met.recovery_thresholds]
    if thresholds != sorted(set(thresholds)) or any(not 0.0 < v <= 1.0 for v in thresholds):
        raise ValueError("metrics.recovery_thresholds must be unique, sorted values in (0, 1]")
    if float(met.rho_threshold) not in thresholds:
        raise ValueError("metrics.recovery_thresholds must include metrics.rho_threshold")
    if int(met.regret_window_episodes) != int(cfg.scenarios.change_episode) // 5:
        raise ValueError("metrics.regret_window_episodes must be 20% of T_pre")
    sev = cfg.analysis.severity
    if not float(sev.moderate_min_rho) < float(sev.mild_min_rho) <= 1.0:
        raise ValueError("need analysis.severity.moderate_min_rho < mild_min_rho <= 1")
    if float(sev.mild_min_rho) != float(met.rho_threshold):
        raise ValueError("analysis.severity.mild_min_rho must equal metrics.rho_threshold "
                         "(mild <=> the frozen policy never drops below the 90% line)")
    d1 = cfg.dp.d1
    if any(not 0.0 < float(g) < 1.0 for g in d1.gammas):
        raise ValueError("dp.d1.gammas must lie in (0, 1)")
    if any(int(k) < 1 for k in d1.mpi_k):
        raise ValueError("dp.d1.mpi_k must be >= 1")


def _validate_bandits(cfg: Config) -> None:
    """Bandit testbed sanity, so an E1 run cannot start from nonsense."""
    band = cfg.bandits
    if int(band.k_arms) < 2:
        raise ValueError("bandits.k_arms must be >= 2")
    for key in ("runs", "steps", "ns_steps", "long_steps"):
        if int(band[key]) < 1:
            raise ValueError(f"bandits.{key} must be >= 1")

    epsilons = [float(e) for e in band.sample_avg_epsilons]
    if any(not 0.0 <= e <= 1.0 for e in epsilons):
        raise ValueError("bandits.sample_avg_epsilons must lie in [0, 1]")
    if not any(e > 0.0 for e in epsilons):
        raise ValueError("at least one epsilon must be > 0, else nothing explores")

    if float(band.constant_alpha) <= 0.0:
        raise ValueError("bandits.constant_alpha must be > 0")
    if float(band.random_walk_sigma) < 0.0:
        raise ValueError("bandits.random_walk_sigma must be >= 0")
    if float(band.ucb_c) < 0.0:
        raise ValueError("bandits.ucb_c must be >= 0")
    if any(float(a) <= 0.0 for a in band.gradient_alphas):
        raise ValueError("bandits.gradient_alphas must all be > 0")
    if float(band.q_star_sd) <= 0.0:
        raise ValueError("bandits.q_star_sd must be > 0")
    if float(band.reward_sd) < 0.0:
        raise ValueError("bandits.reward_sd must be >= 0")

    param = band.parameter_study
    for key in ("epsilons", "gradient_alphas", "ucb_c", "optimistic_q0"):
        values = [float(v) for v in param[key]]
        if not values or any(v <= 0.0 for v in values):
            raise ValueError(f"bandits.parameter_study.{key} must be a non-empty positive grid")
        if int(param.steps) < 1:
            raise ValueError("bandits.parameter_study.steps must be >= 1")

    summary = band.summary
    if not 0.0 < float(summary.ci) < 1.0:
        raise ValueError("bandits.summary.ci must be in (0, 1)")
    if int(summary.bootstrap_resamples) < 100:
        raise ValueError("bandits.summary.bootstrap_resamples must be >= 100")
    if int(summary.early_window) < 1 or int(summary.late_window) < 1:
        raise ValueError("bandits.summary windows must be >= 1")

    for key in ("runs", "steps", "ns_steps", "long_steps"):
        if int(band.quick[key]) < 1:
            raise ValueError(f"bandits.quick.{key} must be >= 1")
        if int(band.quick[key]) >= int(band[key]):
            raise ValueError(f"bandits.quick.{key} must be smaller than bandits.{key}")
