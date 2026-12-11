"""Deterministic, reproducible RNG creation.

Specification: ``np.random.default_rng(SeedSequence([base_seed, run_id]))``.
We extend it with two optional slots so that different sources of randomness
never share a stream -- a leak between them would make "same seed" comparisons
meaningless:

    default_rng(SeedSequence([base_seed, run_id, stream, extra]))

``stream=None`` (and ``extra=None``) reproduces the specification literally:
the sequence is then exactly ``SeedSequence([base_seed, run_id])``.
``extra`` exists so that, for example, each bandit method inside one study gets
its own agent stream without touching another method's stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from rlbot.config import Config, load_config

__all__ = ["STREAMS", "Rngs", "make_seed_sequence", "make_rng", "make_rngs"]

# Named streams: never reuse a stream for two different sources of randomness.
STREAMS: Mapping[str, int] = {
    "env": 0,       # slip, stochastic battery drop, episode starts
    "agent": 1,     # exploration, tie-breaking, planning sample order
    "model": 2,     # model-based sampling that is not the agent's policy
    "bandit": 3,    # bandit agent exploration
    "eval": 4,      # evaluation rollouts / bootstrap resampling
    "testbed": 5,   # bandit testbed q*, rewards, random-walk drift
}


def make_seed_sequence(
    base_seed: int,
    run_id: int,
    stream: int | None = None,
    extra: int | None = None,
) -> np.random.SeedSequence:
    """SeedSequence for one (base_seed, run_id, stream, extra) tuple."""
    for label, value in (("base_seed", base_seed), ("run_id", run_id)):
        if not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{label} must be a non-negative int, got {value!r}")
    if stream is None and extra is not None:
        raise ValueError("extra requires an explicit stream")
    entropy = [int(base_seed), int(run_id)]
    if stream is not None:
        if not isinstance(stream, (int, np.integer)) or stream < 0:
            raise ValueError(f"stream must be a non-negative int, got {stream!r}")
        entropy.append(int(stream))
        if extra is not None:
            if not isinstance(extra, (int, np.integer)) or extra < 0:
                raise ValueError(f"extra must be a non-negative int, got {extra!r}")
            entropy.append(int(extra))
    return np.random.SeedSequence(entropy)


def make_rng(
    base_seed: int,
    run_id: int,
    stream: int | None = None,
    extra: int | None = None,
) -> np.random.Generator:
    """One fresh generator for a single purpose (see module docstring)."""
    return np.random.default_rng(make_seed_sequence(base_seed, run_id, stream, extra))


@dataclass(frozen=True)
class Rngs:
    """Independent generators handed to one run.

    ``env`` and ``agent`` are separate objects on purpose: the agent's
    exploration must not shift the environment's slip sequence.
    """

    env: np.random.Generator
    agent: np.random.Generator
    base_seed: int
    run_id: int

    def named(self, name: str) -> np.random.Generator:
        """Fetch an extra named stream (see :data:`STREAMS`); env/agent reuse."""
        if name == "env":
            return self.env
        if name == "agent":
            return self.agent
        if name not in STREAMS:
            raise KeyError(f"unknown stream {name!r}; known: {sorted(STREAMS)}")
        return make_rng(self.base_seed, self.run_id, STREAMS[name])

    def as_dict(self) -> dict[str, int]:
        return {"base_seed": self.base_seed, "run_id": self.run_id}


def make_rngs(
    base_seed: int | None = None,
    run_id: int = 0,
    cfg: Config | None = None,
) -> Rngs:
    """Create the env/agent generator pair for one run.

    ``base_seed`` defaults to ``project.base_seed`` from the config, so
    ``make_rngs(run_id=7)`` is the canonical call inside experiments.
    """
    if cfg is None:
        cfg = load_config()
    if base_seed is None:
        base_seed = int(cfg.project.base_seed)
    streams = cfg.seeds.rng_streams
    return Rngs(
        env=make_rng(base_seed, run_id, int(streams["env"])),
        agent=make_rng(base_seed, run_id, int(streams["agent"])),
        base_seed=int(base_seed),
        run_id=int(run_id),
    )
