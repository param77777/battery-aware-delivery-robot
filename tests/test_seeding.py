"""Seeding: spec formula, stream independence, reproducibility, validation."""

from __future__ import annotations

import numpy as np
import pytest

from rlbot.config import Config
from rlbot.seeding import STREAMS, make_rng, make_rngs, make_seed_sequence


def test_spec_formula_without_stream() -> None:
    """Spec: default_rng(SeedSequence([base_seed, run_id]))."""
    expected = np.random.default_rng(np.random.SeedSequence([3, 7])).random(5)
    got = make_rng(3, 7).random(5)
    assert np.array_equal(got, expected)


def test_stream_is_the_third_seed_sequence_entropy_element() -> None:
    expected = np.random.default_rng(np.random.SeedSequence([3, 7, 1])).random(5)
    assert np.array_equal(make_rng(3, 7, stream=1).random(5), expected)


def test_extra_is_the_fourth_entropy_element() -> None:
    expected = np.random.default_rng(np.random.SeedSequence([3, 7, 3, 2])).random(5)
    assert np.array_equal(make_rng(3, 7, stream=3, extra=2).random(5), expected)
    assert not np.array_equal(
        make_rng(3, 7, stream=3, extra=2).random(5), make_rng(3, 7, stream=3, extra=0).random(5)
    )


def test_sequence_entropy_shapes() -> None:
    assert list(make_seed_sequence(1, 2).spawn_key) == []
    assert make_seed_sequence(1, 2, 3).n_children_spawned == 0
    assert make_seed_sequence(1, 2).generate_state(2).shape == (2,)


def test_same_seed_gives_identical_streams() -> None:
    a = make_rng(0, 5, stream=STREAMS["env"]).random(10)
    b = make_rng(0, 5, stream=STREAMS["env"]).random(10)
    assert np.array_equal(a, b)


def test_different_run_id_and_stream_differ() -> None:
    base = make_rng(0, 5, stream=0).random(10)
    assert not np.array_equal(base, make_rng(0, 6, stream=0).random(10))
    assert not np.array_equal(base, make_rng(0, 5, stream=1).random(10))
    assert not np.array_equal(base, make_rng(1, 5, stream=0).random(10))


def test_env_and_agent_streams_are_independent(cfg: Config) -> None:
    r = make_rngs(run_id=0, cfg=cfg)
    assert r.env is not r.agent
    assert not np.array_equal(r.env.random(20), r.agent.random(20))


def test_rngs_are_reproducible_and_carry_their_ids(cfg: Config) -> None:
    first = make_rngs(run_id=3, cfg=cfg)
    second = make_rngs(run_id=3, cfg=cfg)
    assert first.base_seed == second.base_seed == cfg.project.base_seed
    assert np.array_equal(first.env.random(8), second.env.random(8))
    assert np.array_equal(first.agent.random(8), second.agent.random(8))


def test_base_seed_defaults_to_config(cfg: Config) -> None:
    assert make_rngs(run_id=0, cfg=cfg).base_seed == cfg.project.base_seed
    assert make_rngs(base_seed=42, run_id=0, cfg=cfg).base_seed == 42


def test_named_streams(cfg: Config) -> None:
    r = make_rngs(run_id=1, cfg=cfg)
    assert r.named("env") is r.env
    assert r.named("agent") is r.agent
    model = r.named("model").random(4)
    assert np.array_equal(model, make_rng(cfg.project.base_seed, 1, STREAMS["model"]).random(4))
    with pytest.raises(KeyError):
        r.named("nope")


def test_configured_streams_are_distinct(cfg: Config) -> None:
    values = list(cfg.seeds.rng_streams.values())
    assert sorted(values) == [0, 1, 2, 3, 4, 5], "env, agent, model, bandit, eval, testbed"
    assert set(values) == set(STREAMS.values()), "config and code must agree on stream numbers"
    assert len(set(values)) == len(values), "two components would share randomness"


def test_invalid_seeds_are_rejected() -> None:
    for bad in (-1, 2.5):
        with pytest.raises(ValueError):
            make_rng(bad, 0)
        with pytest.raises(ValueError):
            make_rng(0, bad)
    with pytest.raises(ValueError):
        make_rng(0, 0, stream=-1)
    with pytest.raises(ValueError):
        make_rng(0, 0, stream=1, extra=-1)
    with pytest.raises(ValueError):
        make_rng(0, 0, extra=1)  # extra without a stream is ambiguous


def test_streams_do_not_shift_each_other(cfg: Config) -> None:
    """Drawing from the agent stream must not move the env stream."""
    rngs = make_rngs(run_id=2, cfg=cfg)
    reference = make_rng(cfg.project.base_seed, 2, STREAMS["env"]).random(100)
    rngs.env.random(37)
    rngs.agent.random(11)
    _ = rngs.agent.random(3)
    assert np.array_equal(rngs.env.random(10), reference[37:47])
