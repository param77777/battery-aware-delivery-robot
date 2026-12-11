"""Spawn-safe Stage E job: one spec -> one npz under results/raw."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from rlbot.agents.runner import run_learning
from rlbot.paths import RAW_DIR

__all__ = ["spec_path", "run_spec", "spec_done", "atomic_savez"]


def spec_path(spec: dict[str, Any]) -> Path:
    subdir = str(spec.get("subdir", "stagee"))
    algo = str(spec["algo"])
    tag = str(spec["tag"])
    scenario = str(spec["scenario"])
    seed = int(spec["seed"])
    return RAW_DIR / subdir / f"{algo}__{tag}__{scenario}__seed{seed}.npz"


def spec_done(spec: dict[str, Any]) -> bool:
    return spec_path(spec).exists()


def atomic_savez(path: Path, **payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.savez(handle, **payload)
    os.replace(tmp, path)


def run_spec(spec: dict[str, Any]) -> str:
    """Module-level worker (spawn-safe)."""
    path = spec_path(spec)
    if path.exists():
        return f"{path.name} (cached)"
    t0 = time.perf_counter()
    res = run_learning(
        spec["algo"],
        spec.get("overrides") or {},
        spec["scenario"],
        int(spec["seed"]),
        int(spec["episodes"]),
        int(spec["eval_every"]),
        change_episode=spec.get("change_episode"),
        visit_probe=bool(spec.get("visit_probe", False)),
        allow_modified=bool(spec.get("allow_modified", False)),
    )
    wall = time.perf_counter() - t0
    payload = {
        "eval_episode": res["eval_episode"],
        "eval_rho": res["eval_rho"],
        "eval_visit_frac": res.get("eval_visit_frac", np.zeros(0, dtype=np.float64)),
        "returns": res["returns"],
        "lengths": res["lengths"],
        "outcomes": res["outcomes"],
        "planning": res["planning"],
        "episodes_run": res["episodes_run"],
        "real_steps": res["real_steps"],
        "planning_updates": res["planning_updates"],
        "train_seconds": res["train_seconds"],
        "eval_seconds": res["eval_seconds"],
        "wall": wall,
        "memory_bytes": res["memory_bytes"],
        "cfg_fingerprint": np.asarray(res.get("cfg_fingerprint", "")),
        "manifest_sha256": np.asarray(res.get("manifest_sha256", "")),
        "modified_since_preregistration": np.asarray(
            bool(res.get("modified_since_preregistration", False))
        ),
        "n_alerts": int(res.get("n_alerts", 0)),
        "alert_start_episode": res.get("alert_start_episode", np.zeros(0, dtype=np.int64)),
        "alert_end_episode": res.get("alert_end_episode", np.zeros(0, dtype=np.int64)),
        "alert_region_size": res.get("alert_region_size", np.zeros(0, dtype=np.int64)),
        "f_by_episode": res.get("f_by_episode", np.zeros(0, dtype=np.float64)),
        "b_by_episode": res.get("b_by_episode", np.zeros(0, dtype=np.float64)),
        "z_mean_by_episode": res.get("z_mean_by_episode", np.zeros(0, dtype=np.float64)),
        "fb_by_episode": res.get("fb_by_episode", np.zeros(0, dtype=np.float64)),
        "max_fb_after_change": float(res.get("max_fb_after_change", float("nan"))),
        "longest_high_run": int(res.get("longest_high_run", 0)),
        "try20_right_z": res.get("try20_right_z", np.zeros(0, dtype=np.float64)),
        "try20_right_e": res.get("try20_right_e", np.zeros(0, dtype=np.float64)),
        "try20_right_episode": res.get("try20_right_episode", np.zeros(0, dtype=np.int64)),
        "enter_30": int(res.get("enter_30", -1)),
        "try_right": int(res.get("try_right", -1)),
        "first_enter_ep": int(res.get("first_enter_ep", -1)),
        "first_try_ep": int(res.get("first_try_ep", -1)),
        "n_sa_visited": int(np.sum(np.asarray(res.get("n_sa_visited", 0)))),
        "policy_at_change": np.asarray(res.get("policy_at_change", np.zeros(0, dtype=np.int64)), dtype=np.int64),
        "policy_final": np.asarray(res.get("policy_final", np.zeros(0, dtype=np.int64)), dtype=np.int64),
        "Q": np.asarray(res.get("Q", np.zeros((0, 0), dtype=np.float64)), dtype=np.float64),
        "Q_at_change": np.asarray(
            res.get("Q_at_change", res.get("Q", np.zeros((0, 0), dtype=np.float64))),
            dtype=np.float64,
        ),
    }
    regions = res.get("alert_regions", [])
    pair_regions = res.get("alert_region_pairs", [])
    payload["n_region_lists"] = len(regions)
    for i, region in enumerate(regions):
        payload[f"region_{i}"] = np.asarray(region, dtype=np.int64)
    for i, region in enumerate(pair_regions):
        payload[f"region_pairs_{i}"] = np.asarray(region, dtype=np.int64)
    atomic_savez(path, **payload)
    stamp = res.get("modified_stamp") or ""
    extra = f" {stamp}" if stamp else ""
    return f"{path.name} {wall:7.1f}s{extra}"
