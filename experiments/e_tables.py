"""Shared Stage E table helpers (metrics from raw npz only)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from rlbot.metrics.curves import regret, smooth_recovery, trailing_mean
from rlbot.stats import (
    bootstrap_mean_ci,
    bootstrap_paired_diff_ci,
    clipped_regret,
    holm_adjust,
    mean_one_minus_rho,
    paired_wilcoxon,
)

__all__ = [
    "load_run",
    "rho_at",
    "mean_rho_window",
    "episodes_to_smoothed",
    "write_csv",
    "paired_table",
]


def load_run(path: Path) -> dict[str, Any]:
    data = np.load(path)
    return {key: data[key] for key in data.files}


def rho_at(ep, rho, episode: int) -> float:
    ep = np.asarray(ep)
    rho = np.asarray(rho, dtype=np.float64)
    hit = np.flatnonzero(ep == int(episode))
    if hit.size:
        return float(rho[hit[0]])
    return float("nan")


def mean_rho_window(ep, rho, start: int, end: int) -> float:
    ep = np.asarray(ep)
    rho = np.asarray(rho, dtype=np.float64)
    mask = (ep >= int(start)) & (ep <= int(end))
    if not mask.any():
        return float("nan")
    return float(np.mean(rho[mask]))


def episodes_to_smoothed(ep, rho, *, threshold: float = 0.9, window: int = 100) -> float:
    ep = np.asarray(ep)
    rho = np.asarray(rho, dtype=np.float64)
    smooth = trailing_mean(ep, rho, window_episodes=window)
    hit = np.flatnonzero(smooth >= float(threshold))
    return float(ep[hit[0]]) if hit.size else float("nan")


def write_csv(path: Path, rows: list[dict], header: str = "") -> None:
    """Write rows. Later rows may add columns; missing cells are blank.

    The E2 summary row carries ``censoring_rate``, which the per-seed rows do
    not. ``csv.DictWriter`` raises if that key is absent from the header taken
    from the first row only.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        if header:
            handle.write(header if header.endswith("\n") else header + "\n")
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n", extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def paired_table(left: np.ndarray, right: np.ndarray, *, alternative: str, names: tuple[str, str]) -> dict:
    ci = bootstrap_paired_diff_ci(left, right, resamples=10000, rng=np.random.default_rng(0))
    w = paired_wilcoxon(left, right, alternative=alternative)
    return {
        "left": names[0],
        "right": names[1],
        "mean_left": f"{float(np.mean(left)):.6f}",
        "mean_right": f"{float(np.mean(right)):.6f}",
        "mean_diff": f"{ci.mean:.6f}",
        "diff_lo": f"{ci.lo:.6f}",
        "diff_hi": f"{ci.hi:.6f}",
        "p": f"{w.pvalue:.6g}",
        "identical": w.identical,
        "rank_biserial": f"{w.rank_biserial:.6f}",
        "n": w.n,
    }
