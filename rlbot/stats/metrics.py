"""Helpers for mean(1-rho) windows, regret summaries and recovery times."""

from __future__ import annotations

import numpy as np

from rlbot.metrics.curves import RecoveryResult, smooth_recovery

__all__ = [
    "mean_one_minus_rho",
    "median_regret",
    "clipped_regret",
    "recovery_at_thresholds",
    "window_mask",
]


def window_mask(eval_episode, *, start: int, window: int | None = None) -> np.ndarray:
    ep = np.asarray(eval_episode, dtype=np.int64)
    mask = ep > int(start)
    if window is not None:
        mask &= ep <= int(start) + int(window)
    return mask


def mean_one_minus_rho(eval_episode, rho, *, start: int = 0, window: int | None = None) -> float:
    """Mean of ``1 - rho`` on evaluation points in the window."""
    ep = np.asarray(eval_episode)
    val = np.asarray(rho, dtype=np.float64)
    mask = window_mask(ep, start=start, window=window)
    if not mask.any():
        return float("nan")
    return float(np.mean(1.0 - val[mask]))


def median_regret(regrets) -> float:
    arr = np.asarray(regrets, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.median(arr))


def clipped_regret(eval_episode, rho, *, start: int = 0, window: int | None = None,
                   eval_every: int | None = None) -> float:
    """Mean of ``1 - clip(rho, 0, 1)`` over the window (not multiplied by Delta).

    Heavy-tailed negative rho after a severe change (S1) does not dominate this
    sensitivity the way unclipped ``sum(1-rho)`` does.
    """
    ep = np.asarray(eval_episode)
    val = np.clip(np.asarray(rho, dtype=np.float64), 0.0, 1.0)
    mask = window_mask(ep, start=start, window=window)
    if not mask.any():
        return float("nan")
    return float(np.mean(1.0 - val[mask]))


def recovery_at_thresholds(
    eval_episode,
    rho,
    *,
    change_episode: int,
    thresholds=(0.80, 0.85, 0.90),
    window_episodes: int = 100,
) -> dict[str, RecoveryResult]:
    """Smoothed recovery at each theta, with n/a and censoring preserved."""
    out: dict[str, RecoveryResult] = {}
    for theta in thresholds:
        key = f"{float(theta):.2f}"
        out[key] = smooth_recovery(
            eval_episode,
            rho,
            change_episode=int(change_episode),
            threshold=float(theta),
            window_episodes=int(window_episodes),
        )
    return out
