"""Summaries of an exact learning curve: smoothing, recovery time and regret.

A learning curve here is a pair of arrays ``(eval_episode, rho)``: the episode
index of each EXACT evaluation of the greedy policy, and
``rho = J_gamma(greedy) / J*`` at that point (``rlbot.agents.runner``).

The legacy crossing rules remain for reproducing Stage B's diagnosis. Reported
adaptation results use :func:`smooth_recovery` (Stage B-VERIFY, ISSUES.md #20):

``rho_smooth(t)`` is the arithmetic mean of exact-rho evaluations in the
trailing 100 episodes, i.e. points with ``t - 100 < episode <= t``. A run is:

* ``not_applicable`` when the smoothed curve never falls below the threshold
  after the change;
* ``recovered`` at the first later evaluation whose smoothed rho is at or above
  the threshold; or
* ``censored`` when it falls below but never returns by the end of the run.

Post-change regret is the discrete area between optimum and the exact-rho
curve, ``eval_every * sum(1 - rho_t)``. Multiplying by the grid spacing makes
the result comparable across evaluation grids. The primary windows are the
first 1,000 post-change episodes and the whole post-change phase.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "first_crossing",
    "consecutive_crossing",
    "sustained_crossing",
    "recovery_episodes",
    "trailing_mean",
    "RecoveryResult",
    "smooth_recovery",
    "regret",
    "subsample",
]


@dataclass(frozen=True)
class RecoveryResult:
    """Outcome of a smoothed recovery-time measurement."""

    status: str
    episode: float
    delay: float

    @property
    def is_recovered(self) -> bool:
        return self.status == "recovered"


def _as_arrays(eval_episode, rho) -> tuple[np.ndarray, np.ndarray]:
    ep = np.asarray(eval_episode, dtype=np.int64)
    val = np.asarray(rho, dtype=np.float64)
    if ep.shape != val.shape:
        raise ValueError(f"eval_episode {ep.shape} and rho {val.shape} must have the same shape")
    if ep.size and np.any(np.diff(ep) <= 0):
        raise ValueError("eval_episode must be strictly increasing")
    return ep, val


def subsample(eval_episode, rho, every: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep only the evaluations whose episode is a multiple of ``every``.

    Used to turn a fine curve into the curve a coarser ``eval_every`` would have
    produced (the coarse grid is a subset of the fine grid, so no interpolation
    is involved).
    """
    ep, val = _as_arrays(eval_episode, rho)
    keep = (ep % int(every)) == 0
    return ep[keep], val[keep]


def first_crossing(eval_episode, rho, threshold: float, *, after: int = 0) -> float:
    """First evaluation episode ``> after`` with ``rho >= threshold`` (nan if never)."""
    ep, val = _as_arrays(eval_episode, rho)
    mask = (ep > int(after)) & (val >= float(threshold))
    return float(ep[mask][0]) if mask.any() else float("nan")


def consecutive_crossing(eval_episode, rho, threshold: float, consecutive: int, *, after: int = 0) -> float:
    """Episode of the k-th of the first k consecutive evaluations >= threshold."""
    ep, val = _as_arrays(eval_episode, rho)
    streak = 0
    for e, r in zip(ep.tolist(), val.tolist()):
        if e <= int(after):
            continue
        streak = streak + 1 if r >= float(threshold) else 0
        if streak >= int(consecutive):
            return float(e)
    return float("nan")


def sustained_crossing(eval_episode, rho, threshold: float, sustain_episodes: int, *, after: int = 0) -> float:
    """First evaluation episode ``e > after`` with ``rho >= threshold`` at ``e`` and at
    every evaluation in ``(e, e + sustain_episodes]``.

    The window must be fully covered by the curve; a candidate whose window runs
    past the last evaluation is censored (so a run that ends just after crossing
    is not credited with a recovery it never demonstrated).
    """
    ep, val = _as_arrays(eval_episode, rho)
    thr = float(threshold)
    span = int(sustain_episodes)
    last = int(ep[-1]) if ep.size else -1
    for i, e in enumerate(ep.tolist()):
        if e <= int(after) or val[i] < thr:
            continue
        if e + span > last:
            break
        window = (ep > e) & (ep <= e + span)
        if bool(np.all(val[window] >= thr)):
            return float(e)
    return float("nan")


def recovery_episodes(eval_episode, rho, *, change_episode: int, threshold: float,
                      sustain_episodes: int) -> float:
    """Episodes from the world change until the curve is back above the threshold
    and stays there for ``sustain_episodes`` (nan = censored, never recovered)."""
    crossing = sustained_crossing(eval_episode, rho, threshold, sustain_episodes, after=int(change_episode))
    return float("nan") if np.isnan(crossing) else float(crossing - int(change_episode))


def trailing_mean(eval_episode, rho, *, window_episodes: int = 100) -> np.ndarray:
    """Mean exact rho in ``(t - window_episodes, t]`` at every evaluation ``t``.

    The interval is open on the left so a 5-episode grid contributes exactly
    20 evaluations and a 25-episode grid contributes exactly 4 once the window
    is full. At the beginning of a curve, all available points are used.
    """
    ep, val = _as_arrays(eval_episode, rho)
    window = int(window_episodes)
    if window < 1:
        raise ValueError("window_episodes must be >= 1")
    out = np.empty(val.size, dtype=np.float64)
    for i, t in enumerate(ep):
        mask = (ep > int(t) - window) & (ep <= int(t))
        out[i] = float(np.mean(val[mask]))
    return out


def smooth_recovery(
    eval_episode,
    rho,
    *,
    change_episode: int,
    threshold: float,
    window_episodes: int = 100,
) -> RecoveryResult:
    """Recovery of the trailing-window exact-rho mean.

    Evaluations at ``change_episode`` itself describe the pre-change policy;
    only points strictly after it are considered. Recovery cannot precede the
    first below-threshold post-change point.
    """
    ep, val = _as_arrays(eval_episode, rho)
    smoothed = trailing_mean(ep, val, window_episodes=window_episodes)
    post = ep > int(change_episode)
    below = np.flatnonzero(post & (smoothed < float(threshold)))
    if below.size == 0:
        return RecoveryResult("not_applicable", float("nan"), float("nan"))
    first_below = int(below[0])
    recovered = np.flatnonzero(
        (np.arange(ep.size) > first_below)
        & post
        & (smoothed >= float(threshold))
    )
    if recovered.size == 0:
        return RecoveryResult("censored", float("nan"), float("nan"))
    episode = float(ep[int(recovered[0])])
    return RecoveryResult("recovered", episode, episode - int(change_episode))


def regret(eval_episode, rho, *, start_episode: int = 0, window_episodes: int | None = None,
           eval_every: int | None = None) -> float:
    """Area between the optimum and the curve over a window, in episodes of lost
    optimal return: ``sum_t (1 - rho_t) * eval_every`` for
    ``start_episode < t <= start_episode + window_episodes``.

    ``window_episodes = None`` uses every evaluation after ``start_episode``.
    ``eval_every`` defaults to the spacing of the grid.
    """
    ep, val = _as_arrays(eval_episode, rho)
    if ep.size == 0:
        return float("nan")
    if eval_every is None:
        eval_every = int(ep[0]) if ep.size == 1 else int(np.min(np.diff(ep)))
    mask = ep > int(start_episode)
    if window_episodes is not None:
        mask &= ep <= int(start_episode) + int(window_episodes)
    if not mask.any():
        return float("nan")
    return float(np.sum(1.0 - val[mask]) * int(eval_every))
