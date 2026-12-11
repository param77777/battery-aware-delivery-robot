"""Plot helpers: learning curves with CI bands, bars with CIs, a change line."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rlbot.stats.bootstrap import bootstrap_mean_ci

__all__ = ["plot_learning_curves", "plot_bars_with_ci"]


def plot_learning_curves(
    series: dict[str, tuple[np.ndarray, np.ndarray]],
    path: Path,
    *,
    xlabel: str = "episode",
    ylabel: str = r"exact $\rho$",
    change_episode: int | None = None,
    title: str = "",
    dpi: int = 150,
    resamples: int = 10000,
) -> Path:
    """``series[label] = (eval_episode, rho_by_seed)`` with rho shape (n_seeds, T)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    rng = np.random.default_rng(0)
    for label, (episode, rho) in series.items():
        ep = np.asarray(episode)
        arr = np.asarray(rho, dtype=np.float64)
        if arr.ndim == 1:
            ax.plot(ep, arr, label=label)
            continue
        mean = arr.mean(axis=0)
        lo = np.empty(arr.shape[1], dtype=np.float64)
        hi = np.empty(arr.shape[1], dtype=np.float64)
        for t in range(arr.shape[1]):
            ci = bootstrap_mean_ci(arr[:, t], resamples=resamples, rng=rng)
            lo[t], hi[t] = ci.lo, ci.hi
        ax.plot(ep, mean, label=label)
        ax.fill_between(ep, lo, hi, alpha=0.2)
    if change_episode is not None:
        ax.axvline(int(change_episode), color="k", ls="--", lw=1.0, label="change")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_bars_with_ci(
    labels: Sequence[str],
    values: Sequence[float],
    lo: Sequence[float],
    hi: Sequence[float],
    path: Path,
    *,
    ylabel: str = "",
    title: str = "",
    dpi: int = 150,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(6.0, 0.7 * len(labels) + 2), 4.2))
    x = np.arange(len(labels))
    y = np.asarray(values, dtype=float)
    ylo = np.asarray(lo, dtype=float)
    yhi = np.asarray(hi, dtype=float)
    err = np.vstack([y - ylo, yhi - y])
    ax.bar(x, y, yerr=err, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(list(labels), rotation=30, ha="right")
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path
