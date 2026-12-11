"""Bootstrap confidence intervals over independent runs.

Used by E1 (per-run scalars) and later by every robot experiment, so the CI
convention is defined in exactly one place: percentile bootstrap over runs, with
a seed so that a table can be reproduced exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "BootstrapCI",
    "bootstrap_ci",
    "bootstrap_mean_ci",
    "bootstrap_paired_diff_ci",
    "ci_from_se",
]


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate with a percentile bootstrap interval."""

    mean: float
    lo: float
    hi: float
    n: int
    resamples: int
    level: float

    def half_width(self) -> float:
        return 0.5 * (self.hi - self.lo)

    def to_dict(self, prefix: str = "value") -> dict[str, float]:
        return {
            f"{prefix}": self.mean,
            f"{prefix}_lo": self.lo,
            f"{prefix}_hi": self.hi,
        }


def bootstrap_ci(
    values: np.ndarray,
    *,
    resamples: int = 1000,
    level: float = 0.95,
    rng: np.random.Generator | None = None,
) -> BootstrapCI:
    """Percentile bootstrap CI for the mean of ``values`` (one entry per run)."""
    values = np.asarray(values, dtype=float).ravel()
    if values.size == 0:
        raise ValueError("bootstrap_ci needs at least one value")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    mean = float(values.mean())
    if values.size == 1 or resamples < 2:
        return BootstrapCI(mean, mean, mean, int(values.size), int(resamples), float(level))
    if rng is None:
        rng = np.random.default_rng(0)
    idx = rng.integers(0, values.size, size=(int(resamples), values.size))
    means = values[idx].mean(axis=1)
    alpha = 0.5 * (1.0 - level)
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return BootstrapCI(mean, float(lo), float(hi), int(values.size), int(resamples), float(level))


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    resamples: int = 10000,
    level: float = 0.95,
    rng: np.random.Generator | None = None,
) -> BootstrapCI:
    """Percentile bootstrap CI for the mean (default 10,000 resamples)."""
    return bootstrap_ci(values, resamples=resamples, level=level, rng=rng)


def bootstrap_paired_diff_ci(
    x: np.ndarray,
    y: np.ndarray,
    *,
    resamples: int = 10000,
    level: float = 0.95,
    rng: np.random.Generator | None = None,
) -> BootstrapCI:
    """Percentile bootstrap CI for the mean of paired differences ``x - y``."""
    left = np.asarray(x, dtype=float).ravel()
    right = np.asarray(y, dtype=float).ravel()
    if left.size != right.size:
        raise ValueError(f"paired arrays must have the same length, got {left.size} and {right.size}")
    return bootstrap_mean_ci(left - right, resamples=resamples, level=level, rng=rng)


def ci_from_se(mean: float, se: float, level: float = 0.95) -> tuple[float, float]:
    """Normal-approximation interval (for shaded bands in figures)."""
    z = 1.959963984540054 if level == 0.95 else float(abs(_z(level)))
    return mean - z * se, mean + z * se


def _z(level: float) -> float:  # pragma: no cover - only the 95% branch is used
    from scipy.stats import norm

    return float(norm.ppf(0.5 * (1.0 + level)))
