"""Multiple-comparison helpers.

The env-vs-model reward check (gate G4) runs one z-test per (s, a) pair. With
m = 4,200 pairs a fixed 4-SE cutoff is too strict: P(|Z| > 4) = 6.3e-5 per
pair gives a 23.4% chance of at least one false alarm even when the model is
exact. The family-wise cutoff is the Bonferroni
critical value. For a global pass/fail on the MAXIMUM statistic, Holm and
Bonferroni agree: Holm's first (strictest) step is exactly the Bonferroni test,
and if the largest |z| passes it, Holm accepts every pair.
"""

from __future__ import annotations

from scipy.stats import norm

__all__ = ["bonferroni_z"]


def bonferroni_z(alpha: float, m: int, two_sided: bool = True) -> float:
    """Critical |z| so that P(max_i |Z_i| > z) <= alpha over ``m`` tests."""
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if int(m) < 1:
        raise ValueError(f"m must be >= 1, got {m!r}")
    tail = float(alpha) / int(m)
    if two_sided:
        tail /= 2.0
    return float(norm.isf(tail))
