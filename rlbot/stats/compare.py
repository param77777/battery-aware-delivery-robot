"""Paired Wilcoxon, Holm correction, matched-pairs rank-biserial correlation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import wilcoxon

__all__ = [
    "WilcoxonResult",
    "paired_wilcoxon",
    "holm_adjust",
    "matched_pairs_rank_biserial",
]


@dataclass(frozen=True)
class WilcoxonResult:
    statistic: float
    pvalue: float
    n: int
    n_nonzero: int
    n_ties: int
    identical: bool
    alternative: str
    rank_biserial: float

    def to_dict(self, prefix: str = "") -> dict[str, object]:
        pfx = f"{prefix}_" if prefix else ""
        return {
            f"{pfx}wilcoxon_stat": self.statistic,
            f"{pfx}p": self.pvalue,
            f"{pfx}n": self.n,
            f"{pfx}n_nonzero": self.n_nonzero,
            f"{pfx}n_ties": self.n_ties,
            f"{pfx}identical": self.identical,
            f"{pfx}alternative": self.alternative,
            f"{pfx}rank_biserial": self.rank_biserial,
        }


def _as_1d(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).ravel()


def matched_pairs_rank_biserial(diff: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation of paired differences.

    ``r = (W+ - W-) / (n (n+1)/2)`` on the non-zero differences, with average
    ranks on ties in absolute value. ``n`` is the number of non-zero diffs.
    All-zero differences give ``r = 0``.
    """
    d = np.asarray(diff, dtype=np.float64).ravel()
    d = d[d != 0.0]
    n = int(d.size)
    if n == 0:
        return 0.0
    order = np.argsort(np.abs(d))
    ranks = np.empty(n, dtype=np.float64)
    abs_d = np.abs(d)[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs_d[j + 1] == abs_d[i]:
            j += 1
        avg = 0.5 * ((i + 1) + (j + 1))
        ranks[order[i : j + 1]] = avg
        i = j + 1
    w_plus = float(ranks[d > 0.0].sum())
    w_minus = float(ranks[d < 0.0].sum())
    denom = n * (n + 1) / 2.0
    if denom == 0.0:
        return 0.0
    return float((w_plus - w_minus) / denom)


def paired_wilcoxon(x, y=None, *, alternative: str = "two-sided") -> WilcoxonResult:
    """Paired Wilcoxon signed-rank test.

    All-zero differences: ``p = 1``, flagged ``identical``. Zeros are dropped
    before ranking (Wilcoxon); remaining ties use SciPy's signed-rank handling.
    """
    if y is None:
        diff = _as_1d(x)
    else:
        left, right = _as_1d(x), _as_1d(y)
        if left.size != right.size:
            raise ValueError(f"paired_wilcoxon length mismatch {left.size} vs {right.size}")
        diff = left - right
    n = int(diff.size)
    nonzero = diff[diff != 0.0]
    n_nz = int(nonzero.size)
    abs_vals = np.abs(nonzero)
    n_ties = int(n_nz - np.unique(abs_vals).size) if n_nz else 0
    r_rb = matched_pairs_rank_biserial(diff)
    if n_nz == 0:
        return WilcoxonResult(0.0, 1.0, n, 0, 0, True, alternative, 0.0)
    result = wilcoxon(nonzero, alternative=alternative, zero_method="wilcox")
    return WilcoxonResult(
        float(result.statistic),
        float(result.pvalue),
        n,
        n_nz,
        n_ties,
        False,
        alternative,
        r_rb,
    )


def holm_adjust(pvalues) -> np.ndarray:
    """Holm family-wise adjusted p-values (monotonic step-down)."""
    p = _as_1d(pvalues)
    m = int(p.size)
    if m == 0:
        return p
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(p[idx]))
        running = max(running, val)
        adj[idx] = running
    return adj
