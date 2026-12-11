"""Statistics: bootstrap CIs, paired Wilcoxon with Holm correction, effect sizes."""

from rlbot.stats.bootstrap import (
    BootstrapCI,
    bootstrap_ci,
    bootstrap_mean_ci,
    bootstrap_paired_diff_ci,
    ci_from_se,
)
from rlbot.stats.compare import (
    WilcoxonResult,
    holm_adjust,
    matched_pairs_rank_biserial,
    paired_wilcoxon,
)
from rlbot.stats.metrics import (
    clipped_regret,
    mean_one_minus_rho,
    median_regret,
    recovery_at_thresholds,
)

__all__ = [
    "BootstrapCI",
    "WilcoxonResult",
    "bootstrap_ci",
    "bootstrap_mean_ci",
    "bootstrap_paired_diff_ci",
    "ci_from_se",
    "clipped_regret",
    "holm_adjust",
    "matched_pairs_rank_biserial",
    "mean_one_minus_rho",
    "median_regret",
    "paired_wilcoxon",
    "recovery_at_thresholds",
]
