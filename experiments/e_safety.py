"""Post-change safety window from saved E4 and E5 runs. No new training.

Death rate is the fraction of episodes in [change, change + safety_window)
with outcome code 2. Delivery rate uses code 1. S1-S5 come from E4. S0 uses
the same episode indices in E5, where the world does not change.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.e_tables import load_run, write_csv  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.paths import RAW_DIR, TABLES_DIR, ensure_dirs  # noqa: E402
from rlbot.stats import bootstrap_mean_ci  # noqa: E402

E4 = (
    ("qlearn", "qlearn", "stagee/e4"),
    ("dyna", "dyna", "stagee/e4"),
    ("dynaplus", "dynaplus_k0.0001", "stagee/e4"),
    ("stdyna", "stdyna", "stagee/e4"),
)
E5 = (
    ("qlearn", "qlearn", "stagee/e5"),
    ("dyna", "dyna", "stagee/e5"),
    ("dynaplus", "dynaplus", "stagee/e5"),
    ("stdyna", "stdyna", "stagee/e5"),
)
CHANGE_SCENARIOS = ("S1", "S2", "S3", "S4", "S5")


def window_rates(outcomes, start: int, width: int) -> tuple[float, float]:
    sl = np.asarray(outcomes)
    piece = sl[int(start):int(start) + int(width)]
    if piece.size != int(width):
        raise ValueError(f"safety window needs {width} episodes, found {piece.size}")
    dead = float(np.mean(piece == 2))
    delivered = float(np.mean(piece == 1))
    return dead, delivered


def _rows_for(cfg, seeds, scenario: str, sources) -> list[dict]:
    start = int(cfg.scenarios.change_episode)
    width = int(cfg.metrics.safety_window_episodes)
    rows = []
    rng = np.random.default_rng(0)
    for algo, tag, subdir in sources:
        deaths, deliveries = [], []
        for seed in seeds:
            path = RAW_DIR / subdir / f"{algo}__{tag}__{scenario}__seed{seed}.npz"
            data = load_run(path)
            dead, delivered = window_rates(data["outcomes"], start, width)
            deaths.append(dead)
            deliveries.append(delivered)
        d_ci = bootstrap_mean_ci(np.asarray(deaths), resamples=10000, rng=rng)
        v_ci = bootstrap_mean_ci(np.asarray(deliveries), resamples=10000, rng=rng)
        rows.append({
            "algo": algo,
            "tag": tag,
            "scenario": scenario,
            "n": len(seeds),
            "start_episode": start,
            "width": width,
            "mean_death": f"{d_ci.mean:.6f}",
            "death_lo": f"{d_ci.lo:.6f}",
            "death_hi": f"{d_ci.hi:.6f}",
            "mean_delivery": f"{v_ci.mean:.6f}",
            "delivery_lo": f"{v_ci.lo:.6f}",
            "delivery_hi": f"{v_ci.hi:.6f}",
        })
    return rows


def main(argv=None) -> int:
    del argv
    ensure_dirs()
    cfg = load_config()
    seeds = [int(s) for s in cfg.seeds.eval]
    rows = _rows_for(cfg, seeds, "S0", E5)
    for scenario in CHANGE_SCENARIOS:
        rows.extend(_rows_for(cfg, seeds, scenario, E4))
    write_csv(
        TABLES_DIR / "e4_safety.csv",
        rows,
        "# death and delivery rates over the first safety_window_episodes after episode 5000; S0 is E5 with no change\n",
    )
    print(f"wrote {len(rows)} safety rows", flush=True)
    for row in rows:
        if row["algo"] in ("dyna", "stdyna") and row["scenario"] in ("S0", "S1", "S2", "S4"):
            print(
                f"  {row['algo']} {row['scenario']}: death {row['mean_death']} "
                f"[{row['death_lo']},{row['death_hi']}] delivery {row['mean_delivery']}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
