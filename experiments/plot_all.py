"""Redraw the summary bar figures from the CSVs. Does not retrain.

    python -u experiments/plot_all.py

Learning-curve PNGs that the experiment scripts already wrote are left in
place. This command rebuilds the bar charts whose numbers are in the tables.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.paths import FIGURES_DIR, TABLES_DIR, ensure_dirs  # noqa: E402
from rlbot.stats.plots import plot_bars_with_ci  # noqa: E402


def _rows(name: str) -> list[dict]:
    path = TABLES_DIR / name
    if not path.exists():
        print(f"missing {path}", flush=True)
        return []
    import csv
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
    return list(csv.DictReader(lines))


def _e6() -> None:
    rows = _rows("e6_ablation.csv")
    if not rows:
        return
    plot_bars_with_ci(
        [f"{r['variant']}/{r['scenario']}" for r in rows],
        [float(r["mean_regret_1000"]) for r in rows],
        [float(r["lo"]) for r in rows],
        [float(r["hi"]) for r in rows],
        FIGURES_DIR / "e6_bars.png",
        ylabel="regret first 1000",
    )


def _e8() -> None:
    rows = [r for r in _rows("e8_co1_summary.csv") if r.get("method") in ("dyna", "stdyna")]
    if not rows:
        return
    labels, means, lo, hi = [], [], [], []
    seen = set()
    for row in rows:
        labels.append(f"{row['method']}/{row['scenario']}")
        means.append(float(row["mean_rho"]))
        lo.append(float(row["lo"]))
        hi.append(float(row["hi"]))
        key = row["scenario"]
        if key not in seen:
            seen.add(key)
            labels.append(f"replan/{key}")
            value = float(row["astar_replan"])
            means.append(value)
            lo.append(value)
            hi.append(value)
    plot_bars_with_ci(labels, means, lo, hi, FIGURES_DIR / "e8_co1_rho.png", ylabel="exact rho")


def _e4() -> None:
    rows = _rows("e4_adaptation.csv")
    if not rows:
        return
    scenarios = []
    for row in rows:
        if row["scenario"] not in scenarios:
            scenarios.append(row["scenario"])
    tags = ("qlearn", "dyna", "dynaplus_k0.0001", "stdyna")
    rng = np.random.default_rng(0)
    from rlbot.stats import bootstrap_mean_ci
    for scenario in scenarios:
        labels, means, lo, hi = [], [], [], []
        for tag in tags:
            vals = [float(r["mean_1_minus_rho_1000"]) for r in rows if r["scenario"] == scenario and r["algo"] == tag]
            if not vals:
                continue
            ci = bootstrap_mean_ci(np.asarray(vals), resamples=10000, rng=rng)
            labels.append(tag)
            means.append(ci.mean)
            lo.append(ci.lo)
            hi.append(ci.hi)
        plot_bars_with_ci(labels, means, lo, hi, FIGURES_DIR / f"e4_{scenario}_regret_bars.png", ylabel="mean(1-rho) first 1000")


def _e7() -> None:
    rows = _rows("e7_h4.csv")
    if not rows:
        return
    labels, means, lo, hi = [], [], [], []
    for row in rows:
        for key, label in (("mean_nominal", "nominal"), ("mean_dr", "dr")):
            value = float(row[key])
            labels.append(f"{row['algo']}/{label}")
            means.append(value)
            lo.append(value)
            hi.append(value)
    plot_bars_with_ci(labels, means, lo, hi, FIGURES_DIR / "e7_grid_mean.png", ylabel="mean exact rho on the 15-point grid")


def main(argv=None) -> int:
    del argv
    ensure_dirs()
    _e4()
    _e6()
    _e7()
    _e8()
    pngs = sorted(FIGURES_DIR.glob("*.png"))
    print(f"figures directory has {len(pngs)} png files", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
