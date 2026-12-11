#!/usr/bin/env python
"""D1 (Phase 3, Part A): exact DP methods compared across discount factors.

    python experiments/d1_dp.py        # or: python run.py dp / python run.py d1

Methods (scenario ``dp.d1.scenario``, default S0):

* VI-sync   synchronous value iteration from V = 0
* VI-GS     Gauss-Seidel (in-place) value iteration from V = 0
* PI        Howard policy iteration, exact linear-solve evaluation, from pi = 0
* MPI-k     modified policy iteration, k policy sweeps per improvement, from the
            lower bound V0 = r_min / (1 - gamma)

for every gamma in ``dp.d1.gammas``, each run to Bellman-residual tolerance
``dp.d1.tol`` (PI: until the policy is stable).

Outputs
* results/tables/d1_dp.csv         deterministic: iterations, sweeps, linear solves,
                                   final residual |TV - V|, max |V - V*| and
                                   |J(greedy) - J*| (policies compared by VALUE).
* results/tables/d1_dp_timing.csv  wall-clock per run (varies run to run by design;
                                   excluded from the md5 reproducibility check).
* results/figures/d1_residuals.png residual vs Bellman sweeps, one panel per gamma.

"Sweeps" counts full Bellman backups over all states: one per VI iteration, k
per MPI outer iteration (the greedy step reuses the last backup), and for PI one
greedy backup per iteration plus one linear solve.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.config import load_config  # noqa: E402
from rlbot.dp.policy_iteration import modified_policy_iteration, policy_iteration  # noqa: E402
from rlbot.dp.value_iteration import (  # noqa: E402
    bellman_q,
    bellman_residual,
    J_gamma,
    policy_value,
    value_iteration_in_place,
    value_iteration_two_array,
)
from rlbot.metrics.reference import optimal_solution, scenario_model  # noqa: E402
from rlbot.paths import FIGURES_DIR, TABLES_DIR, ensure_dirs  # noqa: E402


def greedy(model, V, gamma):
    Q = bellman_q(model, V, gamma)
    pol = np.argmax(Q >= Q.max(axis=1, keepdims=True) - 1e-12, axis=1).astype(np.int64)
    pol[list(model.terminal_ids)] = 0
    return pol


def run_method(model, method: str, gamma: float, tol: float, max_iter: int):
    """Return (V, policy, iterations, sweeps, solves, residual_history, sweeps_axis)."""
    hist: list[float] = []
    if method == "VI-sync":
        r = value_iteration_two_array(model, gamma=gamma, tol=tol, max_sweeps=max_iter, residual_history=hist)
        return r.V, r.policy, r.sweeps, r.sweeps, 0, hist, list(range(1, len(hist) + 1))
    if method == "VI-GS":
        r = value_iteration_in_place(model, gamma=gamma, tol=tol, max_sweeps=max_iter, residual_history=hist)
        return r.V, r.policy, r.sweeps, r.sweeps, 0, hist, list(range(1, len(hist) + 1))
    if method == "PI":
        V, pol, iters, _, _ = policy_iteration(model, gamma=gamma, max_iterations=max_iter, residual_history=hist)
        return V, pol, iters, iters, iters, hist, list(range(1, len(hist) + 1))
    if method.startswith("MPI-"):
        k = int(method.split("-")[1])
        V, pol, outer, sweeps, _ = modified_policy_iteration(
            model, gamma=gamma, k=k, eval_tol=tol, max_iterations=max_iter, residual_history=hist
        )
        return V, pol, outer, sweeps, 0, hist, [k * (i + 1) for i in range(len(hist))]
    raise ValueError(method)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    ensure_dirs()
    cfg = load_config()
    d1 = cfg.dp.d1
    scenario = str(d1.scenario)
    tol = float(d1.tol)
    value_tol = float(d1.value_tol)
    model = scenario_model(scenario, cfg)
    support = np.flatnonzero(model.reachable[: model.n_states])
    methods = ["VI-sync", "VI-GS", "PI"] + [f"MPI-{int(k)}" for k in d1.mpi_k]
    max_iter = 100_000
    rows, timing, curves = [], [], {}
    failures: list[str] = []
    print(f"D1 exact DP comparison  scenario={scenario}  tol={tol:g}  config={cfg.fingerprint()}")
    for gamma in [float(g) for g in d1.gammas]:
        ref = optimal_solution(scenario, gamma, cfg)
        V_star = policy_value(model, ref.policy, gamma=gamma)
        J_star = float(model.start @ V_star)
        for method in methods:
            t0 = time.perf_counter()
            V, pol, iters, sweeps, solves, hist, xs = run_method(model, method, gamma, tol, max_iter)
            elapsed = time.perf_counter() - t0
            pol_g = greedy(model, V, gamma)
            J_g = J_gamma(model, pol_g, gamma=gamma)
            v_err = float(np.max(np.abs(V[support] - V_star[support])))
            ok = abs(J_g - J_star) <= value_tol and float(
                np.max(np.abs(policy_value(model, pol_g, gamma)[support] - V_star[support]))) <= value_tol
            if not ok:
                failures.append(f"{method} gamma {gamma}: greedy policy not optimal by value")
            rows.append({
                "scenario": scenario, "gamma": f"{gamma:g}", "method": method,
                "iterations": iters, "sweeps": sweeps, "linear_solves": solves,
                "final_residual": f"{bellman_residual(model, V, gamma):.3e}",
                "max_abs_V_minus_Vstar": f"{v_err:.3e}",
                "J_star": f"{J_star:.8f}",
                "abs_J_greedy_minus_J_star": f"{abs(J_g - J_star):.3e}",
                "greedy_optimal_by_value": ok,
            })
            timing.append({"gamma": f"{gamma:g}", "method": method, "wall_clock_s": f"{elapsed:.4f}"})
            curves[(gamma, method)] = (xs, hist)
            print(f"  gamma {gamma:<6g} {method:8s} iters {iters:5d} sweeps {sweeps:5d} solves {solves:3d} "
                  f"residual {bellman_residual(model, V, gamma):.2e} max|V-V*| {v_err:.2e} "
                  f"|J_g-J*| {abs(J_g - J_star):.1e} {elapsed:7.3f}s")

    def dump(path: Path, data: list[dict]) -> None:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
        path.write_text(buf.getvalue(), encoding="utf-8", newline="")

    dump(TABLES_DIR / "d1_dp.csv", rows)
    dump(TABLES_DIR / "d1_dp_timing.csv", timing)
    print(f"table -> results/tables/d1_dp.csv ; timing -> results/tables/d1_dp_timing.csv")

    if not args.no_figures:
        gammas = [float(g) for g in d1.gammas]
        fig, axes = plt.subplots(1, len(gammas), figsize=(4.0 * len(gammas), 3.4), squeeze=False)
        for ax, gamma in zip(axes.ravel(), gammas):
            for method in methods:
                xs, hist = curves[(gamma, method)]
                ax.semilogy(xs, np.maximum(hist, 1e-16), marker="." if method == "PI" else None,
                            lw=1.2, label=method)
            ax.axhline(tol, color="grey", ls=":", lw=1)
            ax.set_title(f"gamma = {gamma:g}", fontsize=9)
            ax.set_xlabel("Bellman sweeps")
            ax.set_ylabel("residual")
            ax.tick_params(labelsize=7)
        axes.ravel()[0].legend(fontsize=7)
        fig.suptitle(f"D1: residual vs sweeps ({scenario}; VI-GS shows max in-sweep change; dotted = tol)",
                     fontsize=9)
        fig.tight_layout()
        out = FIGURES_DIR / "d1_residuals.png"
        fig.savefig(out, dpi=int(cfg.figures.dpi))
        plt.close(fig)
        print(f"figure -> {out.relative_to(ROOT)}")

    print(f"failures: {len(failures)}")
    for f in failures:
        print(f"  FAIL {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
