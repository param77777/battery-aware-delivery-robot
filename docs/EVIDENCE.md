# EVIDENCE: course outcome -> artefacts

Every row names the exact script, test or figure that evidences the outcome.
"Pending" means it does not exist yet and must not be claimed. Figures are
produced from `results/raw/` only, so each one can be regenerated with one
command.

## Evidence-backed completion status (2026-10-04)

The repository currently has strong evidence for the original project’s core
scientific requirements and validation pipeline:

- the exact grid/physics/transition model and scenario definitions,
- exact DP value iteration and exact J* computations,
- the Phase-2 gate checks for model agreement, value iteration, blind baseline,
  and reproducibility,
- the E1 bandit experiment and gate suite.

Stage B through Stage H are evidenced below and in `docs/RESULTS.md` and `docs/PROGRESS.md`. The 2026-10-04 list that said Phases 4-10 were absent is out of date.

Phase 3 (exact DP comparison and scenario analysis) is part of the project plan,
not an optional extra. Its artefacts are listed in the CO2-CO4 rows below and in
"Phase 3 details".

Stage B (learners repaired, protocol fixed) is now also evidenced; see
"Stage B details" at the end of this file.

| CO | outcome | artefact | state |
|---|---|---|---|
| CO1 | RL vs non-RL baselines | Final-stage table `results/tables/final_co1.csv` and figure `results/figures/final_co1_bars.png` (episode-10000 median rho, seeds 0-9, next to `e8_baselines_exact.csv`). Earlier comparison: `experiments/e8_co1.py` | **done (final stage, seeds 0-9)** |
| CO2 | formal MDP | `docs/MDP.md` (generated from the config); `rlbot/model/exact.py` (P shape 582x5x582, R, R2, start, reachable by BFS); `rlbot/env/robot_env.py` (independent simulator); `rlbot/physics/dynamics.py`; tests `test_grid.py`, `test_energy.py`, `test_physics.py`, `test_env.py`, `test_model.py`, `test_dp.py`; `experiments/gates_phase2.py` -> `results/tables/phase2_gates.csv` | **done (Phase 2)** |
| CO3 | algorithms from scratch | `rlbot/bandits/` + `tests/test_bandits.py`; `experiments/e1_bandits.py`; `rlbot/dp/`; `rlbot/agents/tabular.py` (MC, SARSA, Q-learning, n-step SARSA, Dyna-Q, Dyna-Q+, ST-Dyna) | **done through Stage C** (S6 selection is Amendment 1: radius 0, Dyna-Q+ kappa 0.0001) |
| CO4 | multi-metric evaluation | Final E2/E4 tables `results/tables/final_e2.csv`, `final_e4.csv`, `final_h1.csv`; `rlbot/metrics/curves.py` | **done (final stage, seeds 0-9)** |
| CO5 | two or more exploration approaches compared | E1 bandit table `results/tables/e1_summary.csv` plus final E3 `results/tables/final_e3.csv` (fixed epsilon, decaying epsilon, optimistic Q0, Dyna-Q+). E4/E5 compare Dyna-Q, Dyna-Q+ and ST-Dyna | **done (E1 plus final E3-E5)** |

## Final stage (seeds 0-9)

`experiments/final_stage.py` wrote the 10-seed tables. `experiments/make_results.py` wrote `docs/RESULTS.md` from those CSVs. H1 is PARTIAL, H2 is FAIL, H3 is PASS; the numbers are in `final_h1.csv`, `final_h2.csv` and `final_h3.csv`. Hardware: `hardware/export_policy.py`, `hardware/check_export.py`, `hardware/rlbot_esp32/rlbot_esp32.ino` (written, not tested on a board), `docs/HARDWARE.md`.

## E1 details (Phase 1)

* Command: `python experiments/e1_bandits.py` (or `python run.py e1` / `make e1`).
* Raw accumulators: `results/raw/e1/S-a__*.npz` ... (reruns skip finished work).
* Figures: `results/figures/e1_s_a.png`, `e1_s_b.png`, `e1_s_c.png`, `e1_s_d.png`,
  `e1_s_e.png`, `e1_s_f.png`, `e1_s_g_parameter_study.png`.
* Tables: `results/tables/e1_summary.csv`, `e1_parameter_study.csv`, `e1_gates.csv`.
* A `--quick` run (debugging) writes the same names with a `_quick` suffix, so it can
  never overwrite the reported artefacts. `--force` recomputes instead of loading
  from `results/raw/`; both sizes cache side by side (the file name carries
  `r<runs>s<steps>`).
* Fairness: all methods inside one study share the same testbed seed and therefore
  the same `q*` trajectory; each method has its own agent RNG stream
  (`stream=bandit`, `extra=method_index`).
* Honest reporting: the gate table has `PASS`/`FAIL` rows plus plain `REPORT` rows,
  and failures are printed with their numbers (see `ISSUES.md`).
* **Reproducibility (Phase 2):** `md5sum results/tables/e1_summary.csv` before and
  after `python experiments/e1_bandits.py --force` both print
  `a89b4f7812675b592273e4d6e7c49a0e *results/tables/e1_summary.csv` (raw output,
  32 hex digits). The run took 96.9 s and reported 0/12 failed gates.
* **Optimistic gate (ISSUES.md #9):** the earlier FAIL was a mis-specified gate.
  Step-by-step %-optimal for Q0=5, alpha=0.1, eps=0 (2000 runs):

  | step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | late |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | %optimal | 10.75 | 10.90 | 9.60 | 9.45 | 10.90 | 10.45 | 9.80 | 8.85 | 10.30 | 9.10 | **43.30** | 24.95 | 17.60 | 85.84 |

  Steps 1-10 mean 10.01% (the forced k-arm sweep), step 11 = 43.30% +/- 1.11%
  (1 binomial SE) = 4.33x, exactly S&B Exercise 2.6. The gate now compares
  step 11 with steps 1-10 and with the late value and PASSes (0/12 failed).

## Phase 2 details (CO2, DP groundwork for CO3/CO4)

* Command: `python run.py gates` (== `python experiments/gates_phase2.py`;
  `--quick` for debugging, `--no-tests` to skip the pytest subprocess).
* Tests: `python -m pytest -m "not slow"` -> 165 fast tests;
  `python -m pytest` -> 167 with the two slow statistical tests in ~14-15 s total.
* Tables: `results/tables/phase2_gates.csv` (18 deterministic rows: G1-G11 plus 7
  `G9` scenario rows and one `FIG` row) and `results/tables/phase2_timing.csv`
  (wall-clock, throughput, gates-CSV md5). Timing is excluded from the gates CSV
  on purpose so that two runs are byte-identical (G11).
* Figures: `results/figures/env_scenarios.png` (S0-S6 panels, changes highlighted,
  S6 labelled "tuning only") and `results/figures/rollout_pi_star.png`
  (one episode under pi* in S0: 21 steps, return 64, delivered, 12 panels).
* Key measured numbers (full run, 2026-10-04 on the reference machine):
  * G2 golden map identical to the spec; P->D S0 9, S1 13, S2 5, S3 9, S4 9,
    S5 9, S6 13; P->C S0 5, S1 5, S2 5, S3 5, S4 10, S5 5, S6 5.
  * G3 model integrity S0-S6: max row-sum error 2.2e-16, max successors 6 (<= 7),
    terminals absorbing, start sums to 1.
  * G4 env vs model: 4200 pairs x 400 samples = 1.68 M draws; min chi-square
    p = 4.73e-05 vs Holm threshold 2.38e-06 (PASS); 0 unexpected successors;
    max reward z 3.80 using the model-exact SE; pooled battery-drop frequencies
    0.2462 vs 0.2460 (empty) and 0.2595 vs 0.2591 (loaded), both < 4 SE.
  * G5 value iteration: 90 sweeps, Bellman residual 5.08e-11 (< 1e-9),
    max |V* - V_pi*| 1.46e-10 (< 1e-6).
  * G6 pi* in S0: exact P(delivered) = 0.9743 (>= 0.95), P(dead) = 0.0257,
    J_T = 69.394, E[len] = 19.80; 20,000 simulator episodes give
    0.9738 +/- 0.0011 success, 0.0261 +/- 0.0011 death, return 69.215 +/- 0.227
    (all within 3 SE of the exact values).
  * G7 battery-blind shortest-path baseline: exact death 0.5154 from starts with
    battery in {3,4} (>= 0.10 required), overall death 0.2127; J_gamma 29.773 vs
    J* 55.277, a gap of 25.503.
  * G8 Charge is optimal in 15 reachable states, all on the charger (0,5):
    battery 0-7 while empty, 0-6 while carrying. No off-charger state chose Charge.
  * G9 (informational): J*_gamma / J_T(pi*) / J_random_gamma / E[len] / P(charge):
    S0 55.277 / 69.394 / -143.482 / 19.80 / 0.4944; S1 41.601 / 59.083 / -147.229 /
    26.71 / 0.7226; S2 68.251 / 78.044 / -140.882 / 13.07 / 0.2568;
    S3 24.780 / 39.537 / -125.753 / 26.11 / 0.8078; S4 49.906 / 63.798 / -143.292 /
    21.07 / 0.4006; S5 34.481 / 49.516 / -143.482 / 25.01 / 0.6164;
    S6 (tuning only) 43.597 / 60.795 / -147.106 / 25.92 / 0.7017.
  * G10 throughput: 1,000,000 uniform-random steps in S0 in 2.7-2.8 s, i.e.
    **356k-367k steps/s** across runs (2.73 s / 366,864 steps/s in the reported
    run; 2.81 s / 355,694 steps/s in the final check) -- well above the 30,000
    steps/s floor. Identical replay for the same seed.
  * G11 reproducibility: two full runs produced byte-identical gate tables;
    raw `md5sum` printed `4e078e473b66ec6410df2e3c5b75461c` both times.
* Independence rule B1 is enforced by tests, not trust: `env.step` and
  `build_model` share no transition code (both checked with an AST scan), and the
  slow agreement test is what proves they implement the same rules.
* Battery relevance: the battery-blind baseline loses ~25.5 J_gamma points and
  dies on half of the low-battery starts, and pi* charges in 49% of S0 episodes
  (81% in S3), so the charge decision matters (no config change needed for G7-G9).

## Phase 3 details (exact DP; Stage A)

* Command: `python run.py dp` runs `experiments/d1_dp.py` and then `experiments/dp_analysis.py`.
* CO3 (algorithms): `rlbot/dp/value_iteration.py` (sync + Gauss-Seidel VI, shared `bellman_q`),
  `rlbot/dp/policy_iteration.py` (PI, MPI). Tests: `tests/test_dp_algorithms.py`. These include a
  closed-form chain MDP, MPI(k=1) equal to the VI iterates to 1e-12 (observed max difference 0.0),
  and PI/MPI/GS equal to VI by VALUE (1e-6) at gamma 0.9/0.95/0.99/0.999.
  Table `results/tables/d1_dp.csv`, figure `results/figures/d1_residuals.png`.
* CO4 (metrics): rho = J/J* as PRIMARY (ISSUES.md #12). Tables `results/tables/dp_metric_reference.csv`
  and `dp_optimal.csv`; `rlbot/metrics/reference.py` (J* cache); `tests/test_dp_analysis.py`.
* CO2 (MDP understanding of the changes): frozen-policy severity `dp_severity.csv`, stale-state
  locality `dp_stale_locality.csv`, S6 decision `dp_s6_decision.csv` (ISSUES.md #13), and all
  28 VERIFIED reference numbers reproduced in `dp_verified_check.csv`. Figures:
  `results/figures/dp_stale_maps.png`, `dp_value_policy_S0..S6.png`.

## Stage B details (CO3 learners, CO4 curve metrics, protocol)

Stage B repaired the learners, fixed the learning protocol and measured the
compute budget. Nothing in it is a claim about ST-Dyna; that is Stage C.

### B1 Learners (CO3)

* Code: `rlbot/agents/tabular.py` (first-visit MC, SARSA, Q-learning, n-step
  SARSA, Dyna-Q with a count-based model, Dyna-Q+), `rlbot/agents/evaluation.py`
  (factory + episode runner), `rlbot/agents/runner.py` (one run with EXACT rho
  evaluation of the greedy policy).
* Five bugs, their root causes and their fixes: ISSUES.md #16.
* Tests: `tests/test_agents_stageb.py` -- 36 fast + 4 slow.
* **G3 (old code fails them):** `python run.py b-g3` re-runs those tests with
  `rlbot/agents/legacy.py` swapped in through the pytest plugin
  `rlbot.agents.legacy_g3_plugin`, and stores the raw pytest output in
  **`results/tables/b_g3_old_code_failures.txt`** (committed, not scratch).
  The old code fails **35 of 36**; the one it passes checks that termination
  does not bootstrap, which it already got right. The script exits non-zero if
  those counts ever change.
* Plumbing (slow test `test_f_plumbing_alpha0_vi_agent_delivers_like_pi_star`):
  an alpha-0 agent holding the value-iteration Q delivers in **0.9737** of 3,000
  episodes against the exact **0.9743**, mean return 69.84 against exact
  J_T 69.39.

### B2 Diagnoses (report only)

`python run.py b-diagnose` runs the frozen legacy agents with the old runner
semantics and reproduces the two reported anomalies: n-step SARSA "getting
worse" is a property of the old optimistic/truncation setup rather than a bug in
the n-step update, and the legacy ST-Dyna detector fires including false alarms
and then starves its own planner. Full write-up with numbers: ISSUES.md #17.

### B3 Protocol: T_pre = 5000 (CO4)

* Command: `python run.py b-feasibility` (resumable; `--workers N`, `--chunk N`,
  `--runs-only`, `--algos`).
* Tables: `results/tables/b_feasibility_curves.csv` (every evaluation point),
  `b_feasibility_summary.csv` (median/IQR rho at 5 checkpoints, episodes to 0.9,
  censoring, **per-seed stop episodes**), `b_protocol_decision.csv`,
  `b_feasibility_timing.csv` (wall-clock, excluded from the reproducibility
  check by design). Figure: `results/figures/b_feasibility_curves.png`.
* 6 algorithms x 2 epsilon schedules x 10 tuning seeds x up to 10,000 episodes
  on S0, exact rho every 100 episodes. Monte Carlo was added in Stage B-finish
  and is reported honestly: it is the worst method by a wide margin (median rho
  -1.873 at 10,000; ISSUES.md #18).
* Decision rule (Dyna-Q only): T_pre = **5000**, 9/10 seeds. `change_episode`,
  `total_episodes` and the epsilon-decay length in the config follow from it.
* **Early-stopping honesty:** the stop rule fires only after episode 8,000 and
  carries a stopped seed forward, so for Dyna-Q (10/10 seeds stopped, at 8000 or
  8400) the "10,000" column is the value at the stop episode. The summary CSV
  states this per seed and the printed table marks the column with `*`.
* **Cross-machine reproduction:** the whole study was re-run from scratch on a
  different OS; recomputed `eval_rho` matched the stored values to 1.3e-15 and
  every deterministic CSV came out unchanged (ISSUES.md #18).

### B4 Learning-curve metrics and the evaluation grid (CO4)

* Code: `rlbot/metrics/curves.py` -- `trailing_mean`, `smooth_recovery`,
  legacy crossing rules for diagnosis, `regret`, `subsample`.
  Tests: `tests/test_metrics_curves.py`.
* `rho_smooth(t)` is the mean of exact-rho evaluations in the trailing 100
  episodes. After the first post-change drop below theta, recovery is the first
  return to theta; never drops = n/a, drops but never returns = censored.
  Theta 0.90 is primary; 0.80/0.85 are sensitivity thresholds.
* `python run.py b-evalres` uses the original three curves (Dyna-Q, S1, seeds
  100-102). Raw pre-fix diagnosis is in
  `results/tables/b_recovery_diagnosis.txt`: the old 3065 discrepancy came from
  the all-points-for-50 rule on S5 seed 100, not the 3-consecutive 15-vs-75
  duration mismatch.
* The replacement metric still **rejects grid 25**. One status mismatch gives
  infinite error and another recovery moves 330 episodes. First-1000 regret
  differs by 4.52%, 2.98%, 0.81%; whole-phase regret by 2.36%, 1.55%, 0.47%,
  against a strict <1% rule. Grid 5 is retained and
  `b_eval_resolution.csv` is the sensitivity table (ISSUES.md #20).
  On the retained 5-grid, censoring is 1/3 at theta 0.80, 2/3 at 0.85 and
  3/3 at 0.90; on the 25-grid it is 2/3, 2/3 and 3/3. No curve is n/a.
* Primary adaptation metric: grid-normalised post-change regret over the first
  1,000 episodes and the whole post-change phase. The old 100-episode window is
  gone.

### B5 Compute plan

* Command: `python run.py b-compute` -> `results/tables/b_compute_plan.csv`
  and the table reproduced in `docs/PROGRESS.md`.
* Per-episode training seconds and per-evaluation seconds are MEASURED (serial
  `--workers 1` rows of `b_feasibility_timing.csv`); the sweep sizes are the
  planned design. ST-Dyna is costed as Dyna-Q+ and flagged until Stage C4
  measures it.
* Every sweep is longer than the 300 s command limit, so all of them run as
  `--chunk N --runs-only` pieces (`rlbot/agents/sweep.py`, exit code 3 means
  "work remains") followed by one final call that writes tables and figures.

### B6 Monte Carlo sanity

* Command: `python run.py b-mc-sanity --workers 3`.
* Outputs: `results/tables/b_mc_sanity.csv` and `.txt`.
* Main task: delivery is zero in 28/30 1,000-episode windows and 0.001 in two;
  exact rho remains about -1.86 to -1.88 at episode 10,000.
* Easy unchanged-environment task (`options={"state": s}`, carrying=1,
  battery>=6, 1-3 BFS steps from D): first-window delivery is
  0.983/0.991/0.983 and final-window delivery is 0.999/0.999/1.000.
  The algorithm learns when the terminal return is observable, so the main-task
  result is sparse-reward/high-variance behaviour, not an implementation defect
  (ISSUES.md #21). No tuning was performed.

### B7 Preregistration and verification

* `docs/PREREGISTRATION.md` freezes evaluation seeds 0-29, excludes S6 from
  reporting, and fixes H1-H3, paired Wilcoxon + Holm, Cliff's delta and 95%
  bootstrap CIs before any Stage C run. H4 and H5 were filled in by Amendment 3 before the Stage F runs.
* `python run.py verify` implements the ordered fast, slow, gates, generator +
  deterministic-CSV md5 twice, and diff workflow. Each pytest invocation has
  `--timeout=120`; `--chunk fast|slow|gates|md5-1|md5-2|diff` supports the
  300-second command limit. Raw output is appended to
  `results/verify_log.txt`. A partial log is not a claim that full verification
  passed.
