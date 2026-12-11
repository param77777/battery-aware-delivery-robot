# Preregistration for Stage C onward

This document was committed **before any Stage C run**. It freezes the reported
scenarios, seeds, hypotheses, metrics and inferential rules. Tuning runs may
select parameters only where explicitly allowed; they may not alter these
hypotheses after outcomes are seen.

## Data split and reporting boundary

* **Evaluation seeds:** exactly `0..29` (30 paired seeds).
* **Tuning seeds:** `100..109`, disjoint from evaluation seeds.
* **S6 is tuning-only and is never reported as an experimental result.**
* Stage C tuning uses S6 only. S1-S5 are untouched evaluation scenarios.
* Pairing is by evaluation seed: algorithms compared at seed `i` share the
  scenario and environment seed but retain separate named agent RNG streams.
* No run is dropped for poor performance. Censoring and failed detections are
  outcomes and are reported.

## Frozen metrics

### Exact-rho curve

At each configured evaluation episode, the greedy policy is evaluated exactly:

`rho(t) = J_gamma(pi_t) / J*_gamma(scenario)`.

The feasibility study retains its independent 100-episode grid. Reported
non-feasibility sweeps use `metrics.eval_every_episodes`, fixed by
`experiments/b_eval_resolution.py` before Stage C.

### Primary adaptation metric: post-change regret

For evaluation spacing `Delta`, post-change regret over window `W` is the
grid-normalised sum

`Regret_W = Delta * sum_{change < t <= change+W} (1 - rho(t))`.

Two windows are frozen:

1. the first **1,000 post-change episodes** (20% of `T_pre`); and
2. the **whole 5,000-episode post-change phase**.

The first-1,000 value is the H1 selection and testing metric. Whole-phase regret
is co-primary descriptive context and may not replace an unfavourable
first-1,000 result.

### Secondary adaptation metric: smoothed recovery

`rho_smooth(t)` is the arithmetic mean of exact-rho evaluations in the trailing
100 episodes: `t-100 < evaluation_episode <= t`.

After the first post-change point with `rho_smooth < theta`, recovery is the
first later evaluation with `rho_smooth >= theta`.

* If the smoothed curve never falls below theta after the change: **n/a**.
* If it falls below but never returns by episode 10,000: **censored**.
* Primary recovery threshold: **theta = 0.90**.
* Sensitivity thresholds: **theta = 0.80 and 0.85**.

Censored observations are never silently converted to episode 10,000.

## Frozen statistical procedure

* Paired algorithm comparisons use the **paired Wilcoxon signed-rank test** on
  the 30 per-seed differences. Directional hypotheses use the preregistered
  one-sided alternative; non-directional diagnostics are two-sided.
* Families of p-values use **Holm correction**. H1's reported-scenario family is
  exactly S1, S2 and S4 (three tests) for each frozen primary metric.
* Effect size is **Cliff's delta**, reported with its sign oriented so that the
  stated hypothesis has a positive favourable direction. The paired per-seed
  differences are also printed, because Cliff's delta itself does not encode
  pairing.
* Every mean is accompanied by a **95% bootstrap confidence interval**, using
  `seeds.bootstrap_resamples = 10000` and a fixed named RNG stream.
* Exact p-values, Holm-adjusted p-values, effect sizes, confidence intervals,
  sample counts, censoring counts and all 30 paired values are retained in
  result tables.
* Statistical significance does not override the direction or magnitude of an
  effect. A contradiction is reported as **FAIL with the observed numbers**.

## Frozen hypotheses

### H1 — adaptation after local structural changes

**Wording.** ST-Dyna has lower post-change regret over the first 1,000
post-change episodes than Dyna-Q on **S1, S2 and S4**.

**Primary metric and decision.** Per-seed first-1,000 regret; one-sided paired
Wilcoxon (`ST-Dyna < Dyna-Q`), Holm correction over exactly the three scenarios,
Cliff's delta and 95% bootstrap CI of the paired mean difference. H1 passes only
if all three Holm-adjusted comparisons support the stated direction.

**Secondary metric.** Sustained smoothed recovery at theta 0.90, with theta
0.80/0.85 sensitivity and explicit n/a/censoring counts. Recovery never replaces
the primary regret decision.

**Scope boundary.** S3 and S5 are **report only** for H1. Their results may
support interpretation but cannot make H1 pass or fail.

### H2 — stable late stationary performance against Dyna-Q+

**Wording.** Over episodes **4,000-5,000** in S0, ST-Dyna has both (a) higher
mean exact rho and (b) higher mean online return than Dyna-Q+.

**Metrics and decision.** For each seed, average exact rho evaluations in
4,000-5,000 and average online episodic return over the same inclusive window.
Each metric uses a one-sided paired Wilcoxon (`ST-Dyna > Dyna-Q+`), Holm
correction over the two metrics, Cliff's delta and a 95% bootstrap CI of the
paired mean difference. H2 passes only if **both** metrics support the stated
direction after correction.

### H3 — no material stationary cost relative to Dyna-Q

**Wording.** In S0, the ST-Dyna minus Dyna-Q difference in mean exact rho has a
95% confidence interval entirely inside **[-0.02, +0.02]** in both
episodes **4,000-5,000** and **9,000-10,000**.

**Metrics and decision.** Compute each seed's mean exact rho in each inclusive
window, then bootstrap the paired mean difference. H3 passes only if both 95%
bootstrap confidence intervals lie wholly inside `[-0.02, +0.02]`. Paired
Wilcoxon and Cliff's delta are reported as diagnostics but cannot substitute for
the equivalence-interval decision.

### H4 — pending Stage F

**Wording and metrics are intentionally pending Stage F.** They must be added
and committed before any Stage F run. No H4 claim may be made from Stage C-E
data.

### H5 — pending Stage F

**Wording and metrics are intentionally pending Stage F.** They must be added
and committed before any Stage F run. No H5 claim may be made from Stage C-E
data.

## Contradictions and deviations

Any result that contradicts H1-H3 is printed as **FAIL** with its raw means,
paired differences, confidence interval, p-value, Holm-adjusted p-value,
Cliff's delta and censoring counts. It is not relabelled as “mixed support.”

Any deviation from this document requires an `ISSUES.md` entry that states:
what changed, why it changed, whether outcomes had already been inspected, and
which results are exploratory rather than confirmatory.

## Amendment 1 (2026-10-05)

This amendment does not rewrite H1–H5. It was written before any official
radius-tuning output. Already measured, and not rerun for this amendment:
ST-Dyna theta 0.8, kappa 0.01, boost_decay 100; Dyna-Q+ kappa 0.003. On seeds
100–109, S0 false alerts were 0. S1 detected 10/10 (delay 0.7, |R| 2300 pairs,
stale coverage 87.2%). S4 detected 10/10 (delay 1.8, |R| 2420 pairs, stale
coverage 81.9%). S2 detected 0/10. S3 detected 0/10. No evaluation seed in
0–29 is used.

### F1 — radius 2 is effectively global

Each cell is 10 battery levels × 2 carry values × 5 actions = 100 pairs, so
|R| = 2300 is 23 of 29 cells (79% of 2900 pairs) and 2420 is about 24 cells
(83%). Radius 2 from the old spec is far too large. ST-Dyna as built is
effectively global. Stale coverage 87.2% versus a region share of 79% is a
lift of about 1.1. Stale coverage 81.9% versus a region share of 83% is below
chance.

### Decision rule (frozen before any radius result)

Tune the region radius r in {none, 0, 1, 2} on S6 only, seeds 100–109.

* **none** = surprised pairs only (no spatial expansion).
* **r ≥ 0** = every pair of every cell within Manhattan radius r of a
  surprised pair's cell (all battery, carry, and action layers).

Keep theta 0.8, kappa 0.01, and boost_decay 100. Select the smallest region
whose mean S6 regret on the first 1000 post-change episodes is within 5% of
the minimum over the four options, subject to at most 2 false alerts per run
in S0. Smallest means none, then 0, then 1, then 2.

The selected variant is the primary ST-Dyna for H1–H3. The original radius-2
variant is an E6 ablation and is not part of the H1 Holm family, unless this
rule selects it.

The eval grid stays every 5 episodes. That spacing was kept because the Stage
B resolution check failed (`results/tables/b_eval_resolution.csv`). Regret in
new tables is the grid-normalised sum `eval_every * sum(1 - rho)` over the
first 1000 post-change episodes, reported next to `mean(1 - rho)` on the eval
points in that window, with a standard error across the 10 seeds. The grid is
stated in every new CSV header.

## Amendment 2 (2026-10-06), written before any seed in 0-29

This amendment is appended. Earlier text is unchanged. The freeze for this
amendment is a file-hash manifest (`python run.py freeze --name e`), not git.

### (a) E2 and E3 are descriptive

E2 and E3 do not test H1-H3. They report the metrics in Part 5 of the Stage E
plan: exact rho at 1,000 / 2,000 / 5,000 / 10,000; mean exact rho over 0-5,000
and 0-10,000; episodes to trailing-100 smoothed rho >= 0.9 with the censoring
rate; optimality gap J* - J in return units; delivery and death rates over the
last 500 training episodes; planning updates per real step; wall-clock per run;
memory_bytes; variance across seeds. E3 adds exploration breadth (fraction of
(s,a) pairs visited by episodes 1,000 and 5,000) and the training death rate.
All pairwise tests use the paired Wilcoxon signed-rank test with Holm
correction. Monte Carlo uses a constant step size (the tuned alpha), not a
sample average.

`rl.tuned` (seeds 100-109, S0, mean exact rho over episodes 1-5,000, eval every
100; highest mean, and within 1 paired SE of the best the cheaper/smaller
setting) is used in E2 and E3 only:

* MC: alpha 0.2, epsilon 0.05
* SARSA: alpha 0.2, epsilon 0.05
* Q-learning: alpha 0.2, epsilon 0.05
* n-step SARSA: n = 2, alpha 0.2, epsilon 0.05
* Dyna-Q: alpha 0.1, epsilon 0.1, n_planning 50

### (b) E4-E6 analysis plan

Primary metric: mean(1 - rho) over the first 1,000 post-change episodes on the
5-episode grid. Sensitivities: whole-phase regret, median regret, clipped
regret (mean of 1 - clip(rho, 0, 1)), and recovery time on the trailing-100
smoothed rho at theta 0.80, 0.85 and 0.90, with censoring and "n/a" reported.
"ST-Dyna" means the radius-0 variant (cells of the surprised pairs, all
actions; no extra radius), theta 0.8, kappa 0.01, boost 100. Exact-zero paired
differences: Wilcoxon p = 1, flagged "identical".

### (c) Hypotheses

H1: ST-Dyna has lower post-change regret than Dyna-Q on S1, S2 and S4.
Per-scenario PASS = lower mean AND Holm-adjusted p < 0.05 (Holm over the
three). Overall H1 = PASS only if all three pass, PARTIAL if one or two, FAIL
if none. S3 and S5 are reported but are not part of H1. Expectation recorded
in advance: S2 will probably not pass (the S2 mechanism measurement: max
f-b after the change 0.9038, longest run above theta 4 steps, alert needs 10).

H2: stable phase = episodes 4,000-5,000. ST-Dyna has higher mean exact rho AND
higher mean online return than Dyna-Q+ (paired, Holm over the two).

H3: in S0, the paired difference ST-Dyna minus Dyna-Q in mean rho over episodes
4,000-5,000, and separately over 9,000-10,000, has a 95% bootstrap CI inside
+/-0.02.

H4 and H5 (domain randomisation, curriculum) are pending Stage F.

Results that contradict a hypothesis are reported as FAIL with numbers.

### (d) Shared base and reported Dyna-Q+ kappas

E4-E6 keep one shared Dyna-family base: alpha 0.1, epsilon 0.1, n_planning 20.
The adaptation hyperparameters were tuned on that base, so E2/E3's tuned
Dyna-Q (n_planning 50) is not used in E4-E6. Dyna-Q+ at kappa 0.003 and 0.01
are reported next to the tuned kappa 0.0001 in E3 and E4.

### (e) E6 list and seed count

Variants: radius 2; no forgetting; global bonus instead of local; no epsilon
boost; theta 0.3; theta 0.5; hybrid with a weak global Dyna-Q+ bonus at the
tuned Dyna-Q+ kappa 0.0001; ORACLE-TRIGGER (fires the full response, forgetting
plus local bonus plus epsilon boost, at episode 5000 regardless of surprise;
the region is the exact set of changed pairs). Oracle-trigger separates
detection from response and is an upper bound, not a deployable method, and is
not part of the H1 comparison. Oracle-trigger runs on S1-S5. The other
variants run on S1, S2 and S4.

Part 2.4 measured 23.634 core-hours for E6 at 30 seeds. At the detected sweep
width (cpu_count 16, workers 15) that is 1.576 wall-hours, under 12. E6
therefore uses seeds 0-29. E4 and E5 also use seeds 0-29.

### (f) Disclosures

Tuning was asymmetric before this amendment: ST-Dyna had four tuned dimensions
on S6, Dyna-Q+ one, Dyna-Q zero. Dyna-Q+ at kappa 0.0001 is nearly plain
Dyna-Q. Radii 0, 1 and 2 differed by about 1 SE; the S6 data show that "none"
is worse and that a bigger region does not help. S6 comparisons are optimistic
for ST-Dyna, so the fresh-seed results on S1, S2 and S4 are the fair test.
The old locality null drew random pairs and counted a stale state as covered
if any of its five actions was drawn; those "locality not supported" verdicts
are invalid. The corrected null is in `results/tables/c_radius_null.csv`. The
freeze for Amendment 1 is unverifiable because git was not used. The freeze
for this amendment uses file hashes, not git.

## Amendment 3 (2026-10-07), written before any Stage F training file

This amendment is appended. Earlier text, including the "pending Stage F" lines under H4 and H5, is unchanged. Git is not used. The hash freeze already exists, so this edit is a recorded post-freeze change (ISSUES.md #28). No results/raw/stagef/ file exists yet.

### H4 — domain randomisation (E7)

Algorithms, shared base, seeds 0-29, S0 map, 10,000 episodes: Dyna-Q; Dyna-Q+ at kappa 0.0001; ST-Dyna at theta 0.8, kappa 0.01, radius 0, boost 100. Alpha 0.1, epsilon 0.1, n_planning 20. Two training conditions, paired by seed:

* nominal: mu 0.6 and energy factor 1 for every episode.
* domain randomised: each episode draws mu uniform on [0.4, 0.8) and energy_factor uniform on [0.8, 1.3) from a generator that is not the environment stream and not the agent stream (stream 6). The map stays S0.

The nominal arm is trained again here. It is not the E5 learning curve, so H4 is not a claim about Stage E tables.

After training, the final greedy policy is scored exactly on the 15-point grid randomisation.eval_grid_mu by randomisation.eval_grid_energy_factor. At each point the map is S0, J* is that point's optimum, and rho = J/J*. Per seed, the decision statistic is the mean of those 15 rhos.

PASS for one algorithm = domain-randomised mean-grid rho is higher than nominal AND the paired Wilcoxon p, Holm-adjusted over the three algorithms, is below 0.05. Overall H4 = PASS only if all three pass, PARTIAL if one or two, FAIL if none. The worst-grid rho and the rho at the nominal point (0.6, 1.0) are reported and are not the decision. Exact-zero paired differences: Wilcoxon p = 1, flagged identical.

Training curves, if saved, use exact nominal-S0 rho every 100 episodes. The decision uses the final policy on the grid, not those curves. eval_every 5 is not used, because this hypothesis is not a post-change regret.

### H5 — curriculum (E7)

Same three algorithms, same base, same seeds, S0, 10,000 episodes. The curriculum arm, read from curriculum in the config:

* Episodes 0 through 149 start only on legal S0 start states whose BFS distance to the drop-off is at most 2. Episode 150 onward uses the full start set. The radius 2 is fixed in this amendment. It is not a config key and it is not tuned.
* Slip follows curriculum.slip_schedule as a step function: hold the latest knot whose episode is less than or equal to the current episode. Knots are (0, 0.0), (100, 0.05), (200, 0.10). Slip is applied by inverting p_slip(mu) with the physics constants, energy factor 1. From episode 200 onward the slip is the nominal 0.10, so mu is the nominal 0.6.

PASS for one algorithm = curriculum final-policy exact rho on nominal S0 is higher than the H4 nominal arm AND Holm-adjusted paired Wilcoxon p below 0.05 over the three algorithms. Overall H5 uses the same PASS / PARTIAL / FAIL rule as H4. The nominal arm is shared with H4; it is not a third training of the same condition.

### E8 and hardware

E8 compares final greedy policies already stored by E4 (S1-S5) and E5 (S0) with the exact baselines (A*-static, A*-replan, imitation unrestricted, imitation depth 8, battery-blind). The metric is exact rho on that scenario. There is no pass rule that RL must beat A*-replan: A*-replan is given the true map. A bootstrap CI of the RL mean that lies entirely above a baseline is reported as higher; one that lies entirely below is reported as lower.

Hardware export is the seed-0 ST-Dyna S0 greedy action for each of the 580 non-terminal states, one int8 per state. Terminal ids are not exported. hardware.q_scale is not applied, because the device stores the action, not Q. The host check is byte identity of the binary, the C header, and policy_final[:580].
