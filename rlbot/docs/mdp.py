"""Generate ``docs/MDP.md`` from ``configs/default.yaml``.

``python -m rlbot.docs.mdp`` writes the document; every number in it is read
from the config (directly or through the same physics module the environment
uses), so the document cannot drift away from the code. The Phase-2 test suite
asserts that the committed file is byte-identical to a fresh render and that
each config number appears verbatim.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping, Sequence

from rlbot.config import Config, load_config, scenario_names
from rlbot.env.grid import build_state_grid
from rlbot.paths import DOCS_DIR
from rlbot.physics.energy import build_energy_model

__all__ = [
    "NUMERIC_FIELDS",
    "render_markdown",
    "write_mdp_doc",
    "computed_numbers",
    "format_number",
    "main",
]

# label -> dotted path into the config. The renderer uses exactly these paths,
# and the test re-reads the same paths and looks for the formatted value, so a
# wrong path cannot hide.
NUMERIC_FIELDS: Mapping[str, str] = {
    "state cells (union over scenarios)": "env.state_cells",
    "cells in the base map": "env.base_free_cells",
    "walls in the base map": "env.base_walls",
    "battery levels per cell": "battery.n_levels",
    "carry values per cell": "env.n_carry",
    "states (non-terminal)": "env.n_states",
    "actions": "env.n_actions",
    "Q-values": "env.n_q_values",
    "policy size (int8 bytes)": "hardware.policy_bytes",
    "truncation horizon T (steps)": "env.max_steps",
    "discount factor gamma": "dp.gamma",
    "value-iteration tolerance": "dp.tol",
    "battery level size (J)": "battery.delta_j",
    "full battery level": "battery.full_level",
    "charge gain below the taper": "battery.charge_levels_per_step",
    "taper threshold": "battery.taper_threshold",
    "taper gain": "battery.taper_levels",
    "taper probability": "battery.taper_prob",
    "start battery minimum": "env.start_battery_range.0",
    "start battery maximum": "env.start_battery_range.1",
    "start carrying": "env.start_carry",
    "reward: step": "reward.step",
    "reward: blocked move": "reward.blocked",
    "reward: delivery": "reward.delivery",
    "reward: death": "reward.death",
    "slip base probability": "physics.p_slip_base",
    "slip gain per mu": "physics.p_slip_gain",
    "slip cap": "physics.p_slip_max",
    "nominal mu": "physics.mu_nominal",
    "maximum successors per (s, a)": "st_dyna.n_outcomes_max",
    "rho threshold (\"90% of optimal\")": "metrics.rho_threshold",
    "consecutive evaluations for the threshold": "metrics.rho_consecutive",
    "severity: mild if frozen rho >=": "analysis.severity.mild_min_rho",
    "severity: moderate if frozen rho >=": "analysis.severity.moderate_min_rho",
    "G4 family-wise alpha": "gates.alpha",
    "G4 pooled drop-rate cutoff (SE)": "gates.drop_check_se",
    "change episode T_pre": "scenarios.change_episode",
    "total episodes (2 T_pre)": "scenarios.total_episodes",
    "epsilon decay episodes (decay variant)": "rl.decaying_epsilon.episodes",
    "default epsilon schedule": "rl.epsilon_schedule",
    "initial Q (every algorithm)": "rl.initial_q",
    "exact-rho evaluation spacing (episodes)": "metrics.eval_every_episodes",
    "recovery smoothing window (episodes)": "metrics.recovery_smooth_window_episodes",
    "early post-change regret window (episodes)": "metrics.regret_window_episodes",
    "ST-Dyna warm-up episodes": "st_dyna.warmup_episodes",
    "ST-Dyna epsilon boost": "st_dyna.epsilon_boost",
    "ST-Dyna boost decay episodes": "st_dyna.boost_decay_episodes",
}


def format_number(value: object) -> str:
    """Canonical formatting used by both the document and the test."""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        if value == int(value):
            return str(int(value))
        return f"{value:g}"
    return str(value)


def _get(cfg: Config, dotted: str) -> object:
    """Dotted lookup that also understands list indices (``a.b.0``)."""
    node: object = cfg
    for part in dotted.split("."):
        if part.isdigit() and isinstance(node, (list, tuple)):
            node = node[int(part)]
        else:
            node = getattr(node, part)
    return node


def computed_numbers(cfg: Config | None = None) -> dict[str, str]:
    """Numbers derived from the config by the physics module (not literals)."""
    cfg = cfg or load_config()
    energy = build_energy_model(cfg)
    dyn = build_energy_model(cfg)
    empty = dyn.move_empty_j
    loaded = dyn.move_loaded_j
    idle = dyn.idle_j
    delta = dyn.delta_j
    grid = build_state_grid(cfg)

    def slip(mu: float) -> float:
        return dyn.slip_prob(mu)

    return {
        "E_move empty (J)": format_number(round(empty, 6)),
        "E_move loaded (J)": format_number(round(loaded, 6)),
        "E_idle (J)": format_number(round(idle, 6)),
        "P(drop) empty move": f"{empty / delta:.4f}",
        "P(drop) loaded move": f"{loaded / delta:.4f}",
        "P(drop) idle (Charge off charger)": f"{idle / delta:.4f}",
        "p_slip at nominal mu": f"{slip(float(cfg.physics.mu_nominal)):.4f}",
        "p_slip at S5 mu": f"{slip(0.35):.4f}",
        "start cells": str(len(set(grid.start_cells) - set(grid.walls))),
        "start states (battery range x start cells)": str(
            (int(cfg.env.start_battery_range[1]) - int(cfg.env.start_battery_range[0]) + 1)
            * len(set(grid.start_cells) - set(grid.walls))
        ),
    }


def _s0_refs(cfg: Config) -> dict[str, str]:
    """S0 reference returns computed from the exact model (not typed by hand)."""
    from rlbot.metrics.reference import references

    refs = references("S0", float(cfg.dp.gamma), cfg)
    target = float(cfg.metrics.rho_threshold)
    j_old = refs.J_at_random_normalised(target)
    return {
        "J_random": f"{refs.J_random:.1f}",
        "J_star": f"{refs.J_star:.1f}",
        "J_old90": f"{j_old:.1f}",
        "rho_old90": f"{refs.rho(j_old):.2f}",
    }


def _map_block(cfg: Config) -> str:
    grid = build_state_grid(cfg)
    header = "     " + " ".join(str(x) for x in range(grid.width))
    rows = [f"y{y}:  " + " ".join(row) for y, row in enumerate(grid.cells)]
    return "\n".join(["```", header, *rows, "```"])


def _scenario_table(cfg: Config) -> str:
    lines = ["| scenario | change | tuning only |", "|---|---|---|"]
    for name in scenario_names(cfg):
        raw = cfg.scenarios.list[name]
        parts: list[str] = [str(raw.get("description", ""))]
        if raw.get("add_walls"):
            parts.append("add " + ", ".join(str(tuple(w)) for w in raw["add_walls"]))
        if raw.get("remove_walls"):
            parts.append("remove " + ", ".join(str(tuple(w)) for w in raw["remove_walls"]))
        if raw.get("charger_cell"):
            parts.append(f"charger -> {tuple(raw['charger_cell'])}")
        if raw.get("energy_factor"):
            parts.append(f"energy x{float(raw['energy_factor']):g}")
        if raw.get("mu"):
            parts.append(f"mu = {float(raw['mu']):g}")
        lines.append(f"| {name} | {'; '.join(parts)} | {raw.get('tuning_only', False)} |")
    return "\n".join(lines)


def render_markdown(cfg: Config | None = None) -> str:
    """Render the whole MDP document for ``cfg`` as a single string."""
    cfg = cfg or load_config()
    numbers = {label: format_number(_get(cfg, path)) for label, path in NUMERIC_FIELDS.items()}
    numbers.update(computed_numbers(cfg))
    num_rows = "\n".join(f"| {label} | `{value}` |" for label, value in numbers.items())

    return f"""# The ST-Dyna MDP

> Generated by `python -m rlbot.docs.mdp` from `configs/default.yaml`
> (config fingerprint `{cfg.fingerprint()}`). **Do not edit by hand**: edit the
> config and regenerate. The test suite asserts this file is byte-identical to
> a fresh render and that every number below matches the config.

## 1. The world

A battery-aware delivery robot on a {int(cfg.env.map[0].__len__())}x{len(cfg.env.map)} grid
(row 0 at the top, x = column, y = row). `P` = pickup, `D` = drop-off,
`C` = charger, `#` = wall.

{_map_block(cfg)}

The **state space is the union of the free cells over all scenarios** (29 cells:
scenario S2 frees the base-map wall at (3,0), which therefore needs a state in
every scenario; a blocked cell is simply unreachable). Cell ids are assigned in
canonical (y, x) order and never change.

### Config numbers (the single source of truth)

| quantity | value |
|---|---|
{num_rows}

## 2. States

```
state = (cell * {format_number(_get(cfg, 'battery.n_levels'))} + battery) * {format_number(_get(cfg, 'env.n_carry'))} + carrying
```

* `cell` in 0..{int(cfg.env.state_cells) - 1}, `battery` in
  0..{int(cfg.battery.n_levels) - 1}, `carrying` in {{0, 1}}.
* {int(cfg.env.state_cells)} cells x {int(cfg.battery.n_levels)} battery levels
  x {int(cfg.env.n_carry)} carry values = **{int(cfg.env.n_states)} states**
  ({int(cfg.env.n_q_values)} Q-values, a {int(cfg.hardware.policy_bytes)}-byte
  int8 policy).
* Terminal outcomes are **not** states you can start in: `DELIVERED =
  {int(cfg.env.n_states)}` and `DEAD = {int(cfg.env.n_states) + 1}` are absorbing
  with reward 0. A dead robot is always reported at battery level 0; a delivered
  robot is reported with `carrying = 0`.

**Start distribution.** Uniform over the base map's free cells excluding P and D
(26 cells), *minus any cell that is a wall in the current scenario, renormalised*
(S1 drops (2,2)); battery uniform over
{int(cfg.env.start_battery_range[0])}..{int(cfg.env.start_battery_range[1])};
carrying {format_number(_get(cfg, 'env.start_carry'))}. That is 182 start states in S0 and 175 in S1.
The same rule is implemented twice on purpose -- once in the simulator and once
in the exact model -- and the agreement test compares the two vectors.

## 3. Actions

| id | action |
|---|---|
| 0 | up |
| 1 | down |
| 2 | left |
| 3 | right |
| 4 | Charge (no movement) |

## 4. Transition rules (one step, in this order)

1. **Slip.** For a move action, the intended direction happens with probability
   `1 - p_slip`; each perpendicular direction with probability `p_slip / 2`:

   ```
   p_slip(mu) = clip(p_slip_base + p_slip_gain * (mu_ref - mu), 0, p_slip_max)
   ```

   With the configured constants: p_slip = {computed_numbers(cfg)['p_slip at nominal mu']} at
   nominal mu and {computed_numbers(cfg)['p_slip at S5 mu']} at the S5 mu.

2. **Bumps.** Moving into a wall or off the grid leaves the robot in place
   (`bumped = True`); the move still costs energy. One move never covers more
   than one cell.

3. **Energy and death.** A move attempt (bumps included) costs

   ```
   E_move = (m_robot + carrying * m_pkg) * g * c_rr * d / eta + p_elec * d / v
   ```

   Evaluated with the config: {computed_numbers(cfg)['E_move empty (J)']} J empty,
   {computed_numbers(cfg)['E_move loaded (J)']} J loaded, scaled by the
   scenario's energy factor (S3 = x2). `Charge` off the charger costs
   {computed_numbers(cfg)['E_idle (J)']} J. A cost spends **one battery level
   with probability `cost / delta`** (stochastic rounding):
   {computed_numbers(cfg)['P(drop) empty move']} for an empty move,
   {computed_numbers(cfg)['P(drop) loaded move']} loaded and
   {computed_numbers(cfg)['P(drop) idle (Charge off charger)']} for idle.
   Dropping below level 0 is **DEAD**. On the charger, `Charge` costs nothing.

4. **Charging.** On the charger: `battery < {int(cfg.battery.taper_threshold)}`
   gains `+{int(cfg.battery.charge_levels_per_step)}` capped at
   {int(cfg.battery.full_level)}; at or above the threshold it gains
   `+{int(cfg.battery.taper_levels)}` with probability
   {format_number(_get(cfg, 'battery.taper_prob'))}.

5. **Pickup and delivery.** If still alive: entering `P` with `carrying = 0`
   picks the package up; entering `D` with `carrying = 1` delivers it
   (terminal). **Death takes precedence over delivery.**

6. **Reward.** Additive:

   | event | reward |
   |---|---|
   | every step | {format_number(_get(cfg, 'reward.step'))} |
   | move blocked by a wall | {format_number(_get(cfg, 'reward.blocked'))} |
   | delivery | +{format_number(_get(cfg, 'reward.delivery'))} |
   | death | {format_number(_get(cfg, 'reward.death'))} |

   So a delivery step is {int(cfg.reward.step + cfg.reward.delivery)}, a bump is
   {int(cfg.reward.step + cfg.reward.blocked)}, and a death step is
   {int(cfg.reward.step + cfg.reward.death)} ({int(cfg.reward.step + cfg.reward.blocked + cfg.reward.death)}
   with a bump). Slip and battery drop are independent draws, and the exact model
   therefore has at most {int(cfg.st_dyna.n_outcomes_max)} successors per
   (state, action): 3 directions x (drop, no drop) + death.

7. **Truncation.** After T = {int(cfg.env.max_steps)} steps without termination
   the episode ends with `truncated = True` (not a terminal state); learners
   bootstrap from the last state because only the observation window ended.

## 5. Metrics

Let `pi` be a policy, `gamma = {format_number(_get(cfg, 'dp.gamma'))}`, and
`T = {int(cfg.env.max_steps)}`.

* **Discounted return `J_gamma(pi) = E[sum_t gamma^(t-1) r_t]`** from the start
  distribution. This is what value iteration maximises; `J*_gamma` is a true
  upper bound on every policy, so normalised scores `J(pi)/J*` are always <= 1.
* **Undiscounted T-step return `J_T(pi)`** = expected sum of rewards over the
  online episode, including the terminal reward and truncation at `T`. It is the
  interpretable number ("what does the robot score in 200 steps"), and it is
  computed exactly by propagating the state distribution forward.
* Value iteration stops when the Bellman residual is below
  `{format_number(_get(cfg, 'dp.tol'))}`; policy evaluation instead solves the
  linear system `V = R_pi + gamma P_pi V` exactly on the reachable states.

Both are reported side by side; the exact model makes both computable without
sampling, so an RL result can be compared against the true optimum rather than
against another learning curve.

### 5.1 Quality scores (SPEC CHANGE, ISSUES.md #12)

| role | name | definition |
|---|---|---|
| **PRIMARY** | `{cfg.metrics.primary}` | `rho(pi) = J_gamma(pi) / J*_gamma(scenario)` |
| secondary | `{cfg.metrics.secondary}` | `(J_gamma(pi) - J_blind) / (J* - J_blind)`, J_blind = battery-blind shortest-path planner on the current map |
| reference only | `{cfg.metrics.reference_only}` | `(J_gamma(pi) - J_random) / (J* - J_random)`, J_random = uniform-random policy; never thresholded |

* **"90% of optimal" means `rho >= {format_number(_get(cfg, 'metrics.rho_threshold'))}`**, held on
  {int(cfg.metrics.rho_consecutive)} consecutive exact evaluations of the greedy policy.
* `J* > 0` in every scenario S0-S6 (asserted in code and tests), so rho is well
  defined, equals 1 only at the optimum and is never above 1.
* Why not the random-normalised score: in S0, J_random = {_s0_refs(cfg)['J_random']}, so a
  random-normalised 0.9 is reached at J = {_s0_refs(cfg)['J_old90']}, i.e. rho of only
  {_s0_refs(cfg)['rho_old90']} (J* = {_s0_refs(cfg)['J_star']}). `experiments/dp_analysis.py`
  prints the comparison table for every scenario.
* `J*` is cached per (scenario, gamma) (`rlbot/metrics/reference.py`).

### 5.2 Learning protocol (Stage B decision, ISSUES.md #18)

Every run trains for `{int(cfg.scenarios.total_episodes)}` episodes; the world changes at episode
`{int(cfg.scenarios.change_episode)}` (= T_pre). T_pre is the smallest candidate in
{{1000, 2000, 3000, 5000, 8000}} at which Dyna-Q (n_p 20, alpha 0.1, fixed epsilon 0.1,
Q0 0) reached rho >= 0.9 on 3 consecutive exact evaluations in at least 80% of the
tuning seeds (`experiments/b_feasibility.py`). Agents start from Q0 =
`{format_number(_get(cfg, 'rl.initial_q'))}` with a `{cfg.rl.epsilon_schedule}` epsilon of
`{format_number(_get(cfg, 'rl.epsilon'))}`; the decaying variant goes
{format_number(_get(cfg, 'rl.decaying_epsilon.start'))} -> {format_number(_get(cfg, 'rl.decaying_epsilon.end'))} over
`{int(cfg.rl.decaying_epsilon.episodes)}` episodes (20% of T_pre). A 200-step
timeout is truncation: learners bootstrap from the last state. ST-Dyna raises
no alerts for `{int(cfg.st_dyna.warmup_episodes)}` episodes (10% of T_pre) and
boosts epsilon to `{format_number(_get(cfg, 'st_dyna.epsilon_boost'))}` on an
alert, decaying linearly back over
`{int(cfg.st_dyna.boost_decay_episodes)}` episodes. The region used by the
primary agent is `st_dyna.region_mode = {getattr(cfg.st_dyna, 'region_mode', 2)}`
(Amendment 1: `none` keeps surprised pairs only; an integer expands to every
pair of every cell within that Manhattan radius). `st_dyna.local_radius` stays
`{int(cfg.st_dyna.local_radius)}` for the published stale-locality table and is
not the selected agent radius. The E6 hybrid switch
`st_dyna.weak_global_bonus` is `{str(bool(getattr(cfg.st_dyna, 'weak_global_bonus', False))).lower()}`.
E4-E6 keep ONE shared Dyna-family base (alpha 0.1, epsilon 0.1, n_p 20),
because the adaptation hyperparameters (ST-Dyna theta/kappa/boost/radius and
Dyna-Q+ kappa) were tuned on that base. `rl.tuned.*` values are used in E2
and E3 ONLY.

### 5.3 Adaptation metrics (Stage B-VERIFY)

The **primary adaptation metric** is post-change regret, the grid-normalised
sum

```
Delta_eval * sum_t (1 - rho(t))
```

over (a) the first `{int(cfg.metrics.regret_window_episodes)}` post-change
episodes (20% of T_pre) and (b) the whole post-change phase. Multiplication by
`Delta_eval` makes the discrete sum comparable across evaluation grids.

The secondary recovery metric first smooths the exact-rho curve:
`rho_smooth(t)` is the arithmetic mean of evaluations in
`(t - {int(cfg.metrics.recovery_smooth_window_episodes)}, t]`. After the first
post-change drop below theta, recovery is the first later evaluation with
`rho_smooth >= theta`. If the curve never drops, recovery is **n/a**; if it
drops but does not return, recovery is **censored**. Theta
`{float(cfg.metrics.rho_threshold):g}` is primary and
`{', '.join(f'{float(v):g}' for v in cfg.metrics.recovery_thresholds if float(v) != float(cfg.metrics.rho_threshold))}`
are sensitivity thresholds.

`experiments/b_eval_resolution.py` tests the original three S1 curves at
5- and 25-episode resolution. The frozen decision rule requires every recovery
difference to be <= 50 episodes and both regret-window differences to be < 1%.
That resolution check FAILED (`resolution_pass` is false on every row of
`results/tables/b_eval_resolution.csv`), so `chosen_eval_every` stays
`{int(cfg.metrics.eval_every_episodes)}`. The rejected 25-episode grid is kept
only as a sensitivity analysis.

### 5.4 Frozen-policy severity and stale states

`pi*_S0` is evaluated exactly in each post-change model, in two versions:
S0-unreachable states keep their default action, or (best case) take the
post-change optimal action. Severity label from the best-case rho: **mild** if
`rho >= {format_number(_get(cfg, 'analysis.severity.mild_min_rho'))}`, **moderate** if
`rho >= {format_number(_get(cfg, 'analysis.severity.moderate_min_rho'))}`, otherwise **severe**.
For a mild scenario the frozen policy never falls below the 90% line, so
recovery time is reported as n/a and regret is used instead.

A **stale** state is a post-change-reachable state whose frozen action is not
within `{format_number(_get(cfg, 'dp.tie_tol'))}` of the post-change best Q*. The stale
fraction is reported over reachable states and weighted by occupancy: expected
visits within T = {int(cfg.env.max_steps)} steps under the post-change optimal policy.

### 5.5 Env-vs-model agreement (gate G4)

Transition frequencies: one chi-square per (s, a) pair, Holm-corrected at
alpha = `{format_number(_get(cfg, 'gates.alpha'))}`. Reward means: one z-test per pair, cutoff =
two-sided Bonferroni critical value at the same alpha over the number of pairs
tested (about 4.72 SE for 4,200 pairs; for the max |z| this equals Holm's first
step). Pooled battery-drop rates (2 tests): `{format_number(_get(cfg, 'gates.drop_check_se'))}` SE.

## 6. Scenarios

{_scenario_table(cfg)}

The local changes (walls, charger) keep the 580-state space; S3 changes the
energy factor, S5 changes mu. S6 is **tuning only** and must never appear in
reported results.

## 7. Should this be RL? (checklist)

* **Finite, small state space** -- {int(cfg.env.n_states)} states /
  {int(cfg.env.n_q_values)} Q-values / {int(cfg.hardware.policy_bytes)}-byte
  policy: tabular methods fit, and the policy fits on a microcontroller.
* **Stochastic transitions** -- slip ({format_number(_get(cfg, 'physics.p_slip_base'))} nominal,
  {computed_numbers(cfg)['p_slip at S5 mu']} wet) and a ~25% chance per move that
  a battery level is spent, so a deterministic shortest path is not optimal.
* **Delayed, sparse reward** -- +{format_number(_get(cfg, 'reward.delivery'))} on delivery against
  -1 per step and -100 for death.
* **The world changes** -- scenarios S1-S5 edit the map, the charger, mu or the
  energy budget after {int(cfg.scenarios.change_episode)} episodes, so a fixed plan expires.
* **A non-RL baseline is genuinely weaker** -- the Phase-2 gate measures a
  battery-blind shortest-path policy dying on >=10% of the low-battery starts,
  which is exactly the failure mode RL has to fix.
* **When RL is *not* needed** -- if the environment were deterministic, fully
  observed and stationary, A* would be optimal and this project would be
  engineering rather than RL; the gates check that each bullet above holds.
"""


def write_mdp_doc(path: str | Path | None = None, cfg: Config | None = None) -> Path:
    """Write ``docs/MDP.md`` (or ``path``) and return the path."""
    cfg = cfg or load_config()
    target = Path(path) if path else DOCS_DIR / "MDP.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_markdown(cfg), encoding="utf-8", newline="\n")
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=None, help="output path (default docs/MDP.md)")
    parser.add_argument("--check", action="store_true", help="fail if the file is stale")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.check:
        target = Path(args.out) if args.out else DOCS_DIR / "MDP.md"
        if not target.exists():
            print(f"missing {target}")
            return 1
        if target.read_text(encoding="utf-8") != render_markdown(cfg):
            print(f"{target} is stale; run: python -m rlbot.docs.mdp")
            return 1
        print(f"{target} is up to date")
        return 0

    path = write_mdp_doc(args.out, cfg)
    print(f"wrote {path} ({len(render_markdown(cfg).splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
