"""Pure energy and slip formulas (no dynamics, no state).

Kept separate from the transition model so that config validation and the
exact model share ONE implementation of:

    p_slip(mu) = clip(p_slip_base + p_slip_gain * (mu_ref - mu), 0, p_slip_max)
    E_move     = (m_robot + c * m_pkg) * g * C_rr * d / eta + P_elec * d / v
    E_idle     = P_elec * d / v

Invariant checked here: ``E_move < delta`` in every scenario and everywhere in
the domain-randomisation envelope. This is what keeps the discretised battery
dynamics exactly Markov (drop probability = E/delta < 1).
"""

from __future__ import annotations

from dataclasses import dataclass

from rlbot.config import Config, get_scenario, scenario_names

__all__ = [
    "EnergyModel",
    "build_energy_model",
    "slip_probability",
    "check_energy_invariants",
]


@dataclass(frozen=True)
class EnergyModel:
    """Energies in joules, derived once from the config."""

    move_empty_j: float
    move_loaded_j: float
    idle_j: float
    delta_j: float
    p_slip_base: float
    p_slip_gain: float
    mu_ref: float
    p_slip_max: float

    def move_j(self, carrying: int | bool) -> float:
        """Energy of one move attempt, loaded or empty."""
        return self.move_loaded_j if int(carrying) else self.move_empty_j

    def move_drop_prob(self, carrying: int | bool) -> float:
        """P(one battery level is spent by a move attempt)."""
        return self.move_j(carrying) / self.delta_j

    def idle_drop_prob(self) -> float:
        """P(one battery level is spent by an idle (charge-off-charger) step)."""
        return self.idle_j / self.delta_j

    def slip_prob(self, mu: float) -> float:
        """Slip probability for a floor friction ``mu`` (clipped to p_slip_max)."""
        return float(
            min(max(self.p_slip_base + self.p_slip_gain * (self.mu_ref - mu), 0.0), self.p_slip_max)
        )


def build_energy_model(cfg: Config) -> EnergyModel:
    """Build the energy model from ``cfg.physics`` and ``cfg.battery``."""
    phys = cfg.physics
    d = float(phys.d_m)
    rolling = float(phys.c_rr)
    eta = float(phys.eta)
    g = float(phys.g)

    drive_empty = float(phys.m_robot_kg) * g * rolling * d / eta
    drive_loaded = (float(phys.m_robot_kg) + float(phys.m_pkg_kg)) * g * rolling * d / eta
    electronics = float(phys.p_elec_w) * d / float(phys.v_mps)

    return EnergyModel(
        move_empty_j=drive_empty + electronics,
        move_loaded_j=drive_loaded + electronics,
        idle_j=electronics,
        delta_j=float(cfg.battery.delta_j),
        p_slip_base=float(phys.p_slip_base),
        p_slip_gain=float(phys.p_slip_gain),
        mu_ref=float(phys.mu_ref),
        p_slip_max=float(phys.p_slip_max),
    )


def slip_probability(cfg: Config, mu: float) -> float:
    """Convenience wrapper: slip probability for a friction coefficient."""
    return build_energy_model(cfg).slip_prob(mu)


def check_energy_invariants(cfg: Config) -> dict[str, float]:
    """Assert E_move * energy_factor < delta for every scenario and DR bound.

    Raises
    ------
    AssertionError
        If any configuration would make a move cost more than one full battery
        level, which would break the stochastic-rounding (Bernoulli) model.
    """
    model = build_energy_model(cfg)
    delta = model.delta_j
    summary: dict[str, float] = {
        "delta_j": delta,
        "move_empty_j": model.move_empty_j,
        "move_loaded_j": model.move_loaded_j,
        "idle_j": model.idle_j,
        "move_empty_prob": model.move_drop_prob(0),
        "move_loaded_prob": model.move_drop_prob(1),
        "idle_prob": model.idle_drop_prob(),
    }
    if model.idle_j >= delta:
        raise AssertionError(f"idle energy {model.idle_j:.2f} J >= delta {delta:.2f} J")

    worst = 1.0
    for name in scenario_names(cfg):
        factor = get_scenario(cfg, name).energy_factor
        worst = max(worst, factor)
        cost = model.move_loaded_j * factor
        summary[f"scenario_{name}_move_cost_j"] = cost
        if cost >= delta:
            raise AssertionError(
                f"scenario {name}: loaded move {cost:.2f} J >= delta {delta:.2f} J"
            )

    dr_high = float(max(cfg.randomisation.energy_factor_range))
    summary["domain_randomisation_max"] = dr_high
    cost_dr = model.move_loaded_j * max(worst, dr_high)
    if cost_dr >= delta:
        raise AssertionError(
            f"domain randomisation: loaded move {cost_dr:.2f} J >= delta {delta:.2f} J"
        )
    summary["worst_case_move_cost_j"] = cost_dr
    return summary
