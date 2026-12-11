"""Rendering: grid panels, the scenario figure and a policy filmstrip.

Everything is drawn with matplotlib's Agg backend (no display needed) and the
same primitive (:func:`draw_state`) is used for the live ``rgb_array`` render,
the scenario overview and the rollout filmstrip, so figures and the simulator
cannot drift apart.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # headless: must be set before pyplot is imported

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from rlbot.config import Config, get_scenario, load_config, scenario_names
from rlbot.env.grid import GridMap, build_state_grid
from rlbot.paths import FIGURES_DIR

__all__ = ["draw_state", "render_env", "save_scenario_panels", "save_rollout_figure"]

WALL_COLOR = "#3b3b3b"
FREE_COLOR = "#f4f4f0"
PICKUP_COLOR = "#8fd694"
DROPOFF_COLOR = "#8db4e2"
CHARGER_COLOR = "#f6c85f"
ROBOT_COLOR = "#d94747"
PACKAGE_COLOR = "#8b5a2b"

BATTERY_COLORS = {"high": "#3f9b4f", "mid": "#e0a02c", "low": "#c0392b"}


def _battery_color(level: int) -> str:
    if level >= 5:
        return BATTERY_COLORS["high"]
    if level >= 3:
        return BATTERY_COLORS["mid"]
    return BATTERY_COLORS["low"]


def draw_state(
    ax,
    grid: GridMap,
    x: int,
    y: int,
    battery: int,
    carrying: int,
    t: int,
    *,
    n_levels: int = 10,
    outcome: str | None = None,
    title: str | None = None,
    highlight: dict[str, object] | None = None,
) -> None:
    """Draw one world state on ``ax``.

    ``highlight`` may carry scenario changes: ``add_walls`` (red border),
    ``remove_walls`` (green dashed border) and ``charger_cell`` (orange ring).
    """
    width, height = grid.width, grid.height
    for cy in range(height):
        for cx in range(width):
            char = grid.cells[cy][cx]
            color = {
                "#": WALL_COLOR,
                "P": PICKUP_COLOR,
                "D": DROPOFF_COLOR,
                "C": CHARGER_COLOR,
            }.get(char, FREE_COLOR)
            ax.add_patch(
                Rectangle(
                    (cx - 0.5, cy - 0.5),
                    1,
                    1,
                    facecolor=color,
                    edgecolor="#cccccc",
                    linewidth=0.5,
                    zorder=1,
                )
            )
            if char in "PDC":
                on_robot = (cx, cy) == (x, y)
                fx, fy = (cx + 0.28, cy - 0.28) if on_robot else (cx, cy)
                ax.text(
                    fx,
                    fy,
                    char,
                    ha="center" if not on_robot else "center",
                    va="center",
                    fontsize=6.5 if on_robot else 9,
                    fontweight="bold",
                    zorder=3,
                )

    if highlight:
        for cell in highlight.get("add_walls", ()):
            ax.add_patch(
                Rectangle(
                    (cell[0] - 0.5, cell[1] - 0.5),
                    1,
                    1,
                    facecolor="none",
                    edgecolor="#c0392b",
                    linewidth=2.2,
                    zorder=5,
                )
            )
        for cell in highlight.get("remove_walls", ()):
            ax.add_patch(
                Rectangle(
                    (cell[0] - 0.5, cell[1] - 0.5),
                    1,
                    1,
                    facecolor="none",
                    edgecolor="#27ae60",
                    linewidth=2.2,
                    linestyle="--",
                    zorder=5,
                )
            )
        charger = highlight.get("charger_cell")
        if charger:
            ax.add_patch(
                Rectangle(
                    (charger[0] - 0.5, charger[1] - 0.5),
                    1,
                    1,
                    facecolor="none",
                    edgecolor="#e67e22",
                    linewidth=2.4,
                    zorder=5,
                )
            )

    # Robot and package.
    ax.add_patch(
        Circle((x, y), 0.33, facecolor=ROBOT_COLOR, edgecolor="white", linewidth=1.1, zorder=4)
    )
    if carrying:
        ax.add_patch(
            Rectangle(
                (x + 0.18, y + 0.18),
                0.32,
                0.32,
                facecolor=PACKAGE_COLOR,
                edgecolor="white",
                linewidth=0.8,
                zorder=6,
            )
        )

    # Battery bar below the grid: one segment per level, filled up to `battery`.
    bar_y = height + 0.12
    for level in range(n_levels):
        filled = level <= battery
        ax.add_patch(
            Rectangle(
                (level - 0.45, bar_y),
                0.9,
                0.34,
                facecolor=_battery_color(battery) if filled else "#ffffff",
                edgecolor="#888888",
                linewidth=0.5,
                zorder=2,
            )
        )
    ax.text(
        width - 0.2,
        bar_y + 0.17,
        f"b={battery}/{n_levels - 1}" + ("  (+pkg)" if carrying else ""),
        ha="right",
        va="center",
        fontsize=6,
        zorder=6,
    )

    ax.set_xlim(-0.6, width - 0.4)
    ax.set_ylim(height + 0.75, -0.6)  # row 0 at the top
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title is not None:
        ax.set_title(title, fontsize=8)
    elif outcome is not None:
        ax.set_title(outcome, fontsize=8)

    label = f"t={t}"
    if outcome:
        label += f"  [{outcome}]"
    ax.text(-0.5, -0.45, label, ha="left", va="bottom", fontsize=6.5, zorder=6)


def render_env(env, mode: str = "rgb_array") -> np.ndarray:
    """Render the current state of ``env`` as an RGB array (uint8, H x W x 3)."""
    if mode != "rgb_array":
        raise ValueError(f"unsupported render mode {mode!r}")
    cfg = env.cfg
    fig, ax = plt.subplots(figsize=(2.3, 2.7), dpi=int(cfg.figures.dpi))
    x, y, battery, carrying = env.decoded()
    outcome = "dead" if env.done and env._battery == 0 else ("delivered" if env.done else None)
    draw_state(
        ax,
        env.grid,
        x,
        y,
        battery,
        carrying,
        env._t,
        n_levels=int(cfg.battery.n_levels),
        outcome=outcome,
    )
    fig.tight_layout()
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return image


def _changes_text(name: str, cfg: Config, grid: GridMap) -> str:
    scenario = get_scenario(cfg, name)
    parts = [name]
    if scenario.tuning_only:
        parts.append("(tuning only)")
    if scenario.add_walls:
        parts.append("wall+" + ",".join(f"({v[0]},{v[1]})" for v in scenario.add_walls))
    if scenario.remove_walls:
        parts.append("wall-" + ",".join(f"({v[0]},{v[1]})" for v in scenario.remove_walls))
    if scenario.charger_cell is not None:
        parts.append(f"charger->({scenario.charger_cell[0]},{scenario.charger_cell[1]})")
    if scenario.energy_factor != 1.0:
        parts.append(f"energy x{scenario.energy_factor:g}")
    if scenario.mu is not None:
        parts.append(f"mu={scenario.mu:g}")
    return "  ".join(parts)


def save_scenario_panels(cfg: Config | None = None, path: str | Path | None = None) -> Path:
    """Figure with one panel per scenario S0..S6, changes highlighted."""
    cfg = cfg or load_config()
    path = Path(path) if path else FIGURES_DIR / "env_scenarios.png"
    path.parent.mkdir(parents=True, exist_ok=True)

    base = build_state_grid(cfg)
    names = scenario_names(cfg)
    ncols = 4
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.0 * ncols, 3.1 * nrows), dpi=int(cfg.figures.dpi)
    )
    flat = np.atleast_1d(axes).ravel()
    for ax, name in zip(flat, names):
        scenario = get_scenario(cfg, name)
        grid = base.apply_scenario(scenario)
        highlight = {
            "add_walls": scenario.add_walls,
            "remove_walls": scenario.remove_walls,
            "charger_cell": scenario.charger_cell,
        }
        draw_state(
            ax,
            grid,
            grid.pickup[0],
            grid.pickup[1],
            9,
            0,
            0,
            n_levels=int(cfg.battery.n_levels),
            title=_changes_text(name, cfg, grid),
            highlight=highlight,
        )
        ax.set_xlabel(
            f"P->D {len(grid.shortest_path(grid.pickup, grid.dropoff)) - 1} moves,"
            f"  P->C {len(grid.shortest_path(grid.pickup, grid.charger)) - 1}",
            fontsize=6.5,
        )
    for ax in flat[len(names) :]:
        ax.axis("off")
    fig.suptitle(
        "Scenario changes (red = new wall, dashed green = removed wall, orange = charger)",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)
    return path


def save_rollout_figure(
    cfg: Config | None = None,
    path: str | Path | None = None,
    env=None,
    policy: np.ndarray | None = None,
    seed: int | None = None,
    scenario: str = "S0",
) -> tuple[Path, dict[str, object]]:
    """One episode under ``policy`` rendered as a filmstrip of evenly spaced frames."""
    cfg = cfg or load_config()
    path = Path(path) if path else FIGURES_DIR / "rollout_pi_star.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    if policy is None:
        raise ValueError("save_rollout_figure needs a policy array")

    if env is None:
        from rlbot.env.robot_env import RobotEnv

        env = RobotEnv(cfg=cfg)
    env.set_scenario(scenario)
    if seed is not None:
        env.reseed(int(seed))
    obs, info = env.reset()

    frames: list[dict[str, object]] = [
        {
            "x": info["x"],
            "y": info["y"],
            "battery": info["battery"],
            "carrying": info["carrying"],
            "t": info["t"],
            "outcome": None,
        }
    ]
    max_frames = int(cfg.figures.rollouts.max_frames)
    total_return = 0.0
    while True:
        x, y, battery, carrying = env.decoded(obs)
        action = int(np.asarray(policy)[obs])
        obs, reward, terminated, truncated, info = env.step(action)
        total_return += float(reward)
        frames.append(
            {
                "x": info["x"],
                "y": info["y"],
                "battery": info["battery"],
                "carrying": info["carrying"],
                "t": info["t"],
                "outcome": info["outcome"],
            }
        )
        if terminated or truncated or len(frames) >= max_frames:
            break
    outcome = str(frames[-1]["outcome"] or "timeout")

    panels = int(cfg.figures.filmstrip_panels)
    if len(frames) <= panels:
        chosen = list(range(len(frames)))
    else:
        chosen = sorted(set(int(i) for i in np.linspace(0, len(frames) - 1, panels).round()))

    ncols = min(6, len(chosen))
    nrows = int(np.ceil(len(chosen) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(2.3 * ncols, 2.75 * nrows), dpi=int(cfg.figures.dpi)
    )
    flat = np.atleast_1d(axes).ravel()
    for ax, index in zip(flat, chosen):
        frame = frames[index]
        draw_state(
            ax,
            env.grid,
            int(frame["x"]),
            int(frame["y"]),
            int(frame["battery"]),
            int(frame["carrying"]),
            int(frame["t"]),
            n_levels=int(cfg.battery.n_levels),
        )
    for ax in flat[len(chosen) :]:
        ax.axis("off")
    fig.suptitle(
        f"pi* rollout in {scenario} (seed {seed}): {len(frames) - 1} steps, "
        f"return {total_return:.0f}, outcome {outcome}",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)
    return path, {
        "steps": len(frames) - 1,
        "return": total_return,
        "outcome": outcome,
        "panels": len(chosen),
    }
