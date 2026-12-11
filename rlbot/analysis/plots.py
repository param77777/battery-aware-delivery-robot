"""Figures for the exact scenario analyses (stale-state maps, V* + policy arrows)."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

__all__ = ["plot_stale_maps", "plot_value_policy"]

# Arrow (dx, dy) in display coordinates with row 0 at the top (imshow origin upper).
_ARROWS = {0: (0.0, -0.32), 1: (0.0, 0.32), 2: (-0.32, 0.0), 3: (0.32, 0.0)}


def _state(cell: int, battery: int, carry: int, n_levels: int = 10, n_carry: int = 2) -> int:
    return (cell * n_levels + battery) * n_carry + carry


def _draw_frame(ax, grid, title: str, changes=()) -> None:
    ax.set_xticks(range(grid.width))
    ax.set_yticks(range(grid.height))
    ax.set_xlim(-0.5, grid.width - 0.5)
    ax.set_ylim(grid.height - 0.5, -0.5)
    ax.set_title(textwrap.fill(title, 30), fontsize=7.5)
    ax.tick_params(labelsize=6)
    for (x, y) in grid.walls:
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, color="#303030", zorder=3))
    for label, (x, y) in (("P", grid.pickup), ("D", grid.dropoff), ("C", grid.charger)):
        ax.text(x - 0.42, y - 0.28, label, fontsize=6, color="black", zorder=5, weight="bold")
    for (x, y) in changes:
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, edgecolor="red", lw=2, zorder=6))


def plot_stale_maps(panels: list[dict], path: Path, dpi: int) -> Path:
    """One panel per scenario: share of reachable (battery, carry) states that are stale.

    Each entry of ``panels``: ``{"title", "grid", "per_cell" (len n_cells, nan =
    no reachable state), "changes"}``.
    """
    n = len(panels)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 3.5 * rows), squeeze=False)
    image = None
    for ax, panel in zip(axes.ravel(), panels):
        grid = panel["grid"]
        data = np.full((grid.height, grid.width), np.nan)
        for cell, value in enumerate(panel["per_cell"]):
            x, y = grid.cell_xy(cell)
            data[y, x] = value
        image = ax.imshow(data, cmap="Reds", vmin=0.0, vmax=1.0)
        for cell, value in enumerate(panel["per_cell"]):
            if np.isfinite(value):
                x, y = grid.cell_xy(cell)
                ax.text(x, y + 0.25, f"{value:.2f}", fontsize=5.5, ha="center", zorder=4)
        _draw_frame(ax, grid, panel["title"], panel.get("changes", ()))
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.7, label="stale share of reachable states")
    fig.suptitle("Frozen pi*_S0 (defaults version): share of stale states per cell; red box = changed cell",
                 fontsize=9)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_value_policy(model, result, slices, title: str, path: Path, dpi: int, changes=()) -> Path:
    """V* heat map with greedy-action arrows for a few (battery, carrying) slices."""
    grid = model.grid
    reach = np.asarray(model.reachable, dtype=bool)
    vals = result.V[: model.n_states][reach[: model.n_states]]
    vmin, vmax = float(vals.min()), float(vals.max())
    fig, axes = plt.subplots(1, len(slices), figsize=(3.0 * len(slices), 3.2), squeeze=False)
    image = None
    for ax, (battery, carry) in zip(axes.ravel(), slices):
        data = np.full((grid.height, grid.width), np.nan)
        for cell in range(grid.n_cells):
            x, y = grid.cell_xy(cell)
            s = _state(cell, int(battery), int(carry))
            if reach[s]:
                data[y, x] = result.V[s]
        image = ax.imshow(data, cmap="viridis", vmin=vmin, vmax=vmax)
        for cell in range(grid.n_cells):
            x, y = grid.cell_xy(cell)
            s = _state(cell, int(battery), int(carry))
            if not reach[s]:
                continue
            action = int(result.policy[s])
            if action == 4:
                ax.text(x, y + 0.1, "chg", fontsize=6, ha="center", color="white", weight="bold", zorder=4)
            else:
                dx, dy = _ARROWS[action]
                ax.arrow(x - dx / 2, y - dy / 2, dx, dy, head_width=0.16, head_length=0.12,
                         fc="white", ec="black", lw=0.4, length_includes_head=True, zorder=4)
        _draw_frame(ax, grid, f"battery {battery}, carrying {carry}", changes)
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8, label="V*(s)")
    fig.suptitle(title, fontsize=9)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path
