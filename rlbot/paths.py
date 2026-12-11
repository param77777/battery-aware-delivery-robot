"""Project filesystem anchors.

Every module resolves paths through this file so that scripts work no matter
which directory they are launched from (experiments, tests, or a notebook).
"""

from __future__ import annotations

from pathlib import Path

# rlbot/paths.py -> rlbot/ -> project root
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

CONFIG_DIR: Path = PROJECT_ROOT / "configs"
DEFAULT_CONFIG_PATH: Path = CONFIG_DIR / "default.yaml"

RESULTS_DIR: Path = PROJECT_ROOT / "results"
RAW_DIR: Path = RESULTS_DIR / "raw"          # one JSON/CSV per finished run
FIGURES_DIR: Path = RESULTS_DIR / "figures"  # PNGs
TABLES_DIR: Path = RESULTS_DIR / "tables"    # CSVs

DOCS_DIR: Path = PROJECT_ROOT / "docs"
HARDWARE_DIR: Path = PROJECT_ROOT / "hardware"

SUBDIRS: tuple[Path, ...] = (RAW_DIR, FIGURES_DIR, TABLES_DIR, CONFIG_DIR, DOCS_DIR)


def ensure_dirs() -> None:
    """Create the results directory tree if it does not exist yet."""
    for path in SUBDIRS:
        path.mkdir(parents=True, exist_ok=True)
