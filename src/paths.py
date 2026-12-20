"""Canonical paths for project data and generated artifacts."""

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
EXPERIMENTS_DIR = ROOT_DIR / "experiments"
HARNESS_DIR = ROOT_DIR / "harness"
LOG_DIR = ROOT_DIR / "logs"


def project_path(path):
    """Resolve a project-relative path while preserving absolute paths."""
    resolved = Path(path)
    return resolved if resolved.is_absolute() else ROOT_DIR / resolved