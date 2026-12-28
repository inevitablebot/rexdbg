"""Workspace directories, config file, and startup recovery."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from rexdbg.store import Store

DEFAULT_CONFIG = """\
device = "auto"
precision = "float32"
worker_count = 1
max_context = 48
capture_budget_bytes = 67108864
event_queue_size = 256
pause_timeout_seconds = 300
max_preview_elements = 4096
"""

DIRECTORIES = (
    "models/inbox",
    "models",
    "runs",
    "datasets",
    "exports",
    "staging",
    "steering",
)


DB_FILENAME = "rexdbg.sqlite"
LEGACY_DB_FILENAME = "neurodbg.sqlite"


def resolve_db_path(home: Path) -> Path:
    """Return rexdbg.sqlite, falling back to an existing legacy neurodbg.sqlite."""
    target = Path(home)
    current = target / DB_FILENAME
    if current.exists():
        return current
    legacy = target / LEGACY_DB_FILENAME
    if legacy.exists():
        return legacy
    return current


def workspace_home() -> Path:
    return Path(os.environ.get("REXDBG_HOME") or os.environ.get("NEURODBG_HOME", "workspace"))


def init_workspace(home: Path | None = None) -> Path:
    target = Path(home) if home is not None else workspace_home()
    target.mkdir(parents=True, exist_ok=True)
    for relative in DIRECTORIES:
        (target / relative).mkdir(parents=True, exist_ok=True)
    config_path = target / "config.toml"
    if not config_path.exists():
        config_path.write_text(DEFAULT_CONFIG, encoding="utf-8")
    store = Store(resolve_db_path(target))
    store.mark_interrupted_failed(target)
    return target


def load_config(home: Path) -> dict:
    return tomllib.loads((Path(home) / "config.toml").read_text(encoding="utf-8"))


def resolve_device(requested: str | None = "cpu") -> str:
    """Resolve configured device ('cpu', 'cuda', 'mps', 'auto') with safe CPU fallback."""
    choice = str(requested or "cpu").strip().lower()
    if choice == "cpu":
        return "cpu"
    try:
        import torch

        if choice == "auto":
            if torch.cuda.is_available():
                return "cuda"
            mps = getattr(getattr(torch, "backends", None), "mps", None)
            if mps is not None and mps.is_available():
                return "mps"
            return "cpu"
        if choice.startswith("cuda") and torch.cuda.is_available():
            return choice
        if choice == "mps":
            mps = getattr(getattr(torch, "backends", None), "mps", None)
            if mps is not None and mps.is_available():
                return "mps"
    except Exception:
        return "cpu"
    return "cpu"
