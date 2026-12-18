"""JSON and directory I/O utilities."""

import json
from pathlib import Path
from typing import Any


def ensure_dir(path: Path | str) -> Path:
    """Create directory (and parents) if missing and return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Any, path: Path | str) -> Path:
    """Serialize data to JSON with readable formatting."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    return p


def load_json(path: Path | str) -> Any:
    """Load JSON file from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
