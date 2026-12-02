"""Repository-relative path helpers safe across Windows, Linux, Colab, and Kaggle."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

PathLike = Union[str, os.PathLike[str]]


def find_repo_root(start: Optional[PathLike] = None) -> Path:
    """Walk upward from start (or this file) to locate the project root."""
    current = Path(start).resolve() if start is not None else Path(__file__).resolve()
    if current.is_file():
        current = current.parent

    markers = ("pyproject.toml", "configs", ".git")
    for candidate in (current, *current.parents):
        if any((candidate / marker).exists() for marker in markers):
            return candidate
    return current


def resolve_path(path: PathLike, *, base_dir: Optional[PathLike] = None) -> Path:
    """Resolve a path relative to base_dir (or repo root) if it is not absolute."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p.resolve()
    root = Path(base_dir).resolve() if base_dir is not None else find_repo_root()
    return (root / p).resolve()


def ensure_dir(path: PathLike) -> Path:
    """Create directory (and parents) if missing and return resolved Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
