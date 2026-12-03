"""JSON experiment run-record logging utilities for Team T01."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from src.common.utilities.device import get_hardware_info
from src.common.utilities.paths import PathLike, ensure_dir, find_repo_root, resolve_path

DEFAULT_RUNS_DIR = Path("results/runs")


def get_git_commit_hash(repo_root: Optional[PathLike] = None) -> str:
    """Return current HEAD commit hash, or 'unknown' if git is unavailable."""
    cwd = resolve_path(repo_root) if repo_root is not None else find_repo_root()
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def create_run_record(
    *,
    experiment_name: str,
    milestone: str,
    owner: str,
    status: str,
    seed: int,
    config: Mapping[str, Any],
    training_time_sec: float,
    peak_gpu_memory_mb: float,
    final_metrics: Mapping[str, Any],
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    checkpoint_path: str = "",
    checkpoint_sha256: str = "",
    hardware: Optional[Mapping[str, Any]] = None,
    git_commit: Optional[str] = None,
    notes: str = "",
) -> dict[str, Any]:
    """Build a structured run record dictionary conforming to `results/run_record_template.json`."""
    return {
        "experiment_name": str(experiment_name),
        "milestone": str(milestone),
        "owner": str(owner),
        "status": str(status),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit if git_commit is not None else get_git_commit_hash(),
        "seed": int(seed),
        "config": dict(config),
        "hardware": dict(hardware) if hardware is not None else get_hardware_info(),
        "training_time_sec": round(float(training_time_sec), 4),
        "peak_gpu_memory_mb": round(float(peak_gpu_memory_mb), 4),
        "final_metrics": dict(final_metrics),
        "history": [dict(row) for row in history] if history is not None else [],
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": str(checkpoint_sha256),
        "notes": str(notes),
    }


def save_run_record(
    record: Mapping[str, Any],
    *,
    runs_dir: PathLike = DEFAULT_RUNS_DIR,
    filename: Optional[str] = None,
) -> Path:
    """Persist a run record dictionary as JSON under `results/runs/`."""
    out_dir = ensure_dir(resolve_path(runs_dir))
    name = filename or f"{record['experiment_name']}.json"
    if not name.endswith(".json"):
        name = f"{name}.json"
    out_path = out_dir / name
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(dict(record), fh, indent=2)
    return out_path


def load_run_record(path: PathLike) -> dict[str, Any]:
    """Load a saved JSON run record."""
    resolved = resolve_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Run record not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in run record {resolved}")
    return data
