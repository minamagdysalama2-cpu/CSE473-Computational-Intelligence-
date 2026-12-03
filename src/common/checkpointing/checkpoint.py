"""Resumable PyTorch checkpoint save/load and CSV registry utilities."""

from __future__ import annotations

import csv
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import numpy as np
import torch
from torch import nn, optim

from src.common.utilities.hashing import compute_sha256
from src.common.utilities.paths import PathLike, ensure_dir, resolve_path

DEFAULT_CHECKPOINTS_CSV = Path("results/checkpoints.csv")
CHECKPOINT_CSV_FIELDS = (
    "checkpoint",
    "experiment_name",
    "milestone",
    "owner",
    "epoch",
    "global_step",
    "sha256",
    "cloud_location",
    "notes",
)


def capture_rng_states() -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and CUDA RNG states for exact resume."""
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return states


def restore_rng_states(states: Optional[Mapping[str, Any]]) -> None:
    """Restore RNG states captured by `capture_rng_states`."""
    if not states:
        return
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch_cpu" in states:
        cpu_state = states["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            torch.set_rng_state(cpu_state.cpu())
    if torch.cuda.is_available() and "torch_cuda_all" in states:
        cuda_states = states["torch_cuda_all"]
        if isinstance(cuda_states, list):
            torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states])


def register_checkpoint(
    checkpoint_path: PathLike,
    *,
    experiment_name: str,
    milestone: str,
    owner: str,
    epoch: int,
    global_step: int,
    registry_path: PathLike = DEFAULT_CHECKPOINTS_CSV,
    cloud_location: str = "local_only",
    notes: str = "",
) -> Path:
    """Record or update a checkpoint's SHA-256 and metadata in `results/checkpoints.csv`."""
    ckpt_resolved = resolve_path(checkpoint_path)
    sha256 = compute_sha256(ckpt_resolved)
    reg_resolved = resolve_path(registry_path)
    ensure_dir(reg_resolved.parent)

    ckpt_name = ckpt_resolved.name
    existing_rows: list[dict[str, str]] = []
    if reg_resolved.is_file():
        with reg_resolved.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if row.get("checkpoint") and row.get("checkpoint") != ckpt_name:
                    existing_rows.append(
                        {field: row.get(field, "") for field in CHECKPOINT_CSV_FIELDS}
                    )

    new_row = {
        "checkpoint": ckpt_name,
        "experiment_name": experiment_name,
        "milestone": milestone,
        "owner": owner,
        "epoch": str(epoch),
        "global_step": str(global_step),
        "sha256": sha256,
        "cloud_location": cloud_location,
        "notes": notes,
    }
    existing_rows.append(new_row)

    with reg_resolved.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CHECKPOINT_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(existing_rows)

    return reg_resolved


def save_checkpoint(
    path: PathLike,
    *,
    model: nn.Module,
    optimizer: Optional[optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    epoch: int,
    global_step: int,
    config: Optional[Mapping[str, Any]] = None,
    seed: int = 42,
    metrics: Optional[Mapping[str, Any]] = None,
    extra: Optional[Mapping[str, Any]] = None,
    include_rng_states: bool = True,
    registry_path: Optional[PathLike] = None,
    experiment_name: str = "",
    milestone: str = "milestone_1",
    owner: str = "member_2",
    cloud_location: str = "local_only",
    notes: str = "",
) -> tuple[Path, str]:
    """Save a resumable PyTorch checkpoint and return `(resolved_path, sha256)`."""
    target = resolve_path(path)
    ensure_dir(target.parent)

    payload: dict[str, Any] = {
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "seed": int(seed),
        "config": dict(config) if config is not None else {},
        "metrics": dict(metrics) if metrics is not None else {},
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "rng_states": capture_rng_states() if include_rng_states else None,
        "extra": dict(extra) if extra is not None else {},
    }
    torch.save(payload, target)
    sha256 = compute_sha256(target)

    if registry_path is not None:
        register_checkpoint(
            target,
            experiment_name=experiment_name or target.stem,
            milestone=milestone,
            owner=owner,
            epoch=epoch,
            global_step=global_step,
            registry_path=registry_path,
            cloud_location=cloud_location,
            notes=notes,
        )

    return target, sha256


def load_checkpoint(
    path: PathLike,
    *,
    model: Optional[nn.Module] = None,
    optimizer: Optional[optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    map_location: Union[str, torch.device] = "cpu",  # type: ignore[name-defined]
    restore_rng: bool = False,
) -> dict[str, Any]:
    """Load a saved checkpoint and optionally restore model, optimizer, scheduler, and RNG."""
    resolved = resolve_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {resolved}")

    payload = torch.load(resolved, map_location=map_location, weights_only=False)
    if model is not None:
        model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if restore_rng:
        restore_rng_states(payload.get("rng_states"))

    return payload
