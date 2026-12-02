"""Device selection and GPU telemetry helpers."""

from __future__ import annotations

import platform
from typing import Any, Optional

import torch


def get_device(preferred: Optional[str] = None) -> torch.device:
    """Select compute device (explicit preference or CUDA -> MPS -> CPU)."""
    if preferred is not None:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_hardware_info(device: Optional[torch.device] = None) -> dict[str, Any]:
    """Return human-readable hardware info for run logs and reports."""
    dev = device or get_device()
    info: dict[str, Any] = {
        "device": str(dev),
        "gpu_name": "CPU",
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = props.name
        info["gpu_total_memory_mb"] = round(props.total_memory / (1024 * 1024), 2)
    return info


def get_peak_gpu_memory_mb(device: Optional[torch.device] = None) -> float:
    """Return peak allocated CUDA memory in MB (0.0 when running on CPU)."""
    dev = device or get_device()
    if dev.type == "cuda" and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 2)
    return 0.0


def reset_peak_gpu_memory(device: Optional[torch.device] = None) -> None:
    """Reset CUDA peak memory statistics before starting a timed run."""
    dev = device or get_device()
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)
