"""Configuration loading helpers with optional environment-variable overrides."""

from __future__ import annotations

import json
import os
from typing import Any, Mapping, Optional

import yaml

from src.common.utilities.paths import PathLike, resolve_path


def load_yaml_config(path: PathLike) -> dict[str, Any]:
    """Load a YAML configuration file and validate that it parses to a mapping."""
    resolved = resolve_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"YAML config file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in YAML config {resolved}, got {type(data).__name__}")
    return data


def load_json_config(path: PathLike) -> dict[str, Any]:
    """Load a JSON configuration file and validate that it parses to a mapping."""
    resolved = resolve_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"JSON config file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {resolved}, got {type(data).__name__}")
    return data


def apply_env_path_overrides(
    paths_cfg: Mapping[str, Any],
    env_mapping: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    """Return a copy of paths_cfg with environment-variable overrides applied."""
    mapping = env_mapping or {
        "raw_train_root": "IMAGENET_RAW_TRAIN_ROOT",
        "raw_val_root": "IMAGENET_RAW_VAL_ROOT",
        "val_ground_truth_path": "IMAGENET_VAL_GROUND_TRUTH",
        "synset_map_path": "IMAGENET_SYNSET_MAP",
        "output_dir": "T01_PROCESSED_DIR",
    }
    updated = dict(paths_cfg)
    for key, env_var in mapping.items():
        val = os.environ.get(env_var)
        if val:
            updated[key] = val
    return updated
