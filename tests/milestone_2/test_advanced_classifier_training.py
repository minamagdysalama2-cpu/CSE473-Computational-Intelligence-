from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml

from src.milestone_2.advanced_classifiers.analysis import (
    EXPECTED_MODELS,
    save_selection_artifacts,
    select_best_advanced_classifier,
)
from src.milestone_2.advanced_classifiers.train import (
    build_advanced_classifier,
    resolve_advanced_config,
)


def _completed_run(
    model_name: str,
    *,
    macro_f1: float,
    checkpoint_path: Path,
    run_dir: Path,
) -> dict[str, Any]:
    checkpoint_bytes = checkpoint_path.read_bytes()
    return {
        "status": "completed",
        "config": {
            "model_name": model_name,
            "experiment_name": f"advanced_{model_name}_seed42",
            "model_config": {"model_type": model_name},
            "runs_dir": str(run_dir),
            "seed": 42,
            "batch_size": 32,
            "max_steps": 300,
            "eval_every_steps": 50,
            "early_stopping_metric": "val_macro_f1",
            "early_stopping_patience": 3,
            "early_stopping_min_delta": 0.0005,
            "grad_clip_norm": 1.0,
            "use_amp": False,
            "optimizer": "adamw",
            "learning_rate": 0.0003,
            "weight_decay": 0.0001,
            "scheduler": "cosine",
            "min_lr": 0.000001,
            "augmentation": {},
            "processed_dir": "data/processed",
            "splits_dir": "data/splits",
        },
        "final_metrics": {
            "val_macro_f1": macro_f1,
            "val_top1_accuracy": macro_f1,
            "total_params": 100,
            "best_step": 100,
        },
        "training_time_sec": 12.5,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
    }


def test_advanced_config_resolves_shared_protocol_and_model_settings() -> None:
    config = resolve_advanced_config(
        "configs/milestone_2/advanced_classifiers.yaml",
        "small_vit",
    )

    assert config["owner"] == "member_4"
    assert config["milestone"] == "milestone_2"
    assert config["batch_size"] == 128
    assert config["max_steps"] == 3000
    assert config["early_stopping_metric"] == "val_macro_f1"
    assert config["model_config"]["model_type"] == "small_vit"
    assert config["experiment_name"] == "advanced_small_vit_seed42"


def test_model_factory_builds_requested_advanced_classifier() -> None:
    model = build_advanced_classifier(
        {
            "model_type": "small_vit",
            "embed_dim": 48,
            "depth": 1,
            "num_heads": 3,
            "dropout": 0.0,
        }
    )

    assert model.model_config()["model_type"] == "small_vit"
    with pytest.raises(ValueError, match="Unsupported model_type"):
        build_advanced_classifier({"model_type": "unknown"})


def test_selection_requires_all_three_completed_models() -> None:
    records = [
        {"status": "completed", "config": {"model_name": "residual_cnn"}, "final_metrics": {"val_macro_f1": 0.8}},
        {"status": "completed", "config": {"model_name": "efficient_cnn"}, "final_metrics": {"val_macro_f1": 0.7}},
    ]

    with pytest.raises(ValueError, match="Missing completed runs"):
        select_best_advanced_classifier(records)


def test_selection_uses_val_macro_f1_and_writes_verified_handoff(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "runs"
    run_dir.mkdir()
    checkpoints_dir = tmp_path / "checkpoints"
    checkpoints_dir.mkdir()
    records = []
    for model_name, macro_f1 in zip(EXPECTED_MODELS, (0.72, 0.81, 0.77)):
        checkpoint_path = checkpoints_dir / f"{model_name}.pt"
        checkpoint_path.write_bytes(model_name.encode("ascii"))
        records.append(
            _completed_run(
                model_name,
                macro_f1=macro_f1,
                checkpoint_path=checkpoint_path,
                run_dir=run_dir,
            )
        )

    comparison_path, frozen_path = save_selection_artifacts(
        records,
        tables_dir=tmp_path / "tables",
        frozen_config_path=tmp_path / "selected.yaml",
    )

    assert select_best_advanced_classifier(records)["config"]["model_name"] == "efficient_cnn"
    with comparison_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["model"] for row in rows] == list(EXPECTED_MODELS)
    frozen = yaml.safe_load(frozen_path.read_text(encoding="utf-8"))
    assert frozen["selected_model"] == "efficient_cnn"
    assert frozen["selection_metric"] == "val_macro_f1"
    assert len(frozen["checkpoint_sha256"]) == 64


def test_selection_rejects_checkpoint_hash_mismatch(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs"
    run_dir.mkdir()
    checkpoints_dir = tmp_path / "checkpoints"
    checkpoints_dir.mkdir()
    records = []
    for model_name in EXPECTED_MODELS:
        checkpoint_path = checkpoints_dir / f"{model_name}.pt"
        checkpoint_path.write_bytes(model_name.encode("ascii"))
        record = _completed_run(
            model_name,
            macro_f1=0.5,
            checkpoint_path=checkpoint_path,
            run_dir=run_dir,
        )
        if model_name == "small_vit":
            record["checkpoint_sha256"] = "0" * 64
        records.append(record)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        save_selection_artifacts(
            records,
            tables_dir=tmp_path / "tables",
            frozen_config_path=tmp_path / "selected.yaml",
        )
