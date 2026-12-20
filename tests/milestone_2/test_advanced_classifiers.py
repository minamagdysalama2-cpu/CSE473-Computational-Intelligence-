"""Tests for Milestone 2 Step 1 advanced classifiers, trial limits, and VAL selection."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from src.common.data_contracts.contracts import validate_classifier_logits
from src.common.metrics import count_parameters
from src.milestone_1.data.splits import DatasetSplits, save_splits
from src.milestone_2.advanced_classifiers import (
    EfficientCNN,
    ResidualCNN,
    SmallViT,
    build_advanced_classifier,
)
from src.milestone_2.advanced_classifiers.analysis import (
    plot_classifier_training_curves,
    save_classifier_comparison_table,
)
from src.milestone_2.advanced_classifiers.train import (
    resolve_advanced_classifier_config,
    run_advanced_classifier,
    validate_trial_count,
)


def _make_tiny_dataset(tmp_path: Path, n_per_class: int = 8) -> tuple[np.ndarray, np.ndarray, Path, Path]:
    rng = np.random.default_rng(7)
    n_total = 10 * n_per_class
    images = rng.integers(0, 256, size=(n_total, 64, 64, 3), dtype=np.uint8)
    labels = np.repeat(np.arange(10, dtype=np.int64), n_per_class)

    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    np.save(processed_dir / "images_uint8.npy", images)
    np.save(processed_dir / "labels.npy", labels)

    splits_dir = tmp_path / "splits"
    train_idx = np.concatenate([np.arange(c * n_per_class, c * n_per_class + 5) for c in range(10)])
    val_idx = np.concatenate([np.arange(c * n_per_class + 5, c * n_per_class + 6) for c in range(10)])
    test_idx = np.concatenate([np.arange(c * n_per_class + 6, c * n_per_class + 8) for c in range(10)])
    train_10_idx = np.arange(0, n_total, n_per_class, dtype=np.int64)
    splits = DatasetSplits(
        train=train_idx,
        train_10pct=train_10_idx,
        val=val_idx,
        test=test_idx,
        seed=42,
        val_fraction=0.1,
        train_label_efficiency_fraction=0.1,
    )
    save_splits(splits, labels=labels, splits_dir=splits_dir)
    return images, labels, processed_dir, splits_dir


@pytest.mark.parametrize(
    ("cls", "expected_min", "expected_max"),
    [
        (ResidualCNN, 2_500_000, 3_100_000),
        (EfficientCNN, 750_000, 1_100_000),
        (SmallViT, 1_800_000, 2_400_000),
    ],
)
def test_classifier_contracts_shapes_gradients_and_param_budgets(
    cls: type[torch.nn.Module],
    expected_min: int,
    expected_max: int,
) -> None:
    model = cls()
    params = count_parameters(model)["total_params"]
    assert expected_min <= params <= expected_max

    for batch_size in (1, 4):
        x = torch.rand(batch_size, 3, 64, 64, dtype=torch.float32)
        logits = model(x)
        validate_classifier_logits(logits, batch_size=batch_size, num_classes=10)

    x_grad = torch.rand(2, 3, 64, 64, dtype=torch.float32)
    out = model(x_grad)
    out.sum().backward()
    grad_norms = [float(p.grad.abs().sum().item()) for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and any(g > 0.0 for g in grad_norms)

    rebuilt = build_advanced_classifier(model.model_config())
    assert count_parameters(rebuilt)["total_params"] == params


def test_small_vit_rejects_wrong_shape_and_trial_limit() -> None:
    vit = SmallViT()
    with pytest.raises(ValueError):
        vit(torch.rand(2, 3, 32, 32))

    with pytest.raises(ValueError):
        validate_trial_count("residual_cnn", 5, max_trials=4)

    with pytest.raises(ValueError):
        resolve_advanced_classifier_config(
            "configs/milestone_2/advanced_classifiers.yaml",
            "residual_cnn",
            trial_index=5,
        )


def test_step1_train_and_val_selection_smoke(tmp_path: Path) -> None:
    images, labels, processed_dir, splits_dir = _make_tiny_dataset(tmp_path)
    records = []
    for model_name in ("residual_cnn", "efficient_cnn", "small_vit"):
        cfg = resolve_advanced_classifier_config(
            "configs/milestone_2/advanced_classifiers.yaml",
            model_name,
            overrides={
                "processed_dir": str(processed_dir),
                "splits_dir": str(splits_dir),
                "batch_size": 10,
                "max_steps": 2,
                "eval_every_steps": 1,
                "checkpoint_dir": str(tmp_path / "ckpts"),
                "runs_dir": str(tmp_path / "runs"),
                "register_checkpoints": False,
                "use_amp": False,
            },
        )
        rec = run_advanced_classifier(
            cfg, images=images, labels=labels, device_preference="cpu", benchmark_batch_size=4
        )
        assert rec["status"] == "completed"
        assert rec["final_metrics"]["inference_ms_per_image"] >= 0.0
        records.append(rec)

    csv_path, frozen_path = save_classifier_comparison_table(
        records,
        output_csv=tmp_path / "table_2_1.csv",
        frozen_config_path=tmp_path / "selected_classifier.yaml",
    )
    fig_path = plot_classifier_training_curves(records, output_path=tmp_path / "curves.png")
    assert csv_path.is_file()
    assert frozen_path.is_file()
    assert fig_path.is_file()
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
