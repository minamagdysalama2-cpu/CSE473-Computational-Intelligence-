"""Tests for Milestone 2 Step 5 synthetic-data augmentation experiment at 10% labels."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.milestone_1.data.splits import DatasetSplits, save_splits
from src.milestone_2.synthetic_augmentation import (
    run_synthetic_augmentation_study,
    save_synthetic_bundle,
)


def test_step5_ratio0_vs_ratio1_10pct_smoke_and_leakage_guard(tmp_path: Path) -> None:
    rng = np.random.default_rng(55)
    n_per_class = 8
    images = rng.integers(0, 256, size=(10 * n_per_class, 64, 64, 3), dtype=np.uint8)
    labels = np.repeat(np.arange(10, dtype=np.int64), n_per_class)

    proc = tmp_path / "processed"
    proc.mkdir()
    np.save(proc / "images_uint8.npy", images)
    np.save(proc / "labels.npy", labels)

    splits = tmp_path / "splits"
    save_splits(
        DatasetSplits(
            train=np.concatenate([np.arange(c * n_per_class, c * n_per_class + 5) for c in range(10)]),
            train_10pct=np.concatenate([np.arange(c * n_per_class, c * n_per_class + 2) for c in range(10)]),
            val=np.concatenate([np.arange(c * n_per_class + 5, c * n_per_class + 6) for c in range(10)]),
            test=np.concatenate([np.arange(c * n_per_class + 6, c * n_per_class + 8) for c in range(10)]),
            seed=42,
            val_fraction=0.1,
            train_label_efficiency_fraction=0.1,
        ),
        labels=labels,
        splits_dir=splits,
    )

    selected_cfg = {
        "owner": "member_2",
        "selected_model": "efficient_cnn",
        "model_config": {
            "model_type": "efficient_cnn",
            "num_classes": 10,
            "in_channels": 3,
            "stem_channels": 8,
            "head_channels": 16,
            "width_multiplier": 0.5,
            "dropout": 0.0,
            "stage_settings": [[1, 8, 1, 1], [2, 16, 1, 2]],
        },
        "augmentation": {"random_horizontal_flip_p": 0.0, "random_crop_padding": 0},
        "training_protocol": {
            "batch_size": 10,
            "max_steps": 1,
            "eval_every_steps": 1,
            "use_amp": False,
            "scheduler": "none",
        },
    }
    selected_path = tmp_path / "selected.yaml"
    selected_path.write_text(yaml.safe_dump(selected_cfg), encoding="utf-8")

    # 100%-label synthetic bundle must be rejected for train_10pct experiments
    synth_imgs = rng.integers(0, 256, size=(40, 64, 64, 3), dtype=np.uint8)
    synth_lbls = np.repeat(np.arange(10, dtype=np.int64), 4)
    meta_100 = {
        "generator_name": "m2_vaegan",
        "checkpoint_id": "ckpt",
        "checkpoint_sha256": "0" * 64,
        "conditional_method": "per_class_gaussian",
        "random_seed": 42,
        "num_samples": 40,
        "class_counts": {str(c): 4 for c in range(10)},
        "source_label_regime": "train_100pct",
        "generation_config": {},
    }
    bad_bundle = tmp_path / "bad_bundle"
    save_synthetic_bundle(bad_bundle, synth_imgs, synth_lbls, meta_100)

    with pytest.raises(ValueError, match="Leakage guard"):
        run_synthetic_augmentation_study(
            selected_classifier_path=selected_path,
            synthetic_dir=bad_bundle,
            split="train_10pct",
            ratios=(1.0,),
            seeds=(42,),
            processed_dir=proc,
            splits_dir=splits,
            device_preference="cpu",
            register_checkpoints=False,
        )

    # Proper 10%-label synthetic bundle passes cleanly for ratio 0 vs 1 across seeds [42, 123, 456]
    good_bundle = tmp_path / "good_bundle"
    meta_10 = dict(meta_100, source_label_regime="train_10pct")
    save_synthetic_bundle(good_bundle, synth_imgs, synth_lbls, meta_10)

    res = run_synthetic_augmentation_study(
        selected_classifier_path=selected_path,
        synthetic_dir=good_bundle,
        split="train_10pct",
        ratios=(0.0, 1.0),
        seeds=(42, 123, 456),
        processed_dir=proc,
        splits_dir=splits,
        tables_dir=tmp_path / "tables",
        figures_dir=tmp_path / "figs",
        checkpoint_dir=tmp_path / "ckpts",
        runs_dir=tmp_path / "runs",
        evaluate_test=True,
        device_preference="cpu",
        register_checkpoints=False,
    )
    assert res["num_runs"] == 6
    assert Path(res["table_path"]).is_file()
    assert Path(res["figure_path"]).is_file()
    with Path(res["table_path"]).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert "test_top1_accuracy_mean" in rows[0]
