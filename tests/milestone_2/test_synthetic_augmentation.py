"""Unit and smoke tests for Milestone 2 synthetic-data augmentation pipeline (Member 3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.common.data_contracts import validate_loader_batch
from src.common.experiment_logging import create_run_record, save_run_record
from src.milestone_1.data.class_mapping import load_class_mapping
from src.milestone_2.synthetic_augmentation.build_dataset import (
    AugmentedImageDataset,
    compute_balanced_synthetic_counts,
    create_augmented_dataloader,
    load_synthetic_archive,
)
from src.milestone_2.synthetic_augmentation.evaluate import (
    build_table_2_5,
    plot_accuracy_vs_synthetic_ratio,
)


def _make_fake_real_and_splits(tmp_path: Path) -> tuple[np.ndarray, np.ndarray, Path]:
    rng = np.random.default_rng(42)
    images = rng.integers(0, 256, size=(80, 64, 64, 3), dtype=np.uint8)
    labels = np.array([i % 10 for i in range(80)], dtype=np.int64)
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    np.save(splits_dir / "train_indices.npy", np.arange(0, 40, dtype=np.int64))
    np.save(splits_dir / "train_10pct_indices.npy", np.arange(0, 20, dtype=np.int64))
    np.save(splits_dir / "val_indices.npy", np.arange(40, 60, dtype=np.int64))
    np.save(splits_dir / "test_indices.npy", np.arange(60, 80, dtype=np.int64))
    return images, labels, splits_dir


def _make_fake_synthetic_archive(tmp_path: Path, per_class: int = 10) -> Path:
    rng = np.random.default_rng(99)
    n = per_class * 10
    syn_images = rng.integers(0, 256, size=(n, 64, 64, 3), dtype=np.uint8)
    syn_labels = np.repeat(np.arange(10, dtype=np.int64), per_class)
    class_names = np.array(load_class_mapping().class_names)
    out = tmp_path / "synthetic.npz"
    np.savez(
        out,
        images=syn_images,
        labels=syn_labels,
        class_names=class_names,
        generator_checkpoint_sha256=np.array("a" * 64),
        sampling_method=np.array("class_conditional_gaussian"),
        seed=np.array(42, dtype=np.int64),
        generation_count=np.array(n, dtype=np.int64),
    )
    return out


def test_synthetic_archive_contract_and_no_val_test_leakage(tmp_path: Path) -> None:
    real_imgs, real_lbls, splits_dir = _make_fake_real_and_splits(tmp_path)
    syn_path = _make_fake_synthetic_archive(tmp_path, per_class=8)

    loaded = load_synthetic_archive(syn_path)
    assert loaded["images"].shape == (80, 64, 64, 3)
    assert loaded["images"].dtype == np.uint8
    assert loaded["labels"].dtype == np.int64

    # VAL and TEST must be strictly rejected
    for forbidden_split in ("val", "test"):
        with pytest.raises(ValueError, match="Never add generated samples"):
            AugmentedImageDataset(
                real_split=forbidden_split,
                ratio=0.5,
                splits_dir=splits_dir,
                real_images=real_imgs,
                real_labels=real_lbls,
                synthetic_archive_path=syn_path,
            )

    # Ratio 0 equals exact real-only data
    ds_r0 = AugmentedImageDataset(
        real_split="train_10pct",
        ratio=0.0,
        splits_dir=splits_dir,
        real_images=real_imgs,
        real_labels=real_lbls,
    )
    assert ds_r0.num_real == 20 and ds_r0.num_synthetic == 0 and len(ds_r0) == 20

    # Ratios 0.25, 0.5, 1.0 keep equal generated counts across all 10 classes
    for ratio in (0.25, 0.5, 1.0):
        expected = compute_balanced_synthetic_counts(20, ratio, num_classes=10)
        assert len(set(expected.values())) == 1
        loader, summary = create_augmented_dataloader(
            real_split="train_10pct",
            ratio=ratio,
            batch_size=8,
            splits_dir=splits_dir,
            real_images=real_imgs,
            real_labels=real_lbls,
            synthetic_archive_path=syn_path,
            seed=42,
        )
        assert summary["synthetic_per_class"] == expected
        xb, yb = next(iter(loader))
        validate_loader_batch(xb, yb)


def test_table_2_5_and_plot_generation(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    for family in ("best_optimizer_study_classifier", "finetuned_vae_encoder"):
        for ratio in (0.0, 0.25, 0.5, 1.0):
            r_tag = str(ratio).replace(".", "_")
            for seed in (42, 123, 456):
                rec = create_run_record(
                    experiment_name=f"m2_aug_{family}_10pct_r{r_tag}_seed{seed}",
                    milestone="milestone_2",
                    owner="member_3",
                    status="completed",
                    seed=seed,
                    config={"ratio": ratio},
                    training_time_sec=1.0,
                    peak_gpu_memory_mb=0.0,
                    final_metrics={
                        "val_top1_accuracy": 0.50 + 0.05 * ratio,
                        "val_macro_f1": 0.48 + 0.05 * ratio,
                        "test_top1_accuracy": 0.49 + 0.04 * ratio,
                        "test_macro_f1": 0.47 + 0.04 * ratio,
                    },
                )
                save_run_record(rec, runs_dir=runs_dir)

            rec_100 = create_run_record(
                experiment_name=f"m2_aug_{family}_100pct_r{r_tag}_seed42",
                milestone="milestone_2",
                owner="member_3",
                status="completed",
                seed=42,
                config={"ratio": ratio},
                training_time_sec=2.0,
                peak_gpu_memory_mb=0.0,
                final_metrics={
                    "val_top1_accuracy": 0.70 + 0.02 * ratio,
                    "val_macro_f1": 0.69 + 0.02 * ratio,
                    "test_top1_accuracy": 0.68 + 0.02 * ratio,
                    "test_macro_f1": 0.67 + 0.02 * ratio,
                },
            )
            save_run_record(rec_100, runs_dir=runs_dir)

    table_path = build_table_2_5(
        aug_config_path="configs/milestone_2/synthetic_augmentation.yaml",
        runs_dir=runs_dir,
        output_csv=tmp_path / "table_2_5.csv",
    )
    assert table_path.is_file()
    fig_path = plot_accuracy_vs_synthetic_ratio(
        table_path,
        metric_prefix="val_acc",
        output_path=tmp_path / "m2_aug.png",
    )
    assert fig_path.is_file() and fig_path.stat().st_size > 0
