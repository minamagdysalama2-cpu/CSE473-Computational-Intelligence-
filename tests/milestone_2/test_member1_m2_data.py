"""Unit tests for Member 1 Milestone 2 synthetic-data contracts and augmented dataloaders."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.milestone_1.classification.dataset import CommonImageAugmentation
from src.milestone_1.data.splits import load_split_indices
from src.milestone_2.synthetic_augmentation import (
    SyntheticAugmentedDataset,
    compute_balanced_synthetic_counts,
    create_augmented_train_dataloader,
    load_synthetic_bundle,
    save_synthetic_bundle,
    select_balanced_synthetic_indices,
    validate_synthetic_arrays,
)


def _make_dummy_bundle(
    per_class: int = 20,
    *,
    regime: str = "train_100pct",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    n = per_class * 10
    images = rng.integers(0, 256, size=(n, 64, 64, 3), dtype=np.uint8)
    labels = np.repeat(np.arange(10, dtype=np.int64), per_class)
    metadata = {
        "generator_name": "vae_gan_v1",
        "checkpoint_id": "vae_gan_best.pt",
        "checkpoint_sha256": "0" * 64,
        "conditional_method": "class_conditional_z",
        "random_seed": seed,
        "num_samples": n,
        "class_counts": {str(c): per_class for c in range(10)},
        "source_label_regime": regime,
        "generation_config": {"latent_dim": 128},
    }
    return images, labels, metadata


def test_m1_splits_remain_unchanged() -> None:
    assert len(load_split_indices("data/splits", "train")) == 11226
    assert len(load_split_indices("data/splits", "train_10pct")) == 1122
    assert len(load_split_indices("data/splits", "val")) == 1247
    assert len(load_split_indices("data/splits", "test")) == 500


def test_validate_synthetic_arrays_happy_and_error_cases() -> None:
    imgs, lbls, meta = _make_dummy_bundle(per_class=10, regime="train_10pct")
    validate_synthetic_arrays(imgs, lbls, meta, expected_regime="train_10pct")

    # Wrong regime -> leakage guard triggers
    with pytest.raises(ValueError, match="Leakage guard"):
        validate_synthetic_arrays(imgs, lbls, meta, expected_regime="train_100pct")

    # Unbalanced conditional labels rejected
    bad_lbls = lbls.copy()
    bad_lbls[0] = 9
    with pytest.raises(ValueError, match="balanced"):
        validate_synthetic_arrays(imgs, bad_lbls, meta)

    # Wrong dtype rejected
    with pytest.raises(ValueError, match="uint8"):
        validate_synthetic_arrays(imgs.astype(np.float32), lbls, meta)

    # Missing provenance key rejected
    bad_meta = dict(meta)
    bad_meta.pop("checkpoint_sha256")
    with pytest.raises(ValueError, match="missing required keys"):
        validate_synthetic_arrays(imgs, lbls, bad_meta)


def test_balanced_synthetic_counts_and_selection() -> None:
    real_lbls = np.repeat(np.arange(10, dtype=np.int64), 10)  # 100 real
    assert compute_balanced_synthetic_counts(real_lbls, 0.0).sum() == 0
    assert compute_balanced_synthetic_counts(real_lbls, 0.25).sum() == 25
    assert compute_balanced_synthetic_counts(real_lbls, 0.5).tolist() == [5] * 10
    assert compute_balanced_synthetic_counts(real_lbls, 1.0).tolist() == [10] * 10

    _, synth_lbls, _ = _make_dummy_bundle(per_class=12)
    idx_a = select_balanced_synthetic_indices(synth_lbls, [5] * 10, seed=42)
    idx_b = select_balanced_synthetic_indices(synth_lbls, [5] * 10, seed=42)
    assert np.array_equal(idx_a, idx_b)
    assert len(idx_a) == 50
    assert np.all(np.bincount(synth_lbls[idx_a], minlength=10) == 5)


def test_synthetic_augmented_dataset_ratios_and_tensors() -> None:
    real_imgs = np.zeros((100, 64, 64, 3), dtype=np.uint8)
    real_lbls = np.repeat(np.arange(10, dtype=np.int64), 10)
    real_idx = np.arange(100, dtype=np.int64)
    synth_imgs, synth_lbls, _ = _make_dummy_bundle(per_class=15)

    aug = CommonImageAugmentation(crop_size=64, padding=4, horizontal_flip_p=0.5)
    for ratio, expected_synth in [(0.0, 0), (0.25, 25), (0.5, 50), (1.0, 100)]:
        ds = SyntheticAugmentedDataset(
            real_imgs,
            real_lbls,
            real_idx,
            synth_images=synth_imgs if ratio > 0 else None,
            synth_labels=synth_lbls if ratio > 0 else None,
            ratio=ratio,
            seed=42,
            transform=aug,
            return_is_synthetic=True,
        )
        assert ds.num_real == 100
        assert ds.num_synthetic == expected_synth
        assert len(ds) == 100 + expected_synth
        x, y, flag = ds[len(ds) - 1]
        assert x.shape == (3, 64, 64)
        assert x.dtype == torch.float32
        assert 0.0 <= float(x.min()) and float(x.max()) <= 1.0
        assert isinstance(int(y.item()), int)
        assert flag == (1 if ratio > 0 else 0)


def test_save_and_load_synthetic_bundle_roundtrip(tmp_path) -> None:
    imgs, lbls, meta = _make_dummy_bundle(per_class=5, regime="train_10pct")
    save_synthetic_bundle(tmp_path, imgs, lbls, meta)
    loaded_imgs, loaded_lbls, loaded_meta = load_synthetic_bundle(
        tmp_path, expected_regime="train_10pct"
    )
    assert np.array_equal(imgs, loaded_imgs)
    assert np.array_equal(lbls, loaded_lbls)
    assert loaded_meta["source_label_regime"] == "train_10pct"


def test_create_augmented_train_dataloader_blocks_val_and_test() -> None:
    for forbidden in ("val", "test"):
        with pytest.raises(ValueError, match="never val/test"):
            create_augmented_train_dataloader(forbidden, ratio=0.25)
