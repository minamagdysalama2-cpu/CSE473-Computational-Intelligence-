"""Unit tests for the Milestone 2 synthetic dataset interface and leakage guards."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.milestone_1.data.dataset import CanonicalImageNetDataset
from src.milestone_2.data.synthetic_dataset import (
    CombinedRealSyntheticTrainDataset,
    assert_no_val_test_leakage,
    build_ratio_train_dataset,
    load_synthetic_dataset,
    save_synthetic_dataset,
)


def _make_dummy_dataset(samples_per_class: int = 20, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = 10 * samples_per_class
    images = rng.integers(0, 256, size=(n, 64, 64, 3), dtype=np.uint8)
    labels = np.repeat(np.arange(10, dtype=np.int64), samples_per_class)
    return images, labels


def test_save_and_load_synthetic_dataset_roundtrip(tmp_path: Path) -> None:
    imgs, lbls = _make_dummy_dataset(samples_per_class=4, seed=7)
    out_dir = tmp_path / "synth_100"

    meta_path = save_synthetic_dataset(
        out_dir,
        imgs,
        lbls,
        generator_name="vae_latent_128_class_gaussian",
        checkpoint_id="vae_latent_128_best.pt",
        checkpoint_sha256="abc123",
        random_seed=42,
        conditional_method="class_conditional_gaussian",
        generation_config={"cov_reg_eps": 1e-3},
        source_label_regime="train_100pct",
    )
    assert meta_path.is_file()

    loaded_imgs, loaded_lbls, meta = load_synthetic_dataset(out_dir)
    assert np.array_equal(loaded_imgs, imgs)
    assert np.array_equal(loaded_lbls, lbls)
    assert meta.generator_name == "vae_latent_128_class_gaussian"
    assert meta.checkpoint_id == "vae_latent_128_best.pt"
    assert meta.random_seed == 42
    assert meta.num_samples == 40
    assert meta.source_label_regime == "train_100pct"
    assert meta.class_counts["0"] == 4


@pytest.mark.parametrize("ratio", [0.0, 0.25, 0.5, 1.0])
def test_build_ratio_train_dataset_all_ratios(ratio: float) -> None:
    real_imgs, real_lbls = _make_dummy_dataset(samples_per_class=20, seed=1)
    synth_imgs, synth_lbls = _make_dummy_dataset(samples_per_class=20, seed=2)

    # Disjoint train/val/test per class: 12 train, 4 val, 4 test
    train_idx, val_idx, test_idx = [], [], []
    for c in range(10):
        base = c * 20
        train_idx.extend(range(base, base + 12))
        val_idx.extend(range(base + 12, base + 16))
        test_idx.extend(range(base + 16, base + 20))

    ds, summary = build_ratio_train_dataset(
        real_images=real_imgs,
        real_labels=real_lbls,
        real_train_indices=np.array(train_idx, dtype=np.int64),
        val_indices=np.array(val_idx, dtype=np.int64),
        test_indices=np.array(test_idx, dtype=np.int64),
        ratio=ratio,
        synthetic_images=synth_imgs if ratio > 0 else None,
        synthetic_labels=synth_lbls if ratio > 0 else None,
        selection_seed=42,
    )

    assert summary.total_real == 120
    expected_synth = int(round((120 * ratio) / 10)) * 10
    assert summary.total_synthetic == expected_synth
    assert len(ds) == 120 + expected_synth

    if ratio == 0.0:
        assert isinstance(ds, CanonicalImageNetDataset)
    else:
        assert isinstance(ds, CombinedRealSyntheticTrainDataset)
        img_t, lbl_t = ds[0]
        assert tuple(img_t.shape) == (3, 64, 64)
        assert 0.0 <= float(img_t.min()) <= float(img_t.max()) <= 1.0
        assert int(lbl_t.item()) == int(real_lbls[train_idx[0]])


def test_val_test_leakage_raises_value_error() -> None:
    train_idx = np.array([0, 1, 2, 10], dtype=np.int64)
    val_idx = np.array([10, 11], dtype=np.int64)
    test_idx = np.array([20, 21], dtype=np.int64)

    with pytest.raises(ValueError, match="VAL"):
        assert_no_val_test_leakage(train_idx, val_indices=val_idx, test_indices=test_idx)

    with pytest.raises(ValueError, match="TEST"):
        assert_no_val_test_leakage(
            np.array([0, 20], dtype=np.int64), val_indices=val_idx, test_indices=test_idx
        )


def test_10pct_regime_blocks_100pct_synthetic_metadata(tmp_path: Path) -> None:
    real_imgs, real_lbls = _make_dummy_dataset(samples_per_class=10, seed=11)
    synth_imgs, synth_lbls = _make_dummy_dataset(samples_per_class=10, seed=12)

    dir_100 = tmp_path / "synth_100"
    save_synthetic_dataset(
        dir_100,
        synth_imgs,
        synth_lbls,
        generator_name="gen_100",
        checkpoint_id="ckpt.pt",
        random_seed=42,
        source_label_regime="train_100pct",
    )
    s100_i, s100_l, s100_m = load_synthetic_dataset(dir_100)

    train_10 = np.array([c * 10 for c in range(10)], dtype=np.int64)
    val_idx = np.array([c * 10 + 8 for c in range(10)], dtype=np.int64)
    test_idx = np.array([c * 10 + 9 for c in range(10)], dtype=np.int64)

    with pytest.raises(ValueError, match="Label-leakage guard"):
        build_ratio_train_dataset(
            real_images=real_imgs,
            real_labels=real_lbls,
            real_train_indices=train_10,
            val_indices=val_idx,
            test_indices=test_idx,
            ratio=1.0,
            synthetic_images=s100_i,
            synthetic_labels=s100_l,
            synthetic_metadata=s100_m,
            label_regime="train_10pct",
            train_10pct_indices=train_10,
        )

    dir_10 = tmp_path / "synth_10"
    save_synthetic_dataset(
        dir_10,
        synth_imgs,
        synth_lbls,
        generator_name="gen_10",
        checkpoint_id="ckpt.pt",
        random_seed=42,
        source_label_regime="train_10pct",
    )
    s10_i, s10_l, s10_m = load_synthetic_dataset(dir_10)
    ds, summary = build_ratio_train_dataset(
        real_images=real_imgs,
        real_labels=real_lbls,
        real_train_indices=train_10,
        val_indices=val_idx,
        test_indices=test_idx,
        ratio=1.0,
        synthetic_images=s10_i,
        synthetic_labels=s10_l,
        synthetic_metadata=s10_m,
        label_regime="train_10pct",
        train_10pct_indices=train_10,
    )
    assert summary.total_real == 10
    assert summary.total_synthetic == 10
    assert len(ds) == 20
