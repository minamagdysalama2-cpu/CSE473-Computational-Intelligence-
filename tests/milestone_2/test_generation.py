"""Tests for Milestone 2 Step 3 VAE generation, latent Gaussians, FID/KID, agreement, and copy check."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.common.checkpointing import save_checkpoint
from src.milestone_1.data.splits import DatasetSplits, save_splits
from src.milestone_1.vae.model import ConvVAE
from src.milestone_2.advanced_classifiers.models import EfficientCNN
from src.milestone_2.generation import (
    ClassConditionalLatentGaussian,
    DecoderGenerator,
    FittedLatentGaussian,
    compute_fid_from_features,
    compute_kid_from_features,
    encode_split_latent_means,
    evaluate_classifier_agreement,
    run_copy_check,
    save_copy_check_grid,
)
from src.milestone_2.generation.run_generation import run_vae_generation_pipeline


def _build_dummy_vae_and_data(tmp_path: Path) -> tuple[Path, Path, Path]:
    rng = np.random.default_rng(11)
    n_per_class = 6
    n_total = 10 * n_per_class
    images = rng.integers(0, 256, size=(n_total, 64, 64, 3), dtype=np.uint8)
    labels = np.repeat(np.arange(10, dtype=np.int64), n_per_class)

    proc = tmp_path / "processed"
    proc.mkdir()
    np.save(proc / "images_uint8.npy", images)
    np.save(proc / "labels.npy", labels)

    splits = tmp_path / "splits"
    save_splits(
        DatasetSplits(
            train=np.concatenate([np.arange(c * n_per_class, c * n_per_class + 4) for c in range(10)]),
            train_10pct=np.concatenate([np.arange(c * n_per_class, c * n_per_class + 2) for c in range(10)]),
            val=np.concatenate([np.arange(c * n_per_class + 4, c * n_per_class + 5) for c in range(10)]),
            test=np.concatenate([np.arange(c * n_per_class + 5, c * n_per_class + 6) for c in range(10)]),
            seed=42,
            val_fraction=0.1,
            train_label_efficiency_fraction=0.1,
        ),
        labels=labels,
        splits_dir=splits,
    )

    vae = ConvVAE(latent_dim=16, channels=(8, 16, 32, 64), use_residual=False)
    ckpt_path = tmp_path / "vae_test.pt"
    save_checkpoint(
        ckpt_path,
        model=vae,
        epoch=1,
        global_step=1,
        config={"recon_loss_type": "mse"},
        seed=42,
        extra={"model_config": vae.model_config()},
    )
    return proc, splits, ckpt_path


def test_fitted_gaussians_encode_guard_and_fid_kid(tmp_path: Path) -> None:
    proc, splits, ckpt_path = _build_dummy_vae_and_data(tmp_path)
    gen, _ = DecoderGenerator.from_vae_checkpoint(ckpt_path, device=torch.device("cpu"))

    # VAL and TEST must be forbidden for generation Gaussian fitting
    for bad_split in ("val", "test"):
        with pytest.raises(ValueError):
            encode_split_latent_means(gen.model, bad_split, processed_dir=proc, splits_dir=splits)

    mu, y = encode_split_latent_means(gen.model, "train", processed_dir=proc, splits_dir=splits)
    assert mu.shape == (40, 16)

    for mode in ("full", "shrinkage", "diag"):
        g = FittedLatentGaussian.fit(mu, cov_mode=mode)
        imgs, lbls = g.sample_images(gen, 6, seed=42)
        assert imgs.shape == (6, 64, 64, 3) and imgs.dtype == np.uint8
        assert np.all(lbls == -1)

    cond = ClassConditionalLatentGaussian.fit(mu, y, cov_mode="shrinkage", source_label_regime="train_100pct")
    c_imgs, c_lbls = cond.sample_balanced(gen, samples_per_class=2, seed=42)
    assert c_imgs.shape == (20, 64, 64, 3)
    assert np.array_equal(np.bincount(c_lbls, minlength=10), np.full(10, 2))

    # FID/KID math sanity checks
    rng = np.random.default_rng(0)
    f1 = rng.standard_normal((120, 32))
    assert compute_fid_from_features(f1, f1) < 1e-8
    f2 = f1 + 1.5
    assert compute_fid_from_features(f1, f2) > 10.0
    kid_m, _ = compute_kid_from_features(f1, f2, num_subsets=10, subset_size=40)
    assert kid_m > 0.0


def test_copy_check_agreement_and_generation_pipeline_smoke(tmp_path: Path) -> None:
    proc, splits, ckpt_path = _build_dummy_vae_and_data(tmp_path)
    real_train = np.load(proc / "images_uint8.npy")

    # Identical image yields distance 0.0, random image yields > 0.0
    probe = real_train[:4].copy()
    probe[1] = 255 - probe[1]
    cc = run_copy_check(probe, real_train, val_images_uint8_nhwc=real_train[4:8])
    assert cc["nearest_train_rmse"][0] < 1e-6
    assert cc["nearest_train_rmse"][1] > 0.1
    grid = save_copy_check_grid(probe, real_train, cc, tmp_path / "copy_check.png", num_pairs=4)
    assert grid.is_file()

    clf = EfficientCNN(stem_channels=8, head_channels=16, stage_settings=((1, 8, 1, 1), (2, 16, 1, 2)))
    agr = evaluate_classifier_agreement(clf, real_train[:20], np.repeat(np.arange(10), 2))
    assert 0.0 <= agr["overall_agreement"] <= 1.0

    res = run_vae_generation_pipeline(
        {
            "owner": "member_2",
            "data": {"processed_dir": str(proc), "splits_dir": str(splits)},
            "selected_vae": {"experiment_name": "vae_test", "checkpoint_path": str(ckpt_path)},
            "sampling": {
                "seed": 42,
                "prior_grid_count": 8,
                "class_grid_per_class": 2,
                "fid_num_samples": 20,
                "batch_size": 10,
                "output_root": str(tmp_path / "generated"),
            },
            "evaluation": {
                "figures_dir": str(tmp_path / "figs"),
                "runs_dir": str(tmp_path / "runs"),
                "copy_check_samples": 10,
            },
        },
        skip_fid_kid=True,
        device_preference="cpu",
    )
    assert (tmp_path / "figs" / "m2_vae_prior_64.png").is_file()
    assert (tmp_path / "figs" / "m2_vae_fitted_gaussian_64.png").is_file()
    assert (tmp_path / "figs" / "m2_vae_copy_check.png").is_file()
    assert (tmp_path / "generated" / "m1_vae_conditional_100pct" / "images_uint8.npy").is_file()
    assert "copy_check" in res


def _create_mini_dataset_and_splits(base_dir: Path) -> tuple[Path, Path]:
    proc = base_dir / "processed"
    splits = base_dir / "splits"
    proc.mkdir(parents=True, exist_ok=True)
    splits.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7)
    imgs = rng.integers(10, 245, size=(100, 64, 64, 3), dtype=np.uint8)
    lbls = np.repeat(np.arange(10, dtype=np.int64), 10)
    np.save(proc / "images_uint8.npy", imgs)
    np.save(proc / "labels.npy", lbls)

    train_idx = np.concatenate([np.arange(c * 10, c * 10 + 6) for c in range(10)]).astype(np.int64)
    train_10_idx = np.concatenate([np.arange(c * 10, c * 10 + 2) for c in range(10)]).astype(np.int64)
    val_idx = np.array([c * 10 + 6 for c in range(10)], dtype=np.int64)
    test_idx = np.array([c * 10 + 7 for c in range(10)], dtype=np.int64)

    np.save(splits / "train_indices.npy", train_idx)
    np.save(splits / "train_10pct_indices.npy", train_10_idx)
    np.save(splits / "val_indices.npy", val_idx)
    np.save(splits / "test_indices.npy", test_idx)
    return proc, splits
