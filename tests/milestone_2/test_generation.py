"""Unit tests for Milestone 2 VAE generation, latent distributions, FID/KID, and Copy Check."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.common.checkpointing import save_checkpoint
from src.milestone_1.vae.model import ConvVAE
from src.milestone_2.generation import (
    ClassConditionalLatentDistribution,
    FallbackResidualCNN64,
    FittedLatentGaussian,
    LatentDecoderGenerator,
    compute_fid_and_kid,
    compute_fid_from_features,
    compute_kid_from_features,
    encode_train_latent_codes,
    evaluate_classifier_agreement,
    run_copy_check,
    run_vae_generation_study,
    save_copy_check_figure,
    save_prior_vs_fitted_grid,
)


def _create_mini_dataset_and_splits(base_dir: Path) -> tuple[Path, Path]:
    proc = base_dir / "processed"
    splits = base_dir / "splits"
    proc.mkdir(parents=True, exist_ok=True)
    splits.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7)
    # 100 total samples: 60 train (6/class), 20 train_10pct (2/class), 10 val (1/class), 10 test (1/class)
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


def test_fitted_and_conditional_gaussians_cover_modes_and_rank_deficient_10pct() -> None:
    rng = np.random.default_rng(42)
    latents = rng.normal(loc=1.5, scale=0.8, size=(120, 16)).astype(np.float32)
    labels = np.repeat(np.arange(10, dtype=np.int64), 12)

    for mode in ("ledoit_wolf", "shrinkage", "full", "diag"):
        g = FittedLatentGaussian.fit(latents, cov_mode=mode)  # type: ignore[arg-type]
        s1 = g.sample_latents(32, seed=99)
        s2 = g.sample_latents(32, seed=99)
        assert s1.shape == (32, 16)
        assert np.allclose(s1, s2)

    # Rank-deficient 10% regime (3 samples/class in D=16 -> N < D)
    small_x = rng.normal(size=(30, 16)).astype(np.float32)
    small_y = np.repeat(np.arange(10, dtype=np.int64), 3)
    cond_10 = ClassConditionalLatentDistribution.fit(
        small_x,
        small_y,
        source_label_regime="train_10pct",
        method="gaussian",
        cov_mode="full",  # auto-upgraded to ledoit_wolf when N < D in 10% regime
    )
    assert cond_10.cov_mode == "ledoit_wolf"
    z_cls = cond_10.sample_class_latents(4, 10, seed=11)
    assert z_cls.shape == (10, 16)
    assert np.isfinite(z_cls).all()

    # GMM conditional mode
    cond_gmm = ClassConditionalLatentDistribution.fit(
        latents,
        labels,
        source_label_regime="train_100pct",
        method="gmm",
        n_components=2,
    )
    z_gmm = cond_gmm.sample_class_latents(2, 15, seed=5)
    assert z_gmm.shape == (15, 16)


def test_encode_train_latent_codes_rejects_val_and_test(tmp_path: Path) -> None:
    proc, splits = _create_mini_dataset_and_splits(tmp_path)
    vae = ConvVAE(latent_dim=8, channels=(8, 16, 16, 32))
    with pytest.raises(ValueError, match="never VAL or TEST"):
        encode_train_latent_codes(vae, "val", processed_dir=proc, splits_dir=splits)
    with pytest.raises(ValueError, match="never VAL or TEST"):
        encode_train_latent_codes(vae, "test", processed_dir=proc, splits_dir=splits)


def test_fid_kid_agreement_and_copy_check(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    feats_a = rng.normal(0.0, 1.0, size=(120, 32))
    feats_a2 = rng.normal(0.0, 1.0, size=(120, 32))
    feats_b = rng.normal(2.0, 1.4, size=(120, 32))

    assert compute_fid_from_features(feats_a, feats_a) < 1e-5
    assert compute_fid_from_features(feats_a, feats_b) > 10.0

    kid_same = compute_kid_from_features(feats_a, feats_a2, num_subsets=20, max_subset_size=60)
    kid_diff = compute_kid_from_features(feats_a, feats_b, num_subsets=20, max_subset_size=60)
    assert abs(kid_same["kid_mean"]) < 0.05
    assert kid_diff["kid_mean"] > 0.2

    real_imgs = rng.integers(0, 255, size=(40, 64, 64, 3), dtype=np.uint8)
    gen_imgs = rng.integers(0, 255, size=(30, 64, 64, 3), dtype=np.uint8)
    val_imgs = rng.integers(0, 255, size=(20, 64, 64, 3), dtype=np.uint8)

    copy_res = run_copy_check(gen_imgs, real_imgs, val_images=val_imgs)
    assert copy_res["exact_copy_count"] == 0
    assert copy_res["min_nn_rmse"] > 0.05
    assert "val_reference_mean_nn_rmse" in copy_res

    fig_p = save_copy_check_figure(gen_imgs, real_imgs, copy_res, tmp_path / "copy_check.png", num_pairs=4)
    assert fig_p.is_file()

    grid_p = save_prior_vs_fitted_grid(gen_imgs[:16], real_imgs[:16], tmp_path / "pvf.png", grid_side=4)
    assert grid_p.is_file()

    clf = FallbackResidualCNN64(channels=(8, 16, 16, 32))
    targets = np.arange(30, dtype=np.int64) % 10
    agree = evaluate_classifier_agreement(clf, gen_imgs, targets, batch_size=16)
    assert 0.0 <= agree["overall_agreement"] <= 1.0
    assert len(agree["per_class_agreement"]) == 10


def test_end_to_end_run_vae_generation_study(tmp_path: Path) -> None:
    proc, splits = _create_mini_dataset_and_splits(tmp_path)
    vae = ConvVAE(latent_dim=8, channels=(8, 16, 16, 32))
    vae_ckpt = tmp_path / "vae_best.pt"
    save_checkpoint(
        vae_ckpt,
        model=vae,
        epoch=5,
        global_step=50,
        config={"experiment_name": "mini_vae"},
        extra={"model_config": vae.model_config()},
    )

    clf = FallbackResidualCNN64(channels=(8, 16, 16, 32))
    clf_ckpt = tmp_path / "clf_best.pt"
    save_checkpoint(
        clf_ckpt,
        model=clf,
        epoch=1,
        global_step=20,
        config={"model_config": clf.model_config()},
        extra={"model_config": clf.model_config()},
    )

    def _mock_extractor(imgs: np.ndarray) -> np.ndarray:
        flat = imgs.reshape(len(imgs), -1).astype(np.float64) / 255.0
        return flat[:, :24]

    cfg = {
        "experiment_name": "test_m2_vae_gen",
        "owner": "member_4",
        "seed": 42,
        "batch_size": 16,
        "vae_checkpoint": str(vae_ckpt),
        "processed_dir": str(proc),
        "splits_dir": str(splits),
        "generated_dir": str(tmp_path / "generated"),
        "figures_dir": str(tmp_path / "figures"),
        "tables_dir": str(tmp_path / "tables"),
        "runs_dir": str(tmp_path / "runs"),
        "num_unconditional_grid_samples": 64,
        "samples_per_class_grid": 2,
        "num_eval_samples": 20,
        "copy_check_queries": 10,
    }
    res = run_vae_generation_study(
        cfg,
        classifier_checkpoint=clf_ckpt,
        feature_extractor=_mock_extractor,
        device_preference="cpu",
    )
    assert "unconditional_fitted_gaussian" in res["fid_kid"]
    assert res["classifier_agreement"] is not None
    assert Path(res["table_path"]).is_file()
    assert (tmp_path / "runs" / "test_m2_vae_gen.json").is_file()
    assert (tmp_path / "generated" / "m1_vae_conditional_10pct" / "images_uint8.npy").is_file()
