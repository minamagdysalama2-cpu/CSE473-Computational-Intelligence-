"""Unit tests for Milestone 2 VAE generation, grids, latent Gaussians, and FID/KID math."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from src.milestone_1.vae.model import ConvVAE
from src.milestone_2.generation.image_grids import (
    save_class_conditional_grid,
    save_image_grid,
    save_reconstruction_comparison_grid,
    to_display_uint8_nhwc,
)
from src.milestone_2.generation.metrics import (
    compute_fid_from_features,
    compute_kid_from_features,
    evaluate_classifier_agreement,
)
from src.milestone_2.generation.model import (
    ClassConditionalLatentGaussian,
    VAEGeneratorWrapper,
)


def _tiny_vae(latent_dim: int = 16) -> ConvVAE:
    return ConvVAE(latent_dim=latent_dim, channels=(8, 16, 32, 64), use_residual=False)


def test_vae_generator_wrapper_prior_sampling_and_determinism() -> None:
    vae = _tiny_vae(latent_dim=16)
    wrapper = VAEGeneratorWrapper(vae, latent_dim=16)

    imgs_a, lbls_a = wrapper.sample_prior(6, seed=42, batch_size=4, device=torch.device("cpu"))
    imgs_b, lbls_b = wrapper.sample_prior(6, seed=42, batch_size=4, device=torch.device("cpu"))
    imgs_c, _ = wrapper.sample_prior(6, seed=99, batch_size=4, device=torch.device("cpu"))

    assert imgs_a.shape == (6, 64, 64, 3)
    assert imgs_a.dtype == np.uint8
    assert lbls_a.shape == (6,)
    assert np.all(lbls_a == -1)
    assert np.array_equal(imgs_a, imgs_b)
    assert np.array_equal(lbls_a, lbls_b)
    assert not np.array_equal(imgs_a, imgs_c)


def test_class_conditional_latent_gaussian_fit_save_load_and_sample(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    latent_dim = 16
    mu = np.vstack([rng.normal(loc=float(c), scale=0.3, size=(12, latent_dim)) for c in range(10)])
    labels = np.repeat(np.arange(10, dtype=np.int64), 12)

    sampler = ClassConditionalLatentGaussian.fit(
        mu, labels, source_label_regime="train_10pct", cov_reg_eps=1e-3
    )
    stats_path = sampler.save(tmp_path / "stats.npz")
    reloaded = ClassConditionalLatentGaussian.load(stats_path)

    assert reloaded.source_label_regime == "train_10pct"
    assert reloaded.latent_dim == latent_dim
    assert np.allclose(reloaded.means, sampler.means)

    vae = _tiny_vae(latent_dim=latent_dim)
    imgs_1, lbls_1 = reloaded.sample_images(vae, samples_per_class=2, seed=42, device=torch.device("cpu"))
    imgs_2, lbls_2 = reloaded.sample_images(vae, samples_per_class=2, seed=42, device=torch.device("cpu"))

    assert imgs_1.shape == (20, 64, 64, 3)
    assert imgs_1.dtype == np.uint8
    assert np.array_equal(lbls_1, np.repeat(np.arange(10, dtype=np.int64), 2))
    assert np.array_equal(imgs_1, imgs_2)
    assert np.array_equal(lbls_1, lbls_2)


def test_image_grids_nchw_nhwc_and_ambiguous_shape_rejection(tmp_path: Path) -> None:
    nchw = torch.rand(4, 3, 64, 64)
    nhwc_out = to_display_uint8_nhwc(nchw)
    assert nhwc_out.shape == (4, 64, 64, 3)
    assert nhwc_out.dtype == np.uint8

    with pytest.raises(ValueError, match="Ambiguous"):
        to_display_uint8_nhwc(np.zeros((2, 3, 3, 3), dtype=np.uint8))

    grid_p = save_image_grid(nchw, tmp_path / "grid.png", nrow=2, title="Test Grid")
    assert grid_p.is_file() and grid_p.stat().st_size > 0

    cond_imgs = np.zeros((20, 64, 64, 3), dtype=np.uint8)
    cond_lbls = np.repeat(np.arange(10, dtype=np.int64), 2)
    cond_p = save_class_conditional_grid(
        cond_imgs, cond_lbls, tmp_path / "cond.png", samples_per_class=2
    )
    assert cond_p.is_file() and cond_p.stat().st_size > 0

    cmp_p = save_reconstruction_comparison_grid(
        nchw, nchw, nchw, tmp_path / "cmp.png", column_labels=["a", "b", "c", "d"]
    )
    assert cmp_p.is_file() and cmp_p.stat().st_size > 0


def test_fid_and_kid_math_on_synthetic_features() -> None:
    rng = np.random.default_rng(42)
    real = rng.normal(loc=0.0, scale=1.0, size=(300, 64))
    same = rng.normal(loc=0.0, scale=1.0, size=(300, 64))
    shifted = rng.normal(loc=2.0, scale=1.5, size=(300, 64))

    fid_self = compute_fid_from_features(real, real)
    fid_same = compute_fid_from_features(real, same)
    fid_shifted = compute_fid_from_features(real, shifted)

    assert fid_self == pytest.approx(0.0, abs=1e-6)
    assert 0.0 <= fid_same < fid_shifted

    kid_same = compute_kid_from_features(real, same, num_subsets=10, subset_size=100, seed=42)
    kid_shifted = compute_kid_from_features(real, shifted, num_subsets=10, subset_size=100, seed=42)
    assert kid_same["kid_mean"] < kid_shifted["kid_mean"]
    assert kid_shifted["kid_subset_size"] == 100


def test_evaluate_classifier_agreement_smoke() -> None:
    class _FixedClassClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Always predicts class = round(mean_pixel * 9) clamped to [0, 9]
            b = x.shape[0]
            logits = torch.full((b, 10), -5.0, device=x.device)
            pred_cls = torch.clamp((x.mean(dim=(1, 2, 3)) * 9.0).round().long(), 0, 9)
            logits[torch.arange(b, device=x.device), pred_cls] = 5.0
            return logits + 0.0 * self.dummy

    imgs = np.zeros((20, 64, 64, 3), dtype=np.uint8)
    intended = np.repeat(np.arange(10, dtype=np.int64), 2)
    for i, c in enumerate(intended):
        # Make first 15 match intended class, last 5 intentionally mismatched
        val = int(round((c / 9.0) * 255)) if i < 15 else int(round((((c + 1) % 10) / 9.0) * 255))
        imgs[i] = val

    res = evaluate_classifier_agreement(
        _FixedClassClassifier(), imgs, intended, batch_size=8, device=torch.device("cpu")
    )
    assert res["overall_agreement"] == pytest.approx(0.75, abs=1e-6)
    assert len(res["off_class_indices"]) == 5
