"""Milestone 2 Step 3 generation wrappers and fitted latent Gaussians (reuses M1 ConvVAE)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Tuple, Union

import numpy as np
import torch
from torch import nn

from src.common.data_contracts.contracts import AUGMENTATION_ALLOWED_SPLITS, NUM_CLASSES
from src.common.utilities.device import get_device
from src.common.utilities.hashing import compute_sha256
from src.common.utilities.paths import PathLike, ensure_dir, resolve_path
from src.milestone_1.data import create_dataloader, load_canonical_arrays
from src.milestone_1.evaluation.image_grids import to_display_uint8_nhwc
from src.milestone_1.vae.evaluate import load_vae_from_checkpoint


def _fit_regularized_gaussian(
    latents: np.ndarray,
    *,
    cov_mode: str = "full",
    shrinkage: float = 0.05,
    cov_reg_eps: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit Gaussian N(mu, Sigma) with Cholesky factor L such that Sigma = L @ L.T is SPD."""
    x = np.asarray(latents, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"Expected 2D latents with at least 2 samples, got {x.shape}.")
    d = x.shape[1]
    mean = x.mean(axis=0)
    mode = cov_mode.lower()

    if mode == "diag":
        var = np.var(x, axis=0, ddof=1) + float(cov_reg_eps)
        cov = np.diag(var)
    elif mode in ("full", "shrinkage"):
        emp_cov = np.cov(x, rowvar=False)
        if emp_cov.ndim == 0:
            emp_cov = np.full((1, 1), float(emp_cov), dtype=np.float64)
        alpha = float(shrinkage) if mode == "shrinkage" or x.shape[0] <= d else min(float(shrinkage), 0.02)
        target_scale = max(float(np.trace(emp_cov)) / float(d), 1e-6)
        cov = (1.0 - alpha) * emp_cov + alpha * target_scale * np.eye(d, dtype=np.float64)
        cov = 0.5 * (cov + cov.T) + float(cov_reg_eps) * np.eye(d, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported cov_mode {cov_mode!r}; expected 'full', 'shrinkage', or 'diag'.")

    # Progressive jitter fallback guarantees positive-definiteness for Cholesky.
    jitter = 0.0
    chol: Optional[np.ndarray] = None
    for attempt in range(6):
        try:
            chol = np.linalg.cholesky(cov + jitter * np.eye(d, dtype=np.float64))
            if jitter > 0.0:
                cov = cov + jitter * np.eye(d, dtype=np.float64)
            break
        except np.linalg.LinAlgError:
            jitter = 1e-6 * (10.0 ** attempt)
    if chol is None:
        raise RuntimeError("Failed to compute positive-definite Cholesky factor for latent covariance.")
    return mean, cov, chol


@torch.no_grad()
def encode_split_latent_means(
    model: nn.Module,
    split: str,
    *,
    processed_dir: PathLike = "data/processed",
    splits_dir: PathLike = "data/splits",
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    batch_size: int = 128,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode unaugmented `train` or `train_10pct` images once to `(mu, labels)`."""
    if split not in AUGMENTATION_ALLOWED_SPLITS:
        raise ValueError(
            f"Generation fitting may only encode {AUGMENTATION_ALLOWED_SPLITS} (never VAL/TEST), got {split!r}."
        )
    if not hasattr(model, "encode"):
        raise TypeError("Model must expose `.encode(x) -> (mu, logvar)`.")

    dev = device or next(model.parameters()).device
    model.eval()
    if images is None or labels is None:
        images, labels = load_canonical_arrays(processed_dir)

    loader = create_dataloader(
        split=split,
        batch_size=int(batch_size),
        images=images,
        labels=labels,
        splits_dir=splits_dir,
        shuffle=False,
    )
    mus: list[np.ndarray] = []
    lbls: list[np.ndarray] = []
    for batch_x, batch_y in loader:
        mu, _ = model.encode(batch_x.to(dev))
        mus.append(mu.detach().cpu().numpy().astype(np.float32, copy=False))
        lbls.append(batch_y.detach().cpu().numpy().astype(np.int64, copy=False))
    return np.concatenate(mus, axis=0), np.concatenate(lbls, axis=0)


class DecoderGenerator:
    """Sampling wrapper over M1 `ConvVAE` or M2 `VAEGAN` decoder without retraining."""

    def __init__(
        self,
        model: nn.Module,
        *,
        latent_dim: Optional[int] = None,
        checkpoint_path: str = "",
        checkpoint_sha256: str = "",
    ) -> None:
        if not hasattr(model, "decode"):
            raise TypeError("Generator model must expose `.decode(z)`.")
        self.model = model
        self.latent_dim = int(latent_dim if latent_dim is not None else getattr(model, "latent_dim"))
        self.checkpoint_path = str(checkpoint_path)
        self.checkpoint_sha256 = str(checkpoint_sha256)

    @classmethod
    def from_vae_checkpoint(
        cls,
        checkpoint_path: PathLike,
        *,
        device: Optional[torch.device] = None,
    ) -> Tuple["DecoderGenerator", dict[str, Any]]:
        """Load Milestone 1 `ConvVAE` checkpoint cleanly for Step 3 generation."""
        dev = device or get_device()
        resolved = resolve_path(checkpoint_path)
        vae, payload = load_vae_from_checkpoint(resolved, device=dev)
        return (
            cls(
                vae,
                latent_dim=vae.latent_dim,
                checkpoint_path=str(resolved),
                checkpoint_sha256=compute_sha256(resolved),
            ),
            payload,
        )

    @torch.no_grad()
    def decode_latents(
        self,
        latents: Union[np.ndarray, torch.Tensor],
        *,
        batch_size: int = 128,
        device: Optional[torch.device] = None,
    ) -> np.ndarray:
        """Decode `[N, D]` latent matrix into `uint8` RGB `[N, 64, 64, 3]`."""
        dev = device or next(self.model.parameters()).device
        self.model.eval()
        z_t = (
            latents.detach().to(dtype=torch.float32)
            if isinstance(latents, torch.Tensor)
            else torch.from_numpy(np.asarray(latents, dtype=np.float32))
        )
        if z_t.ndim != 2 or z_t.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected latents of shape [N, {self.latent_dim}], got {tuple(z_t.shape)}."
            )
        chunks: list[np.ndarray] = []
        for start in range(0, int(z_t.shape[0]), int(batch_size)):
            decoded = self.model.decode(z_t[start : start + int(batch_size)].to(dev))
            chunks.append(to_display_uint8_nhwc(decoded, layout="nchw", value_range="unit"))
        return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 64, 64, 3), dtype=np.uint8)

    @torch.no_grad()
    def sample_prior(
        self,
        num_samples: int,
        *,
        seed: int = 42,
        batch_size: int = 128,
        device: Optional[torch.device] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample unconditional images from standard normal `N(0, I)`."""
        n = int(num_samples)
        if n <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}.")
        rng = np.random.default_rng(int(seed))
        z = rng.standard_normal(size=(n, self.latent_dim)).astype(np.float32)
        images = self.decode_latents(z, batch_size=batch_size, device=device)
        return images, np.full((n,), -1, dtype=np.int64)


class FittedLatentGaussian:
    """Unconditional latent Gaussian `N(mu, Sigma)` fitted to encoded TRAIN codes."""

    def __init__(
        self,
        *,
        mean: np.ndarray,
        covariance: np.ndarray,
        cholesky_factor: np.ndarray,
        cov_mode: str,
        num_samples_fitted: int,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)
        self.covariance = np.asarray(covariance, dtype=np.float64)
        self.cholesky_factor = np.asarray(cholesky_factor, dtype=np.float64)
        self.cov_mode = str(cov_mode)
        self.num_samples_fitted = int(num_samples_fitted)

    @classmethod
    def fit(
        cls,
        latents: np.ndarray,
        *,
        cov_mode: str = "full",
        shrinkage: float = 0.05,
        cov_reg_eps: float = 1e-4,
    ) -> "FittedLatentGaussian":
        mean, cov, chol = _fit_regularized_gaussian(
            latents, cov_mode=cov_mode, shrinkage=shrinkage, cov_reg_eps=cov_reg_eps
        )
        return cls(
            mean=mean,
            covariance=cov,
            cholesky_factor=chol,
            cov_mode=cov_mode,
            num_samples_fitted=int(latents.shape[0]),
        )

    def sample_latents(self, num_samples: int, *, seed: int = 42) -> np.ndarray:
        n = int(num_samples)
        if n <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}.")
        rng = np.random.default_rng(int(seed))
        eps = rng.standard_normal(size=(n, self.mean.shape[0]))
        z = self.mean[None, :] + eps @ self.cholesky_factor.T
        return z.astype(np.float32, copy=False)

    def sample_images(
        self,
        generator: DecoderGenerator,
        num_samples: int,
        *,
        seed: int = 42,
        batch_size: int = 128,
        device: Optional[torch.device] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        z = self.sample_latents(num_samples, seed=seed)
        imgs = generator.decode_latents(z, batch_size=batch_size, device=device)
        return imgs, np.full((int(num_samples),), -1, dtype=np.int64)

    def save(self, output_path: PathLike) -> Path:
        out = resolve_path(output_path)
        ensure_dir(out.parent)
        np.savez_compressed(
            out,
            mean=self.mean,
            covariance=self.covariance,
            cholesky_factor=self.cholesky_factor,
            cov_mode=np.array(self.cov_mode),
            num_samples_fitted=np.array(self.num_samples_fitted, dtype=np.int64),
        )
        return out

    @classmethod
    def load(cls, path: PathLike) -> "FittedLatentGaussian":
        with np.load(resolve_path(path)) as data:
            return cls(
                mean=data["mean"],
                covariance=data["covariance"],
                cholesky_factor=data["cholesky_factor"],
                cov_mode=str(data["cov_mode"].item()),
                num_samples_fitted=int(data["num_samples_fitted"].item()),
            )


class ClassConditionalLatentGaussian:
    """Per-class Gaussian `N(mu_c, Sigma_c)` fitted strictly on TRAIN or TRAIN_10%."""

    def __init__(
        self,
        *,
        means: np.ndarray,
        covariances: np.ndarray,
        cholesky_factors: np.ndarray,
        class_counts: np.ndarray,
        cov_mode: str,
        source_label_regime: str,
    ) -> None:
        self.means = np.asarray(means, dtype=np.float64)
        self.covariances = np.asarray(covariances, dtype=np.float64)
        self.cholesky_factors = np.asarray(cholesky_factors, dtype=np.float64)
        self.class_counts = np.asarray(class_counts, dtype=np.int64)
        self.cov_mode = str(cov_mode)
        self.source_label_regime = str(source_label_regime)

    @classmethod
    def fit(
        cls,
        latents: np.ndarray,
        labels: np.ndarray,
        *,
        num_classes: int = NUM_CLASSES,
        cov_mode: str = "shrinkage",
        shrinkage: float = 0.05,
        cov_reg_eps: float = 1e-4,
        source_label_regime: str = "train_100pct",
    ) -> "ClassConditionalLatentGaussian":
        d = int(latents.shape[1])
        means = np.zeros((num_classes, d), dtype=np.float64)
        covs = np.zeros((num_classes, d, d), dtype=np.float64)
        chols = np.zeros((num_classes, d, d), dtype=np.float64)
        counts = np.zeros((num_classes,), dtype=np.int64)

        for c in range(num_classes):
            mask = labels == c
            n_c = int(mask.sum())
            if n_c < 2:
                raise ValueError(f"Class {c} requires >= 2 samples to fit Gaussian, found {n_c}.")
            mu_c, cov_c, chol_c = _fit_regularized_gaussian(
                latents[mask], cov_mode=cov_mode, shrinkage=shrinkage, cov_reg_eps=cov_reg_eps
            )
            means[c] = mu_c
            covs[c] = cov_c
            chols[c] = chol_c
            counts[c] = n_c

        return cls(
            means=means,
            covariances=covs,
            cholesky_factors=chols,
            class_counts=counts,
            cov_mode=cov_mode,
            source_label_regime=source_label_regime,
        )

    def sample_balanced(
        self,
        generator: DecoderGenerator,
        *,
        samples_per_class: int,
        seed: int = 42,
        batch_size: int = 128,
        device: Optional[torch.device] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample exactly `samples_per_class` images for each of the 10 classes."""
        n_c = int(samples_per_class)
        if n_c <= 0:
            raise ValueError(f"samples_per_class must be positive, got {samples_per_class}.")
        num_classes, d = self.means.shape
        rng = np.random.default_rng(int(seed))

        z_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        for c in range(num_classes):
            eps = rng.standard_normal(size=(n_c, d))
            z_c = self.means[c][None, :] + eps @ self.cholesky_factors[c].T
            z_parts.append(z_c.astype(np.float32, copy=False))
            y_parts.append(np.full((n_c,), c, dtype=np.int64))

        z_all = np.concatenate(z_parts, axis=0)
        y_all = np.concatenate(y_parts, axis=0)
        imgs = generator.decode_latents(z_all, batch_size=batch_size, device=device)
        return imgs, y_all

    def save(self, output_path: PathLike) -> Path:
        out = resolve_path(output_path)
        ensure_dir(out.parent)
        np.savez_compressed(
            out,
            means=self.means,
            covariances=self.covariances,
            cholesky_factors=self.cholesky_factors,
            class_counts=self.class_counts,
            cov_mode=np.array(self.cov_mode),
            source_label_regime=np.array(self.source_label_regime),
        )
        return out

    @classmethod
    def load(cls, path: PathLike) -> "ClassConditionalLatentGaussian":
        with np.load(resolve_path(path)) as data:
            return cls(
                means=data["means"],
                covariances=data["covariances"],
                cholesky_factors=data["cholesky_factors"],
                class_counts=data["class_counts"],
                cov_mode=str(data["cov_mode"].item()),
                source_label_regime=str(data["source_label_regime"].item()),
            )
