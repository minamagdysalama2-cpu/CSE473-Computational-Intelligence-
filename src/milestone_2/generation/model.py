"""Milestone 2 VAE generation wrappers and class-conditional latent samplers.

Reuses Member 2's `ConvVAE` directly without duplicating VAE architecture code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn

from src.common.data_contracts.contracts import NUM_CLASSES
from src.common.utilities.device import get_device
from src.common.utilities.paths import PathLike, ensure_dir, resolve_path
from src.milestone_1.vae.evaluate import load_vae_from_checkpoint
from src.milestone_1.vae.model import ConvVAE


def _float_nchw_to_uint8_nhwc(batch_nchw: torch.Tensor) -> np.ndarray:
    """Convert `[B, 3, H, W]` float in `[0, 1]` to contiguous `uint8` `[B, H, W, 3]`."""
    arr = batch_nchw.detach().cpu().clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy()
    return np.ascontiguousarray(np.round(arr * 255.0).astype(np.uint8))


class VAEGeneratorWrapper:
    """Thin sampling wrapper around a trained `ConvVAE` (or `VAEGAN` exposing `.decode`)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        latent_dim: Optional[int] = None,
        checkpoint_path: str = "",
        checkpoint_sha256: str = "",
    ) -> None:
        if not hasattr(model, "decode"):
            raise TypeError("Generator model must expose a `.decode(z)` method.")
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
    ) -> Tuple["VAEGeneratorWrapper", dict[str, Any]]:
        """Load Member 2's trained `ConvVAE` checkpoint into a generation wrapper."""
        from src.common.utilities.hashing import compute_sha256

        dev = device or get_device()
        resolved = resolve_path(checkpoint_path)
        vae, payload = load_vae_from_checkpoint(resolved, device=dev)
        wrapper = cls(
            vae,
            latent_dim=vae.latent_dim,
            checkpoint_path=str(resolved),
            checkpoint_sha256=compute_sha256(resolved),
        )
        return wrapper, payload

    @torch.no_grad()
    def decode_latents(
        self,
        latents: Union[np.ndarray, torch.Tensor],
        *,
        batch_size: int = 128,
        device: Optional[torch.device] = None,
    ) -> np.ndarray:
        """Decode latent matrix `[N, D]` into `uint8` RGB images `[N, 64, 64, 3]`."""
        dev = device or next(self.model.parameters()).device
        self.model.eval()

        z_tensor = (
            latents.detach().to(dtype=torch.float32)
            if isinstance(latents, torch.Tensor)
            else torch.from_numpy(np.asarray(latents, dtype=np.float32))
        )
        if z_tensor.ndim != 2 or z_tensor.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected latents of shape [N, {self.latent_dim}], got {tuple(z_tensor.shape)}."
            )

        out_batches: list[np.ndarray] = []
        n = int(z_tensor.shape[0])
        for start in range(0, n, int(batch_size)):
            z_chunk = z_tensor[start : start + int(batch_size)].to(dev)
            decoded = self.model.decode(z_chunk)
            out_batches.append(_float_nchw_to_uint8_nhwc(decoded))
        return np.concatenate(out_batches, axis=0) if out_batches else np.empty((0, 64, 64, 3), dtype=np.uint8)

    @torch.no_grad()
    def sample_prior(
        self,
        num_samples: int,
        *,
        seed: int = 42,
        batch_size: int = 128,
        device: Optional[torch.device] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample `num_samples` unconditional images from standard normal prior `N(0, I)`."""
        n = int(num_samples)
        if n <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}.")
        rng = np.random.default_rng(int(seed))
        z = rng.standard_normal(size=(n, self.latent_dim)).astype(np.float32)
        images = self.decode_latents(z, batch_size=batch_size, device=device)
        dummy_labels = np.full((n,), -1, dtype=np.int64)
        return images, dummy_labels


class ClassConditionalLatentGaussian:
    """Per-class regularized Gaussian sampler `N(mu_c, Sigma_c + eps * I)` over encoder means.

    Supports both full-label (`train_100pct`) and 10%-label (`train_10pct`) regimes cleanly
    with explicit regime tracking so 10%-label experiments never leak the remaining 90% labels.
    """

    def __init__(
        self,
        *,
        means: np.ndarray,
        covariances: np.ndarray,
        cholesky_factors: np.ndarray,
        class_counts: np.ndarray,
        cov_reg_eps: float,
        source_label_regime: str,
    ) -> None:
        self.means = np.asarray(means, dtype=np.float64)
        self.covariances = np.asarray(covariances, dtype=np.float64)
        self.cholesky_factors = np.asarray(cholesky_factors, dtype=np.float64)
        self.class_counts = np.asarray(class_counts, dtype=np.int64)
        self.cov_reg_eps = float(cov_reg_eps)
        self.source_label_regime = str(source_label_regime)

        self.num_classes = int(self.means.shape[0])
        self.latent_dim = int(self.means.shape[1])

    @classmethod
    def fit(
        cls,
        mu: np.ndarray,
        labels: np.ndarray,
        *,
        source_label_regime: str = "train_100pct",
        cov_reg_eps: float = 1e-3,
        num_classes: int = NUM_CLASSES,
    ) -> "ClassConditionalLatentGaussian":
        """Fit per-class regularized Gaussians strictly on the supplied `(mu, labels)` split."""
        if source_label_regime not in ("train_100pct", "train_10pct"):
            raise ValueError(
                "source_label_regime must be 'train_100pct' or 'train_10pct', "
                f"got {source_label_regime!r}."
            )
        mu_arr = np.asarray(mu, dtype=np.float64)
        lbl_arr = np.asarray(labels, dtype=np.int64)
        if mu_arr.ndim != 2:
            raise ValueError(f"Expected 2D latent array [N, D], got shape {mu_arr.shape}.")
        if lbl_arr.ndim != 1 or len(lbl_arr) != len(mu_arr):
            raise ValueError(f"Labels shape {lbl_arr.shape} does not match mu count {len(mu_arr)}.")
        if cov_reg_eps <= 0.0:
            raise ValueError(f"cov_reg_eps must be > 0, got {cov_reg_eps}.")

        latent_dim = int(mu_arr.shape[1])
        means = np.zeros((num_classes, latent_dim), dtype=np.float64)
        covs = np.zeros((num_classes, latent_dim, latent_dim), dtype=np.float64)
        chols = np.zeros((num_classes, latent_dim, latent_dim), dtype=np.float64)
        counts = np.zeros((num_classes,), dtype=np.int64)
        eye = np.eye(latent_dim, dtype=np.float64)

        for c in range(num_classes):
            cls_mu = mu_arr[lbl_arr == c]
            n_c = int(len(cls_mu))
            if n_c == 0:
                raise ValueError(f"Class {c} has 0 samples in {source_label_regime!r}; cannot fit Gaussian.")
            counts[c] = n_c
            means[c] = cls_mu.mean(axis=0)

            if n_c > 1:
                centered = cls_mu - means[c]
                emp_cov = (centered.T @ centered) / float(n_c - 1)
            else:
                emp_cov = np.zeros((latent_dim, latent_dim), dtype=np.float64)

            reg_cov = 0.5 * (emp_cov + emp_cov.T) + float(cov_reg_eps) * eye
            # Ensure numerical PSD for Cholesky factorization
            jitter = 0.0
            for _ in range(6):
                try:
                    chol = np.linalg.cholesky(reg_cov + jitter * eye)
                    break
                except np.linalg.LinAlgError:
                    jitter = max(1e-6, jitter * 10.0) if jitter > 0.0 else float(cov_reg_eps)
            else:
                eigvals, eigvecs = np.linalg.eigh(reg_cov)
                eigvals = np.maximum(eigvals, float(cov_reg_eps))
                reg_cov = (eigvecs * eigvals) @ eigvecs.T
                chol = np.linalg.cholesky(reg_cov)

            covs[c] = reg_cov
            chols[c] = chol

        return cls(
            means=means,
            covariances=covs,
            cholesky_factors=chols,
            class_counts=counts,
            cov_reg_eps=cov_reg_eps,
            source_label_regime=source_label_regime,
        )

    def sample_latents_for_labels(
        self,
        target_labels: Sequence[int] | np.ndarray,
        *,
        seed: int = 42,
        temperature: float = 1.0,
    ) -> np.ndarray:
        """Deterministically sample latent vectors `[N, D]` for arbitrary class labels."""
        lbls = np.asarray(target_labels, dtype=np.int64)
        if lbls.ndim != 1:
            raise ValueError(f"target_labels must be 1D, got shape {lbls.shape}.")
        if lbls.size > 0 and (int(lbls.min()) < 0 or int(lbls.max()) >= self.num_classes):
            raise ValueError(f"target_labels out of range [0, {self.num_classes - 1}].")

        rng = np.random.default_rng(int(seed))
        z = np.empty((len(lbls), self.latent_dim), dtype=np.float32)
        scale = float(temperature)
        for c in range(self.num_classes):
            mask = np.where(lbls == c)[0]
            if mask.size == 0:
                continue
            eps = rng.standard_normal(size=(mask.size, self.latent_dim))
            samples_c = self.means[c] + scale * (eps @ self.cholesky_factors[c].T)
            z[mask] = samples_c.astype(np.float32)
        return z

    def sample_balanced_latents(
        self,
        samples_per_class: int,
        *,
        seed: int = 42,
        temperature: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample equal counts per class `[0..num_classes-1]` in canonical class order."""
        k = int(samples_per_class)
        if k <= 0:
            raise ValueError(f"samples_per_class must be positive, got {samples_per_class}.")
        labels = np.repeat(np.arange(self.num_classes, dtype=np.int64), k)
        z = self.sample_latents_for_labels(labels, seed=seed, temperature=temperature)
        return z, labels

    def sample_images(
        self,
        generator: Union[VAEGeneratorWrapper, ConvVAE, nn.Module],
        *,
        samples_per_class: int,
        seed: int = 42,
        batch_size: int = 128,
        device: Optional[torch.device] = None,
        temperature: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample balanced class-conditional `uint8` RGB images `[C*K, 64, 64, 3]` and labels."""
        wrapper = (
            generator
            if isinstance(generator, VAEGeneratorWrapper)
            else VAEGeneratorWrapper(generator, latent_dim=self.latent_dim)
        )
        z, labels = self.sample_balanced_latents(
            samples_per_class=samples_per_class,
            seed=seed,
            temperature=temperature,
        )
        images = wrapper.decode_latents(z, batch_size=batch_size, device=device)
        return images, labels

    def save(self, output_path: PathLike) -> Path:
        """Persist fitted class-conditional Gaussian parameters to a `.npz` file."""
        target = resolve_path(output_path)
        ensure_dir(target.parent)
        np.savez(
            target,
            means=self.means,
            covariances=self.covariances,
            cholesky_factors=self.cholesky_factors,
            class_counts=self.class_counts,
            cov_reg_eps=np.array(self.cov_reg_eps, dtype=np.float64),
            source_label_regime=np.array(self.source_label_regime),
        )
        return target

    @classmethod
    def load(cls, path: PathLike) -> "ClassConditionalLatentGaussian":
        """Load fitted class-conditional Gaussian parameters from a `.npz` file."""
        resolved = resolve_path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Latent Gaussian stats file not found: {resolved}")
        data = np.load(resolved, allow_pickle=False)
        return cls(
            means=data["means"],
            covariances=data["covariances"],
            cholesky_factors=data["cholesky_factors"],
            class_counts=data["class_counts"],
            cov_reg_eps=float(data["cov_reg_eps"]),
            source_label_regime=str(data["source_label_regime"].item()),
        )

    def summary_dict(self) -> dict[str, Any]:
        """Return lightweight JSON-serializable summary of fitted latent statistics."""
        return {
            "source_label_regime": self.source_label_regime,
            "num_classes": self.num_classes,
            "latent_dim": self.latent_dim,
            "cov_reg_eps": self.cov_reg_eps,
            "class_counts": {str(c): int(self.class_counts[c]) for c in range(self.num_classes)},
        }
