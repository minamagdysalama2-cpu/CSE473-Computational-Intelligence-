"""Unconditional and class-conditional latent distribution fitting & decoding for Milestone 2.

Implements:
- Standard normal prior `z ~ N(0, I)` decoding via Milestone 1 `ConvVAE` or Milestone 2 `VAEGAN`.
- Empirical global Gaussian `N(mu, Sigma)` fitted strictly on unaugmented `TRAIN` encoder means
  with Cholesky sampling `z = mu + eps @ L.T` (`ledoit_wolf`, `shrinkage`, `full`, or `diag`).
- Class-conditional latent distributions (`gaussian` per class or multi-component `gmm` per class)
  with strict label-regime isolation (`train_100pct` vs `train_10pct`, never `val` or `test`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional, Sequence, Tuple

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.mixture import GaussianMixture
import torch
from torch import nn

from src.common.data_contracts.contracts import AUGMENTATION_ALLOWED_SPLITS, NUM_CLASSES
from src.common.utilities.device import get_device
from src.common.utilities.hashing import compute_sha256
from src.common.utilities.paths import PathLike, resolve_path
from src.milestone_1.data import create_dataloader, load_canonical_arrays
from src.milestone_1.evaluation.image_grids import to_display_uint8_nhwc
from src.milestone_1.vae.evaluate import load_vae_from_checkpoint

CovarianceMode = Literal["ledoit_wolf", "shrinkage", "full", "diag"]
ConditionalMethod = Literal["gaussian", "gmm"]


def _cholesky_with_jitter(cov: np.ndarray, *, base_eps: float = 1e-5) -> Tuple[np.ndarray, np.ndarray]:
    """Compute lower-triangular Cholesky factor `L` (`Sigma = L @ L.T`) with SPD jitter fallback."""
    sym_cov = 0.5 * (cov + cov.T)
    d = sym_cov.shape[0]
    eye = np.eye(d, dtype=np.float64)
    for attempt in range(8):
        jitter = 0.0 if attempt == 0 else float(base_eps) * (10.0 ** (attempt - 1))
        candidate = sym_cov + jitter * eye
        try:
            chol = np.linalg.cholesky(candidate)
            return candidate, chol
        except np.linalg.LinAlgError:
            continue
    # Eigenvalue floor fallback if severely ill-conditioned.
    eigvals, eigvecs = np.linalg.eigh(sym_cov)
    floored = np.maximum(eigvals, base_eps)
    repaired = (eigvecs * floored) @ eigvecs.T
    repaired = 0.5 * (repaired + repaired.T) + base_eps * eye
    return repaired, np.linalg.cholesky(repaired)


def fit_regularized_gaussian(
    latents: np.ndarray,
    *,
    cov_mode: CovarianceMode = "ledoit_wolf",
    shrinkage: float = 0.05,
    cov_reg_eps: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit `N(mu, Sigma)` to `[N, D]` latent means and return `(mean, cov, chol_L, applied_shrinkage)`.

    Justification of covariance modes:
    - `ledoit_wolf`: analytical optimal linear shrinkage toward scaled identity; well-conditioned
      even when `N < D` (such as `~112` codes/class in `D=128` for 10% label experiments).
    - `diag`: axis-aligned per-dimension variance (zero off-diagonal parameters), lowest variance
      estimator for very small per-class sample counts.
    - `shrinkage`: fixed convex shrinkage `(1 - alpha) * S + alpha * (Tr(S)/D) * I`.
    - `full`: empirical covariance `S + eps * I` (suitable when `N >> D`, e.g., 11,226 global TRAIN codes).
    """
    x = np.asarray(latents, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"Expected 2D latent array `[N >= 2, D]`, got shape {x.shape}.")

    n_samples, dim = x.shape
    mean = x.mean(axis=0)
    mode = str(cov_mode).lower()
    applied_shrinkage = 0.0

    if mode == "diag":
        var = np.var(x, axis=0, ddof=1) + float(cov_reg_eps)
        cov = np.diag(var)
        applied_shrinkage = 1.0
    elif mode == "ledoit_wolf":
        lw = LedoitWolf(assume_centered=False)
        lw.fit(x)
        mean = np.asarray(lw.location_, dtype=np.float64)
        cov = np.asarray(lw.covariance_, dtype=np.float64) + float(cov_reg_eps) * np.eye(
            dim, dtype=np.float64
        )
        applied_shrinkage = float(lw.shrinkage_)
    elif mode in ("shrinkage", "full"):
        emp_cov = np.cov(x, rowvar=False)
        if emp_cov.ndim == 0:
            emp_cov = np.full((1, 1), float(emp_cov), dtype=np.float64)
        if mode == "full" and n_samples > dim:
            alpha = 0.0
        else:
            alpha = float(shrinkage) if mode == "shrinkage" else max(float(shrinkage), 0.1)
        alpha = float(np.clip(alpha, 0.0, 1.0))
        scale = max(float(np.trace(emp_cov)) / float(dim), 1e-6)
        cov = (1.0 - alpha) * emp_cov + alpha * scale * np.eye(dim, dtype=np.float64)
        cov = cov + float(cov_reg_eps) * np.eye(dim, dtype=np.float64)
        applied_shrinkage = alpha
    else:
        raise ValueError(
            f"Unsupported cov_mode {cov_mode!r}; choose 'ledoit_wolf', 'shrinkage', 'full', or 'diag'."
        )

    cov_spd, chol = _cholesky_with_jitter(cov, base_eps=max(float(cov_reg_eps), 1e-6))
    return mean, cov_spd, chol, applied_shrinkage


@torch.no_grad()
def encode_train_latent_codes(
    model: nn.Module,
    split: str = "train",
    *,
    processed_dir: PathLike = "data/processed",
    splits_dir: PathLike = "data/splits",
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    batch_size: int = 128,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode unaugmented `train` or `train_10pct` images once to `(mu, logvar, labels)`.

    Strictly rejects `val` and `test` splits to prevent evaluation leakage.
    """
    if split not in AUGMENTATION_ALLOWED_SPLITS:
        raise ValueError(
            f"Latent distribution fitting is strictly restricted to {AUGMENTATION_ALLOWED_SPLITS} "
            f"(never VAL or TEST); got split={split!r}."
        )
    if not hasattr(model, "encode"):
        raise TypeError("Encoder model must implement `.encode(x) -> (mu, logvar)`.")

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

    mu_chunks: list[np.ndarray] = []
    lv_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    for batch_x, batch_y in loader:
        mu, logvar = model.encode(batch_x.to(dev, non_blocking=True))
        mu_chunks.append(mu.detach().float().cpu().numpy())
        lv_chunks.append(logvar.detach().float().cpu().numpy())
        y_chunks.append(batch_y.detach().cpu().numpy().astype(np.int64, copy=False))

    return (
        np.concatenate(mu_chunks, axis=0),
        np.concatenate(lv_chunks, axis=0),
        np.concatenate(y_chunks, axis=0),
    )


class LatentDecoderGenerator:
    """Deterministic batched decoder wrapper over Milestone 1 `ConvVAE` or Milestone 2 `VAEGAN`."""

    def __init__(
        self,
        model: nn.Module,
        *,
        latent_dim: Optional[int] = None,
        checkpoint_path: str = "",
        checkpoint_sha256: str = "",
    ) -> None:
        if not hasattr(model, "decode"):
            raise TypeError("Generator model must expose `.decode(z) -> Tensor[B, 3, 64, 64]`.")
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
    ) -> Tuple["LatentDecoderGenerator", dict[str, Any]]:
        """Load selected Milestone 1 `ConvVAE` checkpoint in eval mode without retraining."""
        resolved = resolve_path(checkpoint_path)
        dev = device or get_device()
        vae, payload = load_vae_from_checkpoint(resolved, device=dev)
        vae.eval()
        sha = compute_sha256(resolved)
        return (
            cls(
                vae,
                latent_dim=vae.latent_dim,
                checkpoint_path=str(resolved),
                checkpoint_sha256=sha,
            ),
            payload,
        )

    @torch.no_grad()
    def decode_latents(
        self,
        latents: np.ndarray | torch.Tensor,
        *,
        batch_size: int = 128,
        device: Optional[torch.device] = None,
    ) -> np.ndarray:
        """Decode `[N, D]` latent vectors to `[N, 64, 64, 3]` `uint8` RGB images."""
        dev = device or next(self.model.parameters()).device
        self.model.eval()
        z_arr = (
            latents.detach().float().cpu().numpy()
            if isinstance(latents, torch.Tensor)
            else np.asarray(latents, dtype=np.float32)
        )
        if z_arr.ndim != 2 or z_arr.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected latents of shape `[N, {self.latent_dim}]`, got {z_arr.shape}."
            )
        if len(z_arr) == 0:
            return np.empty((0, 64, 64, 3), dtype=np.uint8)

        decoded_batches: list[np.ndarray] = []
        step = max(1, int(batch_size))
        for start in range(0, len(z_arr), step):
            z_t = torch.from_numpy(z_arr[start : start + step]).to(dev)
            x_hat = self.model.decode(z_t).clamp(0.0, 1.0)
            decoded_batches.append(
                to_display_uint8_nhwc(x_hat, layout="nchw", value_range="unit")
            )
        return np.concatenate(decoded_batches, axis=0)

    def sample_prior_n01(
        self,
        num_samples: int,
        *,
        seed: int = 42,
        batch_size: int = 128,
        device: Optional[torch.device] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample `z ~ N(0, I)` and return `(images_uint8_nhwc, latents_float32)`."""
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}.")
        rng = np.random.default_rng(int(seed))
        z = rng.standard_normal(size=(int(num_samples), self.latent_dim)).astype(np.float32)
        imgs = self.decode_latents(z, batch_size=batch_size, device=device)
        return imgs, z


@dataclass
class FittedLatentGaussian:
    """Single unconditional Gaussian `N(mu, Sigma)` fitted to unaugmented `TRAIN` codes."""

    mean: np.ndarray
    cov: np.ndarray
    chol: np.ndarray
    cov_mode: str
    applied_shrinkage: float
    num_train_codes: int

    @property
    def latent_dim(self) -> int:
        return int(self.mean.shape[0])

    @classmethod
    def fit(
        cls,
        train_latents: np.ndarray,
        *,
        cov_mode: CovarianceMode = "ledoit_wolf",
        shrinkage: float = 0.05,
        cov_reg_eps: float = 1e-4,
    ) -> "FittedLatentGaussian":
        mean, cov, chol, sh = fit_regularized_gaussian(
            train_latents,
            cov_mode=cov_mode,
            shrinkage=shrinkage,
            cov_reg_eps=cov_reg_eps,
        )
        return cls(
            mean=mean,
            cov=cov,
            chol=chol,
            cov_mode=str(cov_mode),
            applied_shrinkage=sh,
            num_train_codes=int(len(train_latents)),
        )

    def sample_latents(self, num_samples: int, *, seed: int = 42) -> np.ndarray:
        """Sample `z = mu + eps @ L.T` where `eps ~ N(0, I)` and `Sigma = L @ L.T`."""
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}.")
        rng = np.random.default_rng(int(seed))
        eps = rng.standard_normal(size=(int(num_samples), self.latent_dim))
        z = self.mean[None, :] + eps @ self.chol.T
        return z.astype(np.float32)

    def sample_images(
        self,
        generator: LatentDecoderGenerator,
        num_samples: int,
        *,
        seed: int = 42,
        batch_size: int = 128,
        device: Optional[torch.device] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        z = self.sample_latents(num_samples, seed=seed)
        imgs = generator.decode_latents(z, batch_size=batch_size, device=device)
        return imgs, z

    def metadata(self) -> dict[str, Any]:
        return {
            "distribution": "fitted_global_gaussian",
            "latent_dim": self.latent_dim,
            "cov_mode": self.cov_mode,
            "applied_shrinkage": round(float(self.applied_shrinkage), 6),
            "num_train_codes": self.num_train_codes,
        }


class ClassConditionalLatentDistribution:
    """Per-class Gaussian or GMM fitted strictly on `TRAIN` (`100%`) or `TRAIN_10PCT` (`10%`) codes."""

    def __init__(
        self,
        *,
        method: ConditionalMethod,
        cov_mode: str,
        source_label_regime: str,
        latent_dim: int,
        class_sample_counts: Dict[int, int],
        gaussians: Optional[Dict[int, FittedLatentGaussian]] = None,
        gmms: Optional[Dict[int, GaussianMixture]] = None,
        n_components: int = 1,
    ) -> None:
        if source_label_regime not in ("train_100pct", "train_10pct"):
            raise ValueError(
                f"source_label_regime must be 'train_100pct' or 'train_10pct', got {source_label_regime!r}."
            )
        self.method = method
        self.cov_mode = str(cov_mode)
        self.source_label_regime = source_label_regime
        self.latent_dim = int(latent_dim)
        self.class_sample_counts = dict(class_sample_counts)
        self.gaussians = gaussians or {}
        self.gmms = gmms or {}
        self.n_components = int(n_components)

    @classmethod
    def fit(
        cls,
        train_latents: np.ndarray,
        train_labels: np.ndarray,
        *,
        source_label_regime: str,
        method: ConditionalMethod = "gaussian",
        cov_mode: CovarianceMode = "ledoit_wolf",
        shrinkage: float = 0.05,
        cov_reg_eps: float = 1e-4,
        n_components: int = 2,
        num_classes: int = NUM_CLASSES,
        seed: int = 42,
    ) -> "ClassConditionalLatentDistribution":
        """Fit one regularized Gaussian or small GMM per class on labelled TRAIN codes only."""
        x = np.asarray(train_latents, dtype=np.float64)
        y = np.asarray(train_labels, dtype=np.int64)
        if x.ndim != 2 or y.ndim != 1 or len(x) != len(y):
            raise ValueError(
                f"Mismatched latent/label shapes: latents={x.shape}, labels={y.shape}."
            )

        dim = int(x.shape[1])
        counts: Dict[int, int] = {}
        gaussians: Dict[int, FittedLatentGaussian] = {}
        gmms: Dict[int, GaussianMixture] = {}
        resolved_method: ConditionalMethod = "gmm" if str(method).lower() == "gmm" else "gaussian"

        # In 10% experiments (~112 samples/class in D=128), full sample covariance is singular (N < D),
        # so automatically upgrade 'full' to 'ledoit_wolf' shrinkage unless 'diag' was requested.
        effective_cov_mode: CovarianceMode = cov_mode
        if source_label_regime == "train_10pct" and cov_mode == "full":
            effective_cov_mode = "ledoit_wolf"

        for c in range(int(num_classes)):
            cls_codes = x[y == c]
            if len(cls_codes) < 2:
                raise ValueError(
                    f"Class {c} has only {len(cls_codes)} samples in {source_label_regime}; need >= 2."
                )
            counts[c] = int(len(cls_codes))
            if resolved_method == "gaussian":
                gaussians[c] = FittedLatentGaussian.fit(
                    cls_codes,
                    cov_mode=effective_cov_mode,
                    shrinkage=shrinkage,
                    cov_reg_eps=cov_reg_eps,
                )
            else:
                k = min(max(1, int(n_components)), max(1, len(cls_codes) // 4))
                gmm_cov = "diag" if (effective_cov_mode == "diag" or len(cls_codes) <= dim * k) else "full"
                gmm = GaussianMixture(
                    n_components=k,
                    covariance_type=gmm_cov,
                    reg_covar=max(float(cov_reg_eps), 1e-3),
                    random_state=int(seed) + c,
                    max_iter=150,
                )
                gmm.fit(cls_codes)
                gmms[c] = gmm

        return cls(
            method=resolved_method,
            cov_mode=str(effective_cov_mode),
            source_label_regime=source_label_regime,
            latent_dim=dim,
            class_sample_counts=counts,
            gaussians=gaussians,
            gmms=gmms,
            n_components=1 if resolved_method == "gaussian" else int(n_components),
        )

    def sample_class_latents(
        self,
        class_label: int,
        num_samples: int,
        *,
        seed: int = 42,
    ) -> np.ndarray:
        """Sample `[num_samples, D]` latent vectors conditioned on `class_label`."""
        c = int(class_label)
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}.")

        if self.method == "gaussian":
            if c not in self.gaussians:
                raise KeyError(f"Class {c} not fitted in ClassConditionalLatentDistribution.")
            return self.gaussians[c].sample_latents(num_samples, seed=seed)

        if c not in self.gmms:
            raise KeyError(f"Class {c} not fitted in GMM ClassConditionalLatentDistribution.")
        gmm = self.gmms[c]
        rng = np.random.default_rng(int(seed))
        comp_ids = rng.choice(gmm.n_components, size=int(num_samples), p=gmm.weights_)
        z = np.empty((int(num_samples), self.latent_dim), dtype=np.float64)
        for comp in range(gmm.n_components):
            mask = comp_ids == comp
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            mean_k = gmm.means_[comp]
            if gmm.covariance_type == "diag":
                std_k = np.sqrt(gmm.covariances_[comp])
                z[mask] = mean_k[None, :] + rng.standard_normal((cnt, self.latent_dim)) * std_k[None, :]
            else:
                _, chol_k = _cholesky_with_jitter(gmm.covariances_[comp])
                z[mask] = mean_k[None, :] + rng.standard_normal((cnt, self.latent_dim)) @ chol_k.T
        return z.astype(np.float32)

    def sample_for_class_counts(
        self,
        generator: LatentDecoderGenerator,
        per_class_counts: Sequence[int],
        *,
        seed: int = 42,
        batch_size: int = 128,
        device: Optional[torch.device] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate exact requested counts per class -> `(images_uint8_nhwc, labels_int64, latents_fp32)`."""
        z_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        for cls_idx, count in enumerate(per_class_counts):
            cnt = int(count)
            if cnt <= 0:
                continue
            z_c = self.sample_class_latents(cls_idx, cnt, seed=int(seed) + 997 * (cls_idx + 1))
            z_parts.append(z_c)
            y_parts.append(np.full((cnt,), cls_idx, dtype=np.int64))

        if not z_parts:
            return (
                np.empty((0, 64, 64, 3), dtype=np.uint8),
                np.empty((0,), dtype=np.int64),
                np.empty((0, self.latent_dim), dtype=np.float32),
            )

        z_all = np.concatenate(z_parts, axis=0)
        y_all = np.concatenate(y_parts, axis=0)
        imgs = generator.decode_latents(z_all, batch_size=batch_size, device=device)
        return imgs, y_all, z_all

    def sample_balanced(
        self,
        generator: LatentDecoderGenerator,
        *,
        samples_per_class: int,
        seed: int = 42,
        batch_size: int = 128,
        device: Optional[torch.device] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample equal counts across all fitted classes."""
        n_cls = len(self.class_sample_counts)
        counts = [int(samples_per_class)] * n_cls
        return self.sample_for_class_counts(
            generator,
            counts,
            seed=seed,
            batch_size=batch_size,
            device=device,
        )

    def metadata(self) -> dict[str, Any]:
        mean_shrink = (
            float(np.mean([g.applied_shrinkage for g in self.gaussians.values()]))
            if self.gaussians
            else None
        )
        return {
            "distribution": f"class_conditional_{self.method}",
            "method": self.method,
            "cov_mode": self.cov_mode,
            "source_label_regime": self.source_label_regime,
            "latent_dim": self.latent_dim,
            "n_components": self.n_components,
            "mean_applied_shrinkage": round(mean_shrink, 6) if mean_shrink is not None else None,
            "fitted_train_class_counts": {str(k): v for k, v in self.class_sample_counts.items()},
        }
