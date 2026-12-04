"""Classifier datasets and dataloaders for cached VAE latent means and 64x64 RGB images."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.common.data_contracts.contracts import (
    ALLOWED_SPLITS,
    AUGMENTATION_ALLOWED_SPLITS,
    IMAGE_SIZE,
    NUM_CLASSES,
)
from src.common.utilities.paths import PathLike, resolve_path
from src.common.utilities.seed import make_torch_generator, seed_worker
from src.milestone_1.data.dataset import create_dataloader
from src.milestone_1.data.splits import load_split_indices
from src.milestone_1.vae.encode import export_latent_representations


class CommonImageAugmentation(nn.Module):
    """Deterministic-seed-friendly augmentation for `[3, H, W]` float32 tensors in `[0, 1]`.

    Applies reflect-padded random crop back to `[3, size, size]` and random horizontal flip.
    Used identically across all image-based classifiers in Milestones 1 and 2.
    """

    def __init__(
        self,
        *,
        crop_size: int = IMAGE_SIZE,
        padding: int = 4,
        padding_mode: str = "reflect",
        horizontal_flip_p: float = 0.5,
    ) -> None:
        super().__init__()
        self.crop_size = int(crop_size)
        self.padding = int(padding)
        self.padding_mode = str(padding_mode)
        self.horizontal_flip_p = float(horizontal_flip_p)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        if img.ndim != 3:
            raise ValueError(f"Expected 3D CHW image tensor, got shape {tuple(img.shape)}.")
        out = img
        if self.padding > 0:
            padded = torch.nn.functional.pad(
                out.unsqueeze(0),
                (self.padding, self.padding, self.padding, self.padding),
                mode=self.padding_mode,
            ).squeeze(0)
            _, h, w = padded.shape
            max_top = h - self.crop_size
            max_left = w - self.crop_size
            if max_top < 0 or max_left < 0:
                raise ValueError(
                    f"Padded image ({h}x{w}) is smaller than crop_size={self.crop_size}."
                )
            top = int(torch.randint(0, max_top + 1, (1,)).item())
            left = int(torch.randint(0, max_left + 1, (1,)).item())
            out = padded[:, top : top + self.crop_size, left : left + self.crop_size]

        if self.horizontal_flip_p > 0.0 and float(torch.rand(1).item()) < self.horizontal_flip_p:
            out = torch.flip(out, dims=(-1,))

        return out.clamp(0.0, 1.0)


def build_common_image_augmentation(
    aug_cfg: Optional[Mapping[str, Any]] = None,
) -> CommonImageAugmentation:
    """Construct the shared Milestone 1 & 2 training augmentation from config."""
    cfg = aug_cfg or {}
    return CommonImageAugmentation(
        crop_size=int(cfg.get("random_crop_size", IMAGE_SIZE)),
        padding=int(cfg.get("random_crop_padding", 4)),
        padding_mode=str(cfg.get("random_crop_padding_mode", "reflect")),
        horizontal_flip_p=float(cfg.get("random_horizontal_flip_p", 0.5)),
    )


def load_cached_latents(
    split: str,
    *,
    latents_dir: PathLike = "data/processed/vae_latents",
    splits_dir: PathLike = "data/splits",
    expected_latent_dim: Optional[int] = None,
    verify_split_indices: bool = True,
) -> dict[str, np.ndarray]:
    """Load cached posterior means `mu` and verify split index provenance."""
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"Invalid split {split!r}. Must be one of {ALLOWED_SPLITS}.")

    npz_path = resolve_path(latents_dir) / f"{split}_latents.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(
            f"Cached latents file not found: {npz_path}. "
            "Run `python -m src.milestone_1.vae.encode --checkpoint <vae_ckpt>` or pass "
            "`vae_checkpoint` to `ensure_cached_latents()`."
        )

    with np.load(npz_path) as archive:
        for key in ("mu", "labels", "canonical_indices"):
            if key not in archive:
                raise KeyError(f"Cached latents archive {npz_path} is missing required key {key!r}.")
        mu = np.asarray(archive["mu"], dtype=np.float32)
        logvar = (
            np.asarray(archive["logvar"], dtype=np.float32)
            if "logvar" in archive
            else np.zeros_like(mu, dtype=np.float32)
        )
        labels = np.asarray(archive["labels"], dtype=np.int64)
        canonical_indices = np.asarray(archive["canonical_indices"], dtype=np.int64)

    if mu.ndim != 2 or mu.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty `mu` array in {npz_path}, got shape {mu.shape}.")
    if not np.all(np.isfinite(mu)):
        raise ValueError(f"Non-finite values found in cached `mu` for split {split!r}.")
    if expected_latent_dim is not None and mu.shape[1] != expected_latent_dim:
        raise ValueError(
            f"Expected latent_dim={expected_latent_dim} in {npz_path}, got {mu.shape[1]}."
        )
    if labels.ndim != 1 or labels.shape[0] != mu.shape[0]:
        raise ValueError(
            f"Labels shape {labels.shape} incompatible with mu shape {mu.shape} in {npz_path}."
        )
    if int(labels.min()) < 0 or int(labels.max()) >= NUM_CLASSES:
        raise ValueError(f"Labels out of [0, {NUM_CLASSES - 1}] in {npz_path}.")

    if verify_split_indices:
        expected_indices = load_split_indices(splits_dir, split)
        if not np.array_equal(canonical_indices, expected_indices):
            raise ValueError(
                f"Cached latents canonical_indices for {split!r} do not match frozen split file."
            )

    return {
        "mu": mu,
        "logvar": logvar,
        "labels": labels,
        "canonical_indices": canonical_indices,
    }


def ensure_cached_latents(
    *,
    splits: Sequence[str] = ALLOWED_SPLITS,
    latents_dir: PathLike = "data/processed/vae_latents",
    processed_dir: PathLike = "data/processed",
    splits_dir: PathLike = "data/splits",
    vae_checkpoint: Optional[PathLike] = None,
    expected_latent_dim: Optional[int] = None,
    batch_size: int = 128,
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    device_preference: Optional[str] = None,
) -> Path:
    """Verify cached latent `.npz` files exist for `splits`, exporting them via VAE if needed."""
    resolved_latents_dir = resolve_path(latents_dir)
    missing = [s for s in splits if not (resolved_latents_dir / f"{s}_latents.npz").is_file()]
    if missing:
        if vae_checkpoint is None:
            raise FileNotFoundError(
                f"Missing cached latent files for splits {missing} in {resolved_latents_dir}, "
                "and no `vae_checkpoint` was supplied to extract them."
            )
        export_latent_representations(
            vae_checkpoint,
            splits=splits,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            output_dir=resolved_latents_dir,
            batch_size=batch_size,
            images=images,
            labels=labels,
            device_preference=device_preference,
        )

    for split_name in splits:
        load_cached_latents(
            split_name,
            latents_dir=resolved_latents_dir,
            splits_dir=splits_dir,
            expected_latent_dim=expected_latent_dim,
            verify_split_indices=True,
        )
    return resolved_latents_dir


class LatentFeatureDataset(Dataset):
    """PyTorch Dataset of frozen VAE posterior means `mu` `[N, D]` and integer labels `[N]`."""

    def __init__(
        self,
        split: str,
        *,
        latents_dir: PathLike = "data/processed/vae_latents",
        splits_dir: PathLike = "data/splits",
        expected_latent_dim: Optional[int] = None,
        verify_split_indices: bool = True,
        return_index: bool = False,
        mu: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
        canonical_indices: Optional[np.ndarray] = None,
    ) -> None:
        if split not in ALLOWED_SPLITS:
            raise ValueError(f"Invalid split {split!r}. Must be one of {ALLOWED_SPLITS}.")

        if mu is not None or labels is not None:
            if mu is None or labels is None:
                raise ValueError("Provide both `mu` and `labels` arrays, or neither.")
            mu_arr = np.asarray(mu, dtype=np.float32)
            labels_arr = np.asarray(labels, dtype=np.int64)
            idx_arr = (
                np.asarray(canonical_indices, dtype=np.int64)
                if canonical_indices is not None
                else np.arange(len(labels_arr), dtype=np.int64)
            )
        else:
            loaded = load_cached_latents(
                split,
                latents_dir=latents_dir,
                splits_dir=splits_dir,
                expected_latent_dim=expected_latent_dim,
                verify_split_indices=verify_split_indices,
            )
            mu_arr = loaded["mu"]
            labels_arr = loaded["labels"]
            idx_arr = loaded["canonical_indices"]

        if mu_arr.ndim != 2 or not np.all(np.isfinite(mu_arr)):
            raise ValueError(f"Invalid `mu` array of shape {mu_arr.shape}.")
        if labels_arr.ndim != 1 or len(labels_arr) != len(mu_arr):
            raise ValueError(f"Incompatible `labels` shape {labels_arr.shape} for `mu` {mu_arr.shape}.")

        self.split = split
        self.mu = torch.from_numpy(mu_arr.copy())
        self.labels = torch.from_numpy(labels_arr.copy())
        self.canonical_indices = idx_arr
        self.latent_dim = int(mu_arr.shape[1])
        self.return_index = bool(return_index)

    def __len__(self) -> int:
        return int(self.mu.shape[0])

    def __getitem__(
        self, pos: int
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, int]]:
        if self.return_index:
            return self.mu[pos], self.labels[pos], int(self.canonical_indices[pos])
        return self.mu[pos], self.labels[pos]


def create_latent_dataloader(
    split: str,
    *,
    batch_size: int = 128,
    latents_dir: PathLike = "data/processed/vae_latents",
    splits_dir: PathLike = "data/splits",
    expected_latent_dim: Optional[int] = None,
    verify_split_indices: bool = True,
    return_index: bool = False,
    shuffle: Optional[bool] = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: Optional[int] = None,
    mu: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    canonical_indices: Optional[np.ndarray] = None,
) -> DataLoader:
    """Create a reproducible DataLoader over cached VAE posterior means `mu`."""
    dataset = LatentFeatureDataset(
        split,
        latents_dir=latents_dir,
        splits_dir=splits_dir,
        expected_latent_dim=expected_latent_dim,
        verify_split_indices=verify_split_indices,
        return_index=return_index,
        mu=mu,
        labels=labels,
        canonical_indices=canonical_indices,
    )
    is_train_split = split in AUGMENTATION_ALLOWED_SPLITS
    use_shuffle = is_train_split if shuffle is None else bool(shuffle)
    generator = make_torch_generator(seed) if (seed is not None and use_shuffle) else None
    worker_fn = seed_worker if (num_workers > 0 and seed is not None) else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=use_shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        worker_init_fn=worker_fn,
    )


def create_image_classification_dataloader(
    split: str,
    *,
    batch_size: int = 128,
    processed_dir: PathLike = "data/processed",
    splits_dir: PathLike = "data/splits",
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    augmentation_cfg: Optional[Mapping[str, Any]] = None,
    apply_augmentation: Optional[bool] = None,
    shuffle: Optional[bool] = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: Optional[int] = None,
) -> DataLoader:
    """Create a split-safe image DataLoader applying common augmentation only on train splits."""
    is_train_split = split in AUGMENTATION_ALLOWED_SPLITS
    use_aug = is_train_split if apply_augmentation is None else bool(apply_augmentation)
    if use_aug and not is_train_split:
        raise ValueError(
            f"Augmentation is forbidden on split {split!r}; only {AUGMENTATION_ALLOWED_SPLITS} allow it."
        )
    transform = build_common_image_augmentation(augmentation_cfg) if use_aug else None
    return create_dataloader(
        split=split,
        batch_size=batch_size,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        images=images,
        labels=labels,
        transform=transform,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        seed=seed,
    )
