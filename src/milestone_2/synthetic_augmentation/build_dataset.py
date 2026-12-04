"""Synthetic-augmentation dataset builder enforcing Member 5 -> Member 3 contract and zero leakage."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.common.data_contracts.contracts import (
    ALLOWED_SPLITS,
    AUGMENTATION_ALLOWED_SPLITS,
    IMAGE_SIZE,
    NUM_CLASSES,
    validate_storage_array,
)
from src.common.utilities.paths import PathLike, resolve_path
from src.common.utilities.seed import make_torch_generator, seed_worker
from src.milestone_1.classification.dataset import build_common_image_augmentation
from src.milestone_1.data.class_mapping import load_class_mapping
from src.milestone_1.data.dataset import load_canonical_arrays
from src.milestone_1.data.splits import load_split_indices

REQUIRED_SYNTHETIC_KEYS = (
    "images",
    "labels",
    "class_names",
    "generator_checkpoint_sha256",
    "sampling_method",
    "seed",
    "generation_count",
)


def load_synthetic_archive(
    archive_path: PathLike,
    *,
    num_classes: int = NUM_CLASSES,
    image_size: int = IMAGE_SIZE,
) -> dict[str, Any]:
    """Load and validate a Member 5 generated `.npz` archive against the shared input contract."""
    resolved = resolve_path(archive_path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Synthetic archive not found: {resolved}. "
            "Obtain generated class-conditional samples from Member 5 under data/synthetic/."
        )

    with np.load(resolved, allow_pickle=False) as archive:
        missing = [k for k in REQUIRED_SYNTHETIC_KEYS if k not in archive]
        if missing:
            raise KeyError(
                f"Synthetic archive {resolved} missing required contract keys: {missing}."
            )
        images = np.asarray(archive["images"])
        labels = np.asarray(archive["labels"]).astype(np.int64, copy=False)
        class_names = [str(x) for x in archive["class_names"].tolist()]
        gen_sha = str(archive["generator_checkpoint_sha256"].item())
        sampling_method = str(archive["sampling_method"].item())
        gen_seed = int(archive["seed"].item())
        generation_count = int(archive["generation_count"].item())

    validate_storage_array(
        images,
        labels,
        num_classes=num_classes,
        image_size=image_size,
        check_size_limit=False,
    )
    if len(images) != generation_count:
        raise ValueError(
            f"Synthetic archive generation_count={generation_count} != actual len(images)={len(images)}."
        )

    expected_names = list(load_class_mapping().class_names)
    if class_names != expected_names:
        raise ValueError(
            f"Synthetic archive class_names {class_names} do not match Team T01 order {expected_names}."
        )

    return {
        "images": images,
        "labels": labels,
        "class_names": class_names,
        "generator_checkpoint_sha256": gen_sha,
        "sampling_method": sampling_method,
        "seed": gen_seed,
        "generation_count": generation_count,
        "archive_path": str(resolved),
    }


def compute_balanced_synthetic_counts(
    num_real_images: int,
    ratio: float,
    *,
    num_classes: int = NUM_CLASSES,
) -> dict[int, int]:
    """Compute equal per-class synthetic sample counts for a given synthetic-to-real ratio."""
    if ratio < 0.0:
        raise ValueError(f"Synthetic ratio must be >= 0.0, got {ratio}.")
    if ratio == 0.0:
        return {c: 0 for c in range(num_classes)}
    total_syn = int(round(float(ratio) * float(num_real_images)))
    per_class = max(1, int(round(total_syn / float(num_classes))))
    return {c: per_class for c in range(num_classes)}


def select_balanced_synthetic_indices(
    syn_labels: np.ndarray,
    counts_per_class: Mapping[int, int],
    *,
    seed: int = 42,
) -> np.ndarray:
    """Deterministically select equal numbers of synthetic indices per class."""
    rng = np.random.default_rng(seed)
    selected_parts: list[np.ndarray] = []
    for cls, target_count in sorted(counts_per_class.items()):
        if target_count == 0:
            continue
        cls_pool = np.where(syn_labels == cls)[0]
        if len(cls_pool) < target_count:
            raise ValueError(
                f"Class {cls} has only {len(cls_pool)} synthetic samples, need {target_count}."
            )
        chosen = rng.choice(cls_pool, size=target_count, replace=False)
        selected_parts.append(np.sort(chosen).astype(np.int64))
    if not selected_parts:
        return np.empty((0,), dtype=np.int64)
    return np.concatenate(selected_parts, axis=0).astype(np.int64)


class AugmentedImageDataset(Dataset):
    """Training dataset combining real TRAIN (or TRAIN_10PCT) images with balanced synthetic images.

    VAL and TEST splits are strictly forbidden here so generated data never leaks into evaluation.
    """

    def __init__(
        self,
        *,
        real_split: str,
        ratio: float = 0.0,
        processed_dir: PathLike = "data/processed",
        splits_dir: PathLike = "data/splits",
        real_images: Optional[np.ndarray] = None,
        real_labels: Optional[np.ndarray] = None,
        synthetic_images: Optional[np.ndarray] = None,
        synthetic_labels: Optional[np.ndarray] = None,
        synthetic_archive_path: Optional[PathLike] = None,
        transform: Optional[Any] = None,
        selection_seed: int = 42,
    ) -> None:
        if real_split not in AUGMENTATION_ALLOWED_SPLITS:
            raise ValueError(
                f"AugmentedImageDataset only supports {AUGMENTATION_ALLOWED_SPLITS}, got {real_split!r}. "
                "Never add generated samples to validation or test."
            )
        if ratio < 0.0:
            raise ValueError(f"ratio must be >= 0.0, got {ratio}.")

        if (real_images is None) != (real_labels is None):
            raise ValueError("Provide both `real_images` and `real_labels`, or neither.")
        if real_images is None or real_labels is None:
            real_images, real_labels = load_canonical_arrays(processed_dir)
        else:
            validate_storage_array(real_images, real_labels, check_size_limit=False)

        real_indices = load_split_indices(splits_dir, real_split)
        val_indices = load_split_indices(splits_dir, "val")
        test_indices = load_split_indices(splits_dir, "test")
        if np.intersect1d(real_indices, val_indices).size > 0 or np.intersect1d(real_indices, test_indices).size > 0:
            raise ValueError("Real training indices overlap with VAL or TEST splits.")

        self.real_split = real_split
        self.ratio = float(ratio)
        self.transform = transform

        r_imgs = real_images[real_indices]
        r_lbls = real_labels[real_indices].astype(np.int64, copy=False)

        counts_per_class = compute_balanced_synthetic_counts(len(r_imgs), self.ratio)
        self.real_per_class = {c: int(np.sum(r_lbls == c)) for c in range(NUM_CLASSES)}
        self.synthetic_per_class = dict(counts_per_class)
        self.synthetic_metadata: dict[str, Any] = {}

        if self.ratio == 0.0:
            self._images = r_imgs
            self._labels = r_lbls
            self._is_synthetic = np.zeros(len(r_imgs), dtype=bool)
        else:
            if synthetic_images is None or synthetic_labels is None:
                if synthetic_archive_path is None:
                    raise ValueError(
                        "ratio > 0 requires either (`synthetic_images`, `synthetic_labels`) or `synthetic_archive_path`."
                    )
                loaded = load_synthetic_archive(synthetic_archive_path)
                synthetic_images = loaded["images"]
                synthetic_labels = loaded["labels"]
                self.synthetic_metadata = {
                    k: v for k, v in loaded.items() if k not in ("images", "labels")
                }
            else:
                validate_storage_array(synthetic_images, synthetic_labels, check_size_limit=False)

            syn_idx = select_balanced_synthetic_indices(
                synthetic_labels, counts_per_class, seed=selection_seed
            )
            s_imgs = synthetic_images[syn_idx]
            s_lbls = synthetic_labels[syn_idx].astype(np.int64, copy=False)

            self._images = np.concatenate([r_imgs, s_imgs], axis=0)
            self._labels = np.concatenate([r_lbls, s_lbls], axis=0)
            self._is_synthetic = np.concatenate(
                [np.zeros(len(r_imgs), dtype=bool), np.ones(len(s_imgs), dtype=bool)],
                axis=0,
            )

        self.num_real = int(len(r_imgs))
        self.num_synthetic = int(len(self._images) - len(r_imgs))

    def __len__(self) -> int:
        return int(len(self._images))

    def __getitem__(self, pos: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_hwc = self._images[pos]
        img_chw = torch.from_numpy(img_hwc.copy()).permute(2, 0, 1).to(torch.float32) / 255.0
        if self.transform is not None:
            img_chw = self.transform(img_chw)
        label = torch.tensor(int(self._labels[pos]), dtype=torch.int64)
        return img_chw, label

    def summary(self) -> dict[str, Any]:
        return {
            "real_split": self.real_split,
            "ratio": self.ratio,
            "num_real": self.num_real,
            "num_synthetic": self.num_synthetic,
            "total_samples": len(self),
            "real_per_class": self.real_per_class,
            "synthetic_per_class": self.synthetic_per_class,
            "synthetic_metadata": self.synthetic_metadata,
        }


def create_augmented_dataloader(
    *,
    real_split: str,
    ratio: float = 0.0,
    batch_size: int = 128,
    processed_dir: PathLike = "data/processed",
    splits_dir: PathLike = "data/splits",
    real_images: Optional[np.ndarray] = None,
    real_labels: Optional[np.ndarray] = None,
    synthetic_images: Optional[np.ndarray] = None,
    synthetic_labels: Optional[np.ndarray] = None,
    synthetic_archive_path: Optional[PathLike] = None,
    augmentation_cfg: Optional[Mapping[str, Any]] = None,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 42,
) -> tuple[DataLoader, dict[str, Any]]:
    """Build a reproducible DataLoader for real + balanced synthetic training images."""
    transform = build_common_image_augmentation(augmentation_cfg)
    dataset = AugmentedImageDataset(
        real_split=real_split,
        ratio=ratio,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        real_images=real_images,
        real_labels=real_labels,
        synthetic_images=synthetic_images,
        synthetic_labels=synthetic_labels,
        synthetic_archive_path=synthetic_archive_path,
        transform=transform,
        selection_seed=seed,
    )
    generator = make_torch_generator(seed) if shuffle else None
    worker_fn = seed_worker if num_workers > 0 else None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        worker_init_fn=worker_fn,
    )
    return loader, dataset.summary()
