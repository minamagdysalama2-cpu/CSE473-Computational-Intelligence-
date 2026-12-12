"""Canonical synthetic-image validation, balanced ratio selection, and augmented DataLoader for Milestone 2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.common.data_contracts.contracts import IMAGE_SIZE, NUM_CHANNELS, NUM_CLASSES
from src.common.utilities.paths import PathLike, ensure_dir, resolve_path
from src.common.utilities.seed import make_torch_generator, seed_worker
from src.milestone_1.data.dataset import load_canonical_arrays
from src.milestone_1.data.splits import load_split_indices

ALLOWED_SYNTHETIC_RATIOS: Tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)
ALLOWED_SOURCE_REGIMES: Tuple[str, ...] = ("train_100pct", "train_10pct", "unconditional")
REQUIRED_PROVENANCE_KEYS: Tuple[str, ...] = (
    "generator_name",
    "checkpoint_id",
    "checkpoint_sha256",
    "conditional_method",
    "random_seed",
    "num_samples",
    "class_counts",
    "source_label_regime",
    "generation_config",
)

TransformFn = Callable[[torch.Tensor], torch.Tensor]


def validate_synthetic_arrays(
    images: np.ndarray,
    labels: np.ndarray,
    metadata: Optional[Mapping[str, Any]] = None,
    *,
    num_classes: int = NUM_CLASSES,
    image_size: int = IMAGE_SIZE,
    require_conditional: bool = True,
    require_balanced: bool = True,
    expected_regime: Optional[str] = None,
) -> None:
    """Validate generated image array, labels, and provenance against Team T01's M2 contract."""
    if not isinstance(images, np.ndarray) or images.dtype != np.uint8:
        raise ValueError(f"Synthetic images must be uint8 np.ndarray, got {type(images)} {getattr(images, 'dtype', None)}")
    if images.ndim != 4 or images.shape[1:] != (image_size, image_size, NUM_CHANNELS):
        raise ValueError(
            f"Synthetic images must have shape [N, {image_size}, {image_size}, {NUM_CHANNELS}], got {images.shape}"
        )

    if not isinstance(labels, np.ndarray) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"Synthetic labels must be integer np.ndarray, got {getattr(labels, 'dtype', None)}")
    if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
        raise ValueError(f"Synthetic labels shape {labels.shape} must match image count {images.shape[0]}")

    n_samples = int(images.shape[0])
    if n_samples == 0:
        raise ValueError("Synthetic bundle cannot be empty.")

    if require_conditional:
        if np.any(labels < 0) or np.any(labels >= num_classes):
            raise ValueError(f"Conditional synthetic labels must lie in [0, {num_classes - 1}].")
        counts = np.bincount(labels.astype(np.int64, copy=False), minlength=num_classes)
        if require_balanced and np.any(counts != counts[0]):
            raise ValueError(
                f"Conditional synthetic bundle must be balanced across {num_classes} classes, got {counts.tolist()}."
            )
    else:
        valid = (labels == -1) | ((labels >= 0) & (labels < num_classes))
        if not np.all(valid):
            raise ValueError(f"Synthetic labels must be -1 or in [0, {num_classes - 1}].")

    if metadata is not None:
        missing = [k for k in REQUIRED_PROVENANCE_KEYS if k not in metadata]
        if missing:
            raise ValueError(f"Synthetic provenance metadata missing required keys: {missing}")
        regime = str(metadata["source_label_regime"])
        if regime not in ALLOWED_SOURCE_REGIMES:
            raise ValueError(f"source_label_regime must be one of {ALLOWED_SOURCE_REGIMES}, got {regime!r}")
        if expected_regime is not None and regime != expected_regime:
            raise ValueError(
                f"Leakage guard: expected source_label_regime={expected_regime!r}, got {regime!r}."
            )
        if int(metadata["num_samples"]) != n_samples:
            raise ValueError(
                f"Metadata num_samples ({metadata['num_samples']}) != array length ({n_samples})."
            )


def compute_balanced_synthetic_counts(
    real_labels: np.ndarray,
    ratio: float,
    *,
    num_classes: int = NUM_CLASSES,
) -> np.ndarray:
    """Compute balanced per-class synthetic sample counts for a target `ratio` per real image."""
    ratio_f = float(ratio)
    if ratio_f < 0.0:
        raise ValueError(f"Synthetic ratio must be >= 0, got {ratio_f}")
    if ratio_f == 0.0:
        return np.zeros(num_classes, dtype=np.int64)

    total_real = int(len(real_labels))
    total_synth = int(round(total_real * ratio_f))
    per_class = total_synth // num_classes
    remainder = total_synth % num_classes
    counts = np.full(num_classes, per_class, dtype=np.int64)
    if remainder > 0:
        # Distribute remainder deterministically to the first `remainder` classes.
        counts[:remainder] += 1
    return counts


def select_balanced_synthetic_indices(
    synth_labels: np.ndarray,
    counts_per_class: Sequence[int],
    *,
    seed: int = 42,
) -> np.ndarray:
    """Deterministically sample balanced synthetic indices matching `counts_per_class`."""
    rng = np.random.default_rng(int(seed))
    selected: list[np.ndarray] = []
    for cls_id, needed in enumerate(counts_per_class):
        needed_i = int(needed)
        if needed_i <= 0:
            continue
        cls_indices = np.flatnonzero(synth_labels == cls_id)
        if len(cls_indices) < needed_i:
            raise ValueError(
                f"Class {cls_id} requires {needed_i} synthetic samples, but bundle only contains {len(cls_indices)}."
            )
        chosen = rng.choice(cls_indices, size=needed_i, replace=False)
        selected.append(np.sort(chosen))
    if not selected:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(selected).astype(np.int64, copy=False)


class SyntheticAugmentedDataset(Dataset):
    """PyTorch Dataset combining real `TRAIN`/`TRAIN_10%` images with balanced synthetic images."""

    def __init__(
        self,
        real_images: np.ndarray,
        real_labels: np.ndarray,
        real_indices: np.ndarray,
        *,
        synth_images: Optional[np.ndarray] = None,
        synth_labels: Optional[np.ndarray] = None,
        ratio: float = 0.0,
        seed: int = 42,
        transform: Optional[TransformFn] = None,
        return_is_synthetic: bool = False,
    ) -> None:
        self.real_images = real_images
        self.real_labels = real_labels.astype(np.int64, copy=False)
        self.real_indices = np.asarray(real_indices, dtype=np.int64)
        self.ratio = float(ratio)
        self.transform = transform
        self.return_is_synthetic = bool(return_is_synthetic)

        self.num_real = int(len(self.real_indices))
        real_split_labels = self.real_labels[self.real_indices]

        if self.ratio == 0.0:
            self.synth_images = None
            self.synth_labels = None
            self.synth_indices = np.empty(0, dtype=np.int64)
        else:
            if synth_images is None or synth_labels is None:
                raise ValueError("synth_images and synth_labels must be provided when ratio > 0.")
            validate_synthetic_arrays(
                synth_images,
                synth_labels,
                require_conditional=True,
                require_balanced=True,
            )
            counts = compute_balanced_synthetic_counts(real_split_labels, self.ratio)
            self.synth_images = synth_images
            self.synth_labels = synth_labels.astype(np.int64, copy=False)
            self.synth_indices = select_balanced_synthetic_indices(
                self.synth_labels, counts, seed=seed
            )

        self.num_synthetic = int(len(self.synth_indices))

    def __len__(self) -> int:
        return self.num_real + self.num_synthetic

    def __getitem__(self, idx: int) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, int]]:
        if idx < self.num_real:
            raw_idx = int(self.real_indices[idx])
            img_uint8 = self.real_images[raw_idx]
            label = int(self.real_labels[raw_idx])
            is_synth = 0
        else:
            s_idx = int(self.synth_indices[idx - self.num_real])
            img_uint8 = self.synth_images[s_idx]  # type: ignore[index]
            label = int(self.synth_labels[s_idx])  # type: ignore[index]
            is_synth = 1

        tensor = torch.from_numpy(np.ascontiguousarray(img_uint8)).permute(2, 0, 1).float() / 255.0
        if self.transform is not None:
            tensor = self.transform(tensor)
        label_tensor = torch.tensor(label, dtype=torch.long)
        if self.return_is_synthetic:
            return tensor, label_tensor, is_synth
        return tensor, label_tensor


def save_synthetic_bundle(
    output_dir: PathLike,
    images: np.ndarray,
    labels: np.ndarray,
    metadata: Mapping[str, Any],
) -> Tuple[Path, Path, Path]:
    """Save a validated synthetic-image bundle (`images_uint8.npy`, `labels.npy`, `metadata.json`)."""
    validate_synthetic_arrays(
        images,
        labels,
        metadata,
        require_conditional=str(metadata.get("source_label_regime")) != "unconditional",
        require_balanced=str(metadata.get("source_label_regime")) != "unconditional",
    )
    out = ensure_dir(resolve_path(output_dir))
    img_path = out / "images_uint8.npy"
    lbl_path = out / "labels.npy"
    meta_path = out / "metadata.json"
    np.save(img_path, np.ascontiguousarray(images, dtype=np.uint8))
    np.save(lbl_path, np.ascontiguousarray(labels, dtype=np.int64))
    meta_path.write_text(json.dumps(dict(metadata), indent=2) + "\n", encoding="utf-8")
    return img_path, lbl_path, meta_path


def load_synthetic_bundle(
    bundle_dir: PathLike,
    *,
    expected_regime: Optional[str] = None,
    require_conditional: bool = True,
    require_balanced: bool = True,
) -> Tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load and validate a synthetic-image bundle from disk."""
    base = resolve_path(bundle_dir)
    images = np.load(base / "images_uint8.npy")
    labels = np.load(base / "labels.npy").astype(np.int64, copy=False)
    metadata = json.loads((base / "metadata.json").read_text(encoding="utf-8"))
    validate_synthetic_arrays(
        images,
        labels,
        metadata,
        require_conditional=require_conditional,
        require_balanced=require_balanced,
        expected_regime=expected_regime,
    )
    return images, labels, metadata


def create_augmented_train_dataloader(
    split: str,
    *,
    ratio: float = 0.0,
    synthetic_dir: Optional[PathLike] = None,
    processed_dir: PathLike = "data/processed",
    splits_dir: PathLike = "data/splits",
    batch_size: int = 128,
    num_workers: int = 0,
    seed: int = 42,
    transform: Optional[TransformFn] = None,
    pin_memory: bool = False,
) -> DataLoader:
    """Create a training DataLoader for `train` or `train_10pct` with optional synthetic augmentation.

    Strictly forbids mixing synthetic data into `val` or `test`, and enforces
    `source_label_regime == 'train_10pct'` when `split == 'train_10pct'`.
    """
    if split not in ("train", "train_10pct"):
        raise ValueError(
            f"Synthetic augmentation is allowed ONLY on 'train' or 'train_10pct' (never val/test), got {split!r}."
        )

    real_images, real_labels = load_canonical_arrays(processed_dir)
    real_indices = load_split_indices(splits_dir, split)

    synth_images: Optional[np.ndarray] = None
    synth_labels: Optional[np.ndarray] = None
    if float(ratio) > 0.0:
        if synthetic_dir is None:
            raise ValueError("synthetic_dir must be provided when ratio > 0.")
        expected_regime = "train_10pct" if split == "train_10pct" else "train_100pct"
        synth_images, synth_labels, _ = load_synthetic_bundle(
            synthetic_dir,
            expected_regime=expected_regime,
            require_conditional=True,
            require_balanced=True,
        )

    dataset = SyntheticAugmentedDataset(
        real_images,
        real_labels,
        real_indices,
        synth_images=synth_images,
        synth_labels=synth_labels,
        ratio=float(ratio),
        seed=seed,
        transform=transform,
    )

    generator = make_torch_generator(seed)
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator,
        drop_last=False,
    )
