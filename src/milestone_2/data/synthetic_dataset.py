"""Milestone 2 synthetic dataset interface preserving the Team T01 real-data contract."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.common.data_contracts.contracts import (
    IMAGE_SIZE,
    NUM_CLASSES,
    SyntheticBatchMetadata,
    validate_storage_array,
)
from src.common.utilities.hashing import compute_sha256
from src.common.utilities.paths import PathLike, ensure_dir, resolve_path
from src.common.utilities.seed import make_torch_generator, seed_worker
from src.milestone_1.data.dataset import (
    CanonicalImageNetDataset,
    TransformFn,
    load_canonical_arrays,
)
from src.milestone_1.data.splits import load_all_splits

ALLOWED_SYNTHETIC_RATIOS: Tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)
SYNTH_IMAGES_FILENAME = "synthetic_images_uint8.npy"
SYNTH_LABELS_FILENAME = "synthetic_labels.npy"
SYNTH_META_FILENAME = "synthetic_metadata.json"


@dataclass(frozen=True)
class CompositionSummary:
    """Reproducible summary of real + synthetic sample counts per class."""

    ratio: float
    label_regime: str
    selection_seed: int
    generator_name: Optional[str]
    checkpoint_id: Optional[str]
    generation_seed: Optional[int]
    real_counts_per_class: Dict[int, int]
    synthetic_counts_per_class: Dict[int, int]

    @property
    def total_real(self) -> int:
        return sum(self.real_counts_per_class.values())

    @property
    def total_synthetic(self) -> int:
        return sum(self.synthetic_counts_per_class.values())

    @property
    def total_samples(self) -> int:
        return self.total_real + self.total_synthetic


def save_synthetic_dataset(
    output_dir: PathLike,
    images_uint8: np.ndarray,
    labels: np.ndarray,
    *,
    generator_name: str,
    checkpoint_id: str,
    random_seed: int,
    checkpoint_sha256: str = "",
    conditional_method: str = "class_conditional_gaussian",
    generation_config: Optional[Mapping[str, Any]] = None,
    source_label_regime: str = "train_100pct",
) -> Path:
    """Save generated images in a separate archive without touching the canonical real dataset."""
    if source_label_regime not in ("train_100pct", "train_10pct", "unconditional"):
        raise ValueError(
            "source_label_regime must be 'train_100pct', 'train_10pct', or 'unconditional', "
            f"got {source_label_regime!r}."
        )

    images = np.asarray(images_uint8)
    labels_arr = np.asarray(labels, dtype=np.int64)
    if source_label_regime == "unconditional":
        if images.ndim != 4 or images.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, 3) or images.dtype != np.uint8:
            raise ValueError(f"Invalid unconditional image array: shape={images.shape}, dtype={images.dtype}")
        if labels_arr.ndim != 1 or len(labels_arr) != len(images):
            raise ValueError(f"Unconditional labels shape {labels_arr.shape} != images count {len(images)}")
        class_counts = {"unconditional": int(len(images))}
    else:
        validate_storage_array(
            images,
            labels_arr,
            num_classes=NUM_CLASSES,
            image_size=IMAGE_SIZE,
            check_size_limit=False,
        )
        class_counts = {str(c): int(np.sum(labels_arr == c)) for c in range(NUM_CLASSES)}

    out_dir = ensure_dir(resolve_path(output_dir))
    images_path = out_dir / SYNTH_IMAGES_FILENAME
    labels_path = out_dir / SYNTH_LABELS_FILENAME
    meta_path = out_dir / SYNTH_META_FILENAME

    np.save(images_path, images.astype(np.uint8))
    np.save(labels_path, labels_arr)

    meta = SyntheticBatchMetadata(
        generator_name=str(generator_name),
        checkpoint_id=str(checkpoint_id),
        checkpoint_sha256=str(checkpoint_sha256),
        conditional_method=str(conditional_method),
        random_seed=int(random_seed),
        num_samples=int(len(images)),
        class_counts=class_counts,
        generation_config=dict(generation_config or {}),
        source_label_regime=source_label_regime,  # type: ignore[arg-type]
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    payload = meta.to_dict()
    payload["files"] = {
        SYNTH_IMAGES_FILENAME: compute_sha256(images_path),
        SYNTH_LABELS_FILENAME: compute_sha256(labels_path),
    }
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return meta_path


def load_synthetic_dataset(
    synthetic_dir: PathLike,
) -> Tuple[np.ndarray, np.ndarray, SyntheticBatchMetadata]:
    """Load and validate a saved synthetic image archive and its provenance metadata."""
    base = resolve_path(synthetic_dir)
    images_path = base / SYNTH_IMAGES_FILENAME
    labels_path = base / SYNTH_LABELS_FILENAME
    meta_path = base / SYNTH_META_FILENAME

    for p in (images_path, labels_path, meta_path):
        if not p.is_file():
            raise FileNotFoundError(f"Synthetic archive file missing: {p}")

    images = np.load(images_path)
    labels = np.load(labels_path).astype(np.int64, copy=False)

    with meta_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    regime = raw.get("source_label_regime", "train_100pct")
    if regime != "unconditional":
        validate_storage_array(
            images,
            labels,
            num_classes=NUM_CLASSES,
            image_size=IMAGE_SIZE,
            check_size_limit=False,
        )

    meta = SyntheticBatchMetadata(
        generator_name=str(raw["generator_name"]),
        checkpoint_id=str(raw["checkpoint_id"]),
        checkpoint_sha256=str(raw.get("checkpoint_sha256", "")),
        conditional_method=str(raw.get("conditional_method", "class_conditional_gaussian")),
        random_seed=int(raw["random_seed"]),
        num_samples=int(raw["num_samples"]),
        class_counts=dict(raw["class_counts"]),
        generation_config=dict(raw.get("generation_config", {})),
        source_label_regime=regime,
        created_at_utc=str(raw.get("created_at_utc", "")),
    )
    if meta.num_samples != len(images):
        raise ValueError(
            f"Metadata num_samples ({meta.num_samples}) != array length ({len(images)})."
        )
    return images, labels, meta


class SyntheticImageDataset(Dataset):
    """Standalone PyTorch Dataset over generated images matching the real TRAIN tensor contract."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        *,
        indices: Optional[np.ndarray] = None,
        transform: Optional[TransformFn] = None,
        return_index: bool = False,
    ) -> None:
        validate_storage_array(images, labels, check_size_limit=False)
        self._images = images
        self._labels = np.asarray(labels, dtype=np.int64)
        self.indices = (
            np.arange(len(images), dtype=np.int64)
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )
        self.transform = transform
        self.return_index = return_index

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, pos: int):
        idx = int(self.indices[pos])
        img_chw = (
            torch.from_numpy(self._images[idx].copy()).permute(2, 0, 1).to(torch.float32) / 255.0
        )
        if self.transform is not None:
            img_chw = self.transform(img_chw)
        label = torch.tensor(int(self._labels[idx]), dtype=torch.int64)
        if self.return_index:
            return img_chw, label, idx
        return img_chw, label


class CombinedRealSyntheticTrainDataset(Dataset):
    """TRAIN-only dataset combining real TRAIN indices and selected synthetic samples at loader time."""

    def __init__(
        self,
        *,
        real_images: np.ndarray,
        real_labels: np.ndarray,
        real_train_indices: np.ndarray,
        synthetic_images: np.ndarray,
        synthetic_labels: np.ndarray,
        synthetic_indices: np.ndarray,
        summary: CompositionSummary,
        transform: Optional[TransformFn] = None,
        return_index: bool = False,
        return_source_flag: bool = False,
    ) -> None:
        self._real_images = real_images
        self._real_labels = real_labels
        self.real_indices = np.asarray(real_train_indices, dtype=np.int64)
        self._synth_images = synthetic_images
        self._synth_labels = synthetic_labels
        self.synthetic_indices = np.asarray(synthetic_indices, dtype=np.int64)
        self.summary = summary
        self.transform = transform
        self.return_index = return_index
        self.return_source_flag = return_source_flag

    def __len__(self) -> int:
        return int(len(self.real_indices) + len(self.synthetic_indices))

    def __getitem__(self, pos: int):
        n_real = len(self.real_indices)
        if pos < n_real:
            canonical_idx = int(self.real_indices[pos])
            img_hwc = self._real_images[canonical_idx]
            label_val = int(self._real_labels[canonical_idx])
            is_synthetic = 0
            sample_id = canonical_idx
        else:
            synth_idx = int(self.synthetic_indices[pos - n_real])
            img_hwc = self._synth_images[synth_idx]
            label_val = int(self._synth_labels[synth_idx])
            is_synthetic = 1
            sample_id = -(synth_idx + 1)

        img_chw = torch.from_numpy(img_hwc.copy()).permute(2, 0, 1).to(torch.float32) / 255.0
        if self.transform is not None:
            img_chw = self.transform(img_chw)
        label = torch.tensor(label_val, dtype=torch.int64)

        if self.return_index and self.return_source_flag:
            return img_chw, label, sample_id, is_synthetic
        if self.return_index:
            return img_chw, label, sample_id
        if self.return_source_flag:
            return img_chw, label, is_synthetic
        return img_chw, label


def assert_no_val_test_leakage(
    candidate_train_indices: np.ndarray,
    *,
    val_indices: np.ndarray,
    test_indices: np.ndarray,
    allowed_train_indices: Optional[np.ndarray] = None,
) -> None:
    """Fail loudly if any VAL or TEST index (or non-TRAIN index) is passed into TRAIN composition."""
    cand = np.asarray(candidate_train_indices, dtype=np.int64)
    val = np.asarray(val_indices, dtype=np.int64)
    test = np.asarray(test_indices, dtype=np.int64)

    val_overlap = np.intersect1d(cand, val)
    if val_overlap.size > 0:
        raise ValueError(
            f"Data leakage detected: {val_overlap.size} VAL index(es) passed to synthetic TRAIN builder "
            f"(first few: {val_overlap[:5].tolist()})."
        )
    test_overlap = np.intersect1d(cand, test)
    if test_overlap.size > 0:
        raise ValueError(
            f"Data leakage detected: {test_overlap.size} TEST index(es) passed to synthetic TRAIN builder "
            f"(first few: {test_overlap[:5].tolist()})."
        )
    if allowed_train_indices is not None:
        allowed = np.asarray(allowed_train_indices, dtype=np.int64)
        disallowed = np.setdiff1d(cand, allowed)
        if disallowed.size > 0:
            raise ValueError(
                f"Label-regime violation: {disallowed.size} index(es) lie outside the allowed "
                f"labelled TRAIN subset (first few: {disallowed[:5].tolist()})."
            )


def build_ratio_train_dataset(
    *,
    real_images: np.ndarray,
    real_labels: np.ndarray,
    real_train_indices: np.ndarray,
    val_indices: np.ndarray,
    test_indices: np.ndarray,
    ratio: float,
    synthetic_images: Optional[np.ndarray] = None,
    synthetic_labels: Optional[np.ndarray] = None,
    synthetic_metadata: Optional[SyntheticBatchMetadata] = None,
    label_regime: str = "train_100pct",
    train_10pct_indices: Optional[np.ndarray] = None,
    balanced_equal_per_class: bool = True,
    selection_seed: int = 42,
    transform: Optional[TransformFn] = None,
    return_index: bool = False,
    return_source_flag: bool = False,
) -> Tuple[Union[CanonicalImageNetDataset, CombinedRealSyntheticTrainDataset], CompositionSummary]:
    """Compose a reproducible TRAIN-only dataset at synthetic ratio 0, 0.25, 0.5, or 1.0."""
    if float(ratio) not in ALLOWED_SYNTHETIC_RATIOS:
        raise ValueError(f"ratio must be one of {ALLOWED_SYNTHETIC_RATIOS}, got {ratio!r}.")
    if label_regime not in ("train_100pct", "train_10pct"):
        raise ValueError(f"label_regime must be 'train_100pct' or 'train_10pct', got {label_regime!r}.")

    validate_storage_array(real_images, real_labels, check_size_limit=False)
    real_idx = np.asarray(real_train_indices, dtype=np.int64)

    allowed_pool = train_10pct_indices if label_regime == "train_10pct" else None
    assert_no_val_test_leakage(
        real_idx,
        val_indices=val_indices,
        test_indices=test_indices,
        allowed_train_indices=allowed_pool,
    )

    real_counts = {c: int(np.sum(real_labels[real_idx] == c)) for c in range(NUM_CLASSES)}

    if float(ratio) == 0.0:
        split_name = "train_10pct" if label_regime == "train_10pct" else "train"
        real_ds = CanonicalImageNetDataset(
            split=split_name,
            images=real_images,
            labels=real_labels,
            indices=real_idx,
            transform=transform,
            return_index=return_index,
        )
        summary = CompositionSummary(
            ratio=0.0,
            label_regime=label_regime,
            selection_seed=int(selection_seed),
            generator_name=None,
            checkpoint_id=None,
            generation_seed=None,
            real_counts_per_class=real_counts,
            synthetic_counts_per_class={c: 0 for c in range(NUM_CLASSES)},
        )
        return real_ds, summary

    if synthetic_images is None or synthetic_labels is None:
        raise ValueError(f"synthetic_images and synthetic_labels are required when ratio={ratio} > 0.")
    validate_storage_array(synthetic_images, synthetic_labels, check_size_limit=False)

    if label_regime == "train_10pct" and synthetic_metadata is not None:
        if synthetic_metadata.source_label_regime != "train_10pct":
            raise ValueError(
                "Label-leakage guard: 10%-label experiments may only use synthetic data "
                f"trained/conditioned on 'train_10pct', got {synthetic_metadata.source_label_regime!r}."
            )

    rng = np.random.default_rng(int(selection_seed))
    selected_synth_parts: List[np.ndarray] = []
    synth_counts: Dict[int, int] = {}

    equal_target_per_class = int(round((len(real_idx) * float(ratio)) / NUM_CLASSES))

    for cls in range(NUM_CLASSES):
        target_c = (
            equal_target_per_class
            if balanced_equal_per_class
            else int(round(real_counts[cls] * float(ratio)))
        )
        cls_synth_pool = np.where(synthetic_labels == cls)[0].astype(np.int64)
        if len(cls_synth_pool) < target_c:
            raise ValueError(
                f"Insufficient synthetic samples for class {cls}: requested {target_c}, "
                f"available {len(cls_synth_pool)}."
            )
        chosen = np.sort(rng.choice(cls_synth_pool, size=target_c, replace=False))
        selected_synth_parts.append(chosen)
        synth_counts[cls] = int(len(chosen))

    selected_synth_indices = (
        np.concatenate(selected_synth_parts).astype(np.int64)
        if selected_synth_parts
        else np.empty((0,), dtype=np.int64)
    )

    summary = CompositionSummary(
        ratio=float(ratio),
        label_regime=label_regime,
        selection_seed=int(selection_seed),
        generator_name=synthetic_metadata.generator_name if synthetic_metadata else None,
        checkpoint_id=synthetic_metadata.checkpoint_id if synthetic_metadata else None,
        generation_seed=synthetic_metadata.random_seed if synthetic_metadata else None,
        real_counts_per_class=real_counts,
        synthetic_counts_per_class=synth_counts,
    )

    combined_ds = CombinedRealSyntheticTrainDataset(
        real_images=real_images,
        real_labels=real_labels,
        real_train_indices=real_idx,
        synthetic_images=synthetic_images,
        synthetic_labels=synthetic_labels,
        synthetic_indices=selected_synth_indices,
        summary=summary,
        transform=transform,
        return_index=return_index,
        return_source_flag=return_source_flag,
    )
    return combined_ds, summary


def create_ratio_train_dataloader(
    *,
    ratio: float,
    label_regime: str = "train_100pct",
    batch_size: int = 64,
    processed_dir: PathLike = "data/processed",
    splits_dir: PathLike = "data/splits",
    synthetic_dir: Optional[PathLike] = None,
    transform: Optional[TransformFn] = None,
    selection_seed: int = 42,
    shuffle_seed: Optional[int] = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    balanced_equal_per_class: bool = True,
) -> Tuple[DataLoader, CompositionSummary]:
    """High-level loader factory for Milestone 2 synthetic augmentation ratio studies."""
    real_images, real_labels = load_canonical_arrays(processed_dir)
    splits = load_all_splits(splits_dir)
    real_train_indices = splits["train_10pct"] if label_regime == "train_10pct" else splits["train"]

    synth_images = synth_labels = synth_meta = None
    if float(ratio) > 0.0:
        if synthetic_dir is None:
            raise ValueError("synthetic_dir must be provided when ratio > 0.")
        synth_images, synth_labels, synth_meta = load_synthetic_dataset(synthetic_dir)

    dataset, summary = build_ratio_train_dataset(
        real_images=real_images,
        real_labels=real_labels,
        real_train_indices=real_train_indices,
        val_indices=splits["val"],
        test_indices=splits["test"],
        ratio=ratio,
        synthetic_images=synth_images,
        synthetic_labels=synth_labels,
        synthetic_metadata=synth_meta,
        label_regime=label_regime,
        train_10pct_indices=splits["train_10pct"],
        balanced_equal_per_class=balanced_equal_per_class,
        selection_seed=selection_seed,
        transform=transform,
    )

    generator = make_torch_generator(shuffle_seed) if shuffle_seed is not None else None
    worker_fn = seed_worker if (num_workers > 0 and shuffle_seed is not None) else None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        generator=generator,
        worker_init_fn=worker_fn,
    )
    return loader, summary
