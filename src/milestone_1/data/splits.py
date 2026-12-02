"""Reproducible stratified TRAIN / VAL / TEST and 10%-label split generation and validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Mapping, Optional

import numpy as np

from src.common.data_contracts.contracts import ALLOWED_SPLITS, NUM_CLASSES
from src.common.utilities.hashing import compute_sha256
from src.common.utilities.paths import PathLike, ensure_dir, resolve_path

SPLIT_FILENAMES: Dict[str, str] = {
    "train": "train_indices.npy",
    "train_10pct": "train_10pct_indices.npy",
    "val": "val_indices.npy",
    "test": "test_indices.npy",
}
SPLIT_MANIFEST_FILENAME = "split_manifest.json"


@dataclass(frozen=True)
class DatasetSplits:
    """Frozen canonical index arrays for all four split views."""

    train: np.ndarray
    train_10pct: np.ndarray
    val: np.ndarray
    test: np.ndarray
    seed: int
    val_fraction: float
    train_label_efficiency_fraction: float

    def as_dict(self) -> Dict[str, np.ndarray]:
        return {
            "train": self.train,
            "train_10pct": self.train_10pct,
            "val": self.val,
            "test": self.test,
        }


def _class_counts(labels: np.ndarray, indices: np.ndarray, num_classes: int) -> Dict[int, int]:
    subset_labels = labels[indices]
    return {c: int(np.sum(subset_labels == c)) for c in range(num_classes)}


def create_stratified_splits(
    labels: np.ndarray,
    train_pool_indices: np.ndarray,
    test_indices: np.ndarray,
    *,
    val_fraction: float = 0.10,
    train_label_efficiency_fraction: float = 0.10,
    seed: int = 42,
    num_classes: int = NUM_CLASSES,
) -> DatasetSplits:
    """Create deterministic, class-stratified TRAIN, VAL, fixed 10%-label TRAIN, and TEST indices."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    if not (0.0 < train_label_efficiency_fraction < 1.0):
        raise ValueError(
            f"train_label_efficiency_fraction must be in (0, 1), got {train_label_efficiency_fraction}"
        )

    labels_arr = np.asarray(labels, dtype=np.int64)
    train_pool = np.sort(np.asarray(train_pool_indices, dtype=np.int64))
    test_idx = np.sort(np.asarray(test_indices, dtype=np.int64))

    if train_pool.ndim != 1 or test_idx.ndim != 1:
        raise ValueError("train_pool_indices and test_indices must be 1D arrays.")
    if len(np.unique(train_pool)) != len(train_pool):
        raise ValueError("train_pool_indices contains duplicate indices.")
    if len(np.unique(test_idx)) != len(test_idx):
        raise ValueError("test_indices contains duplicate indices.")
    if np.intersect1d(train_pool, test_idx).size > 0:
        raise ValueError("Data leakage detected: train_pool_indices and test_indices overlap.")

    val_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1]))
    sub_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 2]))

    train_parts = []
    val_parts = []
    train_10pct_parts = []

    for cls in range(num_classes):
        cls_indices = train_pool[labels_arr[train_pool] == cls]
        n_cls = len(cls_indices)
        if n_cls < 2:
            raise ValueError(
                f"Class {cls} has only {n_cls} training-pool images; need at least 2 to split into TRAIN and VAL."
            )

        perm = val_rng.permutation(cls_indices)
        n_val = max(1, int(round(n_cls * val_fraction)))
        if n_val >= n_cls:
            n_val = n_cls - 1

        cls_val = np.sort(perm[:n_val])
        cls_train = np.sort(perm[n_val:])

        sub_perm = sub_rng.permutation(cls_train)
        n_sub = max(1, int(round(len(cls_train) * train_label_efficiency_fraction)))
        n_sub = min(n_sub, len(cls_train))
        cls_train_10pct = np.sort(sub_perm[:n_sub])

        val_parts.append(cls_val)
        train_parts.append(cls_train)
        train_10pct_parts.append(cls_train_10pct)

    train_idx = np.sort(np.concatenate(train_parts)).astype(np.int64)
    val_idx = np.sort(np.concatenate(val_parts)).astype(np.int64)
    train_10pct_idx = np.sort(np.concatenate(train_10pct_parts)).astype(np.int64)

    splits = DatasetSplits(
        train=train_idx,
        train_10pct=train_10pct_idx,
        val=val_idx,
        test=test_idx,
        seed=int(seed),
        val_fraction=float(val_fraction),
        train_label_efficiency_fraction=float(train_label_efficiency_fraction),
    )
    validate_splits(
        splits,
        labels=labels_arr,
        expected_train_pool=train_pool,
        num_classes=num_classes,
    )
    return splits


def validate_splits(
    splits: DatasetSplits | Mapping[str, np.ndarray],
    *,
    labels: np.ndarray,
    expected_train_pool: Optional[np.ndarray] = None,
    num_classes: int = NUM_CLASSES,
) -> None:
    """Verify strict TRAIN / VAL / TEST disjointness, bounds, coverage, and 10%-subset containment."""
    split_map = splits.as_dict() if isinstance(splits, DatasetSplits) else dict(splits)
    for name in ALLOWED_SPLITS:
        if name not in split_map:
            raise ValueError(f"Missing required split {name!r}.")

    n_total = len(labels)
    train = np.asarray(split_map["train"], dtype=np.int64)
    train_10pct = np.asarray(split_map["train_10pct"], dtype=np.int64)
    val = np.asarray(split_map["val"], dtype=np.int64)
    test = np.asarray(split_map["test"], dtype=np.int64)

    for name, idx in (("train", train), ("train_10pct", train_10pct), ("val", val), ("test", test)):
        if idx.ndim != 1:
            raise ValueError(f"Split {name!r} indices must be 1D, got shape {idx.shape}.")
        if len(idx) == 0:
            raise ValueError(f"Split {name!r} is empty.")
        if len(np.unique(idx)) != len(idx):
            raise ValueError(f"Split {name!r} contains duplicate indices.")
        if int(idx.min()) < 0 or int(idx.max()) >= n_total:
            raise ValueError(
                f"Split {name!r} indices out of bounds [0, {n_total - 1}]: "
                f"min={int(idx.min())}, max={int(idx.max())}."
            )

    if np.intersect1d(train, val).size > 0:
        raise ValueError("Data leakage: TRAIN and VAL splits overlap.")
    if np.intersect1d(train, test).size > 0:
        raise ValueError("Data leakage: TRAIN and TEST splits overlap.")
    if np.intersect1d(val, test).size > 0:
        raise ValueError("Data leakage: VAL and TEST splits overlap.")

    if not np.all(np.isin(train_10pct, train)):
        raise ValueError("Data leakage: train_10pct contains indices outside TRAIN.")
    if np.intersect1d(train_10pct, val).size > 0 or np.intersect1d(train_10pct, test).size > 0:
        raise ValueError("Data leakage: train_10pct overlaps with VAL or TEST.")

    if expected_train_pool is not None:
        union_tv = np.sort(np.concatenate([train, val]))
        expected_sorted = np.sort(np.asarray(expected_train_pool, dtype=np.int64))
        if not np.array_equal(union_tv, expected_sorted):
            raise ValueError("Union of TRAIN and VAL does not match the selected training pool.")

    for name, idx in (("train", train), ("train_10pct", train_10pct), ("val", val)):
        counts = _class_counts(labels, idx, num_classes)
        missing = [c for c, cnt in counts.items() if cnt == 0]
        if missing:
            raise ValueError(f"Split {name!r} is missing classes: {missing}")


def save_splits(
    splits: DatasetSplits,
    *,
    labels: np.ndarray,
    splits_dir: PathLike,
    num_classes: int = NUM_CLASSES,
) -> Path:
    """Persist frozen split index files and split_manifest.json into splits_dir."""
    out_dir = ensure_dir(resolve_path(splits_dir))
    split_dict = splits.as_dict()
    file_hashes: Dict[str, str] = {}

    for split_name, filename in SPLIT_FILENAMES.items():
        path = out_dir / filename
        np.save(path, split_dict[split_name].astype(np.int64))
        file_hashes[filename] = compute_sha256(path)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": splits.seed,
        "stratified": True,
        "val_fraction": splits.val_fraction,
        "train_label_efficiency_fraction": splits.train_label_efficiency_fraction,
        "split_rule": (
            "Stratified per-class split on training pool using SeedSequence([seed, 1]) for "
            "VAL/TRAIN and SeedSequence([seed, 2]) for fixed 10%-label TRAIN subset. "
            "TEST is the official ILSVRC-2012 validation set."
        ),
        "counts": {name: int(len(arr)) for name, arr in split_dict.items()},
        "per_class_counts": {
            name: {str(k): v for k, v in _class_counts(labels, arr, num_classes).items()}
            for name, arr in split_dict.items()
        },
        "files": file_hashes,
    }
    manifest_path = out_dir / SPLIT_MANIFEST_FILENAME
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest_path


def load_split_indices(splits_dir: PathLike, split: str) -> np.ndarray:
    """Load one frozen split index array ('train', 'train_10pct', 'val', or 'test')."""
    if split not in SPLIT_FILENAMES:
        raise ValueError(
            f"Unknown split {split!r}. Must be one of {tuple(SPLIT_FILENAMES.keys())}."
        )
    path = resolve_path(splits_dir) / SPLIT_FILENAMES[split]
    if not path.is_file():
        raise FileNotFoundError(
            f"Split index file not found: {path}. Run prepare_subset.py first."
        )
    return np.load(path).astype(np.int64)


def load_all_splits(splits_dir: PathLike) -> Dict[str, np.ndarray]:
    """Load all four frozen split index arrays from splits_dir."""
    return {name: load_split_indices(splits_dir, name) for name in ALLOWED_SPLITS}
