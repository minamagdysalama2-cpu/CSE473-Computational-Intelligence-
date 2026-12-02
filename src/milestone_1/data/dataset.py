"""Stable PyTorch Dataset and DataLoader API for Team T01's canonical 64x64 dataset."""

from __future__ import annotations

from typing import Callable, Optional, Tuple, Union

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
from src.milestone_1.data.splits import load_split_indices

TransformFn = Callable[[torch.Tensor], torch.Tensor]
SampleOutput = Union[
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, int],
]


def load_canonical_arrays(
    processed_dir: PathLike = "data/processed",
    *,
    check_size_limit: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load and validate canonical images_uint8.npy and labels.npy once into memory."""
    base = resolve_path(processed_dir)
    images_path = base / "images_uint8.npy"
    labels_path = base / "labels.npy"
    if not images_path.is_file():
        raise FileNotFoundError(f"Canonical images array not found: {images_path}")
    if not labels_path.is_file():
        raise FileNotFoundError(f"Canonical labels array not found: {labels_path}")

    images = np.load(images_path)
    labels = np.load(labels_path).astype(np.int64, copy=False)
    validate_storage_array(
        images,
        labels,
        num_classes=NUM_CLASSES,
        image_size=IMAGE_SIZE,
        check_size_limit=check_size_limit,
    )
    return images, labels


class CanonicalImageNetDataset(Dataset):
    """PyTorch Dataset backed by Team T01's canonical uint8 array and frozen split indices."""

    def __init__(
        self,
        split: str,
        *,
        processed_dir: PathLike = "data/processed",
        splits_dir: PathLike = "data/splits",
        images: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
        indices: Optional[np.ndarray] = None,
        transform: Optional[TransformFn] = None,
        return_index: bool = False,
    ) -> None:
        if split not in ALLOWED_SPLITS:
            raise ValueError(
                f"Invalid split {split!r}. Must be one of {ALLOWED_SPLITS}."
            )
        if transform is not None and split not in AUGMENTATION_ALLOWED_SPLITS:
            raise ValueError(
                f"Data augmentation/transform is forbidden on split {split!r}. "
                f"Only {AUGMENTATION_ALLOWED_SPLITS} may use augmentation."
            )

        if (images is None) != (labels is None):
            raise ValueError("Provide both `images` and `labels` in-memory arrays, or neither.")

        if images is None or labels is None:
            images, labels = load_canonical_arrays(processed_dir)
        else:
            validate_storage_array(images, labels, check_size_limit=False)

        split_indices = (
            np.asarray(indices, dtype=np.int64)
            if indices is not None
            else load_split_indices(splits_dir, split)
        )
        if split_indices.ndim != 1 or len(split_indices) == 0:
            raise ValueError(f"Split {split!r} indices must be a non-empty 1D array.")
        if int(split_indices.min()) < 0 or int(split_indices.max()) >= len(images):
            raise IndexError(
                f"Split {split!r} indices out of range for dataset of length {len(images)}."
            )

        self.split = split
        self._images = images
        self._labels = labels
        self.indices = split_indices
        self.transform = transform
        self.return_index = return_index

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, pos: int) -> SampleOutput:
        canonical_idx = int(self.indices[pos])
        img_hwc = self._images[canonical_idx]
        img_chw = torch.from_numpy(img_hwc.copy()).permute(2, 0, 1).to(torch.float32) / 255.0

        if self.transform is not None:
            img_chw = self.transform(img_chw)

        label = torch.tensor(int(self._labels[canonical_idx]), dtype=torch.int64)
        if self.return_index:
            return img_chw, label, canonical_idx
        return img_chw, label


def create_dataloader(
    split: str,
    *,
    batch_size: int = 64,
    processed_dir: PathLike = "data/processed",
    splits_dir: PathLike = "data/splits",
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    indices: Optional[np.ndarray] = None,
    transform: Optional[TransformFn] = None,
    return_index: bool = False,
    shuffle: Optional[bool] = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    seed: Optional[int] = None,
) -> DataLoader:
    """Create a reproducible PyTorch DataLoader for 'train', 'train_10pct', 'val', or 'test'."""
    dataset = CanonicalImageNetDataset(
        split=split,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        images=images,
        labels=labels,
        indices=indices,
        transform=transform,
        return_index=return_index,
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
        drop_last=drop_last,
        generator=generator,
        worker_init_fn=worker_fn,
    )


def run_loader_smoke_check(
    processed_dir: PathLike = "data/processed",
    splits_dir: PathLike = "data/splits",
    batch_size: int = 4,
) -> None:
    """Run a quick one-batch interface check across splits and print tensor diagnostics."""
    images, labels = load_canonical_arrays(processed_dir)
    for split in ALLOWED_SPLITS:
        loader = create_dataloader(
            split=split,
            batch_size=batch_size,
            images=images,
            labels=labels,
            splits_dir=splits_dir,
            return_index=True,
            seed=42,
        )
        batch_imgs, batch_labels, batch_idx = next(iter(loader))
        print(
            f"[{split:<11}] images={tuple(batch_imgs.shape)} {batch_imgs.dtype} "
            f"range=[{batch_imgs.min().item():.4f}, {batch_imgs.max().item():.4f}] | "
            f"labels={tuple(batch_labels.shape)} {batch_labels.dtype} "
            f"range=[{batch_labels.min().item()}, {batch_labels.max().item()}] | "
            f"sample_indices={batch_idx.tolist()}"
        )


if __name__ == "__main__":
    run_loader_smoke_check()
