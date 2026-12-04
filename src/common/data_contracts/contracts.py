"""Shared data contracts, tensor specifications, and model interfaces for Team T01."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol, Tuple, runtime_checkable

import numpy as np
import torch

SplitName = Literal["train", "train_10pct", "val", "test"]
ALLOWED_SPLITS: Tuple[str, ...] = ("train", "train_10pct", "val", "test")
AUGMENTATION_ALLOWED_SPLITS: Tuple[str, ...] = ("train", "train_10pct")

# Canonical dataset constants for CSE473 Team T01
NUM_CLASSES: int = 10
IMAGE_SIZE: int = 64
NUM_CHANNELS: int = 3
STORAGE_SHAPE_PER_IMAGE: Tuple[int, int, int] = (IMAGE_SIZE, IMAGE_SIZE, NUM_CHANNELS)
LOADER_SHAPE_PER_IMAGE: Tuple[int, int, int] = (NUM_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
MAX_ARRAY_SIZE_BYTES: int = 200 * 1024 * 1024  # 200 MB limit from course brief


@dataclass(frozen=True)
class ClassSpec:
    """Single class definition in Team T01's fixed label order."""

    label: int
    wordnet_id: str
    name: str


@dataclass(frozen=True)
class SampleRecord:
    """Metadata record tracing one row in images_uint8.npy back to its source file."""

    canonical_index: int
    source_split: Literal["train_pool", "official_val"]
    wordnet_id: str
    label: int
    filename: str
    original_mode: str
    original_width: int
    original_height: int


@dataclass(frozen=True)
class RejectedFileRecord:
    """Record of an image file excluded or rejected during preprocessing."""

    filename: str
    wordnet_id: str
    label: int
    source_split: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SyntheticBatchMetadata:
    """Provenance metadata required for every generated image archive in Milestone 2."""

    generator_name: str
    checkpoint_id: str
    random_seed: int
    num_samples: int
    class_counts: dict[str, int]
    generation_config: dict[str, Any] = field(default_factory=dict)
    source_label_regime: Literal["train_100pct", "train_10pct", "unconditional"] = "train_100pct"
    checkpoint_sha256: str = ""
    conditional_method: str = "class_conditional_gaussian"
    created_at_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class VAEModelContract(Protocol):
    """Shared VAE interface agreed across Members 1-5."""

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode batch x [B, 3, 64, 64] in [0, 1] -> (mu, logvar)."""
        ...

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent batch z [B, D] -> reconstruction [B, 3, 64, 64] in [0, 1]."""
        ...

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass -> (reconstruction, mu, logvar)."""
        ...


def validate_storage_array(
    images: np.ndarray,
    labels: np.ndarray,
    *,
    num_classes: int = NUM_CLASSES,
    image_size: int = IMAGE_SIZE,
    check_size_limit: bool = True,
) -> None:
    """Validate canonical NHWC uint8 image array and integer labels against Team T01 contract."""
    if not isinstance(images, np.ndarray):
        raise TypeError(f"images must be a numpy.ndarray, got {type(images).__name__}")
    if not isinstance(labels, np.ndarray):
        raise TypeError(f"labels must be a numpy.ndarray, got {type(labels).__name__}")

    if images.ndim != 4:
        raise ValueError(
            f"images must be 4D NHWC [N, H, W, C], got shape {images.shape}"
        )
    expected_tail = (image_size, image_size, NUM_CHANNELS)
    if images.shape[1:] != expected_tail:
        raise ValueError(
            f"images spatial/channel shape must be {expected_tail}, got {images.shape[1:]}"
        )
    if images.dtype != np.uint8:
        raise ValueError(f"images dtype must be uint8, got {images.dtype}")

    if labels.ndim != 1:
        raise ValueError(f"labels must be 1D [N], got shape {labels.shape}")
    if labels.shape[0] != images.shape[0]:
        raise ValueError(
            f"images count ({images.shape[0]}) != labels count ({labels.shape[0]})"
        )
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"labels dtype must be integer, got {labels.dtype}")

    if labels.size > 0:
        min_label = int(labels.min())
        max_label = int(labels.max())
        if min_label < 0 or max_label >= num_classes:
            raise ValueError(
                f"labels must be in [0, {num_classes - 1}], got [{min_label}, {max_label}]"
            )

    if check_size_limit and images.nbytes >= MAX_ARRAY_SIZE_BYTES:
        size_mb = images.nbytes / (1024 * 1024)
        raise ValueError(
            f"images array size is {size_mb:.2f} MB, exceeding the 200 MB course limit."
        )


def validate_loader_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    num_classes: int = NUM_CLASSES,
    image_size: int = IMAGE_SIZE,
) -> None:
    """Validate a DataLoader batch against the shared NCHW float32 [0, 1] contract."""
    if not isinstance(images, torch.Tensor) or not isinstance(labels, torch.Tensor):
        raise TypeError("Batch images and labels must be torch.Tensor instances.")
    if images.ndim != 4:
        raise ValueError(f"Expected 4D NCHW tensor, got shape {tuple(images.shape)}")
    expected_chw = (NUM_CHANNELS, image_size, image_size)
    if tuple(images.shape[1:]) != expected_chw:
        raise ValueError(
            f"Expected per-image shape {expected_chw}, got {tuple(images.shape[1:])}"
        )
    if images.dtype != torch.float32:
        raise ValueError(f"Expected float32 image tensor, got {images.dtype}")
    if images.numel() > 0:
        min_val = float(images.min().item())
        max_val = float(images.max().item())
        if min_val < -1e-6 or max_val > 1.0 + 1e-6:
            raise ValueError(
                f"Expected image values in [0, 1], got [{min_val:.4f}, {max_val:.4f}]"
            )

    if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
        raise ValueError(
            f"Labels shape {tuple(labels.shape)} incompatible with batch size {images.shape[0]}"
        )
    if labels.dtype != torch.int64:
        raise ValueError(f"Expected int64 (torch.long) labels, got {labels.dtype}")
    if labels.numel() > 0:
        min_l = int(labels.min().item())
        max_l = int(labels.max().item())
        if min_l < 0 or max_l >= num_classes:
            raise ValueError(
                f"Expected labels in [0, {num_classes - 1}], got [{min_l}, {max_l}]"
            )
