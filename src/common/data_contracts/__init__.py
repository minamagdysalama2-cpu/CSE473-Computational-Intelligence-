"""Public exports for shared Team T01 data contracts."""

from src.common.data_contracts.contracts import (
    ALLOWED_SPLITS,
    AUGMENTATION_ALLOWED_SPLITS,
    IMAGE_SIZE,
    LOADER_SHAPE_PER_IMAGE,
    MAX_ARRAY_SIZE_BYTES,
    NUM_CHANNELS,
    NUM_CLASSES,
    STORAGE_SHAPE_PER_IMAGE,
    ClassSpec,
    RejectedFileRecord,
    SampleRecord,
    SplitName,
    SyntheticBatchMetadata,
    VAEModelContract,
    validate_loader_batch,
    validate_storage_array,
)

__all__ = [
    "ALLOWED_SPLITS",
    "AUGMENTATION_ALLOWED_SPLITS",
    "ClassSpec",
    "IMAGE_SIZE",
    "LOADER_SHAPE_PER_IMAGE",
    "MAX_ARRAY_SIZE_BYTES",
    "NUM_CHANNELS",
    "NUM_CLASSES",
    "RejectedFileRecord",
    "SampleRecord",
    "STORAGE_SHAPE_PER_IMAGE",
    "SplitName",
    "SyntheticBatchMetadata",
    "VAEModelContract",
    "validate_loader_batch",
    "validate_storage_array",
]
