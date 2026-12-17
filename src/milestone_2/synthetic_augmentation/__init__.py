"""Milestone 2 synthetic-data validation, Section 5 dataset manifests, and 16-config augmentation study."""

from src.milestone_2.synthetic_augmentation.augmentation_study import (
    RATIO0_PROTOCOL_MATCH_KEYS,
    build_section3_augmentation_table,
    can_reuse_ratio_zero_record,
    plot_augmentation_matrix_curves,
    run_complete_augmentation_study,
)
from src.milestone_2.synthetic_augmentation.build_datasets import (
    SECTION5_REQUIRED_MANIFEST_FIELDS,
    construct_synthetic_datasets_for_matrix,
    validate_section5_manifest,
)
from src.milestone_2.synthetic_augmentation.dataset import (
    ALLOWED_SOURCE_REGIMES,
    ALLOWED_SYNTHETIC_RATIOS,
    REQUIRED_PROVENANCE_KEYS,
    SyntheticAugmentedDataset,
    compute_balanced_synthetic_counts,
    create_augmented_train_dataloader,
    load_synthetic_bundle,
    save_synthetic_bundle,
    select_balanced_synthetic_indices,
    validate_synthetic_arrays,
)

__all__ = [
    "ALLOWED_SYNTHETIC_RATIOS",
    "ALLOWED_SOURCE_REGIMES",
    "REQUIRED_PROVENANCE_KEYS",
    "SECTION5_REQUIRED_MANIFEST_FIELDS",
    "RATIO0_PROTOCOL_MATCH_KEYS",
    "SyntheticAugmentedDataset",
    "validate_synthetic_arrays",
    "compute_balanced_synthetic_counts",
    "select_balanced_synthetic_indices",
    "save_synthetic_bundle",
    "load_synthetic_bundle",
    "create_augmented_train_dataloader",
    "validate_section5_manifest",
    "construct_synthetic_datasets_for_matrix",
    "can_reuse_ratio_zero_record",
    "build_section3_augmentation_table",
    "plot_augmentation_matrix_curves",
    "run_complete_augmentation_study",
]
