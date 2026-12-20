"""Synthetic-data augmentation contracts, dataset manifests, and Milestone 2 augmentation studies."""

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
from src.milestone_2.synthetic_augmentation.experiment import (
    aggregate_ratio_runs,
    plot_accuracy_vs_synthetic_ratio,
    run_synthetic_augmentation_study,
)

__all__ = [
    "ALLOWED_SYNTHETIC_RATIOS",
    "ALLOWED_SOURCE_REGIMES",
    "REQUIRED_PROVENANCE_KEYS",
    "SECTION5_REQUIRED_MANIFEST_FIELDS",
    "RATIO0_PROTOCOL_MATCH_KEYS",
    "SyntheticAugmentedDataset",
    "compute_balanced_synthetic_counts",
    "create_augmented_train_dataloader",
    "load_synthetic_bundle",
    "save_synthetic_bundle",
    "select_balanced_synthetic_indices",
    "validate_synthetic_arrays",
    "aggregate_ratio_runs",
    "plot_accuracy_vs_synthetic_ratio",
    "run_synthetic_augmentation_study",
    "validate_section5_manifest",
    "construct_synthetic_datasets_for_matrix",
    "can_reuse_ratio_zero_record",
    "build_section3_augmentation_table",
    "plot_augmentation_matrix_curves",
    "run_complete_augmentation_study",
]
