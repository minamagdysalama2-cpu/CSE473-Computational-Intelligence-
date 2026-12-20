"""Synthetic-data augmentation contracts, dataset builders, and dataloaders for Milestone 2."""

from src.milestone_2.synthetic_augmentation.dataset import (
    ALLOWED_SYNTHETIC_RATIOS,
    ALLOWED_SOURCE_REGIMES,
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
]
