"""Milestone 2 synthetic-augmentation evaluation package (Member 3)."""

from src.milestone_2.synthetic_augmentation.build_dataset import (
    AugmentedImageDataset,
    compute_balanced_synthetic_counts,
    create_augmented_dataloader,
    load_synthetic_archive,
    select_balanced_synthetic_indices,
)
from src.milestone_2.synthetic_augmentation.evaluate import (
    build_table_2_5,
    plot_accuracy_vs_synthetic_ratio,
)
from src.milestone_2.synthetic_augmentation.train_classifier import (
    run_synthetic_augmentation_experiment,
)

__all__ = [
    "AugmentedImageDataset",
    "build_table_2_5",
    "compute_balanced_synthetic_counts",
    "create_augmented_dataloader",
    "load_synthetic_archive",
    "plot_accuracy_vs_synthetic_ratio",
    "run_synthetic_augmentation_experiment",
    "select_balanced_synthetic_indices",
]
