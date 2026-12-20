"""Milestone 2 Step 2 optimizer study and manual AdamW implementation."""

from src.milestone_2.optimizer_study.manual_adamw import (
    ManualAdamW,
    verify_manual_adamw_against_torch,
    verify_manual_adamw_vs_torch,
)
from src.milestone_2.optimizer_study.study import (
    OPTIMIZER_NAMES,
    aggregate_seed_runs,
    compute_steps_to_90pct_best_val_acc,
    evaluate_best_optimizer_on_test,
    plot_optimizer_lr_sensitivity,
    plot_seed_training_curves,
    run_optimizer_seed_replications,
    run_optimizer_setting_sweeps,
    run_optimizer_study,
    save_optimizer_table,
)

__all__ = [
    "ManualAdamW",
    "verify_manual_adamw_against_torch",
    "verify_manual_adamw_vs_torch",
    "OPTIMIZER_NAMES",
    "compute_steps_to_90pct_best_val_acc",
    "aggregate_seed_runs",
    "save_optimizer_table",
    "plot_optimizer_lr_sensitivity",
    "plot_seed_training_curves",
    "evaluate_best_optimizer_on_test",
    "run_optimizer_study",
    "run_optimizer_setting_sweeps",
    "run_optimizer_seed_replications",
]
