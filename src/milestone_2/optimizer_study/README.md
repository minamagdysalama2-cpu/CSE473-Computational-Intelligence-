# Step 2 — Optimizer Study & Manual AdamW (`src/milestone_2/optimizer_study`)

Implements Slides 15–19:

1. **Five-optimizer sweep** (`sgd` with Nesterov momentum 0.9, `rmsprop`, `adam`, `nadam`, `adamw`) across five log-spaced learning rates per optimizer on the selected classifier. Baseline optimizer parameters follow the installed PyTorch defaults, except for the required SGD momentum/Nesterov setting. The corrected sweep uses a separate run/checkpoint namespace so the earlier three-rate pilot remains intact.
2. **From-scratch `ManualAdamW`** (`manual_adamw.py`) using decoupled weight decay and bias-corrected raw moments, accompanied by `verify_manual_adamw_against_torch()` comparing parameter trajectories against `torch.optim.AdamW` to numerical rounding precision.

## Step 2 — Run the complete learning-rate sweep

Run this first from the repository root after mounting Drive and preparing the canonical data and splits:

```python
%cd /content/CSE473-Computational-Intelligence-
!python -m src.milestone_2.optimizer_study.study --config configs/milestone_2/optimizer_study.yaml --selected-classifier configs/milestone_2/selected_classifier.yaml --device cuda
```

The five LR runs per optimizer write JSON records under `results/runs/optimizer_study_full_grid/`, checkpoints under `checkpoints/milestone_2/optimizer_study_full_grid/`, and a separate registry at `results/checkpoints_optimizer_study_full_grid.csv`. Copy the run records, checkpoints, registry, table, figures, and summary to Drive before the Colab runtime ends:

```python
!mkdir -p /content/drive/MyDrive/optimizer_steps_full_grid/results/runs
!mkdir -p /content/drive/MyDrive/optimizer_steps_full_grid/results/milestone_2/tables
!mkdir -p /content/drive/MyDrive/optimizer_steps_full_grid/results/milestone_2/figures
!mkdir -p /content/drive/MyDrive/optimizer_steps_full_grid/checkpoints/milestone_2
!cp -r results/runs/optimizer_study_full_grid /content/drive/MyDrive/optimizer_steps_full_grid/results/runs/
!cp -r checkpoints/milestone_2/optimizer_study_full_grid /content/drive/MyDrive/optimizer_steps_full_grid/checkpoints/milestone_2/
!cp results/checkpoints_optimizer_study_full_grid.csv /content/drive/MyDrive/optimizer_steps_full_grid/results/
!cp results/milestone_2/tables/table_2_2_optimizers.csv /content/drive/MyDrive/optimizer_steps_full_grid/results/milestone_2/tables/
!cp results/milestone_2/figures/m2_optimizer_val_acc_vs_lr.png /content/drive/MyDrive/optimizer_steps_full_grid/results/milestone_2/figures/
!cp results/milestone_2/figures/m2_best_optimizer_curves.png /content/drive/MyDrive/optimizer_steps_full_grid/results/milestone_2/figures/
!cp results/milestone_2/optimizer_study_summary.json /content/drive/MyDrive/optimizer_steps_full_grid/results/milestone_2/
```

Keep the same repository checkout available for Steps 3 and 4, since those commands read the LR-sweep records from the configured `runs_dir`.

## Step 3 — Compare additional optimizer settings

After all 25 seed-42 LR-sweep records exist, compare the two configured additional settings for each optimizer at its best learning rate. Selection uses VAL macro-F1 only; TEST is not used.

```python
%cd /content/CSE473-Computational-Intelligence-
!python -m src.milestone_2.optimizer_study.study --config configs/milestone_2/optimizer_study.yaml --selected-classifier configs/milestone_2/selected_classifier.yaml --device cuda --sweep-settings --output-dir /content/drive/MyDrive/optimizer_steps_full_grid
```

This writes setting-run JSONs, checkpoints, a checkpoint registry, `table_2_6_optimizer_settings.csv`, and `optimizer_setting_sweep_summary.json` to the mounted Drive folder.

## Step 4 — Replicate each optimizer's best configuration

After the Step 3 sweep completes, run the replication entry point using the same output directory. It selects the best configuration (the best-LR baseline or either additional setting) for each optimizer by seed-42 VAL macro-F1, reuses completed matching seed records, and trains only missing seeds from `replication_seeds`. It does not rerun either sweep or evaluate TEST.

```python
%cd /content/CSE473-Computational-Intelligence-
!python -m src.milestone_2.optimizer_study.study --config configs/milestone_2/optimizer_study.yaml --selected-classifier configs/milestone_2/selected_classifier.yaml --device cuda --replicate-each-optimizer --output-dir /content/drive/MyDrive/optimizer_steps_full_grid
```

Run both commands from the repository root after mounting Drive and preparing the canonical data and splits. The output directory receives setting and seed-replication run JSONs, checkpoints, and a checkpoint registry. Step 4 also writes `table_2_4_optimizer_seed_replication.csv` and `optimizer_seed_replication_summary.json`. The original LR-sweep records must remain available in the repository's `results/runs/` directory.
