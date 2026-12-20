# Step 2 — Optimizer Study & Manual AdamW (`src/milestone_2/optimizer_study`)

Implements Slides 15–19:

1. **Five-optimizer sweep** (`sgd` with Nesterov momentum 0.9, `rmsprop`, `adam`, `nadam`, `adamw`) across the configured learning rates on the selected classifier. The full-study entry point also replicates the overall winning setting and performs TEST evaluation only when explicitly requested.
2. **From-scratch `ManualAdamW`** (`manual_adamw.py`) using decoupled weight decay and bias-corrected raw moments, accompanied by `verify_manual_adamw_against_torch()` comparing parameter trajectories against `torch.optim.AdamW` to numerical rounding precision.

## Step 3 — Compare additional optimizer settings

After all seed-42 LR-sweep records exist in `results/runs/`, compare the two configured additional settings for each optimizer at its best learning rate. Selection uses VAL macro-F1 only; TEST is not used. The existing three learning rates per optimizer are retained for this continuation, although the project brief describes a five-value sweep.

```python
%cd /content/CSE473-Computational-Intelligence-
!python -m src.milestone_2.optimizer_study.study --config configs/milestone_2/optimizer_study.yaml --selected-classifier configs/milestone_2/selected_classifier.yaml --device cuda --sweep-settings --output-dir /content/drive/MyDrive/optimizer_steps
```

This writes setting-run JSONs, checkpoints, a checkpoint registry, `table_2_6_optimizer_settings.csv`, and `optimizer_setting_sweep_summary.json` to the mounted Drive folder.

## Step 4 — Replicate each optimizer's best configuration

After the Step 3 sweep completes, run the replication entry point using the same output directory. It selects the best configuration (the best-LR baseline or either additional setting) for each optimizer by seed-42 VAL macro-F1, reuses completed matching seed records, and trains only missing seeds from `replication_seeds`. It does not rerun either sweep or evaluate TEST.

```python
%cd /content/CSE473-Computational-Intelligence-
!python -m src.milestone_2.optimizer_study.study --config configs/milestone_2/optimizer_study.yaml --selected-classifier configs/milestone_2/selected_classifier.yaml --device cuda --replicate-each-optimizer --output-dir /content/drive/MyDrive/optimizer_steps
```

Run both commands from the repository root after mounting Drive and preparing the canonical data and splits. The output directory receives setting and seed-replication run JSONs, checkpoints, and a checkpoint registry. Step 4 also writes `table_2_4_optimizer_seed_replication.csv` and `optimizer_seed_replication_summary.json`. The original LR-sweep records must remain available in the repository's `results/runs/` directory.
