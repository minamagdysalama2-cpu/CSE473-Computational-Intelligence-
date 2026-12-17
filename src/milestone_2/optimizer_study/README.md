# Step 2 — Optimizer Study & Manual AdamW (`src/milestone_2/optimizer_study`)

Implements Slides 15–19:

1. **Five-optimizer sweep** (`sgd` with Nesterov momentum 0.9, `rmsprop`, `adam`, `nadam`, `adamw`) across 3 log-spaced learning rates per optimizer (15 runs) on the Step 1 selected classifier, plus 3-seed replication (`[42, 123, 456]`) on the winning `(optimizer, lr)` setting (`VAL` macro-F1 selection), reporting `steps_to_90pct_best_val_acc`, mean +/- std, LR-sensitivity plots, and one-time `TEST` evaluation.
2. **From-scratch `ManualAdamW`** (`manual_adamw.py`) using decoupled weight decay and bias-corrected raw moments, accompanied by `verify_manual_adamw_against_torch()` comparing parameter trajectories against `torch.optim.AdamW` to numerical rounding precision.
