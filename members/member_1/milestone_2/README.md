# Member 1 — Milestone 2 Work Area & Handoffs

**Owner:** Member 1 (Mina Magdy Salama Ibrahim — `2200208`)  
**Scope:** Keep Milestone 1 canonical dataset & frozen splits (`TRAIN`, `TRAIN_10%`, `VAL`, `TEST`) unchanged, and provide Milestone 2 synthetic-data bundle contracts, balanced ratio selection (`0, 0.25, 0.5, 1.0`), leakage guards, and `SyntheticAugmentedDataset` / `create_augmented_train_dataloader` for Members 3 & 5.

## Implemented Deliverables
- `configs/milestone_2/synthetic_augmentation.yaml` — Canonical ratios (`0.0, 0.25, 0.5, 1.0`), regime rules, and real-only `VAL`/`TEST` guardrails.
- `src/milestone_2/synthetic_augmentation/dataset.py` — `validate_synthetic_arrays`, `compute_balanced_synthetic_counts`, `select_balanced_synthetic_indices`, `SyntheticAugmentedDataset`, `save_synthetic_bundle`, `load_synthetic_bundle`, and `create_augmented_train_dataloader`.
- `tests/milestone_2/test_member1_m2_data.py` — Automated contract, leakage-guard, ratio-scaling, and round-trip I/O tests.
