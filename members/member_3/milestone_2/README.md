# Member 3 — Milestone 2: Synthetic-Data Augmentation Evaluation

## Implemented Modules
- `configs/milestone_2/synthetic_augmentation.yaml`
- `src/milestone_2/synthetic_augmentation/build_dataset.py` — Validates Member 5 `.npz` archives (`images`, `labels`, `class_names`, `generator_checkpoint_sha256`, `sampling_method`, `seed`, `generation_count`), enforces zero VAL/TEST leakage, and builds equal per-class subsets for ratios `0, 0.25, 0.5, 1`.
- `src/milestone_2/synthetic_augmentation/train_classifier.py` — Trains both `best_optimizer_study_classifier` (via `--m4-factory`) and `finetuned_vae_encoder` across all ratios at 10% (3 seeds) and 100% labels, reusing matching ratio-0 runs.
- `src/milestone_2/synthetic_augmentation/evaluate.py` — Generates `results/tables/table_2_5_augmentation.csv` and `results/figures/m2_accuracy_vs_synthetic_ratio.png`.
- `tests/milestone_2/test_synthetic_augmentation.py`
- `notebooks/milestone_2/08_synthetic_augmentation.ipynb`
