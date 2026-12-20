# Milestone 2 Synthetic-Data Augmentation Package (`src/milestone_2/synthetic_augmentation/`)

**Owner:** Mina Magdy Salama Ibrahim (`2200208`, Member 4 — Image Generation, VAE-GAN & Complete Augmentation Study)

## Contents

- `dataset.py`: Canonical `[N, 64, 64, 3]` `uint8` synthetic bundle validator, balanced per-class synthetic selector, `SyntheticAugmentedDataset`, and `create_augmented_train_dataloader` enforcing strict `VAL`/`TEST` isolation and `10%`-regime label-leakage guards.
- `build_datasets.py`: Constructs synthetic datasets across ratios `{0.0, 0.25, 0.5, 1.0}` for both `train_10pct` (`10%`-only class Gaussians) and `train_100pct` (`100%` `TRAIN` class Gaussians) with full Section 5 provenance `manifest.json` files and consolidated manifest tables (`table_2_5_dataset_manifests.csv` / `.md`).
- `augmentation_study.py`: Runs all **16 augmentation configurations** (`Winning advanced classifier` & `Fine-tuned VAE encoder` × `{10%, 100%}` labels × `{0, 0.25, 0.5, 1.0}`, 3 seeds `[42, 123, 456]`), enforces identical-protocol ratio-0 reuse rules, exports Section 3 Table 2.5 (`table_2_5_augmentation_results.csv` / `.md`), and plots accuracy/macro-F1 vs. synthetic ratio with seed spread.
