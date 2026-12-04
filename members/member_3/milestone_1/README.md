# Member 3 — Milestone 1: Classification & Label Efficiency

**Owner:** Member 3 (Abanoub Medhat — `abanoubmedhat128@gmail.com`)  
**Status:** Complete (all 5 Milestone 1 classifiers + 9 fixed 10%-label seed runs, Tables 1.3 & 1.4, figures, and tests verified)  
**Dependency:** Member 1 canonical dataset & frozen splits; Member 2 selected VAE (`vae_latent_128_best.pt`, `D = 128`)

---

## Implemented Modules
- `src/common/metrics/classification_metrics.py` — Shared `compute_confusion_matrix`, `compute_classification_metrics`, `count_parameters`, and `evaluate_classifier_on_loader`.
- `src/milestone_1/classification/dataset.py` — Cached VAE posterior mean (`mu`) loader (`LatentFeatureDataset`, `ensure_cached_latents`) and shared `CommonImageAugmentation` (`train` / `train_10pct` only).
- `src/milestone_1/classification/models.py` — `LinearProbe`, `MLPProbe` (single hidden layer), `VAEEncoderClassifier` (fine-tuned or scratch), and `PretrainedResNet18Reference` (`224×224`, TEST-only optimistic upper reference).
- `src/milestone_1/classification/train.py` — Step-budget `train_classifier(...)` loop (`3,000` steps, VAL macro-F1 early stopping, resumable checkpoints, JSON run records).
- `src/milestone_1/classification/evaluate.py` — Checkpoint evaluation, Table 1.3 builder, learning curves, TEST confusion matrix, and most-confused pair example grid.
- `src/milestone_1/classification/label_efficiency.py` — Fixed stratified 10%-label 3-seed study (`[42, 123, 456]`), Table 1.4 builder, and plot.
- `configs/milestone_1/classification.yaml` & `configs/milestone_1/label_efficiency.yaml`
- `tests/milestone_1/test_classification.py`
- `notebooks/milestone_1/03_baseline_classification.ipynb`

---

## Verified Milestone 1 Results

### Table 1.3 — Classifier Comparison (`results/tables/table_1_3_classifiers.csv`)
| Model | Selected (Non-Pretrained) | VAL Top-1 Acc | VAL Macro-F1 | TEST Top-1 Acc | TEST Macro-F1 | Trainable Params | Time (s) |
|---|:---:|---:|---:|---:|---:|---:|---:|
| `linear_probe` | | 44.35% | 0.4352 | 37.40% | 0.3679 | 1,290 | 4.6 |
| `mlp_probe` | | 50.12% | 0.4959 | 45.80% | 0.4516 | 35,594 | 6.0 |
| `finetuned_vae_encoder` | | 82.60% | 0.8218 | 82.20% | 0.8215 | 10,078,218 | 188.9 |
| **`supervised_baseline`** | **Yes** | **86.05%** | **0.8581** | **86.60%** | **0.8660** | **10,078,218** | **184.3** |
| `pretrained_resnet18` (`224×224` ref) | *(TEST ref only)* | 97.75% | 0.9773 | 96.80% | 0.9676 | 11,181,642 | 297.6 |

### Table 1.4 — Label Efficiency: 100% vs. 10% Fixed Stratified Subset (`results/tables/table_1_4_label_efficiency.csv`)
| Model | 100% VAL Acc | 100% TEST Acc | 10% VAL Acc (3 seeds) | 10% TEST Acc (3 seeds) | 10% TEST Macro-F1 |
|---|---:|---:|---:|---:|---:|
| `linear_probe` | 44.35% | 37.40% | 35.12% ± 0.29% | 32.53% ± 0.50% | 0.3152 ± 0.0065 |
| `finetuned_vae_encoder` | 82.60% | 82.20% | 61.64% ± 1.02% | 60.07% ± 2.20% | 0.5983 ± 0.0212 |
| `supervised_baseline` | 86.05% | 86.60% | 64.96% ± 0.56% | 63.80% ± 1.93% | 0.6340 ± 0.0186 |

- **Saved Figures (`results/figures/`):** `m1_classifier_learning_curves.png`, `m1_best_classifier_test_confusion_matrix.png`, `m1_most_confused_pair_examples.png`, `m1_label_efficiency.png`.
- **Checkpoints & SHA-256 Registry:** All 14 best checkpoints logged in `results/checkpoints.csv` (stored on Team Google Drive: https://drive.google.com/drive/folders/1UxM5bn-9xufDwX1Wd9kO7zzIqnw70eQT?usp=sharing).

---

## Handoff to Member 4
- Import `train_classifier`, `build_classifier_optimizer`, `build_classifier_scheduler` from `src.milestone_1.classification.train`.
- Import `compute_classification_metrics`, `evaluate_classifier_on_loader`, `count_parameters` from `src.common.metrics`.
- Import `build_common_image_augmentation`, `create_image_classification_dataloader` from `src.milestone_1.classification.dataset`.

## Run Order (Colab / Kaggle GPU)
```bash
pytest -q tests/milestone_1/test_classification.py
python -m src.milestone_1.classification.train --all
python -m src.milestone_1.classification.label_efficiency --run
python -m src.milestone_1.classification.evaluate --build-tables --eval-test
python -m src.milestone_1.classification.label_efficiency --build-tables
```
