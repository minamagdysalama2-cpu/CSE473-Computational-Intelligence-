# Member 3 — Milestone 1: Classification & Label Efficiency

## Implemented Modules
- `src/common/metrics/classification_metrics.py` — Shared `compute_confusion_matrix`, `compute_classification_metrics`, `count_parameters`, and `evaluate_classifier_on_loader`.
- `src/milestone_1/classification/dataset.py` — Cached VAE posterior mean (`mu`) loader (`LatentFeatureDataset`, `ensure_cached_latents`) and shared `CommonImageAugmentation` (`train` / `train_10pct` only).
- `src/milestone_1/classification/models.py` — `LinearProbe`, `MLPProbe` (single hidden layer), `VAEEncoderClassifier` (fine-tuned or scratch), and `PretrainedResNet18Reference` (TEST-only upper reference).
- `src/milestone_1/classification/train.py` — Step-budget `train_classifier(...)` loop with VAL macro-F1 early stopping, resumable checkpoints, and JSON run records.
- `src/milestone_1/classification/evaluate.py` — Checkpoint evaluation, Table 1.3 builder, learning curves, TEST confusion matrix, and most-confused pair example grid.
- `src/milestone_1/classification/label_efficiency.py` — Fixed stratified 10%-label 3-seed study (`[42, 123, 456]`), Table 1.4 builder, and plot.
- `configs/milestone_1/classification.yaml` & `configs/milestone_1/label_efficiency.yaml`
- `tests/milestone_1/test_classification.py`
- `notebooks/milestone_1/03_baseline_classification.ipynb`

## Handoff to Member 4
- Import `train_classifier`, `build_classifier_optimizer`, `build_classifier_scheduler` from `src.milestone_1.classification.train`.
- Import `compute_classification_metrics`, `evaluate_classifier_on_loader`, `count_parameters` from `src.common.metrics`.
- Import `build_common_image_augmentation`, `create_image_classification_dataloader` from `src.milestone_1.classification.dataset`.

## Run Order (Colab / GPU)
```bash
pytest -q tests/milestone_1/test_classification.py
python -m src.milestone_1.classification.train --all
python -m src.milestone_1.classification.label_efficiency --run
python -m src.milestone_1.classification.evaluate --build-tables --eval-test
python -m src.milestone_1.classification.label_efficiency --build-tables
```
