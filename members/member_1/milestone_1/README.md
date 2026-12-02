# Member 1 — Milestone 1: Dataset & Shared Infrastructure

**Owner:** Member 1  
**Branch:** `member1/milestone1-dataset`  
**Contract Reference:** `docs/interfaces/README.md`

---

## One-Command Commands

### 1. Run Automated Dataset & Contract Tests
```bash
pytest -q tests/common tests/milestone_1
```

### 2. Rebuild Canonical 64×64 Dataset from Raw ILSVRC-2012 Files
```bash
python -m src.milestone_1.data.prepare_subset \
  --config configs/shared/dataset.yaml \
  --raw-train-root /kaggle/input/imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC/train \
  --raw-val-root /kaggle/input/imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC/val \
  --val-ground-truth /kaggle/input/imagenet-object-localization-challenge/LOC_val_solution.csv \
  --output-dir data/processed \
  --splits-dir data/splits
```

### 3. Generate Audit Figures & Table 1.1
```bash
python -m src.milestone_1.data.plot_dataset \
  --processed-dir data/processed \
  --splits-dir data/splits \
  --figures-dir results/figures \
  --tables-dir results/tables
```

### 4. Loader Interface Smoke Check
```bash
python -m src.milestone_1.data.dataset
```

---

## Dataset Handoff Package (Fill After Running Build on Kaggle)

> Never commit `images_uint8.npy`, `labels.npy`, or raw ImageNet files to GitHub.

- **Private Team Cloud Storage Link:** `_TBD — Google Drive link_`
- **Array Shape / Dtype:** `_e.g. [13500, 64, 64, 3], uint8_`
- **File Size:** `_TBD MB (< 200 MB)_`
- **SHA-256 (`images_uint8.npy`):** `_from data/processed/dataset_manifest.json_`
- **SHA-256 (`labels.npy`):** `_from data/processed/dataset_manifest.json_`
- **Teammate Verification:** `_Member name + date confirming loader smoke check passed_`
