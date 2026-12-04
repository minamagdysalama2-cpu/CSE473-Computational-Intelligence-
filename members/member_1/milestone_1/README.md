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
**Verified Result:** `9 passed` (Python 3.13.18, PyTorch 2.11.0, TorchVision 0.26.0, NumPy 2.1.3, Pillow 13.0.0).

### 2. Rebuild Canonical 64×64 Dataset from Raw ILSVRC-2012 Files
```bash
python -m src.milestone_1.data.prepare_subset \
  --config configs/shared/dataset.yaml \
  --raw-train-root /kaggle/input/competitions/imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC/train \
  --raw-val-root /kaggle/input/competitions/imagenet-object-localization-challenge/ILSVRC/Data/CLS-LOC/val \
  --val-ground-truth /kaggle/input/competitions/imagenet-object-localization-challenge/LOC_val_solution.csv \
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

## Dataset Handoff Package (Team T01 Private Storage)

> **Policy:** `images_uint8.npy`, `labels.npy`, and raw ImageNet images are stored **outside GitHub** in Team T01's shared Google Drive. Download them into `data/processed/` in Colab/local before training.

- **Shared Google Drive Folder (Private Team Link):** https://drive.google.com/drive/folders/1UxM5bn-9xufDwX1Wd9kO7zzIqnw70eQT?usp=sharing
- **Source:** ILSVRC-2012 via Kaggle mirror (`imagenet-object-localization-challenge`)
- **Preprocessing:** RGB conversion + aspect-ratio-preserving center crop (`PIL.ImageOps.fit`, `BICUBIC`) to `64 × 64`
- **`images_uint8.npy`:**
  - **Shape:** `(12973, 64, 64, 3)` (NHWC)
  - **Dtype:** `uint8`
  - **File Size:** `152.03 MB` (`159,412,352` bytes — strictly `< 200 MB`)
  - **SHA-256:** `4cc98ec9cadb017156b66e2e323e5a4646bf24fc42edda9ce46c03c6a7aaf548`
- **`labels.npy`:**
  - **Shape:** `(12973,)`
  - **Dtype:** `int64` (values `0..9` matching `configs/shared/classes.json`)
  - **SHA-256:** `869b32bbec915f960fa87a9b83fcdd9f5426a457157b62cb80aa6738a8690b55`
- **Frozen Split Counts (`seed = 42`, saved in `data/splits/`):**
  - `TRAIN`: `11,226`
  - `TRAIN (10% fixed subset)`: `1,122`
  - `VAL`: `1,247`
  - `TEST` (official ILSVRC-2012 val): `500` (`50` per class)
  - `Rejected files`: `0` (logged in `data/processed/rejected_files.csv`)

---

## Table 1.1 — Team T01 Dataset Summary (`results/tables/table_1_1_dataset.csv`)

| Label | WordNet ID | Class | TRAIN | TRAIN 10% | VAL | TEST | Total | Rejected |
|------:|------------|-------|------:|----------:|----:|-----:|------:|---------:|
| 0 | `n01871265` | tusker | 1170 | 117 | 130 | 50 | 1350 | 0 |
| 1 | `n02058221` | albatross | 1170 | 117 | 130 | 50 | 1350 | 0 |
| 2 | `n02109525` | Saint Bernard | 1170 | 117 | 130 | 50 | 1350 | 0 |
| 3 | `n02109961` | husky | 1170 | 117 | 130 | 50 | 1350 | 0 |
| 4 | `n02486410` | baboon | 1170 | 117 | 130 | 50 | 1350 | 0 |
| 5 | `n03485407` | hand-held computer | 931 | 93 | 103 | 50 | 1084 | 0 |
| 6 | `n03854065` | organ | 1170 | 117 | 130 | 50 | 1350 | 0 |
| 7 | `n03956157` | planetarium | 1143 | 114 | 127 | 50 | 1320 | 0 |
| 8 | `n03958227` | plastic bag | 962 | 96 | 107 | 50 | 1119 | 0 |
| 9 | `n13052670` | hen-of-the-woods | 1170 | 117 | 130 | 50 | 1350 | 0 |
| **TOTAL** | — | **All 10 classes** | **11,226** | **1,122** | **1,247** | **500** | **12,973** | **0** |

---

## Handoff Acceptance Checklist
- [x] `images_uint8.npy` (`152.03 MB < 200 MB`) and `labels.npy` uploaded to Team T01 shared Google Drive.
- [x] Frozen split indices (`data/splits/*.npy`, `split_manifest.json`) committed to Git.
- [x] Preprocessing manifest (`dataset_manifest.json`), `rejected_files.csv`, `sample_index.csv`, Table 1.1 CSV, and audit figures committed to Git.
- [x] Automated `pytest` suite (`9 passed`) and DataLoader smoke check (`[4, 3, 64, 64]` `float32` in `[0, 1]`) verified.
- [x] Teammate verification (verified by Member 2 across all 6 GPU VAE runs and Member 3 across all 14 classification/label-efficiency runs).
