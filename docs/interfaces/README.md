# Team T01 Shared Dataset & Model Interface Contract

**Owner:** Member 1 (Dataset & Shared Infrastructure)  
**Applies to:** Members 1–5 across Milestone 1 and Milestone 2  
**Framework:** PyTorch (`torch >= 2.1.0`)

---

## 1. Fixed Label Order (`configs/shared/classes.json`)

Every dataset loader, classifier logit head, probe, generator, table, and confusion matrix **must** load this mapping via `src.milestone_1.data.class_mapping.load_class_mapping()`.

| Label | WordNet ID | Class Name |
|------:|------------|------------|
| 0 | `n01871265` | tusker |
| 1 | `n02058221` | albatross |
| 2 | `n02109525` | Saint Bernard |
| 3 | `n02109961` | husky |
| 4 | `n02486410` | baboon |
| 5 | `n03485407` | hand-held computer |
| 6 | `n03854065` | organ |
| 7 | `n03956157` | planetarium |
| 8 | `n03958227` | plastic bag |
| 9 | `n13052670` | hen-of-the-woods |

---

## 2. Canonical Storage Format (Outside GitHub)

| File | Shape | Dtype | Notes |
|------|-------|-------|-------|
| `data/processed/images_uint8.npy` | `[N, 64, 64, 3]` | `uint8` | RGB NHWC, strictly `< 200 MB` |
| `data/processed/labels.npy` | `[N]` | `int64` | Integer class labels in `0..9` |
| `data/processed/sample_index.csv` | `N` rows | CSV | Traces every canonical index to source file, mode, size |
| `data/processed/rejected_files.csv` | `R` rows | CSV | Every corrupt or excluded file with exact reason |
| `data/processed/dataset_manifest.json` | JSON | JSON | Config, preprocessing, class counts, SHA-256 hashes |

### Preprocessing Rule
- Open safely with `PIL.ImageFile.LOAD_TRUNCATED_IMAGES = False` and `img.load()`.
- Apply EXIF orientation transpose when valid; convert any color mode (`L`, `LA`, `CMYK`, `RGBA`, `P`, etc.) to `RGB`.
- Aspect-ratio-preserving center crop to `64 × 64` via `PIL.ImageOps.fit(..., method=Image.Resampling.BICUBIC, centering=(0.5, 0.5))`.
- Corrupt or excluded files are **never** silently skipped; they are logged to `rejected_files.csv`.

---

## 3. Frozen Split Contract (`data/splits/`)

Splits are created **once** with `seed = 42` and loaded identically in every experiment:

| File | Split Name | Construction Rule | Allowed Usage |
|------|------------|-------------------|---------------|
| `train_indices.npy` | `train` | Stratified 90% of training pool per class (~11,700) | Fitting models, probes, normalisation, VAE |
| `train_10pct_indices.npy` | `train_10pct` | Fixed stratified 10% subset of `train` (~1,170) | Label-efficiency & M2 10%-label studies |
| `val_indices.npy` | `val` | Stratified 10% of training pool per class (~1,300) | Model selection, early stopping, HPs |
| `test_indices.npy` | `test` | Official ILSVRC-2012 validation set (50/class = 500) | **Final evaluation once only; never for decisions** |

---

## 4. PyTorch DataLoader API (`src/milestone_1/data/dataset.py`)

```python
from src.milestone_1.data import create_dataloader, load_canonical_arrays

images, labels = load_canonical_arrays("data/processed")

train_loader = create_dataloader(
    split="train",            # 'train' | 'train_10pct' | 'val' | 'test'
    batch_size=64,
    images=images,
    labels=labels,
    splits_dir="data/splits",
    transform=my_train_aug,   # ONLY allowed on 'train' and 'train_10pct'
    return_index=False,       # Set True to also receive canonical_index
    seed=42,
)
```

- `images`: `torch.Tensor`, shape `[B, 3, 64, 64]` (NCHW), `torch.float32`, range `[0.0, 1.0]`.
- `labels`: `torch.Tensor`, shape `[B]`, `torch.int64`, range `0..9`.
- Passing `transform` to `split='val'` or `split='test'` raises `ValueError`.

---

## 5. Shared VAE Model Contract (`src/common/data_contracts/contracts.py`)

- `encode(x) -> (mu, logvar)` for `x` of shape `[B, 3, 64, 64]` in `[0, 1]`.
- `decode(z) -> reconstruction` of shape `[B, 3, 64, 64]` in `[0, 1]`.
- `forward(x) -> (reconstruction, mu, logvar)`.
