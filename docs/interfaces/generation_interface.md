# Team T01 Image Generation & Synthetic Dataset Interface Contract

**Owner:** Member 5 (Image Generation & VAE-GAN) — coordinated with Member 1 & Member 2  
**Consumers:** Member 3 (synthetic augmentation study), Member 4 (classifier agreement), Member 2 (VAE vs. VAE-GAN comparison)  
**Framework:** PyTorch (`torch >= 2.1.0`)

---

## 1. Selected Baseline VAE Contract (Milestone 1 → Milestone 2)

Member 5 **reuses** Member 2's `ConvVAE` (`src/milestone_1/vae/model.py`) directly — no duplicate VAE implementation:
- **Selected checkpoint:** `checkpoints/milestone_1/vae/vae_latent_128_best.pt` (`D = 128`, `β = 1.0`, `warmup = 10`, epoch `30`, VAL neg-ELBO `250.17`, active units `128 / 128`).
- **Methods:**
  - `encode(x) -> (mu, logvar)` for `x: [B, 3, 64, 64]` `float32` in `[0.0, 1.0]` → `mu, logvar: [B, 128]`.
  - `decode(z) -> x_hat` for `z: [B, 128]` `float32` → `x_hat: [B, 3, 64, 64]` `float32` in `[0.0, 1.0]` (`Sigmoid` output).
- **Display / storage conversion (kept strictly separate from training tensors):**
  ```python
  images_uint8 = (x_hat.detach().clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
  # Shape: [B, 64, 64, 3] RGB uint8 in [0, 255]
  ```

---

## 2. Generated Sample Storage Format (Outside GitHub)

All generated images are stored **separately** from Member 1's canonical `data/processed/images_uint8.npy` (never mutating real arrays or `data/splits/*.npy`), under `data/processed/generated/<archive_name>/` (uploaded to Team Google Drive; gitignored):

| File | Shape / Format | Dtype | Meaning |
|------|----------------|-------|---------|
| `synthetic_images_uint8.npy` | `[M, 64, 64, 3]` | `uint8` | RGB NHWC generated images in `[0, 255]` |
| `synthetic_labels.npy` | `[M]` | `int64` | Intended class labels `0..9` matching `configs/shared/classes.json` (or `-1` only for unconditional archives) |
| `synthetic_metadata.json` | JSON | JSON | Provenance: `generator_name`, `checkpoint_id`, `checkpoint_sha256`, `conditional_method`, `source_label_regime`, `random_seed`, `num_samples`, `class_counts`, `generation_config`, file SHA-256 hashes |

### Separate Output Directories
- `data/processed/generated/vae_unconditional/` — 10,000 prior samples (`z ~ N(0, I)`) for FID/KID
- `data/processed/generated/vae_conditional_100pct/` — 10,000 class-conditional VAE samples (fitted on `TRAIN`)
- `data/processed/generated/vae_gan_unconditional/` — 10,000 prior VAE-GAN samples for FID/KID
- `data/processed/generated/vae_gan_conditional_100pct/` — balanced class-conditional VAE-GAN samples (fitted on `TRAIN`, ≥1,170/class for ratios `0, 0.25, 0.5, 1.0`)
- `data/processed/generated/vae_gan_conditional_10pct/` — balanced class-conditional VAE-GAN samples (**fitted strictly on `train_10pct`**, ≥117/class for ratios `0, 0.25, 0.5, 1.0`)

---

## 3. Fixed Comparison Manifest (VAE vs. VAE-GAN)

Both VAE and VAE-GAN reconstructions and cross-class interpolations use the **exact same canonical VAL indices** stored in `results/milestone_1/vae_analysis_metadata.json`:
- `val_reconstruction_canonical_indices`: 10 canonical VAL indices (one per class `0..9`).
- `interpolation_canonical_pairs`: 5 fixed cross-class VAL pairs.

---

## 4. Handoff to Member 3 (Ratio-Aware Augmentation Loader)

```python
from src.milestone_2.data.synthetic_dataset import create_ratio_train_dataloader

train_loader, summary = create_ratio_train_dataloader(
    ratio=0.5,                                                # 0.0 | 0.25 | 0.5 | 1.0
    label_regime="train_100pct",                              # "train_100pct" | "train_10pct"
    batch_size=64,
    processed_dir="data/processed",
    splits_dir="data/splits",
    synthetic_dir="data/processed/generated/vae_gan_conditional_100pct",
    transform=shared_train_aug,
    selection_seed=42,
)
```

- Ratio `0.0` returns Member 1's exact original `CanonicalImageNetDataset`.
- Passing any `VAL` or `TEST` index or using a `train_100pct` synthetic archive inside `label_regime="train_10pct"` raises `ValueError` immediately.
