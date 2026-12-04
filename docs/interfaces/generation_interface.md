# Team T01 — Generation & Visualization Interface Contract (Member 5 — Milestone 1)

**Owner:** Member 5 (Image Generation & VAE-GAN)  
**Coordinated with:** Member 1 (Dataset & Splits), Member 2 (VAE), Member 3 (Downstream Augmentation), Member 4 (Classifier Agreement)  
**Scope:** Milestone 1 preparation — VAE decoder contract, display conversion rules, image-grid utilities, fixed validation examples, and downstream generated-data specification for Milestone 2.

---

## 1. Agreed VAE Decoder Contract (Member 2 -> Member 5)

Member 5 reuses Member 2's `ConvVAE` (`src/milestone_1/vae/model.py`, loaded via `load_vae_from_checkpoint` in `src/milestone_1/vae/evaluate.py`) and does **not** duplicate the VAE architecture.

- **Selected Milestone 1 Checkpoint:** `checkpoints/milestone_1/vae/vae_latent_128_best.pt` (stored on Team Google Drive; SHA-256 logged in `results/checkpoints.csv`).
- **Latent dimension:** `D = 128` (`beta = 1.0`, `warmup_epochs = 10`).
- **Model methods:**
  - `encode(x)` — Input `x`: `float32` `[B, 3, 64, 64]` in `[0, 1]` -> Output `(mu, logvar)` of shape `[B, 128]`.
  - `decode(z)` — Input `z`: `float32` `[B, 128]` -> Output `recon`: `float32` `[B, 3, 64, 64]` in `[0, 1]` (via Sigmoid).
  - `forward(x)` — Output `(recon, mu, logvar)`.
- **Preprocessing convention:** Images are stored as `uint8` NHWC `[N, 64, 64, 3]` RGB and scaled to `float32` NCHW `[B, 3, 64, 64]` in `[0, 1]` via `/ 255.0`.

---

## 2. Display Conversion Rule (Keeping Training Tensors Separate)

Training and evaluation losses operate strictly on `float32` NCHW tensors in `[0, 1]`. Conversion to `uint8` RGB for PNG plotting is performed **only** at visualization/export boundaries via `to_display_uint8_nhwc(...)` in `src/milestone_1/evaluation/image_grids.py`:

1. Explicitly validates 4D layout (`[B, 3, H, W]` NCHW or `[B, H, W, 3]` NHWC) and raises `ValueError` on ambiguous shapes rather than silently swapping channels.
2. Clamps float values to `[0.0, 1.0]`, multiplies by `255.0`, rounds, and casts to contiguous `np.uint8` `[B, 64, 64, 3]` RGB.

---

## 3. Fixed Validation Examples Manifest (Coordinated with Member 2)

`results/milestone_1/val_comparison_manifest.json` freezes the exact unaugmented `VAL` canonical indices and cross-class pairs from Member 2's `results/milestone_1/vae_analysis_metadata.json` (one image per class across all 10 Team T01 classes + 5 cross-class interpolation pairs), so Milestone 1 VAE and future Milestone 2 VAE-GAN comparisons evaluate on identical `VAL` inputs.

---

## 4. Downstream Generated-Image Format (Prepared for Milestone 2)

When generation runs in Milestone 2, generated images will be saved **outside GitHub** (separate from real `data/processed/images_uint8.npy`) using the same canonical Team T01 conventions:

- **Image array:** `uint8`, NHWC `[N, 64, 64, 3]`, RGB `[0, 255]`.
- **Class labels:** `int64`, shape `[N]`, strictly matching `configs/shared/classes.json`:
  - `0: tusker (n01871265)`, `1: albatross (n02058221)`, `2: Saint Bernard (n02109525)`, `3: husky (n02109961)`, `4: baboon (n02486410)`, `5: hand-held computer (n03485407)`, `6: organ (n03854065)`, `7: planetarium (n03956157)`, `8: plastic bag (n03958227)`, `9: hen-of-the-woods (n13052670)`.
  - Unconditional prior samples use sentinel label `-1`.
- **Required provenance metadata (`JSON`):** `generator_name`, `checkpoint_id`, `checkpoint_sha256`, `conditional_method`, `random_seed`, `num_samples`, `class_counts`, `source_label_regime` (`train_100pct`, `train_10pct`, or `unconditional`), and `generation_config`.
- **Leakage rule:** Generated images are **never** mixed into `VAL` or `TEST`, and any 10%-label class-conditional generator may use labels strictly from `train_10pct_indices.npy`.
