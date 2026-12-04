# Member 5 — Milestone 2: Image Generation & VAE-GAN

## Scope & Ownership
Member 5 owns Milestone 2 image generation, quantitative generation evaluation (FID, KID, classifier agreement), VAE-GAN training with a **from-scratch discriminator**, VAE vs. VAE-GAN comparison (Tables 2.3 and 2.4), and balanced synthetic dataset export for Member 3's augmentation study.

## Implemented Files
- **Configs:**
  - `configs/milestone_2/generation.yaml`
  - `configs/milestone_2/vae_gan.yaml`
- **Synthetic Data Contract (Member 1 M2 Interface):**
  - `src/milestone_2/data/synthetic_dataset.py` (`save_synthetic_dataset`, `load_synthetic_dataset`, `build_ratio_train_dataset`, `create_ratio_train_dataloader`)
- **VAE Generation & Metrics:**
  - `src/milestone_2/generation/model.py` (`VAEGeneratorWrapper`, `ClassConditionalLatentGaussian`)
  - `src/milestone_2/generation/train.py` (fits 100%-label and strictly 10%-label latent Gaussians)
  - `src/milestone_2/generation/metrics.py` (`InceptionFeatureExtractor`, `compute_fid_from_features`, `compute_kid_from_features`, `evaluate_classifier_agreement`)
  - `src/milestone_2/generation/image_grids.py`
  - `src/milestone_2/generation/sample.py`
- **VAE-GAN:**
  - `src/milestone_2/vae_gan/model.py` (`ConvDiscriminator`, `VAEGAN`)
  - `src/milestone_2/vae_gan/losses.py` (non-saturating BCE + one-sided label smoothing + from-scratch D feature matching; zero pretrained training losses)
  - `src/milestone_2/vae_gan/train.py` (strictly separated D/G steps, FP16 AMP with float32 losses, periodic FID >= 2,048 samples, resumable checkpoints)
  - `src/milestone_2/vae_gan/sample.py` (canonical VAL comparison plots, Table 2.3, Table 2.4 linear probe, Member 3 synthetic dataset export & handoff check)
- **Notebooks:**
  - `notebooks/milestone_2/06_image_generation.ipynb`
  - `notebooks/milestone_2/07_vae_gan.ipynb`
- **Automated Tests:**
  - `tests/milestone_2/test_synthetic_dataset.py`
  - `tests/milestone_2/test_generation.py`
  - `tests/milestone_2/test_vae_gan.py`

## How to Run (Kaggle / Colab GPU)
1. **VAE Generation + FID/KID (10,000 samples vs. `TRAIN`):**
   ```bash
   python -m src.milestone_2.generation.sample --config configs/milestone_2/generation.yaml
   ```
2. **Train VAE-GAN (from-scratch SpectralNorm discriminator, 40 epochs):**
   ```bash
   python -m src.milestone_2.vae_gan.train --config configs/milestone_2/vae_gan.yaml
   ```
3. **Evaluate VAE-GAN, build Tables 2.3 & 2.4, comparison figures, and Member 3 synthetic exports:**
   ```bash
   python -m src.milestone_2.vae_gan.sample --config configs/milestone_2/vae_gan.yaml
   ```
4. **Classifier Agreement (once Member 4 delivers best classifier checkpoint):**
   Call `evaluate_classifier_agreement(classifier, images, intended_labels)` from `src.milestone_2.generation.metrics` on `data/processed/generated/vae_conditional_100pct` and `data/processed/generated/vae_gan_conditional_100pct` to populate the `classifier_agreement` column in `results/milestone_2/tables/table_2_3_generation.csv`.

## Scientific & Course Integrity Rules Enforced
- Pretrained ImageNet Inception-v3 is used **strictly for FID and KID evaluation**, never inside any model training loss.
- FID and KID are computed strictly against `TRAIN` (11,226 images) using 10,000 generated samples (and >= 2,048 samples per periodic training checkpoint).
- The 10%-label synthetic archive (`*_conditional_10pct`) is conditioned **exclusively** on `train_10pct` labels with runtime leakage assertions.
- Large weights (`.pt`) and generated image arrays (`.npy`) are kept strictly on Team Google Drive and gitignored.
