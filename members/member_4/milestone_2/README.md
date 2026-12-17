# Member 4 — Milestone 2: Image Generation, VAE-GAN & Complete Augmentation Study

**Owner:** Mina Magdy Salama Ibrahim (`2200208`)  
**Guide Reference:** `CSE480 · Milestone 2 · Updated member guide — MEMBER 4` & `Milestone 2 Slides - Autoencoder.pdf`

## Owned Modules & Deliverables

1. **Unconditional & Class-Conditional VAE Generation (`src/milestone_2/generation/`, `configs/milestone_2/generation.yaml`)**
   - Reuses Milestone 1 selected `ConvVAE` (`vae_latent_128_best.pt`, `D=128`) without altering Milestone 1 splits.
   - Unconditional generation comparing 64 standard normal `z ~ N(0, I)` samples vs. 64 empirical `TRAIN`-fitted Gaussian `N(mu, Sigma)` samples (Ledoit-Wolf shrinkage + Cholesky `z = mu + L eps`).
   - Class-conditional generation fitting per-class Gaussians (or 2-component GMMs) strictly on `TRAIN` (`100%`) and `TRAIN_10PCT` (`10%`, zero label leakage).
   - Quantitative & visual evaluation: TorchVision InceptionV3 `pool3` **FID** and unbiased polynomial-kernel **KID**, **Classifier Agreement**, nearest-`TRAIN` **Copy Check**, and **Representative Failure** grids.

2. **From-Scratch VAE-GAN & Direct Comparison (`src/milestone_2/vae_gan/`, `configs/milestone_2/vae_gan.yaml`)**
   - From-scratch 4-layer strided `ConvDiscriminator` (`3 -> 64 -> 128 -> 256 -> 512`, `Linear(8192, 1)`, ~2.76M weights; zero pretrained perceptual/LPIPS networks).
   - Explicit loss decomposition (`L_recon + beta * KL + lambda_fm * L_fm + lambda_adv * L_adv`), spectral normalization, one-sided label smoothing (`0.9`), R1 gradient penalty, adaptive D throttling, and `decoder_only_adv` routing.
   - Logs **both** an unregularized unstable trial (`--preset unstable_trial`) and the stabilized run (`--preset stable`) to `results/runs/`, plus periodic FID during training.
   - Discards discriminator at evaluation time to compare M1 `ConvVAE` vs. M2 `VAE-GAN` on identical fixed `VAL` reconstructions and cross-class interpolations (`results/milestone_1/val_comparison_manifest.json`), full-`VAL` per-pixel MSE in `[0, 1]`, frozen **linear-probe comparison** (`table_2_4_linear_probe_comparison.csv`), and Section 4 table (`table_2_3_generation_vaegan_results.csv`).

3. **Synthetic Datasets & Complete 16-Configuration Augmentation Matrix (`src/milestone_2/synthetic_augmentation/`, `configs/milestone_2/synthetic_augmentation.yaml`)**
   - Constructs synthetic datasets across ratios `{0, 0.25, 0.5, 1.0}` for both `10%` and `100%` regimes with complete Section 5 `manifest.json` provenance (`table_2_5_dataset_manifests.csv`).
   - Trains **all 16 configurations**: `{Winning advanced classifier, Fine-tuned VAE encoder}` × `{10%, 100%}` labels × `{0, 0.25, 0.5, 1.0}` (3 seeds `[42, 123, 456]`), enforcing identical-protocol ratio-0 reuse rules and `TEST` isolation.
   - Exports Section 3 Table 2.5 (`table_2_5_augmentation_results.csv` / `.md`) and multi-panel Accuracy & Macro-F1 vs. Ratio plots.

## Execution Commands (Colab / Kaggle GPU)

```bash
# 1. M1 ConvVAE Generation + FID/KID + Copy Check + Class Agreement
python -m src.milestone_2.generation.run_generation --config configs/milestone_2/generation.yaml --classifier-checkpoint <WINNING_CLF_CKPT>

# 2. VAE-GAN Unstable Diagnostic Trial + Stabilized Training Run
python -m src.milestone_2.vae_gan.train --config configs/milestone_2/vae_gan.yaml --preset unstable_trial
python -m src.milestone_2.vae_gan.train --config configs/milestone_2/vae_gan.yaml --preset stable

# 3. Direct VAE vs VAE-GAN Comparison + Linear-Probe Comparison + Section 4 Table
python -m src.milestone_2.vae_gan.compare --vae-checkpoint checkpoints/milestone_1/vae/vae_latent_128_best.pt --vaegan-checkpoint checkpoints/milestone_2/vae_gan/m2_vae_gan_best.pt --classifier-checkpoint <WINNING_CLF_CKPT>

# 4. Build Section 5 Synthetic Dataset Manifests & Run Complete 16-Configuration Augmentation Matrix
python -m src.milestone_2.synthetic_augmentation.build_datasets --generator-checkpoint checkpoints/milestone_2/vae_gan/m2_vae_gan_best.pt --generator-kind vaegan
python -m src.milestone_2.synthetic_augmentation.augmentation_study --config configs/milestone_2/synthetic_augmentation.yaml
```
