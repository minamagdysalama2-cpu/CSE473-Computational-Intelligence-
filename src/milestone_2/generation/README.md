# Milestone 2 Generation Module (`src/milestone_2/generation/`)

**Owner:** Mina Magdy Salama Ibrahim (`2200208`, Member 4 — Image Generation, VAE-GAN & Complete Augmentation Study)

## Contents

- `latent_distributions.py`: Reuses Milestone 1 `ConvVAE` (`D=128`, `vae_latent_128_best.pt`) without modifying splits; fits global `FittedLatentGaussian` (`N(mu, Sigma)` via Cholesky with Ledoit-Wolf shrinkage, fixed shrinkage, full, or diagonal covariance) and `ClassConditionalLatentDistribution` (per-class Gaussian or GMM) strictly on `train` (`100%`) or `train_10pct` (`10%`) latent means.
- `metrics.py`: Evaluation-only `InceptionPool3Extractor` (2048-D `pool3`), Fréchet Inception Distance (`FID`), unbiased polynomial-kernel Kernel Inception Distance (`KID`), `evaluate_classifier_agreement`, nearest-`TRAIN` Copy Check (`run_copy_check`, `save_copy_check_figure`), `save_prior_vs_fitted_grid`, and `save_representative_failures_grid`.
- `classifier_handoff.py`: Resolves the winning advanced classifier from the Milestone 2 classifier/optimizer study (`configs/milestone_2/selected_classifier.yaml`) and Milestone 1's `VAEEncoderClassifier` (`finetuned_vae_encoder`).
- `run_generation.py`: End-to-end CLI producing unconditional and class-conditional grids, Copy Check, FID/KID, Classifier Agreement, synthetic bundles, and JSON run records.
