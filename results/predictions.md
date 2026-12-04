# Team T01 Experiment Predictions (Pre-Experiment Expectation Log)

> **Rule (`README.md` Section 8):** Record predicted results, reasoning, and author **before** running each major study. Do not overwrite predictions retroactively after experiments finish.

---

## Study 1 — Milestone 1: Six Controlled Convolutional VAE Runs

- **Author:** Member 2
- **Scope:** `configs/milestone_1/vae.yaml` (`vae_default`, `vae_latent_32`, `vae_latent_128`, `vae_beta_0_5`, `vae_beta_4_0`, `vae_no_warmup`)
- **Dataset:** 11,226 TRAIN images (unlabelled) / 1,247 VAL images (`64x64` RGB in `[0, 1]`), 50 epochs each.

### Predictions & Reasoning

1. **Default (`vae_default`: `D=64`, `beta=1.0`, `warmup=10`):**
   - Expected to achieve a balanced trade-off between pixel-level reconstruction quality and regularized latent structure, yielding the lowest or near-lowest VAL negative ELBO ($\beta = 1$) with most latent units remaining active (roughly 35–55 active units out of 64).
2. **Smaller Latent Dimension (`vae_latent_32`: `D=32`, `beta=1.0`, `warmup=10`):**
   - Higher VAL reconstruction error than `D=64` because 32 dimensions cannot preserve fine texture details across 10 diverse ImageNet classes, accompanied by lower KL divergence and a higher fraction of active units (fewer unused dimensions).
3. **Larger Latent Dimension (`vae_latent_128`: `D=128`, `beta=1.0`, `warmup=10`):**
   - Lower (or similar) reconstruction error compared to `D=64`, but more inactive/collapsed dimensions under `beta=1.0` and potential slight overfitting or higher KL without significant VAL ELBO improvement over `D=64`.
4. **Lower Beta (`vae_beta_0_5`: `D=64`, `beta=0.5`, `warmup=10`):**
   - Lowest VAL reconstruction error among all six runs because the KL penalty is halved, allowing sharper reconstructions at the cost of much higher KL divergence and a less Gaussian-regularized latent space (potentially worse or comparable $\beta=1$ negative ELBO and noisier prior samples).
5. **Higher Beta (`vae_beta_4_0`: `D=64`, `beta=4.0`, `warmup=10`):**
   - Strongest KL regularization: lowest KL divergence and fewer active latent units (stronger posterior collapse pressure), noticeably blurrier reconstructions (highest reconstruction error and higher $\beta=1$ negative ELBO), but cleaner single-dimension traversals among surviving active units.
6. **No KL Warm-up (`vae_no_warmup`: `D=64`, `beta=1.0`, `warmup=0` vs `vae_default` `warmup=10`):**
   - Applying full `beta=1.0` from epoch 1 is predicted to push the encoder toward early posterior collapse (`KL` drops sharply in early epochs), yielding fewer active latent units and slightly worse final VAL negative ELBO ($\beta=1$) than `vae_default` with 10-epoch linear warm-up.
7. **Expected Latent Class Overlap (Section 3.3):**
   - Visually and semantically similar quadruped/animal classes (`Saint Bernard` vs `husky`, and potentially `tusker` vs `baboon` outdoor backgrounds) are expected to overlap more in 2D latent space than distinct man-made object classes (`planetarium`, `hand-held computer`, `organ`).

---

## Study 5 — Milestone 2: VAE vs. VAE-GAN Generation & Representation

- **Author:** Member 5
- **Scope:** Baseline selected Milestone 1 VAE (`vae_latent_128`, `D=128`) vs. Milestone 2 Conv VAE-GAN (from-scratch SpectralNorm discriminator + feature matching on D features + non-saturating adversarial loss, no pretrained loss networks).
- **Evaluation:** FID and KID against `TRAIN` (`10,000` generated samples each), VAL reconstruction MSE per pixel, and frozen linear-probe accuracy/macro-F1 on VAL & TEST for both encoders.

### Predictions & Reasoning

1. **Sample Sharpness, FID & KID (Table 2.3):**
   - Adding a from-scratch convolutional discriminator is expected to reduce the over-smoothing typical of pure MSE VAEs, yielding noticeably sharper edges/textures and **lower (better) FID and KID** than the Milestone 1 VAE for both prior and class-conditional samples.
   - Class-conditional latent Gaussian sampling (`z ~ N(mu_c, Sigma_c + eps I)`) is expected to achieve **lower FID/KID than unconditional `N(0, I)` sampling** for both models because it avoids sampling low-density regions between class clusters in the 128-D latent space.
2. **Reconstruction MSE per Pixel on VAL (Table 2.3):**
   - Pure MSE VAE directly minimizes pixel-wise MSE, so the VAE-GAN is predicted to have **slightly higher (worse) per-pixel VAL reconstruction MSE** than the Milestone 1 VAE while looking visually crisper (the classic distortion-perception trade-off).
3. **Encoder Representation Quality — Linear Probe (Table 2.4):**
   - Adversarial training primarily sharpens high-frequency decoder textures rather than adding class-discriminative supervision, so the VAE-GAN encoder's linear-probe accuracy/macro-F1 is predicted to be **similar to or slightly lower than** the pure Milestone 1 VAE encoder (unless discriminator feature matching preserves/improves mid-level semantic structure).
4. **Expected Failure Modes & Training Stability:**
   - Without spectral normalization, one-sided label smoothing, and a slower discriminator learning rate (`lr_d = 1e-4 < lr_g = 2e-4`), the discriminator can easily overpower the decoder early on natural `64x64` ImageNet patches; visually ambiguous or cluttered classes (`plastic bag`, `hen-of-the-woods`) are expected to show lower classifier agreement and more off-class/blurry failure samples than structured classes (`planetarium`, `albatross`).
