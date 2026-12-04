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
