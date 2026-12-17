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

## Study 2 — Milestone 1: Encoder-Based Classification & Label Efficiency

- **Author:** Member 3
- **Scope:** `configs/milestone_1/classification.yaml` and `configs/milestone_1/label_efficiency.yaml`
- **Selected VAE:** `vae_latent_128` (`latent_dim=128`, `VAL neg_elbo_beta1=250.1718`, `AU=128/128`)
- **Splits:** 11,226 `TRAIN`, 1,122 `TRAIN_10PCT` (fixed stratified), 1,247 `VAL`, 500 `TEST` (`64x64` RGB)

### Predictions & Reasoning

1. **Frozen Probes (`linear_probe` vs `mlp_probe` at 100% labels):**
   - `mlp_probe` (one hidden layer of width 256 with ReLU + dropout) is expected to outperform `linear_probe` on VAL top-1 accuracy and macro-F1 because unsupervised VAE latent spaces capture entangled visual factors (background color, pose, texture) that are not strictly linearly separable across 10 diverse ImageNet classes. However, overall frozen-probe accuracy will remain moderate (roughly 35%–55%) because the VAE objective optimizes pixel MSE reconstruction rather than class-discriminative features.
2. **End-to-End Image Classifiers at 100% labels (`finetuned_vae_encoder` vs `supervised_baseline`):**
   - Both share the exact `ConvVAEEncoder` architecture (~11M parameters) and identical step budget (3,000 steps) and augmentation. At 100% labels (~11.2k images), `finetuned_vae_encoder` is expected to converge faster in early steps and achieve slightly higher or comparable VAL accuracy/macro-F1 than `supervised_baseline`, though the gap at 100% labels may be modest once random-init training reaches sufficient steps.
3. **Pretrained Reference (`pretrained_resnet18` on `224x224`):**
   - Expected to achieve by far the highest TEST accuracy (likely >80%), serving strictly as an optimistic upper reference because its ImageNet-1k pretraining included these classes and training/validation images.
4. **Label Efficiency (`10%` labels = 1,122 images, 3 seeds):**
   - Unsupervised VAE pretraining is expected to help **most** in the low-label (`10%`) regime: `finetuned_vae_encoder` should outperform `supervised_baseline` by a clear margin exceeding seed-to-seed standard deviation because the pretrained convolutional filters already encode edges, textures, and object parts from all 11,226 unlabelled TRAIN images, reducing overfitting on 1,122 labelled examples. `linear_probe` will have the lowest variance across seeds and degrade much more gracefully than `supervised_baseline` relative to its 100%-label score, even if its absolute ceiling remains lower than fine-tuning.
5. **Most Confused Pair on TEST:**
   - Visually similar canine classes (`Saint Bernard` vs `husky`) and potentially natural-scene animal pairs (`tusker` vs `baboon`) are expected to show the largest off-diagonal confusion.


---

## Study 3 — Milestone 2 (Member 4): Unconditional & Class-Conditional VAE Generation

- **Author:** Mina Magdy Salama Ibrahim (`2200208`, Member 4 — Generation, VAE-GAN & Augmentation Study)
- **Date Recorded:** 2026-12-17 (prior to Milestone 2 generation & training runs)
- **Scope:** `configs/milestone_2/generation.yaml` reusing selected Milestone 1 `ConvVAE` (`vae_latent_128_best.pt`, `D=128`, `beta=1.0`, `warmup=10`).

### Predictions & Reasoning

1. **Prior `N(0, I)` vs. Empirical Fitted Gaussian `N(mu, Sigma)` (Unconditional):**
   - Decoding `z ~ N(0, I)` directly will produce recognizable global color palettes and coarse silhouettes, but some samples will fall into low-density "holes" between encoded clusters where the aggregate posterior $q(z) = \frac{1}{N}\sum_i q_\phi(z|x_i)$ deviates from $\mathcal{N}(0, I)$, resulting in washed-out or ambiguous hybrids.
   - Fitting $\mathcal{N}(\hat{\mu}, \hat{\Sigma})$ (with Ledoit-Wolf shrinkage / Cholesky sampling $z = \hat{\mu} + L\varepsilon$) to the 11,226 unaugmented `TRAIN` encoder means $\mu$ is predicted to concentrate samples on the true encoded manifold and lower FID/KID relative to raw $\mathcal{N}(0, I)$.
2. **Class-Conditional Latent Gaussians (`100%` vs `10%` Label Regimes):**
   - Fitting one regularized Gaussian (or small 2-component GMM) per class on `TRAIN` codes will improve class specificity, yielding lower FID/KID than unconditional sampling and moderate-to-good classifier agreement on visually distinct classes (`planetarium`, `albatross`, `organ`), while visually overlapping animal classes (`Saint Bernard` vs `husky`, `tusker` vs `baboon`) will show lower class agreement and occasional off-class hybrids.
   - In the `10%` regime (`~112` labelled codes per class in `D=128`), sample covariance would be rank-deficient (`N < D`), so Ledoit-Wolf shrinkage or diagonal covariance is essential to prevent singular/overfitted covariances.
3. **Nearest-`TRAIN` Copy Check:**
   - Generated samples will exhibit pixel-space nearest-neighbour RMSE distances well above zero and comparable to real `VAL`-to-`TRAIN` nearest-neighbour distances, confirming smooth latent interpolation rather than training-set memorization.

---

## Study 4 — Milestone 2 (Member 4): From-Scratch VAE-GAN & Representation Comparison

- **Author:** Mina Magdy Salama Ibrahim (`2200208`, Member 4 — Generation, VAE-GAN & Augmentation Study)
- **Date Recorded:** 2026-12-17 (prior to VAE-GAN adversarial runs)
- **Scope:** `configs/milestone_2/vae_gan.yaml` (`ConvVAE` + from-scratch 4-layer `ConvDiscriminator`, ~2.76M weights, zero pretrained perceptual losses).

### Predictions & Reasoning

1. **Visual Sharpness vs. Pixel-Level `VAL` Reconstruction Error:**
   - Pure MSE reconstruction averages over uncertain high-frequency textures, producing smooth/blurry `64x64` images. Adding the from-scratch adversarial loss and discriminator intermediate feature-matching loss is predicted to sharpen edges and high-frequency textures—lowering **FID** and **KID** and improving **classifier agreement**—at the cost of slightly **higher** per-pixel `VAL` MSE reconstruction error in `[0, 1]` because sharp synthesized textures do not align pixel-for-pixel with ground truth.
2. **Adversarial Stability & Failure Modes:**
   - Without spectral normalization, one-sided label smoothing, discriminator warm-up/balance, or small adversarial weight $\lambda_{\text{adv}}$, the 2.76M-parameter discriminator will rapidly overpower the decoder on `64x64` images ($P(\text{real}) \to 1$, $P(\text{fake}) \to 0$, $\mathcal{L}_D \to 0$), causing vanishing or exploding generator gradients, color-blotch artifacts, or mode collapse (sharp drop in prior sample pixel diversity).
3. **Linear-Probe Comparison (`ConvVAE` vs. `VAE-GAN` Frozen Encoder):**
   - Because discriminator feature matching encourages mid-level structural consistency beyond raw pixel L2 color averages (especially when encoder updates retain KL + feature-matching alignment while keeping $\lambda_{\text{adv}}$ focused on the decoder), the `VAE-GAN` encoder is predicted to preserve or modestly improve frozen linear-probe `VAL`/`TEST` macro-F1 relative to the pure MSE `ConvVAE`, unless excessive adversarial gradients distort the latent Gaussian structure.

---

## Study 5 — Milestone 2 (Member 4): Complete 16-Configuration Synthetic Augmentation Study

- **Author:** Mina Magdy Salama Ibrahim (`2200208`, Member 4 — Generation, VAE-GAN & Augmentation Study)
- **Date Recorded:** 2026-12-17 (prior to running the 16 augmentation configurations)
- **Scope:** `configs/milestone_2/synthetic_augmentation.yaml` (`Winning advanced classifier` & `Fine-tuned VAE encoder` $\times$ `{10%, 100%}` labels $\times$ ratios `{0, 0.25, 0.5, 1.0}`, 3 seeds `[42, 123, 456]` for `10%` runs).

### Predictions & Reasoning

1. **`10%` Label Regime (`1,122` real images, strict `train_10pct`-only class Gaussians):**
   - Low-ratio synthetic augmentation (`ratio = 0.25` or `0.5`) has the best chance of yielding a modest positive or neutral gain in `VAL` macro-F1—particularly for the from-scratch `Winning advanced classifier` which lacks unsupervised pretraining on the remaining 90% of `TRAIN`—by acting as manifold-aligned data regularization.
   - At high synthetic ratio (`ratio = 1.0`, equal synthetic and real samples), imperfect class fidelity from `10%`-fitted Gaussians (`~112` codes/class) may introduce label noise and domain shift (blurrier textures than real ImageNet crops), causing accuracy/macro-F1 to plateau or dip slightly relative to `ratio = 0.25` or `0.0`.
   - `Fine-tuned VAE encoder` already benefits from unsupervised pretraining on all 11,226 `TRAIN` images, so synthetic samples decoded from the same latent space are predicted to add less new information to it than to a scratch classifier.
2. **`100%` Label Regime (`11,226` real images):**
   - With full real supervision across 11,226 images and standard geometric/color augmentation, adding `64x64` VAE-GAN synthetic images (`ratios 0.25, 0.5, 1.0`) is predicted **not** to significantly beat the real-only (`ratio = 0`) 3-seed mean—and high ratios (`0.5, 1.0`) may slightly reduce top-1 accuracy by diluting real high-frequency image statistics with lower-fidelity generated samples (distribution shift / generative capacity bottleneck).
