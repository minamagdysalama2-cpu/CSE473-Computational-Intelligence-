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

## Study 3 — Milestone 2 Step 1: Three From-Scratch Advanced Classifiers

- **Author:** Member 2
- **Scope:** `configs/milestone_2/advanced_classifiers.yaml` (`residual_cnn`, `efficient_cnn`, `small_vit`)
- **Dataset:** 11,226 `TRAIN` / 1,247 `VAL` (`64x64` RGB in `[0, 1]`), 3,000 steps, shared augmentation, at most 4 trials per classifier.

### Predictions & Reasoning

1. **Architecture Ranking on VAL Macro-F1 (`ResidualCNN` vs. `EfficientCNN` vs. `SmallViT`):**
   - `ResidualCNN` (~2.80M parameters) is expected to achieve the highest `VAL` macro-F1 when trained from scratch on ~11.2k `64x64` images, because standard `3x3` convolutional inductive biases and dense skip connections optimize reliably within 3,000 steps.
   - `EfficientCNN` (~0.90M parameters) is expected to achieve competitive accuracy with ~3x fewer weights and faster inference, trailing `ResidualCNN` slightly due to lower capacity.
   - `SmallViT` (~2.13M parameters, 64 `8x8` patch tokens) lacks translation equivariance and locality priors; on 11.2k small images without ImageNet pretraining or heavy MixUp/CutMix regularization, it is expected to converge slower and underfit or generalize less cleanly than the CNNs.

---

## Study 3A - Milestone 2 Step 1: EfficientCNN Three-Seed Repeatability

- **Author:** Member 2
- **Scope:** `configs/milestone_2/experiments/efficient_cnn_seed123.yaml` and `efficient_cnn_seed456.yaml`, alongside the completed seed-42 run.
- **Protocol:** MobileNetV2-style MBConv from random initialization; same data splits, augmentation, optimizer, batch size, step budget, and VAL-based early stopping as the completed seed-42 run.

### Predictions & Reasoning

- The two new VAL macro-F1 results are expected to be broadly comparable to the completed seed-42 result (`0.802891`), with some variation from random initialization and data order. No improvement or ranking change is assumed in advance; report the measured results and their mean and standard deviation across all three seeds.

### Observed Results (Post-Run)

| Seed | VAL Macro-F1 | VAL Top-1 Accuracy | Best Step | Steps Executed | GPU |
|---:|---:|---:|---:|---:|---|
| 42 | 0.802891 | 0.805132 | 3000 | 3000 | NVIDIA A100-SXM4-80GB |
| 123 | 0.816307 | 0.817963 | 2100 | 2900 | Tesla T4 |
| 456 | 0.785659 | 0.789094 | 2400 | 3000 | Tesla T4 |

- Across the three seeds, VAL macro-F1 is `0.801619 ± 0.015364` (mean ± sample standard deviation, `n=3`).
- The seed-42 run used an A100 while seeds 123 and 456 used T4 GPUs. All runs used the same recorded training protocol; hardware differed.
- These are validation metrics; no TEST-set evaluation was performed for this repeatability study.

---

## Study 4 — Milestone 2 Step 2: Five-Optimizer Study & Manual AdamW Verification

- **Author:** Member 2
- **Scope:** `configs/milestone_2/optimizer_study.yaml` (`sgd` + Nesterov, `rmsprop`, `adam`, `nadam`, `adamw`) across 3 log-spaced LRs each, plus 3-seed replication and `ManualAdamW` verification.

### Predictions & Reasoning

1. **Optimizer & LR Sensitivity:**
   - `AdamW` and `NAdam` around `lr = 3e-4` to `1e-3` are expected to converge fastest (lowest `steps_to_90pct_best_val_acc`) and reach top `VAL` macro-F1 smoothly.
   - `SGD + Nesterov (0.9)` is predicted to require learning rates roughly one order of magnitude higher (`~1e-2` to `3e-2`), potentially matching or nearly matching adaptive methods near the end of 3,000 steps while failing badly at `1e-4` (under-training) or too-high LRs.
   - `RMSprop` and `Adam` without decoupled decay may show slightly wider sensitivity across LRs compared to `AdamW`.
2. **Manual AdamW Check:**
   - `ManualAdamW` is mathematically identical to decoupled AdamW, so step-by-step parameter trajectories against `torch.optim.AdamW` are predicted to agree within floating-point rounding (`< 1e-6` in float32, `< 1e-12` in float64).

---

## Study 4B — Corrected Five-LR Optimizer Study

- **Author:** Member 4
- **Scope:** Rerun the five optimizers using five log-spaced learning rates each and PyTorch-default baseline settings, with a separate run/checkpoint namespace from the three-rate pilot.

### Predictions & Reasoning

- The earlier pilot suggests SGD with Nesterov will favor the higher end of its LR range, while RMSprop, Adam, NAdam, and AdamW will favor the middle-to-upper portion of their ranges. The added endpoints may change those choices.
- NAdam and AdamW are expected to remain competitive on VAL macro-F1, but the selected optimizer and setting will be determined only from the completed validation results.
- The optimizer-study baseline will use the installed PyTorch defaults for non-LR parameters; SGD uses momentum 0.9 with Nesterov as required. All runs keep the selected classifier, data splits, augmentation, batch size, schedule, step budget, and early-stopping rule fixed.

---

## Study 5 — Milestone 2 Steps 3 & 4: Decoder Generation & VAE-GAN Comparison

- **Author:** Member 2
- **Scope:** `configs/milestone_2/generation.yaml` (reusing M1 `vae_latent_128`) and `configs/milestone_2/vae_gan.yaml` (from-scratch 2.76M-param `ConvDiscriminator`).

### Predictions & Reasoning

1. **Prior `N(0, I)` vs. Fitted Latent Gaussian `N(mu, Sigma)` vs. Class-Conditional Gaussian:**
   - Sampling from the empirical fitted Gaussian `N(mu, Sigma)`—and especially per-class `N(mu_c, Sigma_c)`—is predicted to yield lower FID than uncalibrated `N(0, I)` because aggregate encoded `mu` mass does not fill `N(0, I)` uniformly across all 128 dimensions.
2. **VAE vs. VAE-GAN (Discarded Discriminator):**
   - Adding the 4-layer from-scratch discriminator + feature matching is expected to reduce MSE pixel blurring and lower 5,000-image FID relative to pure M1 VAE, at the cost of slightly higher VAL pixel reconstruction MSE and higher risk of training instability (discriminator dominance without spectral norm and label smoothing).
3. **Copy Check:**
   - Nearest-`TRAIN` pixel distances of generated images are expected to remain well above zero and comparable to real `VAL`-to-`TRAIN` nearest-neighbor distances, confirming synthesis rather than memorization.

---

## Study 6 — Milestone 2 Step 5: Synthetic Data Augmentation at 10% Labels

- **Author:** Member 2
- **Scope:** `src/milestone_2/synthetic_augmentation/experiment.py` (`ratio = 0.0` vs `ratio = 1.0` on fixed `train_10pct`, 3 seeds `[42, 123, 456]`).

### Predictions & Reasoning

1. **10%-Label Regime (`ratio = 0` vs. `ratio = 1`):**
   - Adding 1x class-balanced generated images (~1,122 synthetic + ~1,122 real) generated strictly from `train_10pct`-fitted Gaussians is expected to provide at most a modest gain—or neutral/slightly noisy effect—depending on generator FID and class fidelity: sharper class-conditional samples may modestly reduce overfitting on rare textures, whereas off-class or blurry generated images can introduce label noise that caps `VAL` macro-F1 improvement relative to `ratio = 0`.

---

## Study 3B — Milestone 2 (Member 3): Small ViT Four-Trial Study & Manual AdamW Verification

- **Author:** Member 3
- **Scope:** `configs/milestone_2/vit_classifier.yaml` (`vit_t1_p8_d192_l6`, `vit_t2_p8_d256_l6`, `vit_t3_p4_d192_l6`, `vit_t4_p4_d256_l6_reg`) and `src/milestone_2/optimizer_study/manual_adamw.py`
- **Protocol:** Exact Milestone 1 splits (`11,226` TRAIN / `1,247` VAL / `500` TEST, `64x64` RGB), random initialization (no pretrained weights), `batch_size=128`, `max_steps=3000`, `eval_every_steps=100`, `early_stopping_patience=8` on VAL macro-F1, `AdamW` with linear warmup + cosine decay.

### Predictions & Reasoning

1. **Patch Size (`4x4` vs `8x8` on `64x64` images):**
   - `4x4` patches (`256` tokens: `vit_t3_p4_d192_l6` and `vit_t4_p4_d256_l6_reg`) are expected to outperform `8x8` patches (`64` tokens: `vit_t1_p8_d192_l6` and `vit_t2_p8_d256_l6`) on VAL macro-F1 because `64x64` images already have limited spatial resolution; `8x8` patches collapse fine local cues (animal faces, fur patterns, musical keys) into a single linear projection, whereas `4x4` patches preserve 4x finer spatial detail at the cost of higher quadratic attention compute (`256^2` vs `64^2`).
2. **Capacity vs Overfitting from Random Initialization (`11,226` training images):**
   - Unlike CNNs (which have built-in translation equivariance and locality inductive biases), a ViT trained from scratch on ~11k images must learn spatial structure from data alone. Therefore, Small ViT is expected to converge slower and achieve lower accuracy than our Milestone 1 CNN supervised baseline (`86.6%` TEST) and than the team's Residual/Efficient CNNs (~60%–75% VAL expected for Small ViT), with stronger regularization (`dropout=0.15`, `weight_decay=0.05`) helping prevent late-step overfitting on the wider `d=256` model.
3. **Strongest & Weakest Classes:**
   - Global-color and coarse-layout classes (e.g., `planetarium`, `organ`, or `hand-held computer`) are expected to be easier for global self-attention, while fine-grained animal pairs with similar textures/backgrounds (`Saint Bernard` vs `husky`, `baboon` vs `tusker`) are expected to remain the primary confusion pairs on TEST.
4. **Manual AdamW Verification (`ManualAdamW` vs `torch.optim.AdamW`):**
   - Implementing decoupled weight decay directly on parameters (`p <- p * (1 - lr * wd)`) followed by bias-corrected first/second moments is expected to match `torch.optim.AdamW` weights within floating-point rounding tolerance (`< 1e-6` max absolute difference across 50 steps).

---

## Study 5B — Milestone 2 (Member 4): Unconditional & Class-Conditional VAE Generation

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

## Study 5C — Milestone 2 (Member 4): From-Scratch VAE-GAN & Representation Comparison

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

## Study 6B — Milestone 2 (Member 4): Complete 16-Configuration Synthetic Augmentation Study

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
