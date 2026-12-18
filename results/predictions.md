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

## Study 3 — Milestone 2: Small ViT Architecture Trials & Manual AdamW Verification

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
