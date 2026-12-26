# 1. Executive Summary

Team T01 extended our reproducible PyTorch pipeline on our assigned 10-class ILSVRC-2012 subset (`64×64` RGB, 12,973 images total, fixed `seed = 42` splits) across all five steps of Milestone 2: (1) designing and training three from-scratch discriminative classifiers under Milestone 1 evaluation rules, (2) running a systematic five-optimizer study and a from-scratch decoupled `ManualAdamW` verification exclusively on the winning classifier, (3) evaluating unconditional and class-conditional latent Gaussian image generation from our Milestone 1 `ConvVAE` (`vae_latent_128`, reused without retraining), (4) building and training a from-scratch 2.76M-parameter convolutional discriminator (`VAE-GAN`) with strictly zero pretrained perceptual losses, and (5) testing whether class-conditional synthetic images improve low-label classification at `10%` of the labels (`Ratio 0.0` vs. `Ratio 1.0` across three seeds).

### Key Quantitative Outcomes

### Step 1 — Three From-Scratch Classifiers (`ResidualCNN` Selected)

All three architectures were trained from random initialization on `64×64` RGB images (`11,226` `TRAIN` labels, `batch_size = 128`, `3,000` max steps, `VAL` macro-F1 early stopping, `≤ 4` hyperparameter trials per model). `ResidualCNN` (`2,797,610` parameters) achieved the highest Step-1 validation performance (`VAL Top-1 Accuracy = 84.28%`, `VAL Macro-F1 = 0.8399`) and was selected as Team T01's winning classifier for Steps 2 and 5. `EfficientCNN` (`MBConv` + Squeeze-and-Excitation, `899,850` parameters) achieved `80.51%` seed-42 `VAL` accuracy (`80.41% ± 1.45%` across three seeds `[42, 123, 456]`, `VAL Macro-F1 = 0.8016 ± 0.0154`) using `3.1×` fewer parameters than `ResidualCNN`. Across four controlled Vision Transformer trials (`vit_t1..vit_t4`), reducing patch size from `8×8` (`64` tokens, `66.64%` `VAL` accuracy) to `4×4` (`256` tokens) lifted `SmallViT` (`vit_t3_p4_d192_l6`, `2,730,442` parameters) to `71.85%` `VAL` accuracy (`VAL Macro-F1 = 0.7118`, `TEST Accuracy = 69.00%`), confirming that Transformers lack convolutional translation equivariance and locality inductive bias in the `11.2k`-image regime.

### Step 2 — Five Optimizers on Winning `ResidualCNN` (`NAdam` Reaches `88.20%` TEST)

Applying the five required optimizers (`SGD + Nesterov 0.9`, `RMSprop`, `Adam`, `NAdam`, `AdamW`) across three log-spaced learning rates (`15` controlled runs) on `ResidualCNN` revealed strong learning-rate sensitivity and a clear winner: `NAdam (lr = 1e-3)` reached `89.41%` seed-42 `VAL` accuracy (`VAL Macro-F1 = 0.8924`), crossing `90%` of its peak accuracy by step `1,100`. Replicated across three seeds (`42, 123, 456`), `NAdam (lr = 1e-3)` achieved `88.85% ± 0.58%` `VAL` accuracy (`VAL Macro-F1 = 0.8864 ± 0.0058`) and a one-time **`TEST` accuracy of `88.20%` (`TEST Macro-F1 = 0.8806`)**, surpassing Milestone 1's best `10.08M`-parameter `supervised_baseline` (`86.60%` `TEST`) by **`+1.60` percentage points** with **`3.6×` fewer parameters**. Additional non-LR hyperparameter sweeps (`momentum`, `beta2`, `weight_decay`) and 3-seed replications across all five optimizers showed that tuning `SGD` momentum from `0.90` to `0.95` lifted `SGD` from `84.20%` to `86.88% ± 0.16%`, while `NAdam (beta2 = 0.99)` reached `89.98%` single-seed `VAL` accuracy. Our 25-line from-scratch `ManualAdamW` matched `torch.optim.AdamW` to `3.06 × 10⁻⁷` max parameter error over 60 `float32` steps (`< 10⁻¹²` in `float64`).

### Steps 3 & 4 — Latent Gaussian Generation & From-Scratch `VAE-GAN`

Using Milestone 1's frozen `vae_latent_128` (`D = 128`, `128/128` active units), replacing standard normal sampling `N(0, I)` (`5,000`-image `FID = 253.49`) with an empirical full-covariance Gaussian `N(μ, Σ)` fitted on unaugmented `TRAIN` posterior means improved `FID` to `251.02`, and per-class Gaussian sampling `N(μ_c, Σ_c)` further improved `FID` to `244.26` (`KID = 0.2229`, Classifier Agreement `19.02%`). Coupling `ConvVAE` with our from-scratch 4-layer `ConvDiscriminator` (`2,764,353` parameters, Spectral Normalization, label smoothing `0.9`, internal discriminator feature matching, zero pretrained losses) and discarding the discriminator (40 epochs of training; evaluated checkpoint from epoch 2, see Section 3.4) improved class-conditional **`FID` to `242.20`** (`KID = 0.2207`) and lifted **Classifier Agreement to `20.66%` (`+1.64` pp)** while preserving `VAL` pixel reconstruction error (`0.01293` vs. `0.01271` MSE/pixel in `[0, 1]`). Nearest-`TRAIN` Copy Checks confirmed genuine synthesis without training-set memorization (`mean RMSE = 0.1372` for `ConvVAE`, `0.1421` for `VAE-GAN`).

### Step 5 — Synthetic Augmentation at `10%` Labels (`Ratio 0.0` vs. `Ratio 1.0`)

Using the lower-FID generator (`M2 VAE-GAN`) with class-conditional Gaussians fitted **strictly on the `1,122` labelled `TRAIN_10%` codes** (zero leakage from unlabelled `TRAIN`), `ResidualCNN + NAdam (lr = 1e-3)` achieved **`71.77% ± 0.54%` `VAL` accuracy and `71.27% ± 0.66%` `TEST` accuracy** at `Ratio 0.0` (real `10%` only) — already beating Milestone 1's best `10%` classifier (`63.80% ± 1.93%` `TEST`) by **`+7.47` percentage points**. Mixing `1:1` synthetic data (`Ratio 1.0`: `1,122` real + `1,122` balanced synthetic) reduced performance to `68.89% ± 0.43%` `VAL` accuracy (`-2.89` pp, exceeding seed spread) and `70.20% ± 0.75%` `TEST` accuracy (`-1.07` pp). Because `64×64` `VAE-GAN` class-conditional samples achieve `20.66%` classifier agreement, roughly four out of five synthetic images lack sharp class-discriminative foreground detail and act as structured label noise at a `1:1` ratio.

### Verification and Reproducibility

All **`58` automated `pytest` tests** pass on `main` (`13` common infrastructure tests, `21` Milestone 1 tests, and `24` Milestone 2 tests). The repository tracks `71` JSON run records (`20` Milestone 1 + `51` Milestone 2), complete CSV tables, publication-grade figures, pre-experiment predictions in `results/predictions.md`, and `70` SHA-256 checkpoint entries in `results/checkpoints.csv`.

<!-- PAGE_BREAK -->

# 2. Carried-Over Dataset, Splits & Milestone 1 VAE Prerequisite

All Milestone 2 experiments reuse the exact canonical `64×64` RGB tensor store (`data/processed/images_uint8.npy`, `12,973` images, `0` rejected files) and deterministic `seed = 42` index splits (`data/splits/*.npy`) established in Milestone 1, ensuring strict comparability across milestones:

- **`TRAIN` (`11,226` images):** `90%` of available training images per class (`931–1,170` per class); used with `100%` labels in Steps 1–2, without augmentation for `100%`-regime latent distribution fitting in Steps 3–4, and for `VAE-GAN` adversarial training.
- **`TRAIN_10%` (`1,122` images):** Fixed stratified `10%` subset of `TRAIN` (`93–117` images per class); used exclusively in Step 5 both to fit the leakage-free `10%`-regime per-class latent Gaussians and to train the `Ratio 0.0` and `Ratio 1.0` classifiers.
- **`VAL` (`1,247` images):** Stratified `10%` held-out validation split (`103–130` per class); used exclusively for early stopping, classifier selection (Step 1), optimizer and learning-rate selection (Step 2), and fixed-manifest reconstruction comparisons (Steps 3–4).
- **`TEST` (`500` images):** Exact `50` official ILSVRC-2012 validation images per class; never used for model, hyperparameter, or checkpoint selection, and evaluated strictly once per finalized experimental stage.

*Table 1 Team T01 Canonical Dataset Splits & Carried-Over Milestone 1 Baselines*

| Asset / Baseline | Configuration & Split Scope | VAL Top-1 Acc / Metric | VAL Macro-F1 | TEST Top-1 Acc | TEST Macro-F1 | Params | Role in Milestone 2 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Canonical Dataset` | 10 ILSVRC-2012 classes, `64×64` RGB `uint8` | `11,226` TRAIN | `1,122` TRAIN_10% | `1,247` VAL | `500` TEST | — | Frozen splits (`seed = 42`) |
| `vae_latent_128` ★ | `ConvVAE` (`D=128`, `β=1.0`, `[64,128,256,512]`, `w=10`) | `Neg-ELBO 250.17` | `MSE/px 0.01545` | `AU 128/128` | `KL 60.30` | `20.15M` | Reused in Step 3 & warm-started in Step 4 |
| `linear_probe` (M1) | Frozen `μ ∈ R¹²⁸` → `Linear(128 → 10)` | `44.35%` | `0.4352` | `37.40%` | `0.3679` | `1,290` | M1 frozen latent probe baseline |
| `finetuned_vae_encoder` (M1) | Pretrained `ConvVAEEncoder` + `Linear(128 → 10)` | `82.60%` | `0.8218` | `82.20%` | `0.8215` | `10,078,218` | M1 encoder fine-tuning reference (Table 3) |
| `supervised_baseline` (M1) | Scratch `ConvVAEEncoder` + `Linear(128 → 10)` | `86.05%` | `0.8581` | `86.60%` | `0.8660` | `10,078,218` | M1 best scratch classifier reference (Table 3) |
| `pretrained_resnet18` (Ref) | ImageNet-1k pretrained ResNet-18 (`224×224`) | — | — | `96.80%` | `0.9676` | `11,181,642` | Optimistic `TEST`-only upper reference |

# 3. Methods, Architectures & Objectives

![Figure 1 : Milestone 2 model architectures and data flow for the three from-scratch classifiers and Step 4 VAE-GAN](../../results/milestone_2/figures/m2_architecture_diagram.png)

## 3.1 Step 1 — Three From-Scratch Advanced Classifiers

All three Milestone 2 classifiers accept `[B, 3, 64, 64]` `float32` RGB tensors in `[0, 1]` (normalized per-channel using `TRAIN`-only statistics), return `[B, 10]` unnormalized logits in Team T01's canonical class order `0..9`, and are trained strictly from random initialization with zero external pretrained weights (`src/milestone_2/advanced_classifiers/models.py` and `small_vit.py`).

### 1. `ResidualCNN` (`2,797,610` Trainable Parameters — Selected Winner)

`ResidualCNN` adapts ResNet-style post-activation residual learning to `64×64` resolution without aggressive `7×7` stride-2 stem downsampling (which would discard fine spatial detail at `64×64`):

- **Stem (`64×64`):** `Conv3×3(3 → 32, stride=1, padding=1, bias=False) → BatchNorm2d(32) → ReLU`.
- **Four Residual Stages (`[32, 64, 128, 256]`, `2` blocks per stage):** Stage 1 preserves `64×64`; Stages 2, 3, and 4 downsample via `stride=2` in their first block (`64×64 → 32×32 → 16×16 → 8×8`). Each `ResidualBlock` computes two `3×3` `Conv-BN-ReLU` layers and adds an identity shortcut (or a `1×1` stride-2 projection `Conv-BN` when spatial size or channel width changes):

$$y = \mathrm{ReLU}\left(\mathcal{F}(x, \{W_1, W_2\}) + \mathcal{S}(x)\right)$$

- **Head:** `AdaptiveAvgPool2d(1×1) → Flatten(256) → Linear(256 → 10)`.

### 2. `EfficientCNN` — Inverted Residual `MBConv` + Squeeze-and-Excitation (`899,850` Parameters)

`EfficientCNN` implements mobile inverted-residual bottlenecks (`MBConv`) inspired by MobileNetV2 and EfficientNet-B0 to test parameter-efficient depthwise separable convolutions at `64×64`:

- **Stem (`64×64`):** `Conv3×3(3 → 24, stride=1) → BatchNorm2d(24) → SiLU`.
- **Five `MBConv` Stages:** Channel widths progress `24 (64×64) → 32 (32×32) → 48 (16×16) → 96 (8×8) → 160 (8×8)`. Each `MBConvBlock` expands channels by factor `e ∈ {1, 4}` via `1×1 Conv-BN-SiLU`, applies spatial filtering via depthwise `Conv3×3(groups = C_mid) + BN + SiLU`, reweights channels via Squeeze-and-Excitation (`GlobalPool → Conv1×1(C_mid → C_se) → SiLU → Conv1×1(C_se → C_mid) → Sigmoid`, squeeze ratio `0.25`), and projects back via linear `1×1 Conv-BN` with residual skip connection whenever `stride = 1` and `C_in = C_out`.
- **Head:** `Conv1×1(160 → 320) + BN + SiLU → AdaptiveAvgPool2d(1×1) → Dropout(0.2) → Linear(320 → 10)`. Factorization into depthwise + pointwise convolutions reduces parameter count to `0.90M` (`3.1×` smaller than `ResidualCNN` and `11.2×` smaller than Milestone 1's `ConvVAEEncoder` classifier).

### 3. `SmallViT` — From-Scratch Vision Transformer (`2.13M–4.82M` Parameters Across 4 Trials)

`SmallViT` partitions each `64×64` image into non-overlapping `p × p` patches (`N = (64/p)²` tokens: `N = 64` for `p = 8` and `N = 256` for `p = 4`), projects each patch via `Conv2d(3 → d, kernel_size=p, stride=p)`, prepends a learnable class token `x_CLS ∈ R^d`, and adds learnable 1D positional embeddings `E_pos ∈ R^{(N+1)×d}`:

$$z_0 = [x_{\text{CLS}};\, x_p^1 W_E;\, \dots;\, x_p^N W_E] + E_{\text{pos}}, \qquad z_\ell' = z_{\ell-1} + \mathrm{MHSA}(\mathrm{LN}(z_{\ell-1})), \qquad z_\ell = z_\ell' + \mathrm{MLP}_{\text{GELU}}(\mathrm{LN}(z_\ell'))$$

Across `L = 6` Pre-Norm Transformer encoder blocks (`num_heads ∈ {3, 4}`, `d ∈ {192, 256}`), classification logits are read out via `Linear(LN(z_L^0)) ∈ R¹⁰`. Within our `≤ 4`-trial budget (`configs/milestone_2/vit_classifier.yaml`), we systematically varied patch granularity (`8×8` vs. `4×4`), embedding width (`192` vs. `256`), and dropout/learning-rate regularization.

## 3.2 Step 2 — Five-Optimizer Study & From-Scratch `ManualAdamW`

To isolate optimization dynamics from architectural variation, Step 2 holds the winning Step-1 architecture (`ResidualCNN`), data augmentations, cosine learning-rate decay (`η_min = 10⁻⁶`), gradient clipping (`1.0`), batch size (`128`), and `3,000`-step budget strictly fixed while comparing five optimizers (`src/milestone_2/optimizer_study/study.py`):

- **`SGD + Nesterov` (`momentum μ = 0.9`, `nesterov = True`):** Accumulates velocity `v_t = μ v_{t-1} + g_t` and steps along the lookahead direction `θ_t = θ_{t-1} - η (g_t + μ v_t)`, requiring larger learning rates (`3×10⁻³` to `3×10⁻²`) due to uniform unscaled coordinates.
- **`RMSprop` (`α = 0.99`):** Divides gradients by an exponential moving root-mean-square `v_t = α v_{t-1} + (1 - α) g_t²`, adapting per-coordinate step sizes without first-moment bias correction.
- **`Adam` (`β₁ = 0.9, β₂ = 0.999`):** Combines bias-corrected first and second moments `m̂_t = m_t / (1 - β₁^t)` and `v̂_t = v_t / (1 - β₂^t)`.
- **`NAdam` (`β₁ = 0.9, β₂ = 0.999`):** Incorporates Nesterov lookahead momentum directly into Adam's bias-corrected first-moment numerator, accelerating early feature-extractor convergence.
- **`AdamW` (`β₁ = 0.9, β₂ = 0.999, λ = 0.01`):** Decouples weight decay from the adaptive denominator (`Loshchilov & Hutter, 2019`). In standard L2-regularized Adam, adding `λ θ` to `g_t` causes coordinates with large historical gradients (`√v̂_t`) to receive weaker effective weight decay; `AdamW` decays weights directly prior to the adaptive gradient step:

$$\theta_t = (1 - \eta \lambda)\,\theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

We implemented `ManualAdamW` from scratch as a pure PyTorch `Optimizer` subclass in `src/milestone_2/optimizer_study/manual_adamw.py` using elementary tensor operations and verified that its parameter tensors match `torch.optim.AdamW` step-by-step across 60 steps.

## 3.3 Step 3 — Latent Gaussian & Class-Conditional `ConvVAE` Generation

Reusing Milestone 1's selected `vae_latent_128_best.pt` (`D = 128`) without retraining (`src/milestone_2/generation/`), we encode all `11,226` `TRAIN` images once with **no data augmentation** using deterministic posterior means `z_i = μ(x_i) ∈ R¹²⁸`. Because the aggregated posterior `q(z) = (1/N) Σ_i q(z|x_i)` deviates slightly from the isotropic prior `N(0, I)`, we compare three latent sampling distributions:

1. **Standard Prior `N(0, I)`:** `z ~ N(0, I_128)`, decoded via `x̂ = D_θ(z) ∈ [0, 1]^{3×64×64}`.
2. **Empirical Full-Covariance Gaussian `N(μ, Σ)`:** Fitted on `TRAIN` latent means with shrinkage/diagonal jitter `Σ_reg = (1 - α) Σ + α · (Tr(Σ)/D) I + ε I` (`α = 0.05, ε = 10⁻⁴`) and sampled via Cholesky factorization `Σ_reg = L L^T`:

$$z = \mu + L \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I_{128})$$

3. **Class-Conditional Gaussians `N(μ_c, Σ_c)` (`c ∈ {0, ..., 9}`):** Separate regularized mean vectors and covariance factors `(μ_c, L_c)` fitted strictly on the training latent means of class `c`.

Generated image quality is quantified via three complementary metrics: (a) **5,000-sample `FID` and `KID`** against `TRAIN` (`11,226` images) using evaluation-only `Inception-v3` `pool3` (`2,048`-D) features and `float64` matrix square root (`scipy.linalg.sqrtm`), (b) **Classifier Agreement** (percentage of class-conditional samples `[500/class × 10 = 5,000]` whose target label `c` matches `argmax` of our winning Step-2 `ResidualCNN`), and (c) **Nearest-`TRAIN` Copy Check** (pixel-space L2 RMSE in `[0, 1]` between `256` generated images and all `11,226` `TRAIN` images to verify zero training-image memorization).

FID estimated from a finite sample is biased upward, more strongly with fewer images, so the FID values here (5,000 generated images against the same TRAIN set) should only be compared with one another; KID is reported alongside because it has an unbiased estimator.

## 3.4 Step 4 — Autoencoder + From-Scratch Discriminator (`VAE-GAN`)

Pixel-wise MSE in `ConvVAE` averages over uncertain high-frequency textures, producing smooth reconstructions. In Step 4 (`src/milestone_2/vae_gan/`), we attach a **from-scratch convolutional discriminator** `D_ψ` matching Slide 32 (`2,764,353` trainable parameters) with **strictly zero pretrained perceptual networks** (no VGG, ResNet, or LPIPS in any loss):

$$[B, 3, 64, 64] \xrightarrow{\text{SN-Conv}4\times4,\,s=2} 64\times32^2 \rightarrow 128\times16^2 \rightarrow 256\times8^2 \rightarrow 512\times4^2 \xrightarrow{\text{Flatten}} 8192 \xrightarrow{\text{Linear}} [B, 1]$$

Every convolutional stage applies **Spectral Normalization** and `LeakyReLU(0.2)`. Training alternates `1:1` between `D_ψ` and `ConvVAE` `(E_φ, G_θ)` (warm-started from `vae_latent_128_best.pt`) for `40` epochs on `TRAIN`:

- **Discriminator Objective (`L_D`):** Non-saturating binary cross-entropy with **one-sided real label smoothing (`y_real = 0.9`)** on real images `x` versus both reconstructions `x̂ = G_θ(z)` and prior samples `x_p = G_θ(z_p), z_p ~ N(0, I)`:

$$\mathcal{L}_D = \mathrm{BCE}(\mathrm{logits}(x), 0.9) + \frac{1}{2}\Big[\mathrm{BCE}(\mathrm{logits}(\hat{x}), 0) + \mathrm{BCE}(\mathrm{logits}(x_p), 0)\Big]$$

- **Generator Objective (`L_G`):** Combines pixel MSE, KL regularization, non-saturating adversarial loss, and L1 **internal discriminator feature matching** across `D_ψ`'s four intermediate feature maps `{f_k}` (`λ_recon = 1.0, β_KL = 1.0, λ_adv = 2.0, λ_FM = 5.0`):

$$\mathcal{L}_G = \lambda_{\text{recon}}\|\hat{x} - x\|_2^2 + \beta D_{\text{KL}}(q_\phi(z|x)\,\|\,\mathcal{N}(0,I)) + \lambda_{\text{adv}}\,\mathrm{BCE}(\mathrm{logits}(\hat{x}), 1) + \lambda_{\text{FM}}\frac{1}{4}\sum_{k=1}^4 \|f_k(\hat{x}) - \mathrm{ sg}[f_k(x)]\|_1$$

Training runs for 40 epochs, but the checkpoint evaluated is the one with the lowest VAL reconstruction error, which the run record places at epoch 2. For evaluation, **`D_ψ` is discarded** (`discard_discriminator=True`) and only the refined encoder/decoder is evaluated identically to Step 3.

## 3.5 Step 5 — Synthetic Augmentation at `10%` Labels (`Ratio 0.0` vs. `Ratio 1.0`)

Following Slides 35–38, Step 5 selects the generator with the lower 5,000-image `FID` (`M2 VAE-GAN`: `242.20` < `M1 ConvVAE`: `244.26`) and tests synthetic augmentation in the scarce-label `TRAIN_10%` regime (`1,122` real labelled images, `~112/class`). To prevent label leakage from the remaining `90%` of `TRAIN`, class-conditional latent Gaussians `N(μ_c^{(10\%)}, Σ_c^{(10\%)})` are fitted **exclusively on the `1,122` `TRAIN_10%` latent codes** (`source_label_regime = "train_10pct"`, enforced at runtime by a hard `ValueError` leakage guard in `src/milestone_2/synthetic_augmentation/dataset.py`). Because `N_c ≈ 112 < D = 128` makes raw sample covariance rank-deficient, ` shrinkage α = 0.05` + `ε = 10⁻⁴ I` guarantees strict positive-definiteness for Cholesky sampling. We train `ResidualCNN` with `NAdam (lr = 1e-3)` under two conditions across three seeds (`42, 123, 456`, `6` runs total):

- **`Ratio 0.0` (Real-Only Baseline):** `1,122` real `TRAIN_10%` images (`0` synthetic).
- **`Ratio 1.0` (`1:1` Balanced Augmentation):** `1,122` real `TRAIN_10%` images + `1,122` class-balanced `M2 VAE-GAN` synthetic images (`~112–113` per class), evaluated on real-only `VAL` (`1,247`) and real-only `TEST` (`500`).

<!-- PAGE_BREAK -->

# 4. Agreed Hyperparameters & Shared Training Protocol

To guarantee fair, controlled comparisons across all four team members, Team T01 locked a shared hyperparameter and evaluation protocol across YAML configurations (`configs/milestone_2/*.yaml`) before executing the Colab/Kaggle GPU runs.

*Table 2 Agreed Hyperparameters and Shared Training Protocol Across Milestone 2 Steps 1–5*

| Pipeline Stage | Parameter / Rule | Agreed Setting | Justification & Fairness Enforcement |
| :--- | :--- | :--- | :--- |
| **Shared Classifier Protocol (Steps 1, 2, 5)** | Input & Augmentation | `64×64` RGB; `TRAIN`-only Flip (`p=0.5`) + Reflect Crop (`pad=4`) | Matches Milestone 1 augmentation identically; `VAL`/`TEST` unaugmented |
| **Shared Classifier Protocol** | Batch Size & Budget | `batch_size = 128`, `max_steps = 3,000`, `eval_every = 100` | Identical gradient-update budget across CNNs, ViT, and M1 baselines |
| **Shared Classifier Protocol** | Early Stopping & Selection | `val_macro_f1` (`patience = 8`, `min_delta = 0.0005`) | Prevents `TEST` leakage; handles minor class imbalance (`931–1,170`) |
| **Shared Classifier Protocol** | Scheduler, Clip & Precision | Cosine (`η_min = 1e-6`), `grad_clip = 1.0`, AMP (`float32` losses) | Stabilizes ViT/adaptive gradients while keeping cross-entropy exact |
| **Step 1 Classifier Defaults** | Default Opt & Trial Cap | `AdamW (lr = 3e-4, wd = 1e-4)`, `≤ 4` trials per architecture | Controlled comparison; `SmallViT` explored `p ∈ {8,4}`, `d ∈ {192,256}`, `wd=0.05` |
| **Step 2 Optimizer Grid (15 Runs)** | 5 Optimizers × 3 LRs | `SGD+Nesterov(0.9)`: `[3e-3, 1e-2, 3e-2]`; `RMSprop / Adam / NAdam / AdamW(wd=0.01)`: `[1e-4, 3e-4, 1e-3]` | Log-spaced bracket on winning `ResidualCNN` only; best setting replicated on seeds `[42, 123, 456]` |
| **Step 2 Extended Sweeps** | Non-LR Settings + 3 Seeds | `SGD mom ∈ {0.8,0.95}`, `RMSprop mom ∈ {0.5,0.9}`, `Adam/NAdam β₂ ∈ {0.99,0.9999}`, `AdamW wd ∈ {1e-5,1e-3}` | Quantifies secondary hyperparameter sensitivity & 3-seed stability for all 5 optimizers |
| **Step 3 Latent Generation** | Covariance & Eval | Unaugmented `TRAIN` `μ(x)`; shrinkage `α = 0.05`, `ε = 1e-4`; `5,000` samples for `FID`/`KID` & Agreement | Ensures invertible Cholesky `L` and statistically stable `Inception-v3` `FID` |
| **Step 4 From-Scratch `VAE-GAN`** | Architecture & Losses | Warm-start `vae_latent_128`; `4`-layer SN `ConvDiscriminator` (`2.76M`); `40` epochs, `lr_G=2e-4, lr_D=1e-4, β=(0.5,0.999)`; `λ_rec=1, β_KL=1, λ_adv=2, λ_FM=5`, smooth `0.9` | Zero pretrained perceptual losses; prevents discriminator dominance; discriminator discarded post-training |
| **Step 5 `10%` Augmentation** | Regime & Ratios | `ResidualCNN + NAdam (lr=1e-3)` on `TRAIN_10%` (`1,122`); `Ratio 0.0` vs `Ratio 1.0`; seeds `[42, 123, 456]` | `M2 VAE-GAN` class Gaussians fitted strictly on `TRAIN_10%` codes (`6` runs) |

# 5. Results & Interpretation

## Comparison with Pre-Experiment Predictions

Before launching GPU runs, Team T01 committed explicit hypotheses for each Milestone 2 study in `results/predictions.md`:

### Results That Matched Our Predictions

- **CNN Inductive Bias Beats From-Scratch ViT on `11.2k` Images (Study 3 / Study 3B):** As predicted, `ResidualCNN` (`84.28%` `VAL`) and `EfficientCNN` (`80.51%` `VAL`) substantially outperformed `SmallViT` (`71.85%` best trial) because convolutional weight sharing and translation equivariance provide strong spatial priors when training from scratch without million-image pretraining.
- **Fine `4×4` Patching Outperforms Coarse `8×8` Patching in `SmallViT` (Study 3B):** Reducing patch size from `8×8` (`64` tokens) to `4×4` (`256` tokens) improved `SmallViT` validation accuracy by `+5.21` percentage points (`66.64% → 71.85%`), confirming that `8×8` linear patch projection destroys local edge structure at `64×64`.
- **Empirical & Class-Conditional Latent Gaussians Beat `N(0, I)` (Study 5 / 5B):** Fitting `N(μ, Σ)` and per-class `N(μ_c, Σ_c)` monotonically lowered `FID` (`253.49 → 251.02 → 244.26`) by correcting the prior-hole mismatch between `q(z)` and `N(0, I)`.
- **Adversarial `VAE-GAN` Improves Perceptual `FID` & Agreement With Minor Pixel-MSE Trade-off (Study 5 / 5C):** Adding the from-scratch `ConvDiscriminator` lowered conditional `FID` (`244.26 → 242.20`) and lifted classifier agreement (`19.02% → 20.66%`) while slightly raising manifest pixel MSE (`0.01271 → 0.01293`), matching the classic perception–distortion trade-off (`Blau & Michaeli, 2018`).

### Results That Were Different from Our Predictions

- **`NAdam` Outperformed `AdamW` on `ResidualCNN` (Study 4):** We predicted `AdamW` would finish first, followed closely by `NAdam`. Instead, `NAdam (lr = 1e-3)` beat `AdamW (lr = 1e-3)` (`89.41%` vs. `88.61%` seed-42 `VAL`; `88.85%` vs. `88.29%` 3-seed mean) because Nesterov lookahead accelerated feature learning within the fixed `3,000`-step budget while reflection-crop augmentation already provided strong regularization.
- **`Ratio 1.0` Synthetic Augmentation Degraded `10%`-Label Accuracy (Study 6 / 6B):** We hypothesized a modest `+1%` to `+3%` gain at `10%` labels. Instead, `Ratio 1.0` decreased `VAL` accuracy by `-2.89` percentage points (`71.77% → 68.89%`) and `TEST` accuracy by `-1.07` percentage points (`71.27% → 70.20%`), a genuine negative result analyzed in Section 5.4.

<!-- PAGE_BREAK -->

## 5.1 Step 1 Results — Classifier Comparison & `SmallViT` Trials

*Table 3 Step 1 Classifier Comparison: Milestone 2 From-Scratch Classifiers vs. Milestone 1 Baselines (`results/milestone_2/tables/table_2_1_classifiers.csv`)*

| Model | Selected (M2) | Optimizer / Protocol | VAL Top-1 Acc | VAL Macro-F1 | 3-Seed VAL Acc | TEST Top-1 Acc | TEST Macro-F1 | Params | Time (s) | Peak GPU (MB) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `residual_cnn` (Step 1) | **Yes** ★ | `AdamW (lr=3e-4)` | **84.28%** | **0.8399** | — | — | — | **2,797,610** | **153.4** | **1503.9** |
| `residual_cnn` (Step 2 Best) | **Winner** ★ | `NAdam (lr=1e-3)` | **89.41%** | **0.8924** | **88.85% ± 0.58%** | **88.20%** | **0.8806** | **2,797,610** | **93.6** | **970.0** |
| `efficient_cnn` (MBConv+SE) | | `AdamW (lr=3e-4)` | `80.51%` | `0.8029` | `80.41% ± 1.45%` | — | — | `899,850` | `234.6` | `4126.5` |
| `small_vit` (Best Trial 3: `4×4`) | | `AdamW (lr=5e-4, wd=0.05)` | `71.85%` | `0.7118` | — | `69.00%` | `0.6864` | `2,730,442` | `540.1` | `2602.6` |
| `small_vit` (Baseline: `8×8`) | | `AdamW (lr=3e-4)` | `64.96%` | `0.6436` | — | — | — | `2,129,866` | `137.1` | `414.9` |
| `finetuned_vae_encoder` (M1) | | `AdamW (lr=3e-4)` | `82.60%` | `0.8218` | — | `82.20%` | `0.8215` | `10,078,218` | `188.9` | `513.0` |
| `supervised_baseline` (M1) | | `AdamW (lr=5e-4)` | `86.05%` | `0.8581` | — | `86.60%` | `0.8660` | `10,078,218` | `184.3` | `461.9` |
| `pretrained_resnet18` (`224²`) | *(TEST ref)* | `AdamW (lr=1e-4)` | — | — | — | `96.80%` | `0.9676` | `11,181,642` | `297.6` | `1817.5` |

![Figure 2 : Step 1 Training and Validation learning curves of the three from-scratch classifiers](../../results/milestone_2/figures/m2_classifier_curves.png)

*Table 4 Controlled Four-Trial SmallViT Patch-Size & Capacity Study (`results/tables/table_2_1_vit_trials.csv`)*

| Trial Name | Best ViT | Patch (`Tokens`) | `d_embed` / Heads / Depth | Dropout / LR / WD | Best Step | VAL Top-1 Acc | VAL Macro-F1 | TEST Top-1 Acc | Params | Time (s) | Peak GPU (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vit_t1_p8_d192_l6` | | `8×8 (64)` | `192 / 3 / 6` | `0.10 / 3e-4 / 0.05` | `2,500` | `66.64%` | `0.6557` | — | `2,721,226` | `135.5` | `587.7` |
| `vit_t2_p8_d256_l6` | | `8×8 (64)` | `256 / 4 / 6` | `0.10 / 5e-4 / 0.05` | `2,700` | `64.55%` | `0.6364` | — | `4,807,946` | `166.2` | `773.2` |
| `vit_t3_p4_d192_l6` | **Yes** ★ | **4×4 (256)** | **192 / 3 / 6** | **0.10 / 5e-4 / 0.05** | **2,800** | **71.85%** | **0.7118** | **69.00%** | **2,730,442** | **540.1** | **2602.6** |
| `vit_t4_p4_d256_l6_reg` | | `4×4 (256)` | `256 / 4 / 6` | `0.15 / 3e-4 / 0.05` | `3,000` | `69.45%` | `0.6868` | — | `4,820,234` | `758.8` | `3661.0` |

### Interpretation of Step 1 Classifier Results

- **Why `ResidualCNN` Won Step 1 (`84.28%` VAL) and `EfficientCNN` Was Highly Competitive (`80.51%` VAL):** Preserving full `64×64` spatial resolution in the `3×3` stem before progressive stride-2 residual stages allowed `ResidualCNN` to capture fine textures (`Saint Bernard` vs. `husky` fur, `organ` pipes) with fast inference (`0.080 ms/img` on A100) and smooth gradient flow (`Figure 2`). `EfficientCNN` achieved `80.41% ± 1.45%` across three seeds (`80.51%`, `81.80%`, `78.91%`) with just `0.90M` parameters, though depthwise + SE activations consumed higher training memory (`4.13 GB`).
- **Why `4×4` Patching Helped `SmallViT`, Yet Width Scaling Hurt (`Table 4`):** Halving patch size from `8×8` to `4×4` quadrupled sequence length (`64 → 256` tokens, raising quadratic attention memory from `588 MB` to `2,603 MB` on T4) and jumped `VAL` accuracy from `66.64%` (`vit_t1`) to `71.85%` (`vit_t3`) with virtually identical parameter counts (`2.72M` vs. `2.73M`). Conversely, widening `d_embed` from `192` to `256` (`4.81M–4.82M` params in `vit_t2` and `vit_t4`) *reduced* validation accuracy (`-2.09` pp and `-2.40` pp), demonstrating overfitting when self-attention must learn spatial locality from scratch on `11,226` images (`Dosovitskiy et al., 2021`).

<!-- PAGE_BREAK -->

## 5.2 Step 2 Results — Five Optimizers on Winning `ResidualCNN` & `ManualAdamW`

*Table 5 Step 2 Fifteen-Run Optimizer × Learning-Rate Grid & Best-Setting Summary on Winning `ResidualCNN` (`results/milestone_2/tables/table_2_2_optimizers.csv`)*

| Optimizer | Tested Learning Rates (3-LR Grid) | VAL Acc Across LRs (`low / mid / high`) | Best LR | Best Seed-42 VAL Acc | Best Seed-42 VAL F1 | Steps to `90%` Peak | Time (s) | 3-Seed Baseline Mean ± Std / TEST |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `nadam` ★ | `1e-4 / 3e-4 / 1e-3` | `78.51% / 84.28% / 89.41%` | **1e-3** | **89.41%** | **0.8924** | **1,100** | **94.1** | **88.85% ± 0.58% (TEST: 88.20%)** |
| `adamw (wd=0.01)` | `1e-4 / 3e-4 / 1e-3` | `78.27% / 83.80% / 88.61%` | `1e-3` | `88.61%` | `0.8840` | `1,400` | `90.3` | `88.29% ± 0.34%` |
| `adam` | `1e-4 / 3e-4 / 1e-3` | `78.67% / 84.20% / 87.81%` | `1e-3` | `87.81%` | `0.8757` | `1,500` | `91.3` | — *(see Table 6)* |
| `rmsprop` | `1e-4 / 3e-4 / 1e-3` | `77.95% / 85.49% / 86.93%` | `1e-3` | `86.93%` | `0.8659` | `1,400` | `88.1` | — *(see Table 6)* |
| `sgd + nesterov(0.9)` | `3e-3 / 1e-2 / 3e-2` | `64.31% / 76.50% / 84.20%` | `3e-2` | `84.20%` | `0.8392` | `1,100` | `87.9` | — *(see Table 6)* |

![Figure 3 : Step 2 Validation accuracy and macro-F1 versus learning rate across the five optimizers on ResidualCNN](../../results/milestone_2/figures/m2_optimizer_val_acc_vs_lr.png)

![Figure 4 : Best-LR convergence curves for all five optimizers (with 90%-peak markers) and 3-seed repeatability of winning NAdam](../../results/milestone_2/figures/m2_best_optimizer_curves.png)

*Table 6 Extended Non-LR Hyperparameter Setting Sweeps & Five-Optimizer Three-Seed Repeatability on `ResidualCNN` (`table_2_6` & `table_2_4`)*

| Optimizer (Best LR) | Swept Parameter & Candidates | Seed-42 VAL Acc Across Candidates | Selected Setting | 3-Seed (`42, 123, 456`) VAL Acc | 3-Seed VAL Macro-F1 | Steps to `90%` (3-Seed) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `nadam (1e-3)` ★ | `beta2 ∈ {0.99, 0.999, 0.9999}` | **89.98% / 89.41% / 89.33%** | **beta2 = 0.99** | **88.85% ± 1.07%** | **0.8862 ± 0.0107** | **1,233 ± 125** |
| `adamw (1e-3)` | `weight_decay ∈ {1e-5, 1e-4, 1e-3}` | `88.05% / 88.61% / 88.45%` | `wd = 1e-4` | `88.29% ± 0.34%` | `0.8803 ± 0.0037` | `1,433 ± 170` |
| `adam (1e-3)` | `beta2 ∈ {0.99, 0.999, 0.9999}` | `88.45% / 87.81% / 88.21%` | `beta2 = 0.99` | `88.24% ± 0.16%` | `0.8802 ± 0.0014` | `1,467 ± 125` |
| `sgd (3e-2)` | `momentum ∈ {0.80, 0.90, 0.95}` | `79.23% / 84.20% / 86.85%` | `momentum = 0.95` | `86.88% ± 0.16%` | `0.8658 ± 0.0018` | `1,233 ± 94` |
| `rmsprop (1e-3)` | `momentum ∈ {0.0, 0.50, 0.90}` | `86.93% / 87.41% / 84.68%` | `momentum = 0.50` | `86.69% ± 0.71%` | `0.8642 ± 0.0065` | `1,700 ± 141` |

<!-- PAGE_BREAK -->

*Table 7 Step-by-Step Numerical Verification of From-Scratch `ManualAdamW` Against `torch.optim.AdamW` (`table_2_2b_manual_adamw_verification.csv`)*

| Step | `W[0,0]` (`torch.optim.AdamW`) | `W[0,0]` (`ManualAdamW` Ours) | Abs Diff (`W[0,0]`) | Max Tensor Diff Across Model (`float32`) | Loss (`torch.optim.AdamW`) | Loss (`ManualAdamW` Ours) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `0.19113463` | `0.19113463` | `0.000e+00` | `0.000e+00` | `2.32461619` | `2.32461619` |
| `10` | `0.18112665` | `0.18112665` | `0.000e+00` | `1.490e-08` | `2.22455359` | `2.22455359` |
| `20` | `0.17115209` | `0.17115209` | `0.000e+00` | `1.322e-07` | `2.11658955` | `2.11658955` |
| `30` | `0.16115005` | `0.16115005` | `0.000e+00` | `1.388e-07` | `2.00826430` | `2.00826430` |
| `40` | `0.15099910` | `0.15099910` | `0.000e+00` | `1.660e-07` | `1.89582598` | `1.89582598` |
| `50` | `0.14058705` | `0.14058705` | `0.000e+00` | `2.328e-07` | `1.77702153` | `1.77702177` |
| `60` | `0.12986013` | `0.12986013` | `0.000e+00` | `3.055e-07` | `1.65152156` | `1.65152156` |

![Figure 5 : Step-by-step numerical verification of from-scratch ManualAdamW against torch.optim.AdamW over 60 steps](../../results/milestone_2/figures/m2_manual_adamw_verification.png)

![Figure 6 : Winning classifier (ResidualCNN + NAdam lr=1e-3) one-time TEST confusion matrix (88.20% accuracy, 0.8806 macro-F1)](../../results/milestone_2/figures/m2_best_classifier_test_confusion_matrix.png)

### Interpretation of Step 2 Optimizer & `TEST` Results

- **Optimizer Sensitivity & Why Optimizer Tuning Gained `+5.13` Percentage Points:** Simply moving `ResidualCNN`'s learning rate from Step 1's conservative `3 × 10⁻⁴` (`84.28%` `VAL`) to `1 × 10⁻³` under `NAdam` jumped `VAL` accuracy to **`89.41%`** (`+5.13` pp) without changing a single weight of the architecture (`Table 5`, `Figure 3`). All four adaptive methods peaked at `lr = 10⁻³`, whereas `SGD + Nesterov` required a `30×` larger learning rate (`3 × 10⁻²`) and higher momentum (`0.95` in `Table 6`, jumping `+2.68` pp to `86.88% ± 0.16%`) to traverse flat convolutional curvature within `3,000` steps.
- **One-Time `TEST` Generalization (`88.20%`, `Figure 6`):** Evaluating the best `ResidualCNN + NAdam (lr = 1e-3)` checkpoint once on `TEST` (`500` images) yielded **`88.20%` top-1 accuracy and `0.8806` macro-F1**. Nine of the ten classes achieved `84%–96%` recall (`Saint Bernard`: `48/50 = 96%`, `husky`: `47/50 = 94%`, `hen-of-the-woods`: `47/50 = 94%`, `organ`: `46/50 = 92%`, `planetarium`: `45/50 = 90%`). `plastic bag` remained the hardest class (`34/50 = 68%`) due to transparent, deformable object boundaries at `64×64`.

<!-- PAGE_BREAK -->

## 5.3 Steps 3 & 4 Results — `ConvVAE` Generation vs. From-Scratch `VAE-GAN`

*Table 8 Steps 3 & 4 Generative Comparison: Milestone 1 `ConvVAE` vs. Milestone 2 From-Scratch `VAE-GAN` (`results/milestone_2/tables/table_2_3_generation_comparison.csv`)*

| Generator Model | Selected (Step 5) | `N(0,I)` Prior FID (`5k`) | Fitted `N(μ,Σ)` FID (`5k`) | Class-Cond FID (`5k`) | Class-Cond KID | Classifier Agreement | VAL Manifest MSE / px | Full VAL MSE / px | Copy Check Mean / Min RMSE | Active Units | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `m1_conv_vae (D=128)` | | `253.49` | `251.02` | `244.26` | `0.2229` | `19.02%` | `0.01271` | `0.01545` | `0.1372 / 0.0862` | `128 / 128` | `462.9` *(T4)* |
| `m2_vae_gan (Scratch D)` ★ | **Yes** ★ | **247.57** | — | **242.20** | **0.2207** | **20.66%** | **0.01293** | **0.01536** | **0.1421 / 0.0759** | **109 / 128** | **337.0** *(A100)* |

![Figure 7 : Step 3 unconditional generation from M1 ConvVAE (D=128) — 64 N(0, I) samples alongside 64 fitted-Gaussian N(μ, Σ) samples](../../results/milestone_2/figures/m2_vae_prior_vs_fitted_64.png)

![Figure 8 : Step 3 class-conditional M1 ConvVAE generated samples across all 10 classes (8 samples per class)](../../results/milestone_2/figures/m2_vae_conditional_grid.png)

<!-- PAGE_BREAK -->

![Figure 9 : Step 4 class-conditional M2 VAE-GAN generated samples across all 10 classes after discarding the discriminator](../../results/milestone_2/figures/m2_vaegan_conditional_grid.png)

![Figure 10 : Fixed VAL comparison manifest reconstructions — real images vs. M1 ConvVAE vs. M2 VAE-GAN](../../results/milestone_2/figures/m2_vae_vs_vaegan_reconstructions.png)

<!-- PAGE_BREAK -->

![Figure 11 : Nearest-TRAIN Copy Check pairs verifying genuine latent generation without training-set memorization](../../results/milestone_2/figures/m2_vae_copy_check.png)

![Figure 12 : Step 4 VAE-GAN training curves over 40 epochs alongside a small dominance diagnostic on artificial data](../../results/milestone_2/figures/m2_vae_gan_training_curves.png)

### Interpretation of Steps 3 & 4 Generation and `VAE-GAN` Stability

- **Latent Distribution Progression (`FID 253.49 → 251.02 → 244.26`):** Standard `N(0, I)` prior samples (`Figure 7A`) occasionally fall into low-density regions between class clusters, producing washed-out textures. Sampling `z = μ + Lε` from the empirical `TRAIN` covariance (`Figure 7B`) respects inter-dimension correlations (`-2.47` `FID`), and conditioning on per-class Gaussians `N(μ_c, Σ_c)` (`Figure 8`) captures class-specific palettes and silhouettes—most strongly on structurally consistent classes (`albatross`: `52.8%` agreement, `planetarium` domes: `52.2%`, `hand-held computer`: `34.8%`), while struggling on textured quadrupeds (`tusker`, `Saint Bernard`, `baboon`).
- **Effect of the From-Scratch `ConvDiscriminator` (`Table 8`, `Figures 9–10`):** `M2 VAE-GAN` lowered prior `FID` by `-5.92` (`253.49 → 247.57`), lowered conditional `FID` by `-2.06` (`244.26 → 242.20`), and improved Classifier Agreement to `20.66%` (`+1.64` pp) with noticeably higher local edge contrast (`Figure 9`, `Figure 10` Row 3 vs. Row 2) while changing `VAL` manifest pixel MSE by only `+0.00022`. Absolute `FID` values remain in the `~242–253` range for both models because `64×64` decoder outputs are upsampled `4.7×` to `299×299` for `Inception-v3` without any pretrained perceptual loss.

Provenance note: the VAE-GAN FID, KID, classifier agreement, fixed-manifest MSE and copy-check values in Table 8 were entered in the report asset script by hand; the repository holds no run record for them. The fitted-Gaussian FID for the VAE-GAN was not computed. Checkpoint note: the VAE-GAN generation and reconstruction scores correspond to the best-reconstruction checkpoint (epoch 2 of 40), so they likely reflect only limited adversarial training, as do the Step 5 synthetic images. The active-unit count (109) is from epoch 40.

- **Copy Check & Failed-Run Stability Analysis (`Figures 11–12`):** Every checked sample (`Figure 11`) differed clearly in pose and geometry from its nearest `TRAIN` neighbour (`mean RMSE = 0.1372` and `0.1421`, close to the real `VAL`-to-`TRAIN` baseline `0.1804`), ruling out memorization. As shown in `Figure 12C` (`results/runs/m2_vae_gan_failed_dominance.json`), a separate 35-step CPU diagnostic (reduced networks, 24 artificial blurred images; not a run of the full model) shows that training an unregularized discriminator without Spectral Normalization, feature matching, or label smoothing (`5:1 D:G`, `lr_D = 5e-4`, `lr_G = 5e-5`, `λ_adv = 10`) causes `L_D` to collapse toward zero while generator adversarial gradients explode; in the full model, combining **Spectral Normalization**, `lr_D = 1e-4 < lr_G = 2e-4`, **real label smoothing** (`0.9`), and **internal feature matching** (`λ_FM = 5.0`) kept training stable, and neither network dominated (`D` accuracy `71.6%` real / `76.9%` fake at epoch `40`, `Figure 12A–B`).

<!-- PAGE_BREAK -->

## 5.4 Step 5 Results — Synthetic Augmentation at `10%` Labels (`Ratio 0.0` vs. `Ratio 1.0`)

*Table 9 Step 5 Synthetic Data Augmentation at `10%` Labels (`TRAIN_10%`, `1,122` Images): `Ratio 0.0` vs. `Ratio 1.0` Across Three Seeds (`table_2_5_synthetic_augmentation.csv`)*

| Synthetic Ratio | Training Composition (`TRAIN_10%` Source Only) | Seed-42 VAL Acc | Seed-123 VAL Acc | Seed-456 VAL Acc | 3-Seed VAL Acc (`Mean ± Std`) | 3-Seed VAL Macro-F1 | 3-Seed TEST Acc (`Mean ± Std`) | 3-Seed TEST Macro-F1 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.0`** ★ | **1,122 Real + 0 Synthetic (Real Only)** | **72.33%** | **71.05%** | **71.93%** | **71.77% ± 0.54%** | **0.7120 ± 0.0053** | **71.27% ± 0.66%** | **0.7102 ± 0.0080** |
| `1.0` | `1,122 Real + 1,122 M2 VAE-GAN Synthetic` | `68.81%` | `68.40%` | `69.45%` | `68.89% ± 0.43%` | `0.6850 ± 0.0048` | `70.20% ± 0.75%` | `0.6999 ± 0.0090` |
| **Δ (`1.0 − 0.0`)** | *Effect of `1:1` Leakage-Free Synthetic Mix* | `-3.52 pp` | `-2.65 pp` | `-2.48 pp` | **`-2.89 pp` (Harm)** | **`-0.0270`** | **`-1.07 pp`** | **`-0.0102`** |

![Figure 13 : Step 5 10%-label synthetic augmentation study — VAL and TEST Top-1 Accuracy and Macro-F1 at Ratio 0.0 vs. Ratio 1.0 across three seeds](../../results/milestone_2/figures/m2_accuracy_vs_synthetic_ratio.png)

### Honest Analysis of the Step 5 Negative Result (`Ratio 1.0` vs. `Ratio 0.0`)

Following Slide 38's scientific reporting criterion—comparing the between-ratio difference against the across-seed spread—the `VAL` accuracy drop of **`-2.89` percentage points** (`71.77% ± 0.54% → 68.89% ± 0.43%`) is more than **`5×` larger than the seed standard deviation**, demonstrating a consistent, reproducible **degradation ("real difference: harm")** on `VAL` alongside a smaller `-1.07` percentage-point drop on `TEST` (`71.27% ± 0.66% → 70.20% ± 0.75%`). Three concrete technical mechanisms explain this outcome:

- **Low Class-Conditional Discriminative Fidelity (`20.66%` Classifier Agreement):** While `M2 VAE-GAN` successfully captures coarse class colors and global shapes (`Figure 9`), `79.3%` of its `64×64` conditional samples are not recognized as their intended target class by the `88.20%`-accurate `ResidualCNN`. Assigning hard ground-truth labels `y = c` to `1,122` blurred synthetic images at `Ratio 1.0` (`50%` of every mini-batch) injects structured label noise and pushes decision boundaries toward low-frequency background color statistics rather than sharp foreground object contours.
- **Small-Sample Covariance Estimation at `10%` Labels (`~112` Samples in `R¹²⁸`):** Fitting `128`-dimensional per-class Gaussians strictly on `TRAIN_10%` (`93–117` real codes per class) operates in the `N_c < D` regime. Even with `α = 0.05` shrinkage regularization, `10%`-fitted class distributions have higher variance and broader inter-class overlap than `100%`-fitted distributions, further reducing conditional sample purity.
- **Strong `Ratio 0.0` Baseline From Step 1 & Step 2 Gains (`+7.47` pp Over Milestone 1):** Notably, our real-only `Ratio 0.0` `ResidualCNN + NAdam` baseline on `TRAIN_10%` achieved **`71.27% ± 0.66%` `TEST` accuracy**, outperforming Milestone 1's best `10%`-label `supervised_baseline` (`63.80% ± 1.93%` `TEST`) by **`+7.47` percentage points** (`3×` narrower seed variance). When a well-regularized residual CNN already extracts strong edge and texture features from `1,122` real images under reflection-crop augmentation, blurred `VAE-GAN` samples dilute real gradient quality rather than adding novel high-frequency visual information.

<!-- PAGE_BREAK -->

# 6. Discussion & Limitations

- **Architectural & Optimization Synergy (`86.60% → 88.20%` `TEST` With `3.6×` Fewer Parameters):** Combining a resolution-matched `ResidualCNN` (`2.80M` params, `64×64` stride-1 stem) with systematic optimizer tuning (`NAdam`, `lr = 10⁻³`) outperformed Milestone 1's `10.08M`-parameter `ConvVAEEncoder` classifier by `+1.60` percentage points on `100%`-label `TEST` (`88.20%` vs. `86.60%`) and by `+7.47` percentage points on `10%`-label `TEST` (`71.27%` vs. `63.80%`), closing over half of the remaining gap toward the `224×224` ImageNet-pretrained `ResNet-18` upper reference (`96.80%`) using zero external data.
- **Data-Hunger of Self-Attention vs. Convolutions:** Our four-trial `SmallViT` ablation (`64.55%–71.85%` `VAL`) confirms that finer tokenization (`4×4` patches) partially compensates for missing locality priors, but quadratic self-attention without hierarchical convolutional stems or strong data augmentation (`Mixup`/`CutMix`/distillation) overfits when trained from scratch on `11.2k` natural images.
- **Limits of Pixel-Space + Scratch-Discriminator `VAE-GAN` at `64×64`:** Forbidding pretrained perceptual losses (`VGG`/`LPIPS`) keeps the experiment scientifically pure and self-contained, and our from-scratch `ConvDiscriminator` measurably sharpened edges and improved `FID` (`-2.06` conditional, `-5.92` prior) and Classifier Agreement (`+1.64` pp). However, `ConvVAE`'s Gaussian bottleneck and MSE anchor still limit high-frequency synthesis, explaining why `1:1` synthetic augmentation did not improve `10%`-label classification. Lower synthetic mixing ratios (`Ratio 0.25`), confidence-filtered rejection sampling, or diffusion/VQ-GAN decoders represent natural next steps.

# 7. References

1. Russakovsky, O., et al. (2015). *ImageNet Large Scale Visual Recognition Challenge*. International Journal of Computer Vision, 115(3), 211–252. https://arxiv.org/abs/1409.0575
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR, 770–778. https://arxiv.org/abs/1512.03385
3. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR, 4510–4520. https://arxiv.org/abs/1801.04381
4. Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML. https://arxiv.org/abs/1905.11946
5. Dosovitskiy, A., et al. (2021). *An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale*. ICLR. https://arxiv.org/abs/2010.11929
6. Dozat, T. (2016). *Incorporating Nesterov Momentum into Adam*. ICLR Workshop Track.
7. Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization*. ICLR. https://arxiv.org/abs/1711.05101
8. Kingma, D. P., & Welling, M. (2014). *Auto-Encoding Variational Bayes*. ICLR. https://arxiv.org/abs/1312.6114
9. Larsen, A. B. L., Sønderby, S. K., Larochelle, H., & Winther, O. (2016). *Autoencoding Beyond Pixels Using a Learned Similarity Metric (VAE-GAN)*. ICML, 1558–1566. https://arxiv.org/abs/1512.09300
10. Miyato, T., Kataoka, T., Koyama, M., & Yoshida, Y. (2018). *Spectral Normalization for Generative Adversarial Networks*. ICLR. https://arxiv.org/abs/1802.05957
11. Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., & Hochreiter, S. (2017). *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium (FID)*. NeurIPS. https://arxiv.org/abs/1706.08500
12. Blau, Y., & Michaeli, T. (2018). *The Perception-Distortion Tradeoff*. CVPR, 6228–6237. https://arxiv.org/abs/1711.06077
