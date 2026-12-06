# CSE473 Computational Intelligence — Milestone 1 Report
## Learning ImageNet Representations with Variational Autoencoders and GANs

**Institution:** Ain Shams University — Faculty of Engineering  
**Course:** CSE473 Computational Intelligence (Fall 2026)  
**Team:** Team T01  
**Milestone:** Milestone 1 — Dataset Pipeline, Convolutional VAE, Latent Space Analysis & Encoder-Based Classification  
**Framework:** PyTorch (all modules, training loops, evaluation, and tests)

---

## 1. Executive Summary (One-Page Overview)

Team T01 built a fully reproducible, PyTorch-only pipeline over our assigned 10-class ILSVRC-2012 subset (`64×64` RGB, `12,973` images total, `0` corrupt/rejected files), trained six controlled convolutional Variational Autoencoders (VAEs) from scratch, analyzed the learned 128-dimensional latent geometry on `VAL`, and benchmarked five Milestone 1 classifiers across both 100%-label (`11,226` images) and fixed 10%-label (`1,122` images, 3 seeds) regimes.

### Key Quantitative Outcomes
- **Canonical Dataset & Splits (`seed = 42`):** `11,226` `TRAIN` (`1,122` fixed stratified `TRAIN_10%`), `1,247` `VAL` (10% held out per class), and `500` official ILSVRC-2012 `TEST` (`50`/class). Compact `images_uint8.npy` is `152.03 MB` (`< 200 MB` Colab memory target), stored on Team Google Drive with SHA-256 verification.
- **Selected Milestone 1 VAE (`vae_latent_128`):** Among six controlled 50-epoch Tesla T4 runs, **`vae_latent_128`** (`D = 128`, $\beta = 1.0$, 10-epoch linear KL warm-up, best epoch `30`) achieved the lowest `VAL` negative ELBO at $\beta = 1$ (**`250.17`**, `MSE/px = 0.01545`, `KL = 60.30`) with **zero posterior collapse (`128 / 128` active units)**. Only `vae_beta_4_0` ($\beta = 4.0$) exhibited partial collapse (`52 / 64` active units).
- **Latent Space Analysis (`VAL`):** Unsupervised leave-one-out 5-NN accuracy in 128-d $\mu$-space is `23.74%` (`2.4×` random chance). Closest class centroids are `Saint Bernard` ↔ `husky` (`L2 = 1.191`), while top 5-NN background/texture confusions are `tusker` ↔ `baboon` (`261` cross-class hits) and `albatross` ↔ `planetarium` (`247` hits).
- **Downstream Classification (Table 1.3 & Table 1.4):**
  - Frozen VAE probes achieved **`37.40%`** `TEST` accuracy (`LinearProbe`, `1,290` params) and **`45.80%`** `TEST` accuracy (`MLPProbe`, `35,594` params), confirming that unsupervised pixel-MSE latents are non-linearly structured.
  - Among end-to-end non-pretrained classifiers (`10.08M` trainable params, identical `ConvVAEEncoder` backbone and `3,000`-step budget), **`supervised_baseline` (from scratch)** reached **`86.60%` `TEST` accuracy (`0.8660` macro-F1)** vs. **`82.20%` (`0.8215` macro-F1)** for `finetuned_vae_encoder`.
  - In the fixed **10%-label (3-seed)** regime, `supervised_baseline` again led (`63.80 ± 1.93%` `TEST` acc) ahead of `finetuned_vae_encoder` (`60.07 ± 2.20%`) and `linear_probe` (`32.53 ± 0.50%`), yielding an **honest negative result** that pixel-MSE VAE pretraining through a 128-d bottleneck does not automatically beat supervised random initialization on discriminative classification.
  - The ImageNet-1k `pretrained_resnet18` (`224×224`) optimistic upper reference scored **`96.80%` `TEST` accuracy (`0.9676` macro-F1)** (reported on `TEST` only).
- **Verification:** All `33 / 33` automated `pytest` tests pass cleanly (`10` shared contract/infrastructure + `23` Milestone 1 tests); all `20` experiment JSON run records (`6` VAE + `14` classification), `4` report tables, `15` figures, and SHA-256 checkpoint hashes are tracked cleanly in Git.

---

## 2. Dataset & Split Description

We extracted strictly the 10 assigned Team T01 WordNet folders from ILSVRC-2012 (Russakovsky et al., 2015), capping available training images at `1,300` per class. Every image was converted to `RGB` (handling grayscale `L`/`LA` and `CMYK` modes cleanly) and resized to `64×64` via aspect-ratio-preserving center crop (`PIL.ImageOps.fit`, `BICUBIC` resampling) to avoid aspect distortion.

Splits were generated **once** with `seed = 42` and frozen in `data/splits/*.npy`:
- **`TRAIN` (`11,226`):** 90% of available training images per class; used without labels for VAE training and with labels for 100%-label classifiers.
- **`TRAIN_10%` (`1,122`):** Fixed stratified 10% subset of `TRAIN` reused identically across all 10%-label efficiency runs.
- **`VAL` (`1,247`):** Stratified 10% held out per class; used exclusively for hyperparameter selection, early stopping, VAE model selection, and latent analysis.
- **`TEST` (`500`):** Exact `50` official ILSVRC-2012 validation images per class matched via official ground truth (`LOC_val_solution.csv`); strictly touched **once** after all decisions were fixed.

### Table 1.1 — Team T01 Dataset Statistics & Split Counts (`results/tables/table_1_1_dataset.csv`)

| Label | WordNet ID | Class | TRAIN | TRAIN 10% | VAL | TEST | Total | Rejected |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 0 | `n01871265` | tusker | 1,170 | 117 | 130 | 50 | 1,350 | 0 |
| 1 | `n02058221` | albatross | 1,170 | 117 | 130 | 50 | 1,350 | 0 |
| 2 | `n02109525` | Saint Bernard | 1,170 | 117 | 130 | 50 | 1,350 | 0 |
| 3 | `n02109961` | husky | 1,170 | 117 | 130 | 50 | 1,350 | 0 |
| 4 | `n02486410` | baboon | 1,170 | 117 | 130 | 50 | 1,350 | 0 |
| 5 | `n03485407` | hand-held computer | 931 | 93 | 103 | 50 | 1,084 | 0 |
| 6 | `n03854065` | organ | 1,170 | 117 | 130 | 50 | 1,350 | 0 |
| 7 | `n03956157` | planetarium | 1,143 | 114 | 127 | 50 | 1,320 | 0 |
| 8 | `n03958227` | plastic bag | 962 | 96 | 107 | 50 | 1,119 | 0 |
| 9 | `n13052670` | hen-of-the-woods | 1,170 | 117 | 130 | 50 | 1,350 | 0 |
| **TOTAL** | — | **All 10 classes** | **11,226** | **1,122** | **1,247** | **500** | **12,973** | **0** |

![Dataset Sample Grid](../../results/figures/m1_dataset_sample_grid.png)
![Dataset Split Counts](../../results/figures/m1_dataset_split_counts.png)

---

## 3. Methods, Architectures & Objectives

![Milestone 1 Architecture Diagram](../../results/figures/m1_architecture_diagram.png)

### 3.1 Convolutional Variational Autoencoder (`ConvVAE`)
Implemented from scratch in `src/milestone_1/vae/model.py` (Kingma & Welling, 2014):
- **Encoder (`ConvVAEEncoder`):** 4 stride-2 downsampling stages (`64 → 32 → 16 → 8 → 4`) with channels `[64, 128, 256, 512]`, each combining `Conv2d(4×4, stride=2) + BatchNorm2d + SiLU` followed by a same-resolution `ResidualConvBlock`, flattened (`8,192`-d) into linear heads `fc_mu` and `fc_logvar` (clamped to `[-12, 12]`).
- **Reparameterization:** $z = \mu + \exp(0.5 \cdot \log \sigma^2) \odot \epsilon$, $\epsilon \sim \mathcal{N}(0, I)$ during training; deterministic $z = \mu$ during `eval()` and latent export.
- **Decoder (`ConvVAEDecoder`):** Linear projection `D → 8,192` (`512×4×4`) followed by 4 upsampling stages (`Nearest Upsample ×2 + 3×3 Conv + BatchNorm + SiLU + ResidualConvBlock`, avoiding checkerboard artifacts per Odena et al., 2016) and final `Sigmoid` output in `[0, 1]`.
- **Training Objective ($\beta$-VAE with Linear KL Warm-up):**
  $$\mathcal{L}_{\text{VAE}}(x) = \sum_{i=1}^{3\times 64\times 64} (x_i - \hat{x}_i)^2 + \beta(t) \cdot \left(-\frac{1}{2}\sum_{j=1}^{D} \left(1 + \log \sigma_j^2 - \mu_j^2 - \sigma_j^2\right)\right)$$
  where $\beta(t) = \beta_{\text{target}} \cdot \min(1, t / T_{\text{warmup}})$ (Higgins et al., 2017; Bowman et al., 2016). For fair cross-run comparison, `VAL` negative ELBO is always evaluated at $\beta = 1.0$. Active units follow Burda et al. (2016): $\mathrm{Var}_{x \sim \mathrm{VAL}}(\mu_j(x)) > 0.01$.

### 3.2 Classification Models & Shared Protocol
Implemented in `src/milestone_1/classification/` using Team T01's exact 10-class ordering:
1. **`linear_probe` (`1,290` params):** Single `Linear(128, 10)` on cached deterministic `vae_latent_128` posterior means $\mu$.
2. **`mlp_probe` (`35,594` params):** One hidden layer `Linear(128, 256) → ReLU → Dropout(0.2) → Linear(256, 10)` on frozen $\mu$.
3. **`finetuned_vae_encoder` (`10,078,218` trainable params):** `ConvVAEEncoder` initialized from `vae_latent_128_best.pt` (`fc_logvar` frozen) + `Dropout(0.2) + Linear(128, 10)` trained end-to-end (`lr = 3e-4`, AdamW + cosine decay).
4. **`supervised_baseline` (`10,078,218` trainable params):** Identical `ConvVAEEncoder` + linear head initialized randomly (`lr = 5e-4`, AdamW + cosine decay).
5. **`pretrained_resnet18` (`11,181,642` params):** ImageNet-1k pretrained `ResNet-18` (He et al., 2016), inputs bicubic-resized to `224×224` with ImageNet normalization (`lr = 1e-4`), treated strictly as an optimistic `TEST`-only reference.

### 3.3 Member 4 Milestone 1 Classifier Infrastructure & Contracts
Member 4 established the shared classification interface and resource-measurement contract across `docs/interfaces/classifier_interface.md`, `docs/interfaces/architecture_template.md`, `src/common/data_contracts/contracts.py` (`ClassifierModelContract`, `validate_classifier_logits`), `src/common/metrics/classification_metrics.py` (`benchmark_classifier_inference` with warm-up steps, CUDA synchronization, and reset peak-memory tracking), `tests/common/test_common.py`, and `members/member_4/milestone_1/README.md`, ensuring Milestone 1 baselines and future Milestone 2 models share identical `[B, 3, 64, 64] -> [B, 10]` contracts and timing methodology.

### 3.4 Member 5 Milestone 1 Preparation
Member 5 documented the agreed VAE decoder and downstream generation contract (`docs/interfaces/generation_interface.md`), built the reusable layout-validated visualization helper (`src/milestone_1/evaluation/image_grids.py`), and froze the shared `VAL` comparison manifest (`results/milestone_1/val_comparison_manifest.json`) matching Member 2's exact 10 `VAL` indices and 5 cross-class pairs.

---

## 4. Training & Evaluation Protocol

- **Hardware & Precision:** NVIDIA Tesla T4 GPU (`15 GB` VRAM) with PyTorch FP16 AMP for convolutions while explicitly forcing `float32` for `exp(logvar)`, summed MSE, KL divergence, and cross-entropy losses to eliminate numerical overflow.
- **VAE Budget:** All 6 runs used identical `50`-epoch budgets, `batch_size = 128`, `AdamW(lr=3e-4, weight_decay=1e-4)`, `seed = 42`, and 1-batch overfit sanity verification (`m1_vae_overfit_check.png`).
- **Classifier Budget & Augmentation:** Image classifiers shared identical `TRAIN`-only augmentation (`RandomHorizontalFlip(0.5)` + `RandomCrop(64, padding=4, padding_mode='reflect')`), `max_steps = 3,000` (`batch_size = 128`), `eval_every_steps = 100`, and `VAL` macro-F1 early stopping (`patience = 8`, `min_delta = 5e-4`). Probes used `max_steps = 2,000`, `eval_every_steps = 50`, `patience = 10`.
- **Reproducibility:** Pre-experiment hypotheses were committed to `results/predictions.md` before running Study 1 (VAE) and Study 2 (Classification). Every run produced a machine-readable JSON in `results/runs/` and a SHA-256 entry in `results/checkpoints.csv` pointing to Team Google Drive.

---

## 5. Results & Interpretation

### 5.1 Six Controlled Convolutional VAE Runs (Table 1.2)

| Run Name | Selected | $D$ | $\beta$ | Warm-up | Best Ep | VAL Recon (MSE) | MSE / px | VAL KL | VAL Neg-ELBO ($\beta=1$) | Active Units | Time (s) | Peak GPU (MB) |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vae_default` | | 64 | 1.0 | 10 | 25 | 192.76 | 0.01569 | 60.81 | 253.57 | 64 / 64 | 465.4 | 1288.0 |
| `vae_latent_32` | | 32 | 1.0 | 10 | 18 | 230.06 | 0.01872 | 48.73 | 278.79 | 32 / 32 | 462.0 | 1285.5 |
| **`vae_latent_128`** | **Yes** | **128** | **1.0** | **10** | **30** | **189.87** | **0.01545** | **60.30** | **250.17** | **128 / 128** | **462.9** | **1193.3** |
| `vae_beta_0_5` | | 64 | 0.5 | 10 | 25 | 178.57 | 0.01453 | 87.97 | 266.54 | 64 / 64 | 473.2 | 1171.0 |
| `vae_beta_4_0` | | 64 | 4.0 | 10 | 48 | 254.02 | 0.02067 | 23.29 | 277.31 | 52 / 64 | 466.3 | 1177.0 |
| `vae_no_warmup` | | 64 | 1.0 | 0 | 25 | 194.53 | 0.01583 | 58.09 | 252.63 | 64 / 64 | 482.0 | 1171.8 |

*(Exact values generated directly from `results/runs/vae_*.json` into `results/tables/table_1_2_vae_experiments.csv`.)*

**Comparison with Pre-Experiment Predictions (`results/predictions.md`):**
- **Confirmed:** `vae_latent_32` suffered the worst reconstruction (`230.06`) due to bottleneck capacity; `vae_beta_0_5` achieved the lowest reconstruction error (`178.57`) at the cost of high KL (`87.97`) and worse $\beta=1$ negative ELBO (`266.54`); `vae_beta_4_0` had the lowest KL (`23.29`), blurriest reconstructions (`254.02`), and was the **only** model to exhibit posterior collapse (`52/64` active units).
- **Surprising finding:** Contrary to our prediction that `D=128` might collapse dimensions without beating `D=64`, **`vae_latent_128`** kept **all `128/128` units active** and achieved the lowest `VAL` negative ELBO (`250.17`), likely because `64×64` natural ImageNet scenes contain rich high-frequency variation. Likewise, `vae_no_warmup` (`252.63`, `64/64` active) did not collapse without warm-up, showing that the residual BatchNorm+SiLU architecture resists early collapse under $\beta=1.0$.

![VAE 6-Run Training Curves](../../results/figures/m1_vae_training_curves.png)
![Selected VAE Train vs VAL Curves](../../results/figures/m1_vae_selected_train_val_curves.png)
![Selected VAE VAL Reconstructions](../../results/figures/m1_vae_reconstructions.png)

### 5.2 Latent Space Analysis (`vae_latent_128`, `VAL`)
- **2D Projection (t-SNE) & Overlap (`results/milestone_1/vae_analysis_metadata.json`):** Unsupervised leave-one-out 5-NN accuracy in 128-d $\mu$-space is **`23.74%`**. Closest class centroids confirm our prediction: `Saint Bernard` ↔ `husky` (`L2 = 1.191`), `husky` ↔ `plastic bag` (`1.209`), `albatross` ↔ `husky` (`1.260`), and `tusker` ↔ `baboon` (`1.342`). Most confused 5-NN neighbor pairs are `tusker` ↔ `baboon` (`261` cross-class hits; shared earthy/savannah textures) and `albatross` ↔ `planetarium` (`247` hits; dominant blue/bright sky backgrounds).
- **Active Dimension Traversals & Cross-Class Interpolations:** Traversing top-variance dimensions (`[97, 21, 68, 100, 120, 7]`) smoothly modulates global luminance, background hue, and foreground silhouette rather than isolated semantic labels. Linear interpolations across canonical cross-class `VAL` pairs transition smoothly without abrupt artifacts, confirming a well-regularized continuous manifold.

![Latent t-SNE Projection](../../results/figures/m1_vae_latent_projection.png)
![Latent Traversals](../../results/figures/m1_vae_latent_traversals.png)
![Latent Interpolations](../../results/figures/m1_vae_latent_interpolations.png)

### 5.3 Encoder-Based Classification (Table 1.3)

| Model | Selected (Non-Pretrained) | VAL Top-1 Acc | VAL Macro-F1 | TEST Top-1 Acc | TEST Macro-F1 | Trainable Params | Time (s) | Inf. (ms/img) | Peak GPU (MB) |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `linear_probe` | | 44.35% | 0.4352 | 37.40% | 0.3679 | 1,290 | 4.6 | 0.129 | 17.5 |
| `mlp_probe` | | 50.12% | 0.4959 | 45.80% | 0.4516 | 35,594 | 6.0 | 0.084 | 18.2 |
| `finetuned_vae_encoder` | | 82.60% | 0.8218 | 82.20% | 0.8215 | 10,078,218 | 188.9 | 1.110 | 513.0 |
| **`supervised_baseline`** | **Yes** | **86.05%** | **0.8581** | **86.60%** | **0.8660** | **10,078,218** | **184.3** | **0.199** | **461.9** |
| `pretrained_resnet18` (`224×224`) | *(TEST ref only)* | 97.75% | 0.9773 | 96.80% | 0.9676 | 11,181,642 | 297.6 | 0.697 | 1817.5 |

![Classifier Validation Learning Curves](../../results/figures/m1_classifier_learning_curves.png)
![Best M1 Classifier TEST Confusion Matrix](../../results/figures/m1_best_classifier_test_confusion_matrix.png)
![Most Confused TEST Pair Examples](../../results/figures/m1_most_confused_pair_examples.png)

**Interpretation:**
- `mlp_probe` outperformed `linear_probe` by **+8.40% on `TEST`** (`45.80%` vs `37.40%`), confirming that class boundaries in VAE $\mu$-space are non-linear.
- **`supervised_baseline`** achieved the strongest non-pretrained generalization (`86.60%` `TEST` accuracy, `0.8660` macro-F1), with 9 of 10 classes scoring between `41/50` (`82%`) and `47/50` (`94%`). Only `plastic bag` (`34/50 = 68%`) trailed because transparent/deformable bags take diverse shapes and backgrounds at `64×64`.
- The **most confused `TEST` pair** was **`organ` vs. `plastic bag` (`7` total confusions: `4` organs → plastic bag, `3` plastic bags → organ)**, driven by low-resolution vertical/striped indoor textures and cluttered shelving.

### 5.4 Label-Efficiency Study: 100% vs. 10% Fixed Stratified Subset (Table 1.4)

| Model | 100% VAL Acc | 100% TEST Acc | 10% VAL Acc (3 seeds) | 10% TEST Acc (3 seeds) | 10% TEST Macro-F1 (3 seeds) |
|---|---:|---:|---:|---:|---:|
| `linear_probe` | 44.35% | 37.40% | 35.12% ± 0.29% | 32.53% ± 0.50% | 0.3152 ± 0.0065 |
| `finetuned_vae_encoder` | 82.60% | 82.20% | 61.64% ± 1.02% | 60.07% ± 2.20% | 0.5983 ± 0.0212 |
| `supervised_baseline` | 86.05% | 86.60% | 64.96% ± 0.56% | 63.80% ± 1.93% | 0.6340 ± 0.0186 |

![Label Efficiency 100% vs 10%](../../results/figures/m1_label_efficiency.png)

**Honest Negative Result Analysis:** Contrary to our pre-experiment hypothesis, `supervised_baseline` outperformed `finetuned_vae_encoder` in **both** the 100%-label (`+4.40%` `TEST`) and 10%-label (`+3.73%` `TEST`) regimes. Two technical factors explain this cleanly:
1. **Objective mismatch:** A pixel-MSE VAE encoder allocates capacity to background color, lighting, and low-level texture (as seen in the `albatross` ↔ `planetarium` sky overlap), whereas cross-entropy from random initialization immediately learns foreground class-discriminative filters.
2. **Bottleneck & learning-rate inertia:** Fine-tuning used a slightly lower learning rate (`3e-4` vs. `5e-4`) starting from weights already converged in a generative pixel-reconstruction basin (`fc_mu` constrained to an isotropic Gaussian prior), making it harder to re-organize mid-level filters within `3,000` steps. Conversely, `linear_probe` exhibited the smallest relative accuracy drop (`-4.87%` vs. `-22.80%`) and lowest variance across seeds (`±0.50%`), confirming high stability despite a lower ceiling.

---

## 6. Discussion & Limitations

1. **Resolution & Pixel-MSE Blurriness (`64×64`):** Summed pixel MSE averages over high-frequency textures (fur, wood carvings, translucent plastic folds), explaining both blurred VAE reconstructions and the `plastic bag` / `organ` confusion. Milestone 2's adversarial VAE-GAN directly tests whether a from-scratch discriminator sharpens visual structure and affects probe quality.
2. **Single-Seed 100%-Label Runs:** Following the project compute budget, 100%-label models used one fixed seed (`42`), while 10%-label efficiency runs quantified seed variance across 3 seeds (`42, 123, 456`).
3. **Pretrained Reference Caveat:** `pretrained_resnet18` (`96.80%`) saw ImageNet-1k images during pretraining and uses `224×224` resolution; it is strictly an upper reference and excluded from non-pretrained model selection.
4. **Milestone 1 Completeness & Member Integration:** All five members' Milestone 1 responsibilities—canonical dataset & splits (Member 1), 6-run ConvVAE + latent analysis (Member 2), 5 baseline classifiers + 3-seed 10%-label efficiency study (Member 3), shared classifier interface, architecture template & warm-up inference benchmark (Member 4), and decoder interface, image-grid utilities & fixed `VAL` manifest (Member 5)—are integrated and tested on `main` ahead of Milestone 2.

---

## 7. Team Contribution Report (Generated from Git History)

Generated directly from `git log --no-merges` (full CSV breakdown in [`contribution_summary.csv`](contribution_summary.csv)) using:
```bash
python report/milestone_1/generate_report_assets.py
```

| Contributor | Role | Commits (Co-auth) | Active Days | Code Lines (+/-) | Notebooks (+/-) | Other Files (+/-) | Primary Milestone 1 Files & Ownership |
|---|---|---:|---:|---:|---:|---:|---|
| Mina Magdy Salama | Member 1 | 22 (0) | 5 | +8,277 / -5,184 | +900 / -518 | +19,670 / -4,996 | `src/milestone_1/data/`, `src/common/`, `configs/shared/`, Kaggle AMP/run support, repo integration & M5 M1 prep/docs |
| Remon Hanna | Member 4 | 6 (0) | 2 | +258 / -1 | +0 / -0 | +366 / -1 | `docs/interfaces/{classifier_interface,architecture_template}.md`, `src/common/{data_contracts,metrics}/`, `tests/common/test_common.py`, `members/member_4/milestone_1/README.md` |
| Abanoub Medhat | Member 3 | 2 (+1) | 1 | +4,014 / -3 | +240 / -6 | +15,482 / -2 | `src/milestone_1/classification/`, `configs/milestone_1/`, `notebooks/milestone_1/03_baseline_classification.ipynb`, Tables 1.3–1.4 & figures |
| Belal Nasr | Member 2 | 1 (+1) | 1 | +2,539 / -1 | +262 / -6 | +144 / -2 | `src/milestone_1/{vae,latent_analysis}/`, `configs/milestone_1/vae.yaml`, `notebooks/milestone_1/{01,02}_*.ipynb`, Table 1.2 & VAE figures |
| Member 5 | Member 5 | *(supported via M1 prep)* | — | *(included in integration)* | — | — | `docs/interfaces/generation_interface.md`, `src/milestone_1/evaluation/image_grids.py`, `results/milestone_1/val_comparison_manifest.json` |

![Git Contribution Audit](../../results/figures/m1_git_contributions.png)

---

## 8. AI-Tool Disclosure

In accordance with CSE473 course policy, we disclose the use of AI coding assistants (Antigravity / LLM assistants and GitHub Copilot) during Milestone 1 for boilerplate scaffolding, debugging PyTorch FP16 AMP `float32` loss casting, writing `pytest` unit tests, formatting Markdown/CSV tables, and polishing Matplotlib figure layouts. All experimental runs (ILSVRC-2012 subset construction, 6 controlled VAE GPU trainings, 14 classifier/label-efficiency GPU trainings, and `33 / 33` `pytest` checks) were executed genuinely on Kaggle/local hardware; zero metrics, plots, or run records were fabricated or altered. All team members reviewed and verified the code and results.

---

## 9. References

See [`docs/literature/README.md`](../../docs/literature/README.md) for full bibliographic entries (Russakovsky et al., 2015; Kingma & Welling, 2014; Higgins et al., 2017; Bowman et al., 2016; Burda et al., 2016; Odena et al., 2016; van der Maaten & Hinton, 2008; He et al., 2016; Loshchilov & Hutter, 2019; Elfwing et al., 2018; Paszke et al., 2019; Pedregosa et al., 2011).
