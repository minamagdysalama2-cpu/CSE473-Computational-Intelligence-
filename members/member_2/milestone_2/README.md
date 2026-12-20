# Member 2 — Milestone 2 Complete Workflow (Slides Steps 1–5)

**Owner:** Member 2 (Team T01)  
**Plan Reference:** `Milestone 2 Slides - Autoencoder.pdf` (Steps 1–5)

## Implemented Modules & Files

1. **Step 1 — Advanced Classifiers (`src/milestone_2/advanced_classifiers/`)**
   - `models.py`: From-scratch `ResidualCNN` (~2.80M params), `EfficientCNN` (MBConv inverted residuals, ~0.90M params), and `SmallViT` (`8x8` patch tokens, 6 pre-LN encoder layers, ~2.13M params).
   - `train.py`: Reuses Milestone 1 shared augmentation, step budget (`3000` steps), `VAL` macro-F1 early stopping, trial budget validation (`<= 4` trials/model), and inference latency benchmarking.
   - `analysis.py`: Selects the winner strictly on `VAL` macro-F1, exports `results/milestone_2/tables/table_2_1_classifiers.csv`, freezes `configs/milestone_2/selected_classifier.yaml`, and plots `m2_classifier_curves.png`.

2. **Step 2 — Five-Optimizer Study & Manual AdamW (`src/milestone_2/optimizer_study/`)**
   - `manual_adamw.py`: Pure PyTorch tensor implementation `ManualAdamW` (decoupled weight decay + bias-corrected first/second moments) with `verify_manual_adamw_against_torch()` verifying numerical equivalence against `torch.optim.AdamW`.
   - `study.py`: Runs `sgd` (Nesterov 0.9), `rmsprop`, `adam`, `nadam`, and `adamw` across 3 log-spaced LRs each (15 runs), runs 3-seed replication `[42, 123, 456]` on the winning setting, logs `steps_to_90pct_best_val_acc`, plots LR sensitivity + training curves, writes `table_2_2_optimizers.csv`, and evaluates the selected checkpoint **once** on `TEST`.

3. **Step 3 — M1 VAE Decoder Generation (`src/milestone_2/generation/`)**
   - `sampler.py`: Reuses Milestone 1 `ConvVAE` (`load_vae_from_checkpoint`) without retraining; encodes unaugmented `TRAIN` once; fits full/regularized `FittedLatentGaussian` (`N(mu, Sigma)` via Cholesky) and per-class `ClassConditionalLatentGaussian` (strictly separating `train_100pct` and `train_10pct`).
   - `metrics.py`: Evaluation-only `InceptionFeatureExtractor` (pool3 2048-d) for FID & KID against `TRAIN` (never inside training loss), classifier agreement, and nearest-`TRAIN` **Copy Check** (`run_copy_check`, `save_copy_check_grid`).
   - `run_generation.py`: End-to-end CLI generating 64 `N(0, I)` vs. 64 `N(mu, Sigma)` grids, class-conditional grids, 5,000-image FID/KID, copy check, and exporting synthetic bundles.

4. **Step 4 — Autoencoder + From-Scratch Discriminator / VAE-GAN (`src/milestone_2/vae_gan/`)**
   - `model.py`: `ConvDiscriminator` (~2.76M params: four `4x4` stride-2 conv layers + `LeakyReLU(0.2)`, `64->128->256->512`, `Linear(8192, 1)`) + `VAEGAN`.
   - `losses.py`: Non-saturating adversarial BCE with one-sided label smoothing and from-scratch discriminator feature matching (zero pretrained perceptual/LPIPS losses).
   - `train.py` & `compare.py`: Alternating `D` and `G` updates with stability/collapse monitoring, then discards `D` to compare M1 VAE vs. M2 VAE-GAN on identical `VAL` reconstructions from `results/milestone_1/val_comparison_manifest.json`, 5,000-image FID/KID, and classifier agreement.

5. **Step 5 — Synthetic Augmentation at 10% Labels (`src/milestone_2/synthetic_augmentation/`)**
   - Reuses Member 1's `dataset.py` (`create_augmented_train_dataloader`) unchanged; `experiment.py` compares `ratio = 0.0` vs. `ratio = 1.0` on fixed `train_10pct` across seeds `[42, 123, 456]`, reporting mean +/- std on `VAL` and one-time `TEST` evaluation.

## Run Order (Colab / GPU)

```bash
# Step 1: Train 3 advanced classifiers & select best on VAL macro-F1
python -m src.milestone_2.advanced_classifiers.train --config configs/milestone_2/advanced_classifiers.yaml
python -m src.milestone_2.advanced_classifiers.analysis --runs results/runs/m2_residual_cnn_seed42.json results/runs/m2_efficient_cnn_seed42.json results/runs/m2_small_vit_seed42.json

# Step 2: Run 5-optimizer sweep (15 runs + 3 seeds) + TEST evaluation
python -m src.milestone_2.optimizer_study.study --config configs/milestone_2/optimizer_study.yaml --selected-classifier configs/milestone_2/selected_classifier.yaml --evaluate-test

# Step 3: Generate from M1 ConvVAE decoder + FID/KID + Copy Check
python -m src.milestone_2.generation.run_generation --config configs/milestone_2/generation.yaml --classifier-checkpoint <BEST_CLF_CKPT>

# Step 4: Train VAE-GAN & compare against M1 VAE
python -m src.milestone_2.vae_gan.train --config configs/milestone_2/vae_gan.yaml --init-vae checkpoints/milestone_1/vae/vae_latent_128_best.pt
python -m src.milestone_2.vae_gan.compare --vae-checkpoint checkpoints/milestone_1/vae/vae_latent_128_best.pt --vaegan-checkpoint checkpoints/milestone_2/vae_gan/m2_vae_gan_best.pt --classifier-checkpoint <BEST_CLF_CKPT>

# Step 5: Evaluate ratio 0 vs 1 at 10% labels across 3 seeds
python -m src.milestone_2.synthetic_augmentation.experiment --selected-classifier configs/milestone_2/selected_classifier.yaml --synthetic-dir data/processed/generated/m2_vaegan_conditional_10pct --evaluate-test
```

To run the two additional EfficientCNN seeds (123 and 456) on Colab, use `notebooks/milestone_2/10_efficient_cnn_seed_runs_colab.ipynb` and upload the provided `Remon_milstone2.bundle` when prompted. Add a Colab secret named `DRIVE_FOLDER_URL` containing the shared data folder link. It copies canonical data from Drive, requires a CUDA runtime, and saves each run record and checkpoint back to Drive.
