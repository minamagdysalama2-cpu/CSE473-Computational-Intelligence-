# Member 2 — Milestone 1: Convolutional VAE & Latent Space Analysis

**Owner:** Member 2  
**Branch:** `member2/vae-model`  
**Contract Reference:** `docs/interfaces/README.md` (`VAEModelContract` in `src/common/data_contracts/contracts.py`)  
**Dependency:** Member 1 canonical dataset (`data/processed/images_uint8.npy`, `labels.npy`) and frozen splits (`data/splits/`)

---

## 1. Architecture & Controlled Experiment Design

- **Model (`src/milestone_1/vae/model.py`):** `ConvVAE` built from scratch in PyTorch:
  - **Encoder (`ConvVAEEncoder`):** 4 stride-2 convolutional downsampling stages (`64→32→16→8→4`) with `BatchNorm2d`, `SiLU`, residual refinement blocks, and linear heads `fc_mu`, `fc_logvar` (clamped to `[-12, 12]`).
  - **Reparameterization:** $z = \mu + \exp(0.5 \cdot \text{logvar}) \odot \epsilon$, $\epsilon \sim \mathcal{N}(0, I)$ during training; deterministic $z = \mu$ in `eval()` mode or when `deterministic=True` for repeatable VAL reconstructions and metrics.
  - **Decoder (`ConvVAEDecoder`):** Linear projection to `512 × 4 × 4` followed by 4 nearest-neighbor upsampling + `3×3` conv stages (`4→8→16→32→64`) with residual blocks and final `Sigmoid()` mapping outputs strictly to `[0, 1]`.
- **Loss & Metrics (`src/milestone_1/vae/losses.py`, `src/common/metrics/vae_metrics.py`):**
  - Reconstruction loss: per-image summed MSE over `(3, 64, 64)`, averaged over the batch (`recon_mse_per_pixel` also logged).
  - KL divergence: $-\frac{1}{2}\sum_j (1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2)$.
  - Training objective: $\mathcal{L} = \text{Recon} + \beta_{\text{eff}} \cdot \text{KL}$ with optional linear KL warm-up.
  - **VAL selection metric:** Negative ELBO at $\beta = 1$ ($\text{Recon} + \text{KL}$) subject to non-collapsed active units ($\text{Var}_{x \in \text{VAL}}(\mu_u(x)) > 0.01$).

### Six Controlled Experiments (`configs/milestone_1/vae.yaml`)
All runs share `epochs: 50`, `batch_size: 128`, `AdamW(lr=3e-4, weight_decay=1e-4)`, `seed: 42`, and unlabelled `TRAIN`:

| Run Name | Latent Dim | $\beta$ | KL Warm-up Epochs | Purpose |
|---|---:|---:|---:|---|
| `vae_default` | 64 | 1.0 | 10 | Default justified configuration |
| `vae_latent_32` | 32 | 1.0 | 10 | Alternative latent size (tighter bottleneck) |
| `vae_latent_128` | 128 | 1.0 | 10 | Alternative latent size (wider bottleneck) |
| `vae_beta_0_5` | 64 | 0.5 | 10 | Alternative $\beta$ (reconstruction-focused) |
| `vae_beta_4_0` | 64 | 4.0 | 10 | Alternative $\beta$ ($\beta$-VAE regularization) |
| `vae_no_warmup` | 64 | 1.0 | 0 | KL warm-up comparison vs `vae_default` |

---

## 2. One-Command CLIs

### 1. Run Automated Unit & Integration Tests
```bash
pytest -q
```

### 2. One-Batch Overfit Sanity Check
```bash
python -m src.milestone_1.vae.overfit_check --batch-size 8 --steps 200
```

### 3. Train All Six Controlled VAE Runs (GPU / Colab recommended)
First place Member 1's `images_uint8.npy` and `labels.npy` inside `data/processed/`, then run:
```bash
python -m src.milestone_1.vae.train --config configs/milestone_1/vae.yaml --all
```
Or run/resume a single configuration (resuming accumulates `training_time_sec` and preserves peak GPU memory & checkpoint SHA-256):
```bash
python -m src.milestone_1.vae.train --config configs/milestone_1/vae.yaml --run vae_default
python -m src.milestone_1.vae.train --config configs/milestone_1/vae.yaml --run vae_default --resume checkpoints/milestone_1/vae/vae_default_last.pt
```

### 4. Generate Table 1.2 (With Selected VAE Marked) & Training Curves
```bash
python -m src.milestone_1.vae.compare_runs --config configs/milestone_1/vae.yaml
```

### 5. Standalone Checkpoint Evaluation (VAL or TEST)
```bash
python -m src.milestone_1.vae.evaluate --checkpoint checkpoints/milestone_1/vae/<selected>_best.pt --split val
```

### 6. Export Deterministic Latent Features (`mu`) for Member 3
```bash
python -m src.milestone_1.vae.encode --checkpoint checkpoints/milestone_1/vae/<selected>_best.pt
```

### 7. Run VAL Latent Space Analysis & Figures
```bash
python -m src.milestone_1.latent_analysis.analyze --checkpoint checkpoints/milestone_1/vae/<selected>_best.pt
```

---

## 3. Handoff Contracts (Member 2 → Member 3 & Member 5)

```python
import numpy as np
from src.milestone_1.vae.evaluate import load_vae_from_checkpoint

# Option A: Load frozen encoder directly
vae, payload = load_vae_from_checkpoint("checkpoints/milestone_1/vae/<selected>_best.pt")
mu, logvar = vae.encode(x)      # x: [B, 3, 64, 64] float32 in [0, 1] -> mu: [B, latent_dim]
recon = vae.decode(mu)          # recon: [B, 3, 64, 64] float32 in [0, 1]

# Option B: Load cached deterministic posterior means exported by encode.py
train_latents = np.load("data/processed/vae_latents/train_latents.npz")
X_train_mu, y_train, canon_idx = train_latents["mu"], train_latents["labels"], train_latents["canonical_indices"]
```

- **Why posterior mean `mu` (not sampled `z`):** `mu` is deterministic and noise-free for cached probe features and fair comparisons across linear/MLP probes.
- **For Member 3 (Classification & Label-Efficiency):** Use `vae.encoder` (`ConvVAEEncoder`) or exported `*_latents.npz` for frozen probes, and fine-tune `vae.encoder` end-to-end.
- **For Member 5 (Milestone 2 Generation & VAE-GAN):** Reuse `vae.encoder`, `vae.decoder`, `vae.latent_dim`, and the exact canonical VAL indices in `results/milestone_1/vae_analysis_metadata.json` for reconstruction and interpolation comparisons.

---

## 4. Acceptance Checklist
- [x] `ConvVAE` implements `VAEModelContract` (`encode`, `decode`, `forward`) with deterministic `z = mu` eval mode.
- [x] Six controlled configurations defined in `configs/milestone_1/vae.yaml`.
- [x] Pre-experiment predictions recorded in `results/predictions.md`.
- [x] Resumable checkpointing (cumulative time & SHA-256 registry), JSON run records (`results/runs/`), one-batch overfit check (`overfit_check.py`), and latent exporter (`encode.py`) implemented.
- [x] Standalone evaluation (`evaluate.py`), Table 1.2 with `selected` marker & TRAIN/VAL curves (`compare_runs.py`), and VAL latent analysis (`analyze.py`) implemented.
- [ ] Execute the 6 VAE runs on GPU with `data/processed/images_uint8.npy`, upload the selected checkpoint to Google Drive, and commit `results/runs/*.json`, Table 1.2, figures, `vae_analysis_metadata.json`, and `results/checkpoints.csv`.
