# Member 2 — Milestone 1: Convolutional VAE & Latent Space Analysis

**Owner:** Member 2  
**Branch:** `member2/vae-model`  
**Contract Reference:** `docs/interfaces/README.md` (`VAEModelContract` in `src/common/data_contracts/contracts.py`)  
**Dependency:** Member 1 canonical dataset (`data/processed/images_uint8.npy`, `labels.npy`) and frozen splits (`data/splits/`)

---

## 1. Architecture & Controlled Experiment Design

- **Model (`src/milestone_1/vae/model.py`):** `ConvVAE` built from scratch in PyTorch:
  - **Encoder (`ConvVAEEncoder`):** 4 stride-2 convolutional downsampling stages (`64→32→16→8→4`) with `BatchNorm2d`, `SiLU`, residual refinement blocks, and linear heads `fc_mu`, `fc_logvar` (clamped to `[-12, 12]`).
  - **Reparameterization:** $z = \mu + \exp(0.5 \cdot \text{logvar}) \odot \epsilon$, $\epsilon \sim \mathcal{N}(0, I)$.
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

### 2. Train All Six Controlled VAE Runs (GPU / Colab recommended)
First place Member 1's `images_uint8.npy` and `labels.npy` inside `data/processed/`, then run:
```bash
python -m src.milestone_1.training.vae_trainer --config configs/milestone_1/vae.yaml --all
```
Or run/resume a single configuration:
```bash
python -m src.milestone_1.training.vae_trainer --config configs/milestone_1/vae.yaml --run vae_default
python -m src.milestone_1.training.vae_trainer --config configs/milestone_1/vae.yaml --run vae_default --resume checkpoints/milestone_1/vae/vae_default_last.pt
```

### 3. Generate Table 1.2 & Training Curves from JSON Run Records
```bash
python -m src.milestone_1.vae.compare_runs --config configs/milestone_1/vae.yaml
```

### 4. Standalone Checkpoint Evaluation (VAL or TEST)
```bash
python -m src.milestone_1.vae.evaluate --checkpoint checkpoints/milestone_1/vae/vae_default_best.pt --split val
```

### 5. Run VAL Latent Space Analysis & Figures
```bash
python -m src.milestone_1.latent_analysis.analyze --checkpoint checkpoints/milestone_1/vae/vae_default_best.pt
```

---

## 3. Handoff Contracts (Member 2 → Member 3 & Member 5)

```python
from src.milestone_1.vae.evaluate import load_vae_from_checkpoint

vae, payload = load_vae_from_checkpoint("checkpoints/milestone_1/vae/<selected>_best.pt")
mu, logvar = vae.encode(x)      # x: [B, 3, 64, 64] float32 in [0, 1] -> mu: [B, latent_dim]
recon = vae.decode(mu)          # recon: [B, 3, 64, 64] float32 in [0, 1]
recon_s, mu, logvar = vae(x)    # full forward pass
```

- **For Member 3 (Classification & Label-Efficiency):** Use `vae.encoder` (`ConvVAEEncoder`) for frozen linear/MLP probes on `mu` (`[B, latent_dim]`) and end-to-end fine-tuning.
- **For Member 5 (Milestone 2 Generation & VAE-GAN):** Use `vae.encoder`, `vae.decoder`, `vae.latent_dim`, and reuse the exact canonical VAL indices stored in `results/milestone_1/vae_analysis_metadata.json` for reconstruction and interpolation comparisons.

---

## 4. Acceptance Checklist
- [x] `ConvVAE` implements `VAEModelContract` (`encode`, `decode`, `forward`).
- [x] Six controlled configurations defined in `configs/milestone_1/vae.yaml`.
- [x] Pre-experiment predictions recorded in `results/predictions.md`.
- [x] Resumable checkpointing, SHA-256 registry (`results/checkpoints.csv`), and JSON run records (`results/runs/`) implemented.
- [x] Standalone evaluation (`src.milestone_1.vae.evaluate`), comparison table/curves (`src.milestone_1.vae.compare_runs`), and VAL latent analysis (`src.milestone_1.latent_analysis.analyze`) implemented.
- [ ] Run the 6 VAE experiments on GPU with `data/processed/images_uint8.npy` and commit resulting `results/runs/*.json`, Table 1.2, figures, and `results/checkpoints.csv`.
