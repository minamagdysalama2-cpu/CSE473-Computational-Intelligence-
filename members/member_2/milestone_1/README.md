# Member 2 — Milestone 1: Convolutional VAE & Latent Space Analysis

**Owner:** Member 2 (Belal — `belalnasr57@gmail.com`)  
**Contributors:** Architecture, controlled experiment design, trainer, evaluation, and latent analysis by Member 2 (Belal); FP16 AMP speedup & Kaggle GPU run support by Member 1.  
**Status:** Complete (all 6 controlled GPU runs, latent analysis, Member 3 latent export, and tests verified)  
**Contract Reference:** `docs/interfaces/README.md` (`VAEModelContract` in `src/common/data_contracts/contracts.py`)  
**Dependency:** Member 1 canonical dataset (`data/processed/images_uint8.npy`, `labels.npy`) and frozen splits (`data/splits/`)

---

## 1. Selected Milestone 1 VAE Handoff Package

- **Selected Model:** **`vae_latent_128`** (`D = 128`, `β = 1.0`, `10`-epoch linear KL warm-up, best epoch `30`, `50`-epoch budget, Tesla T4 GPU with FP16 AMP + `float32` loss/KL)
- **Selection Criterion (VAL only):** Lowest VAL negative ELBO computed at `β = 1` (`250.17`) with no posterior collapse (`128 / 128` active latent units, `Var(mu_j) > 0.01`).
- **Google Drive Storage (Checkpoints + Member 3 Latents):** https://drive.google.com/drive/folders/1UxM5bn-9xufDwX1Wd9kO7zzIqnw70eQT?usp=sharing
- **Selected Checkpoint:** `vae_latent_128_best.pt`
  - **SHA-256:** `df4cfa35bc85bda66e9b383c284aec73706b02636c4b6af61b89611d461d8347`
- **Exported Deterministic Latents (`mu`, `float32`, `D = 128`) in Drive (`data/processed/vae_latents/latents_manifest.json`):**
  - `train_latents.npz` (`11,226 × 128`) | `train_10pct_latents.npz` (`1,122 × 128`) | `val_latents.npz` (`1,247 × 128`) | `test_latents.npz` (`500 × 128`)
- **Shared VAL Indices & Interpolation Pairs for Milestone 2 VAE-GAN:** `results/milestone_1/vae_analysis_metadata.json`

---

## 2. Table 1.2 — Six Controlled VAE Runs (`results/tables/table_1_2_vae_experiments.csv`)

All runs trained from scratch on unlabelled `TRAIN` (`11,226` images), `50` epochs, `batch_size = 128`, `AdamW(lr=3e-4, weight_decay=1e-4)`, `seed = 42`, Tesla T4 GPU (FP16 AMP, `float32` loss/KL):

| Run Name | Selected | $D$ | $\beta$ | Warm-up | Best Ep | VAL Recon (MSE) | MSE / px | VAL KL | VAL Neg-ELBO ($\beta=1$) | Active Units | Time (s) | Peak GPU (MB) |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vae_default` | | 64 | 1.0 | 10 | 25 | 192.76 | 0.01569 | 60.81 | 253.57 | 64 / 64 | 465.4 | 1288.0 |
| `vae_latent_32` | | 32 | 1.0 | 10 | 18 | 230.06 | 0.01872 | 48.73 | 278.79 | 32 / 32 | 462.0 | 1285.5 |
| **`vae_latent_128`** | **Yes** | **128** | **1.0** | **10** | **30** | **189.87** | **0.01545** | **60.30** | **250.17** | **128 / 128** | **462.9** | **1193.3** |
| `vae_beta_0_5` | | 64 | 0.5 | 10 | 25 | 178.57 | 0.01453 | 87.97 | 266.54 | 64 / 64 | 473.2 | 1171.0 |
| `vae_beta_4_0` | | 64 | 4.0 | 10 | 48 | 254.02 | 0.02067 | 23.29 | 277.31 | 52 / 64 | 466.3 | 1177.0 |
| `vae_no_warmup` | | 64 | 1.0 | 0 | 25 | 194.53 | 0.01583 | 58.09 | 252.63 | 64 / 64 | 482.0 | 1171.8 |

### Key Latent-Space Findings (VAL, `vae_latent_128`)
- **Posterior collapse observation:** Only `vae_beta_4_0` showed partial collapse (`52/64` active units, 12 collapsed) due to 4× KL weight; all `β ≤ 1` runs kept 100% active units.
- **Closest latent class centroids:** `Saint Bernard` ↔ `husky` (`L2 = 1.191`), `husky` ↔ `plastic bag` (`1.209`), `albatross` ↔ `husky` (`1.260`), `tusker` ↔ `baboon` (`1.342`).
- **Top LOO 5-NN confused pairs (`23.74%` unsupervised VAL 5-NN accuracy):** `tusker` ↔ `baboon` (`261` hits, shared natural/savannah backgrounds), `albatross` ↔ `planetarium` (`247` hits, open sky backgrounds).
- **Saved Figures (`results/figures/`):** `m1_vae_overfit_check.png`, `m1_vae_training_curves.png`, `m1_vae_selected_train_val_curves.png`, `m1_vae_reconstructions.png`, `m1_vae_latent_projection.png`, `m1_vae_latent_traversals.png`, `m1_vae_latent_interpolations.png`.

---

## 3. Handoff Usage (Member 2 → Member 3 & Member 5)

```python
import numpy as np
from src.milestone_1.vae.evaluate import load_vae_from_checkpoint

# Option A: Load selected VAE encoder/decoder directly (D = 128)
vae, payload = load_vae_from_checkpoint("checkpoints/milestone_1/vae/vae_latent_128_best.pt")
mu, logvar = vae.encode(x)      # x: [B, 3, 64, 64] float32 in [0, 1] -> mu: [B, 128]
recon = vae.decode(mu)          # recon: [B, 3, 64, 64] float32 in [0, 1]

# Option B: Load cached deterministic posterior means (mu) for frozen probes
train_latents = np.load("data/processed/vae_latents/train_latents.npz")
X_train_mu, y_train, canon_idx = train_latents["mu"], train_latents["labels"], train_latents["canonical_indices"]
```

- **Why posterior mean `mu` (not sampled `z`):** `mu` is deterministic and noise-free for cached probe features and fair comparisons across linear/MLP probes.

---

## 4. Acceptance Checklist
- [x] `ConvVAE` implements `VAEModelContract` (`encode`, `decode`, `forward`) with deterministic `z = mu` eval mode.
- [x] Six controlled configurations defined in `configs/milestone_1/vae.yaml` and executed on Tesla T4 GPU.
- [x] Pre-experiment predictions recorded in `results/predictions.md`.
- [x] All 6 JSON run records (`results/runs/vae_*.json`), Table 1.2 (`results/tables/table_1_2_vae_experiments.csv`), and all 7 figures committed.
- [x] All 6 `*_best.pt` checkpoints and 4 `*_latents.npz` files uploaded to Team Google Drive with SHA-256 hashes recorded in `results/checkpoints.csv` and `data/processed/vae_latents/latents_manifest.json`.
- [x] All automated unit/integration tests pass (`pytest -q` → `19 passed`).
