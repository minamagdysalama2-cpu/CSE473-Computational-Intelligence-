# Milestone 2 From-Scratch VAE-GAN Module (`src/milestone_2/vae_gan/`)

**Owner:** Mina Magdy Salama Ibrahim (`2200208`, Member 4 — Image Generation, VAE-GAN & Complete Augmentation Study)

## Contents

- `model.py`: `ConvDiscriminator` (~2.76M weights: 4x `4x4` stride-2 convs `3->64->128->256->512` + `LeakyReLU(0.2)`, `Linear(8192, 1)`, trained strictly from scratch with zero pretrained weights) and `VAEGAN` wrapping Milestone 1 `ConvVAE`.
- `losses.py`: Explicit discriminator logistic loss with one-sided label smoothing & optional R1 gradient penalty, internal from-scratch discriminator intermediate feature matching, and decoupled `decoder_only_adv` generator routing.
- `train.py`: Alternating training loop monitoring discriminator dominance (`P(real)`, `P(fake)`), mode-collapse inter-sample diversity, periodic FID during training, checkpoint SHA-256 registry, and JSON run-record logging for both stable and unstable/failed runs.
- `compare.py`: Discards discriminator and compares M1 `ConvVAE` vs M2 `VAE-GAN` on identical fixed `VAL` reconstructions and cross-class interpolations (`results/milestone_1/val_comparison_manifest.json`), full-`VAL` per-pixel MSE in `[0, 1]`, frozen **linear-probe comparison**, Copy Check, FID, KID, Classifier Agreement, and exports the exact Section 4 table (`table_2_3_generation_vaegan_results.csv`).
