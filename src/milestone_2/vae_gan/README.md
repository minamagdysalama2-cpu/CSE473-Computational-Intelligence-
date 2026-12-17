# Step 4 — Autoencoder + From-Scratch Discriminator / VAE-GAN (`src/milestone_2/vae_gan`)

Implements Slides 28–34:

1. `ConvDiscriminator` (~2.76M weights): four `4x4` stride-2 convolutions with `LeakyReLU(0.2)` (`64 -> 32 -> 16 -> 8 -> 4`, channels `64 -> 128 -> 256 -> 512`), flatten `8192 -> 1` logit, trained purely from scratch without any pretrained perceptual loss / LPIPS.
2. `train_vae_gan`: alternating Discriminator (`D`) and Encoder/Generator (`G`) updates, one-sided label smoothing, from-scratch discriminator feature matching, instability / dominance / collapse logging.
3. `compare_vae_and_vaegan`: discards the discriminator after training and compares Milestone 1 `ConvVAE` vs. `VAEGAN` on identical `VAL` reconstructions from `results/milestone_1/val_comparison_manifest.json`, 5,000-image FID & KID, class-conditional grids, classifier agreement, and exports synthetic training bundles for Step 5.
