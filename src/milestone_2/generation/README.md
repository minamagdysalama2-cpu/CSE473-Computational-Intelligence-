# Step 3 — Image Generation with the Milestone 1 Decoder (`src/milestone_2/generation`)

Generates new `64x64` RGB images from the Milestone 1 `ConvVAE` decoder without retraining (Slides 20–27):

- Standard normal prior `z ~ N(0, I)` vs. full-covariance / regularized `FittedLatentGaussian` (`N(mu, Sigma)`) fitted once on unaugmented `TRAIN` posterior means.
- Class-conditional sampling (`ClassConditionalLatentGaussian`) fitted separately on `train` (100% labels) and `train_10pct` (10% labels, zero leakage).
- Quantitative evaluation: Inception-v3 pool3 FID & KID against `TRAIN` (strictly evaluation-only, 5,000 samples default), classifier agreement with the best Step 1–2 classifier, and nearest-`TRAIN` Copy Check (`run_copy_check` + `save_copy_check_grid`).
