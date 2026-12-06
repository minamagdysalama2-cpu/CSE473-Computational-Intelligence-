# Team T01 — Learning ImageNet Representations with VAEs and GANs

**Course:** CSE473 Computational Intelligence  
**Institution:** Ain Shams University — Faculty of Engineering  
**Term:** Fall 2026  
**Team:** T01

This repository contains the code, experiment configurations, tests, run records, figures, and reports for the Team T01 project.

The project learns image representations from an assigned ten-class ImageNet subset using a convolutional Variational Autoencoder (VAE), uses the learned representation for classification, compares advanced classifiers and optimizers, generates images, extends the VAE into a VAE-GAN, and tests generated images as additional training data.

> **Important dataset rule:** All five members work with the same ten classes and the same TRAIN / VAL / TEST splits. Classes are not divided among members. The `members/` folders describe technical ownership and workflow; they do not assign a different class subset to each person.

---

## 1. Repository Structure

The project is separated into two milestones. Shared infrastructure remains in `src/common/` and `configs/shared/` so both milestones use the same data definitions and experiment rules.

- `src/milestone_1/` — Dataset preparation, VAE, latent analysis, and encoder-based classification.
- `src/milestone_2/` — Advanced classifiers, optimizer study, generation, VAE-GAN, and synthetic-data experiments.
- `src/common/` — Shared utilities used by both milestones.
- `members/member_1/` through `members/member_5/` — Each member's Milestone 1 and Milestone 2 work instructions, responsibilities, dependencies, and handoffs.
- `configs/` — Shared, Milestone 1, and Milestone 2 configuration files.
- `tests/` — Tests grouped by common code and milestone.
- `notebooks/` — Exploration, audits, plots, and result review. Reusable code belongs in `src/`, not only in notebooks.
- `results/` — JSON run records, predictions, checkpoint hashes, tables, and figures.
- `report/` — The two milestone reports and final contribution evidence.

See `PROJECT_FILE_CLASSIFICATION.txt` for the complete folder tree, file purposes, and member ownership.

---

## 2. Team T01 Class Mapping

Use this exact label order in every model output, dataset, table, plot, and confusion matrix.

| Label | WordNet ID | Class |
|---:|---|---|
| 0 | `n01871265` | tusker |
| 1 | `n02058221` | albatross |
| 2 | `n02109525` | Saint Bernard |
| 3 | `n02109961` | husky |
| 4 | `n02486410` | baboon |
| 5 | `n03485407` | hand-held computer |
| 6 | `n03854065` | organ |
| 7 | `n03956157` | planetarium |
| 8 | `n03958227` | plastic bag |
| 9 | `n13052670` | hen-of-the-woods |

The machine-readable mapping is stored in:

`configs/shared/classes.json`

Import this mapping in the dataset, model, generation, and evaluation code. Do not recreate label orders independently inside individual model files or notebooks.

---

## 3. Milestone Overview

### Milestone 1 — Encoder and Classification

**Objective:** Build a reproducible dataset, train a convolutional VAE, analyze its latent space, and use its encoder for classification.

#### 3.1 Dataset Preparation

- Use only the ten assigned WordNet folders.
- Use no more than 1,300 available training images per class.
- Convert images to RGB and resize/crop them to 64×64 pixels.
- Handle grayscale and CMYK images.
- Choose and document the resize/crop method.
- Select the 50 official ILSVRC-2012 validation images per class for the project's TEST split, using official ground truth.
- Hold out 10% of each class's training images for VAL; use the remaining images for TRAIN.
- Save split indices and one compact image array that can be loaded into memory in Google Colab.

#### 3.2 Variational Autoencoder

Implement a convolutional VAE from scratch.

The VAE must include:

- An encoder that outputs `mu` and `logvar`.
- The reparameterization trick.
- A decoder that maps latent samples back to 64×64 RGB images.
- A reconstruction loss plus beta-weighted KL divergence.

Run the six controlled configurations with the same epoch budget:

- One justified default configuration.
- Two alternative latent sizes.
- Two alternative beta values, with beta = 1 included among the three beta settings.
- The required KL warm-up comparison.

For every run, report on VAL:

- Reconstruction error.
- KL divergence.
- Negative ELBO calculated with beta = 1.
- Number of active latent units.
- Training time.
- Peak GPU memory.

Choose the final VAE using a stated VAL selection criterion. Use that selected VAE for the remaining project experiments.

#### 3.3 Latent Space Analysis

Perform the following analyses using VAL images:

- Project latent means into two dimensions using t-SNE or UMAP, with points colored by class.
- Traverse selected active latent dimensions and show how each dimension changes the decoded image.
- Interpolate in latent space between images belonging to different classes.
- Identify overlapping classes in latent space and explain the observations using examples.

#### 3.4 Classification with the VAE Encoder

Implement and compare:

1. **Linear probe:** Train a linear classifier on the frozen encoder's latent means.
2. **MLP probe:** Train a one-hidden-layer MLP on the frozen encoder's latent means.
3. **Fine-tuned encoder:** Initialize from the selected VAE encoder, attach a classification head, and train end to end.
4. **Supervised baseline:** Train the same encoder architecture from random initialization using labels only.
5. **Pretrained reference:** Fine-tune an ImageNet-1k-pretrained network, such as ResNet-18. State the input size used.

The pretrained reference has already seen ImageNet training and validation images during pretraining. Treat it as an optimistic upper reference and compare it with the other models on TEST only.

#### 3.5 Label-Efficiency Study

- Use a fixed, stratified 10% subset of TRAIN labels.
- Use exactly the same labelled subset for the linear probe, fine-tuned encoder, and supervised baseline.
- Train the VAE using all TRAIN images without labels.
- Keep all VAL labels available.
- Repeat each required 10%-label run with three seeds.
- Report mean and standard deviation.

#### 3.6 Milestone 1 Deliverables

Required tables:

- Dataset statistics and split counts.
- Six VAE experiment comparisons.
- Classification model comparisons.
- Label-efficiency comparisons.

Required figures:

- Preprocessed image examples from all ten classes.
- VAE reconstruction and KL training curves.
- VAE reconstructions for VAL images.
- Latent projection.
- Latent traversals.
- Latent interpolations.
- TEST confusion matrix of the best non-pretrained classifier.

---

### Milestone 2 — Classifiers, Generation, and GANs

**Objective:** Compare advanced classifiers and optimizers, generate images, develop a VAE-GAN, and evaluate generated images as additional training data.

The original dataset and TRAIN / VAL / TEST splits from Milestone 1 must remain unchanged.

#### 3.7 Advanced Classifiers

Train three classifier families from random initialization:

1. Residual convolutional network, such as a ResNet or ConvNeXt variant.
2. Efficient convolutional network, such as EfficientNet or MobileNet.
3. Small Vision Transformer adapted to 64×64 images.

Requirements:

- No pretrained weights.
- Use the same augmentation policy, maximum training-step budget, and VAL early-stopping rule.
- At most eight hyperparameter trials per model.
- Explain each architecture and include a diagram.
- Select the best model using VAL macro-F1.

#### 3.8 Optimizer Study

Study the following five optimizers on the selected advanced classifier:

- SGD with Nesterov momentum.
- RMSprop.
- Adam.
- AdamW.
- NAdam.

For every optimizer:

- Test five learning rates on a logarithmic scale.
- At the best learning rate, test two alternative values of the specified key setting.
- This gives seven runs per optimizer.
- Repeat the selected configuration using three seeds.
- Keep the architecture, augmentation, batch size, learning-rate schedule, and training-step budget fixed.

Implement one optimizer update rule manually and compare it with the corresponding library implementation on a small deterministic problem.

Report:

- VAL accuracy and macro-F1.
- Mean and standard deviation over three seeds.
- Steps needed to reach 90% of the best VAL accuracy.
- Learning-rate sensitivity.
- Training time.

Evaluate the best classifier from the optimizer study once on TEST after selection is complete.

#### 3.9 Image Generation with the VAE Decoder

Generate images using the selected VAE decoder.

Required work:

- Generate at least 64 unconditional samples from the standard normal prior.
- Generate class-conditional samples for all ten classes.
- Choose either a conditional VAE or a class-specific latent distribution fitted to latent means.
- Explain and justify the chosen method.
- Evaluate generation quality using FID and KID against TRAIN.
- Generate 10,000 images per model for the FID/KID comparison.
- Use the same metric implementation and preprocessing throughout.
- Classify class-conditional samples using the best classifier from the optimizer study and report classifier agreement.

#### 3.10 VAE-GAN

Extend the VAE by adding a discriminator trained from scratch.

Requirements:

- Train the encoder, decoder, and discriminator together.
- State every loss term and its weight.
- Do not use pretrained networks inside the VAE-GAN training loss.
- Document training stability measures and every failure encountered.
- Monitor issues such as mode collapse and a discriminator overpowering the generator.

Compare the VAE and VAE-GAN in terms of:

- Reconstructions.
- Unconditional samples.
- Class-conditional samples.
- FID and KID.
- Linear-probe accuracy of the encoders.

Use the same VAL reconstruction images and interpolation pairs for both models.

#### 3.11 Generated Images as Training Data

Use VAE-GAN class-conditional images as additional TRAIN data.

Required generated-image ratios:

- 0 generated images per labelled real image.
- 0.25 generated images per labelled real image.
- 0.5 generated images per labelled real image.
- 1 generated image per labelled real image.

Test both:

- 10% of the TRAIN labels.
- 100% of the TRAIN labels.

Train both:

1. The best classifier from the optimizer study.
2. The fine-tuned VAE encoder.

Important rules:

- Keep generated samples balanced across classes.
- Keep VAL and TEST unchanged and real-only.
- At 10% labels, anything requiring class labels during generation must use only the fixed labelled 10% TRAIN subset.
- Reuse earlier ratio-0 runs when they use the exact same configuration.
- At 100% labels, compare augmented runs with the mean of the three seed runs of the best optimizer setting.
- Report honestly whether synthetic data helps, hurts, or makes no meaningful difference.

#### 3.12 Milestone 2 Deliverables

Required tables:

- Advanced classifier comparisons.
- Optimizer comparisons.
- Generation quality comparisons.
- VAE versus VAE-GAN representation comparisons.
- Synthetic-data augmentation comparisons.
- Model training and inference cost comparisons.

Required figures:

- Training and validation curves of the three advanced classifiers.
- VAL accuracy versus learning rate for each optimizer.
- Training curves of the best optimizer settings.
- Unconditional and class-conditional sample grids.
- VAE and VAE-GAN reconstruction comparisons.
- VAE and VAE-GAN interpolation comparisons.
- Generator, discriminator, and reconstruction loss curves.
- FID during VAE-GAN training.
- Accuracy versus synthetic-data ratio.
- Failure examples such as collapsed or off-class samples.

---

## 4. Execution Order and Dependencies

Follow this dependency order. Some documentation, tests, and visualization utilities can be prepared in parallel, but model experiments depend on the agreed dataset and interfaces.

| Phase | Main Work | Primary Owner(s) | Dependency |
|---|---|---|---|
| 0 | Repository, framework, interfaces, environment | All | Project preparation |
| 1 | Dataset builder, preprocessing, fixed splits, loader | Member 1; all validate | Before model training |
| 2 | VAE implementation, six runs, latent analysis | Member 2; Member 1 supports | Dataset completion |
| 3 | Probes, fine-tuning, supervised baseline, reference, label efficiency | Member 3; Members 2 and 4 support | Selected VAE |
| 4 | Residual CNN, efficient CNN, ViT | Member 4; Member 3 supports evaluation | Shared training protocol |
| 5 | Five-optimizer study and manual optimizer verification | Member 4 | Selected advanced classifier |
| 6 | VAE generation, FID/KID, VAE-GAN | Members 2 and 5; Member 1 supports data | Selected VAE |
| 7 | Synthetic-data ratios and classifier evaluation | Members 3 and 5; Member 4 supplies classifier | Generator and classifier handoffs |
| 8 | Tables, figures, report, contribution audit, oral preparation | All | Completion of experiments |

### Required Handoffs

- **Member 1 → Everyone:** Processed array, labels, fixed split indices, fixed 10%-label indices, class map, preprocessing manifest, and loader interface.
- **Member 2 → Member 3:** Selected VAE encoder, checkpoint, latent-mean output shape, and preprocessing assumptions.
- **Member 2 → Member 5:** VAE encoder/decoder, selected checkpoint, latent dimension, and generation interface.
- **Member 3 → Member 4:** Shared training/evaluation protocol and metric interface.
- **Member 4 → Member 3:** Selected advanced classifier and optimizer configuration/checkpoint.
- **Member 5 → Member 3:** Generated class-conditional images, labels, ratio metadata, generator checkpoint, and seed.

The member-specific folders contain more detailed responsibilities, dependencies, implementation steps, and acceptance checks.

---

## 5. Software and Environment Setup

Read `SOFTWARE_REQUIREMENTS.txt` before installing anything.

**Agreed Team T01 Framework & Verified Stack:**
- **Deep Learning Framework:** **PyTorch** (all modules, models, dataloaders, and tests strictly PyTorch-only)
- **Local Development / Test Environment (Verified):** Python `3.13.5`, PyTorch `2.15.0+cpu`, TorchVision `0.29.2+cpu`, NumPy `2.5.5`, scikit-learn `1.9.1`, Matplotlib `3.11.2`, pytest `9.2.0` (full snapshot in [`environment-lock.txt`](environment-lock.txt))
- **GPU Training Environment (Verified):** Kaggle / Google Colab NVIDIA **Tesla T4** (`15 GB` VRAM, CUDA FP16 AMP with `float32` loss/KL accumulation); exact per-run versions and hardware are also logged in every `results/runs/*.json` record.

### Recommended Setup

1. Install Git and create the team's private GitHub repository.
2. Use Google Colab with a GPU runtime, or another documented GPU environment.
3. Create a Python virtual environment for local development, if working locally.
4. Install the matching PyTorch and torchvision builds for the available CPU/CUDA environment.
5. Install the base dependencies:

   ```bash
   pip install -r requirements.txt
   ```

6. Install optional analysis tools only if the team uses them:

   ```bash
   pip install -r requirements-optional.txt
   ```

7. Record actual package versions and hardware in every run record. Once the environment is verified, export a lock snapshot:

   ```bash
   pip freeze > environment-lock.txt
   ```

Do not assume that CUDA is installed just because a GPU is present. The PyTorch build, NVIDIA driver, and available CUDA runtime must be compatible. Use the official PyTorch installation selector when choosing the installation command.

---

## 6. Data Access and Storage

Every member must accept the ImageNet terms of access. The source may be ImageNet, the permitted Kaggle mirror, or the Hugging Face `ILSVRC/imagenet-1k` dataset named in the course brief.

- Extract only the ten assigned WordNet folders.
- Do not download or unpack the entire 140–170 GB archive just for this project.
- Never redistribute ImageNet images.
- Never commit raw images, processed arrays, generated images, or model checkpoints to GitHub.
- Keep raw/processed data and checkpoints on permitted dataset storage, Google Drive, or other shared cloud storage.
- Build the compact 64×64 array and copy it to the Colab runtime before training.
- Load the processed array into memory; do not repeatedly read thousands of individual images from Drive.
- Keep the real TRAIN / VAL / TEST definitions fixed across both milestones.

`data/README.md` explains local storage locations. Actual data files are intentionally absent from this repository.

Small CSV/JSON split-index files and metadata manifests may be committed so every member uses identical dataset definitions. The image arrays themselves must remain outside GitHub.

Suggested local environment variables or private config entries may point to the data and checkpoint folders. Do not commit personal machine paths or access tokens.

---

## 7. Split Discipline and Evaluation Rules

- **TRAIN:** Fit model parameters and any fitted preprocessing.
- **VAL:** Select architectures, hyperparameters, checkpoints, early stopping, and generation settings.
- **TEST:** Final evaluation only, after decisions are fixed. Do not use TEST to choose or tune anything.
- The official ILSVRC-2012 validation images are called the project's TEST split in this assignment. Do not confuse that with the project's internal VAL split.
- The VAE is trained on all TRAIN images without labels.
- The fixed 10%-label subset is drawn once with a fixed seed and reused where required.
- For every classifier, keep augmentation, maximum training-step budget, and VAL early-stopping rule consistent.
- At most eight hyperparameter trials per classifier model at 100% labels, where the brief specifies that limit.
- Report all trials, including unsuccessful ones.

---

## 8. Experiment Records and Checkpoints

Every run, including failed or abandoned runs, must have a JSON file in:

`results/runs/`

Each run record must contain at least:

- Member/owner.
- Git commit hash.
- Experiment name and milestone.
- Configuration and seed.
- GPU/hardware.
- Training time.
- Peak GPU memory.
- Final metrics.
- Run status and notes for failures.

Use `results/run_record_template.json` as the starting schema.

Before each major study, add the predicted result, reasoning, and author to:

`results/predictions.md`

This is an expectation record, not a place to write predictions after the experiment has finished.

Save resumable checkpoints outside GitHub. A training checkpoint should include:

- Model weights.
- Optimizer state.
- Learning-rate scheduler state, if used.
- Epoch and global step.
- Configuration and seed.
- Random-number generator states when practical.

List checkpoint file names, cloud locations, and SHA-256 hashes in:

`results/checkpoints.csv`

Provide an evaluation script that can load a listed checkpoint and evaluate it on VAL or TEST.

---

## 9. Coding and GitHub Collaboration

- Use one private GitHub repository.
- Add all five members and the teaching team as collaborators, following the course instructions.
- Each member commits regularly from their own GitHub account.
- Use a consistent author name/email for each member.
- Use descriptive commit messages, for example:

  ```text
  feat(vae): add reparameterization module
  ```

- Work on focused branches, open pull requests, review changes, and merge using **Create a merge commit**.
- Do not force-push.
- Do not delete a branch before its pull request is merged.
- Each member should review the interfaces they depend on.
- A task is not complete merely because code was uploaded. It must run, pass tests, have documented inputs/outputs, and integrate with dependent modules.

### Suggested Branch Names

```text
member-1/dataset-builder
member-2/vae-model
member-3/classification-pipeline
member-4/advanced-classifiers
member-5/vae-gan
```

The course requires final tags:

```text
m1-final
m2-final
```

---

## 10. Testing and Completion Criteria

Before merging a module:

1. Document its objective, inputs, outputs, and dependencies.
2. Implement the module in the correct `src/` milestone folder.
3. Add tests under the corresponding `tests/` folder.
4. Run a smoke test on a small batch.
5. Check tensor shapes, value ranges, label mapping, and edge cases.
6. Save expected plots/metrics and a run JSON when it is an experiment.
7. Ask another member to review the interface.
8. Merge only after the tests pass.

Run tests from the repository root:

```bash
pytest -q
```

Use notebooks for exploration and visualization. Move reusable functions into `src/` so they can be tested and imported by other members.

---

## 11. Reports and Submission Outputs

Each milestone report is a PDF and should include:

- One-page summary.
- Dataset and split description.
- Methods and architecture diagrams.
- Training/evaluation protocol.
- Results with interpretation.
- Discussion and limitations.
- Contribution report.
- AI-tool disclosure.

Generate report tables from JSON run records instead of manually typing metric values.

Generate the contribution table and weekly-commit chart from Git history, and include the command or script used.

Report negative results and failures honestly. Every member should be able to explain and modify the project code and discuss the experiments during the oral assessment.

---

## 12. Where to Start

1. Confirm the five actual names and map them to Member 1–5 based on skills and availability.
2. Agree on PyTorch or TensorFlow. This repository is currently arranged for PyTorch.
3. Create the private GitHub repository and add collaborators.
4. Commit the README, requirements, `.gitignore`, configurations, and directory scaffold.
5. Every member reads their own:
   - `members/member_N/milestone_1/README.md`
   - `members/member_N/milestone_2/README.md`
6. Start dataset-source access and preprocessing research.
7. Do not begin VAE or classifier training until the dataset, labels, splits, and loader have passed their acceptance tests.

**Use `PROJECT_FILE_CLASSIFICATION.txt` as the directory and ownership reference.**
