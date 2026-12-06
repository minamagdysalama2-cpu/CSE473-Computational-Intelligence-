# Team T01 — Classifier Interface Contract

**Owner:** Member 4 (Advanced classifiers and optimizers)
**Applies to:** Members 3–5 across Milestone 1 and Milestone 2
**Framework:** PyTorch

## 1. Shared Class and Split Contract

Every classifier must load the fixed ten-class mapping from
`configs/shared/classes.json` and preserve label indices `0..9`.
The split files under `data/splits/` are frozen once and loaded in every
experiment:

- `train`: fit model parameters and fitted preprocessing.
- `train_10pct`: label-efficiency studies only.
- `val`: model selection, hyperparameter decisions, and early stopping.
- `test`: final evaluation only after model selection is fixed.

TEST must never be used to choose an architecture, optimizer, learning rate,
augmentation, checkpoint, or decision threshold.

## 2. Image and Label Inputs

Image storage and loader conventions are:

- Canonical storage: `uint8` NHWC `[N, 64, 64, 3]` RGB.
- Loader output: `float32` NCHW `[B, 3, 64, 64]`.
- Loader value range: `[0.0, 1.0]`.
- Labels: `int64` tensor shaped `[B]`, with values in `[0, 9]`.

The shared loader validates these shapes and dtypes. Augmentation is allowed
only for `train` and `train_10pct`; VAL and TEST loaders must remain
unaugmented.

## 3. Forward Interface

Every image classifier must implement:

```python
def forward(self, x: torch.Tensor) -> torch.Tensor:
    ...
```

For input shaped `[B, 3, 64, 64]`, the output must be unnormalized logits
shaped `[B, 10]`. Logits must use a floating-point dtype and contain only finite
values.

The runtime contract is represented by `ClassifierModelContract` and
`validate_classifier_logits()` in
`src/common/data_contracts/contracts.py`.

```python
validate_classifier_logits(logits, batch_size=batch_size, num_classes=10)
```

Implementations must not assume a fixed batch size. Shapes and gradients must
work for small batches such as one or four images.

## 4. Shared Training Protocol

Milestone 1 and Milestone 2 image classifiers reuse the following protocol:

- fixed seed policy;
- batch size agreed before the experiment;
- one shared augmentation policy;
- maximum 3000 training steps unless a model-specific configuration declares
  a lower Milestone 1 study budget;
- evaluation every 100 steps for the default Milestone 2 protocol;
- early stopping based on **VAL macro-F1**;
- checkpoint selection based on the same VAL macro-F1 rule;
- no TEST access during training or model selection.

Every run record must retain model configuration, seed, split paths, optimizer,
learning-rate schedule, step budget, hardware, runtime, final VAL metrics,
checkpoint path, and checkpoint SHA-256.

## 5. Evaluation Interface

Use `evaluate_classifier_on_loader()` from
`src/common/metrics/classification_metrics.py` for consistent evaluation.
The minimum report fields are:

- top-1 accuracy;
- macro-F1 over all ten fixed classes;
- cross-entropy loss;
- parameter count;
- training time;
- peak GPU memory;
- inference time per image;
- confusion matrix.

Milestone 2 advanced classifiers are compared on VAL macro-F1. Accuracy,
parameter count, and compute cost are reported alongside the selection metric.

## 6. Checkpoint Handoff

Classifier checkpoints must contain or expose:

- model state;
- constructor/model configuration;
- optimizer and scheduler state;
- seed and global step;
- VAL metrics used for the best checkpoint;
- full run configuration;
- checkpoint SHA-256 in the experiment registry.
