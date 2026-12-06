# Member 4 — Milestone 1 Infrastructure and Handoff

Member 4 supports the shared Milestone 1 classifier pipeline. Member 3 owns the
baseline classification implementation and baseline result selection; Member 4
does not replace or rerun that baseline implementation under a separate label
order or data split.

## Shared Interface

The agreed classifier interface is documented in
`docs/interfaces/classifier_interface.md`.

The fixed contract is:

- storage images: `uint8` NHWC `[N, 64, 64, 3]`;
- loader input: `float32` NCHW `[B, 3, 64, 64]` in `[0, 1]`;
- labels: `int64` shaped `[B]` with values in `0..9`;
- classifier output: logits shaped `[B, 10]`;
- augmentation only for `train` and `train_10pct`;
- model selection and early stopping on VAL;
- TEST reserved for final evaluation after selection is fixed.

Runtime validation is implemented in
`src/common/data_contracts/contracts.py`:

- `ClassifierModelContract`
- `validate_loader_batch()`
- `validate_classifier_logits()`

The interface unit checks are in `tests/common/test_common.py`.

## Architecture Documentation

Use `docs/interfaces/architecture_template.md` for every classifier
architecture. It records:

- input and output tensor shapes;
- stem and major stages;
- output head;
- configurable constructor fields;
- random initialization policy;
- parameter count;
- warm-up and inference measurement fields;
- acceptance evidence.

It must describe the actual forward implementation, not an unrelated generic
paper diagram.

## Resource and Inference Measurement

The shared parameter counter and evaluation helper remain in
`src/common/metrics/classification_metrics.py`.

`benchmark_classifier_inference()` additionally provides:

- warm-up inference steps;
- CUDA synchronization before and after measured calls;
- reset and readback of peak CUDA memory;
- repeated batch timing;
- mean and standard-deviation inference time per image;
- AMP state;
- hardware-independent parameter counts;
- restoration of the model's prior `train`/`eval` mode.

CPU execution reports peak GPU memory as `0.0` MiB.

## Tiny Training Compatibility Check

Member 4's shared training evidence includes a small forward, loss, backward,
and optimizer-step test using a batch of four 64x64 RGB images.

This check verifies:

- `[B,3,64,64]` float32 input;
- `[B,10]` finite logits;
- cross-entropy loss;
- non-empty gradients;
- compatibility with the common AdamW-style training step.

It does not replace Member 3's baseline training, validation, or TEST
evaluation.

## Test Commands

Run the Milestone 1 shared contract and benchmark checks with:

```powershell
python -m pytest tests/common/test_common.py -q
```

Run the Member 3 baseline-classification suite where applicable with:

```powershell
python -m pytest tests/milestone_1/test_classification.py -q
```

The baseline reproduction and review notebook is:

- `notebooks/milestone_1/03_baseline_classification.ipynb`

Member 4 should compare and support that baseline without recreating it under
different split indices or label mappings.

## Review Handoff

Before a PR is opened or merged, record:

- branch and commit hash;
- test command and pass count;
- hardware used;
- torch and CUDA versions;
- benchmark warm-up and measured-step counts;
- whether inference ran on CPU or GPU;
- validation performed with Member 3;
- confirmation that datasets, generated images, and checkpoints are outside Git.

No TEST decision or baseline metric may be changed by Member 4 infrastructure
deliverables.
