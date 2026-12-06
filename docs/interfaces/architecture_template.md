# Team T01 — Architecture Description Template

**Owner:** Member 4 (Advanced classifiers and optimizers)
**Applies to:** Milestone 1 and Milestone 2 classifier descriptions
**Required input:** 64 x 64 RGB images
**Required output:** ten logits for the fixed Team T01 label order

Use this template for every classifier architecture. The description must match
the implemented forward path, tensor shapes, and parameter configuration rather
than providing a generic diagram or an image from a paper.

## Model Identity

- Model name:
- Model family:
- Implementation path:
- Configuration path:
- Random initialization policy:
- Pretrained weights used: `No`
- Research reference:

## Shared Tensor Contract

- Input shape: `[B, 3, 64, 64]`
- Input dtype: `torch.float32`
- Input range: `[0.0, 1.0]`
- Output shape: `[B, 10]`
- Output meaning: unnormalized logits in fixed class-index order

Use `validate_classifier_logits()` before reporting a forward-pass result.

## Architecture Diagram

```text
[B, 3, 64, 64]
    -> stem
    -> stage/block 1: [B, C1, H1, W1]
    -> stage/block 2: [B, C2, H2, W2]
    -> stage/block 3: [B, C3, H3, W3]
    -> global pooling or token aggregation
    -> linear head: [B, 10]
```

Replace the placeholder stages with the real module names and tensor shapes.
For a Transformer, include patch size, patch grid, class token, positional
embedding, encoder blocks, and final aggregation.

## Stem

- Purpose:
- Kernel size:
- Stride:
- Padding:
- Normalization:
- Activation:
- Output shape:

## Major Blocks

For each stage or block family, record:

| Item | Description |
|---|---|
| Stage name | |
| Input shape | `[B, C_in, H, W]` or `[B, N_tokens, D]` |
| Output shape | `[B, C_out, H_out, W_out]` or `[B, N_tokens, D]` |
| Number of repeats | |
| Stride/downsampling | |
| Width or embedding dimension | |
| Attention heads, if applicable | |
| Normalization | |
| Activation | |
| Residual or skip connection | |

## Classification Head

- Aggregation: global average pooling, class token, or another verified method
- Feature dimension before the head:
- Dropout:
- Linear layer:
- Output shape: `[B, 10]`

## Configuration

List constructor fields that can be changed without editing the forward path:

```yaml
model_name: ""
model_type: ""
num_classes: 10
in_channels: 3
image_size: 64
```

Add architecture-specific fields and state their valid ranges.

## Initialization

- Weight initialization method:
- Bias initialization method:
- LayerNorm or BatchNorm initialization, if applicable:
- Random seed source:
- Pretrained checkpoint: none
- Strict loading or reconstruction requirements:

## Parameter and Compute Report

| Metric | Value | Units |
|---|---:|---|
| Total parameters | | count |
| Trainable parameters | | count |
| Warm-up batch size | | images |
| Inference time per batch | | seconds |
| Inference time per image | | milliseconds/image |
| Training time | | seconds |
| Peak GPU memory | | MiB |

Keep hardware name and torch/cuda versions beside these values.
Run inference more than once and report only measurements that use warm-up,
CUDA synchronization, and cleared peak-memory state.

## Validation Evidence

Before a model is accepted, include:

- batch-size 1 output test;
- batch-size 4 output test;
- logits shape `[B,10]`;
- finite logits;
- backward pass with non-zero gradients;
- wrong-shape input rejection;
- invalid configuration rejection;
- parameter count;
- model configuration reproducibility.

## Acceptance Checklist

- [ ] Input, output, and intermediate shapes match the code.
- [ ] Fixed class order is preserved.
- [ ] No pretrained or downloaded weights are loaded.
- [ ] Every constructor field is documented.
- [ ] Parameter count and compute measurements are labelled.
- [ ] Reproduction steps use the same data split and configuration.
