# Advanced classifiers

`models.py` contains the Milestone 2 classifiers. The first implemented architecture is
`ResidualCNN`, a from-scratch residual convolutional network for Team T01 images.

## ResidualCNN

- Input: float32 images shaped `[B, 3, 64, 64]` in `[0, 1]`.
- Default stem: 3x3 convolution with stride 1, preserving the 64x64 resolution.
- Default residual stages: channels `[32, 64, 128, 256]`, with `[2, 2, 2, 2]` blocks.
- Downsampling: the first block in each stage after the first uses stride 2.
- Head: global average pooling followed by a linear layer with ten logits.
- Initialization: random Kaiming initialization; no pretrained weights are loaded.

`ResidualCNN.model_config()` returns the settings needed to recreate the architecture.
Run its shape and gradient checks with:

```powershell
python -m pytest tests/milestone_2/test_advanced_classifiers.py -q
```

Efficient CNN and Vision Transformer architectures will be added in their respective
implementation steps.
