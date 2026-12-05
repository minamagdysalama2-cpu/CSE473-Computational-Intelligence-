# Advanced classifiers

`models.py` contains the Milestone 2 classifiers implemented from scratch for Team T01 images.

## ResidualCNN

- Input: float32 images shaped `[B, 3, 64, 64]` in `[0, 1]`.
- Default stem: 3x3 convolution with stride 1, preserving the 64x64 resolution.
- Default residual stages: channels `[32, 64, 128, 256]`, with `[2, 2, 2, 2]` blocks.
- Downsampling: the first block in each stage after the first uses stride 2.
- Head: global average pooling followed by a linear layer with ten logits.
- Initialization: random Kaiming initialization; no pretrained weights are loaded.

## EfficientCNN

- MobileNetV2-style inverted residual blocks with depthwise 3x3 convolutions and linear pointwise projections.
- The stem preserves the 64x64 input resolution; later stages downsample with stride 2.
- `width_multiplier` scales channel counts; default is 1.0.
- Global average pooling and a dropout-plus-linear ten-logit head.
- Random Kaiming initialization; no pretrained weights are loaded.
- Based on Sandler et al., “MobileNetV2: Inverted Residuals and Linear Bottlenecks,” CVPR 2018, https://arxiv.org/abs/1801.04381.

## SmallViT

- Input: float32 images shaped `[B, 3, 64, 64]` in `[0, 1]`.
- Patch size 8 gives 64 image tokens, plus a learned class token and positional embeddings.
- Default encoder: six pre-normalized Transformer blocks, embedding dimension 192, and three attention heads.
- Head: final LayerNorm and a linear ten-logit classifier using the class token.
- Random initialization; no pretrained weights are loaded.
- Based on Dosovitskiy et al., “An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale,” ICLR 2021, https://arxiv.org/abs/2010.11929.

All models expose `model_config()` for reproducible reconstruction. Run shape and gradient checks with:

```powershell
python -m pytest tests/milestone_2/test_advanced_classifiers.py -q
```
