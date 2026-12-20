# Step 1 — Advanced Classifiers (`src/milestone_2/advanced_classifiers`)

Implements the three from-scratch `64x64` RGB 10-class classifier families defined in Milestone 2 Slides (Steps 1 & 2):

1. `ResidualCNN` (~2.80M parameters): 3x3 stem -> 32 channels, 4 residual stages of 2 blocks (`32 -> 64 -> 128 -> 256`), global average pooling + linear 10-class head.
2. `EfficientCNN` (~0.90M parameters): MobileNetV2-style MBConv inverted residual blocks (`1x1 expand + BN + ReLU6 -> 3x3 depthwise + BN + ReLU6 -> 1x1 linear project + BN` with residual skip when stride=1 & channels match), global average pooling + dropout + linear 10-class head.
3. `SmallViT` (~2.13M parameters): `8x8` patch embedding (`64` tokens, `embed_dim=192`) + learnable class token & positional embeddings + `6` pre-norm Transformer encoder layers (`num_heads=3`) + LayerNorm + linear 10-class head.

All models conform to `ClassifierModelContract` (`[B, 3, 64, 64]` float32 `[0, 1]` -> `[B, 10]` logits), use zero pretrained weights, enforce `<= 4` trials per classifier (`max_hyperparameter_trials`), and select solely by `VAL` macro-F1.
