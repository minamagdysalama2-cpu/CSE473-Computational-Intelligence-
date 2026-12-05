"""From-scratch advanced classifier architectures for Milestone 2."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
from torch import nn

from src.common.data_contracts.contracts import NUM_CHANNELS, NUM_CLASSES


class ResidualBlock(nn.Module):
    """Two-convolution residual block with a projection shortcut when dimensions change."""

    def __init__(self, in_channels: int, out_channels: int, *, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        x = self.activation(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.activation(x + residual)


class ResidualCNN(nn.Module):
    """ResNet-style classifier for 64x64 RGB images, initialized from scratch.

    The stem preserves the input resolution. Later residual stages downsample with stride 2,
    followed by global average pooling and a linear ten-class head.
    """

    def __init__(
        self,
        *,
        num_classes: int = NUM_CLASSES,
        in_channels: int = NUM_CHANNELS,
        stem_channels: int = 32,
        stage_channels: Sequence[int] = (32, 64, 128, 256),
        blocks_per_stage: Sequence[int] = (2, 2, 2, 2),
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.stem_channels = int(stem_channels)
        self.stage_channels = tuple(int(channels) for channels in stage_channels)
        self.blocks_per_stage = tuple(int(blocks) for blocks in blocks_per_stage)

        if self.num_classes <= 1:
            raise ValueError(f"num_classes must be greater than 1, got {self.num_classes}.")
        if self.in_channels <= 0 or self.stem_channels <= 0:
            raise ValueError("in_channels and stem_channels must be positive.")
        if not self.stage_channels:
            raise ValueError("stage_channels must contain at least one stage.")
        if len(self.stage_channels) != len(self.blocks_per_stage):
            raise ValueError(
                "stage_channels and blocks_per_stage must have the same number of entries."
            )
        if any(channels <= 0 for channels in self.stage_channels):
            raise ValueError("All stage_channels values must be positive.")
        if any(blocks <= 0 for blocks in self.blocks_per_stage):
            raise ValueError("All blocks_per_stage values must be positive.")

        self.stem = nn.Sequential(
            nn.Conv2d(
                self.in_channels,
                self.stem_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(self.stem_channels),
            nn.ReLU(inplace=True),
        )

        stages: list[nn.Module] = []
        current_channels = self.stem_channels
        for stage_index, (out_channels, num_blocks_in_stage) in enumerate(
            zip(self.stage_channels, self.blocks_per_stage)
        ):
            stride = 1 if stage_index == 0 else 2
            blocks: list[nn.Module] = [
                ResidualBlock(current_channels, out_channels, stride=stride)
            ]
            blocks.extend(
                ResidualBlock(out_channels, out_channels)
                for _ in range(num_blocks_in_stage - 1)
            )
            stages.append(nn.Sequential(*blocks))
            current_channels = out_channels

        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(current_channels, self.num_classes)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = self.pool(x)
        return self.classifier(torch.flatten(x, start_dim=1))

    def model_config(self) -> dict[str, Any]:
        """Return the constructor settings needed to recreate this architecture."""
        return {
            "model_type": "residual_cnn",
            "num_classes": self.num_classes,
            "in_channels": self.in_channels,
            "stem_channels": self.stem_channels,
            "stage_channels": list(self.stage_channels),
            "blocks_per_stage": list(self.blocks_per_stage),
        }


def _make_divisible(value: float, divisor: int = 8) -> int:
    rounded = max(divisor, int(value + divisor / 2) // divisor * divisor)
    if rounded < 0.9 * value:
        rounded += divisor
    return rounded


class _ConvBNReLU(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        stride: int = 1,
        groups: int = 1,
        activation: bool = True,
    ) -> None:
        padding = (kernel_size - 1) // 2
        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if activation:
            layers.append(nn.ReLU6(inplace=True))
        super().__init__(*layers)


class _InvertedResidual(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        stride: int,
        expansion_ratio: int,
    ) -> None:
        super().__init__()
        hidden_channels = in_channels * expansion_ratio
        layers: list[nn.Module] = []
        if expansion_ratio != 1:
            layers.append(
                _ConvBNReLU(
                    in_channels,
                    hidden_channels,
                    kernel_size=1,
                )
            )
        layers.append(
            _ConvBNReLU(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                stride=stride,
                groups=hidden_channels,
            )
        )
        layers.append(
            _ConvBNReLU(
                hidden_channels,
                out_channels,
                kernel_size=1,
                activation=False,
            )
        )
        self.block = nn.Sequential(*layers)
        self.use_residual = stride == 1 and in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.block(x)
        return x + output if self.use_residual else output


class EfficientCNN(nn.Module):
    """MobileNetV2-style classifier using inverted residuals and depthwise convolutions.

    This compact variant preserves the 64x64 input resolution in its stem and is initialized
    from scratch. Width can be scaled with ``width_multiplier`` for controlled experiments.
    """

    _STAGE_SETTINGS = (
        (1, 16, 1, 1),
        (6, 24, 2, 2),
        (6, 32, 3, 2),
        (6, 64, 4, 2),
        (6, 96, 3, 1),
    )

    def __init__(
        self,
        *,
        num_classes: int = NUM_CLASSES,
        in_channels: int = NUM_CHANNELS,
        width_multiplier: float = 1.0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.width_multiplier = float(width_multiplier)
        self.dropout_p = float(dropout)

        if self.num_classes <= 1:
            raise ValueError(f"num_classes must be greater than 1, got {self.num_classes}.")
        if self.in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {self.in_channels}.")
        if not math.isfinite(self.width_multiplier) or self.width_multiplier <= 0.0:
            raise ValueError(
                f"width_multiplier must be finite and positive, got {self.width_multiplier}."
            )
        if not math.isfinite(self.dropout_p) or not 0.0 <= self.dropout_p < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout_p}.")

        stem_channels = _make_divisible(32 * self.width_multiplier)
        self.stem = _ConvBNReLU(
            self.in_channels,
            stem_channels,
            kernel_size=3,
        )

        blocks: list[nn.Module] = []
        current_channels = stem_channels
        for expansion_ratio, base_channels, repeats, first_stride in self._STAGE_SETTINGS:
            out_channels = _make_divisible(base_channels * self.width_multiplier)
            for block_index in range(repeats):
                stride = first_stride if block_index == 0 else 1
                blocks.append(
                    _InvertedResidual(
                        current_channels,
                        out_channels,
                        stride=stride,
                        expansion_ratio=expansion_ratio,
                    )
                )
                current_channels = out_channels

        head_channels = _make_divisible(128 * self.width_multiplier)
        self.features = nn.Sequential(*blocks)
        self.head = _ConvBNReLU(current_channels, head_channels, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout_p),
            nn.Linear(head_channels, self.num_classes),
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.head(x)
        x = self.pool(x)
        return self.classifier(torch.flatten(x, start_dim=1))

    def model_config(self) -> dict[str, Any]:
        """Return the constructor settings needed to recreate this architecture."""
        return {
            "model_type": "efficient_cnn",
            "family": "mobilenetv2_style",
            "num_classes": self.num_classes,
            "in_channels": self.in_channels,
            "width_multiplier": self.width_multiplier,
            "dropout": self.dropout_p,
        }


class _TransformerEncoderBlock(nn.Module):
    def __init__(
        self,
        *,
        embed_dim: int,
        num_heads: int,
        mlp_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.norm1(x)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            need_weights=False,
        )
        x = x + self.attention_dropout(attended)
        return x + self.mlp(self.norm2(x))


class SmallViT(nn.Module):
    """Small Vision Transformer for fixed-size 64x64 Team T01 images.

    Images are embedded as non-overlapping patches, prepended with a learned class token,
    and processed by pre-normalized Transformer encoder blocks.
    """

    def __init__(
        self,
        *,
        image_size: int = 64,
        patch_size: int = 8,
        num_classes: int = NUM_CLASSES,
        in_channels: int = NUM_CHANNELS,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.dropout_p = float(dropout)

        if self.image_size <= 0 or self.patch_size <= 0:
            raise ValueError("image_size and patch_size must be positive.")
        if self.image_size % self.patch_size != 0:
            raise ValueError(
                f"image_size ({self.image_size}) must be divisible by patch_size "
                f"({self.patch_size})."
            )
        if self.num_classes <= 1 or self.in_channels <= 0:
            raise ValueError("num_classes must exceed 1 and in_channels must be positive.")
        if self.embed_dim <= 0 or self.depth <= 0 or self.num_heads <= 0:
            raise ValueError("embed_dim, depth, and num_heads must be positive.")
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by num_heads "
                f"({self.num_heads})."
            )
        if not math.isfinite(self.mlp_ratio) or self.mlp_ratio <= 0.0:
            raise ValueError(f"mlp_ratio must be finite and positive, got {self.mlp_ratio}.")
        if int(self.embed_dim * self.mlp_ratio) <= 0:
            raise ValueError("mlp_ratio produces an empty Transformer MLP dimension.")
        if not math.isfinite(self.dropout_p) or not 0.0 <= self.dropout_p < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout_p}.")

        patches_per_side = self.image_size // self.patch_size
        self.num_patches = patches_per_side * patches_per_side
        self.patch_embedding = nn.Conv2d(
            self.in_channels,
            self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        self.class_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.position_embedding = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, self.embed_dim)
        )
        self.embedding_dropout = nn.Dropout(self.dropout_p)
        mlp_dim = int(self.embed_dim * self.mlp_ratio)
        self.blocks = nn.Sequential(
            *(
                _TransformerEncoderBlock(
                    embed_dim=self.embed_dim,
                    num_heads=self.num_heads,
                    mlp_dim=mlp_dim,
                    dropout=self.dropout_p,
                )
                for _ in range(self.depth)
            )
        )
        self.norm = nn.LayerNorm(self.embed_dim)
        self.classifier = nn.Linear(self.embed_dim, self.num_classes)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        nn.init.trunc_normal_(self.class_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expected_shape = (self.in_channels, self.image_size, self.image_size)
        if x.ndim != 4 or tuple(x.shape[1:]) != expected_shape:
            raise ValueError(
                f"Expected input shape [B, {expected_shape[0]}, {expected_shape[1]}, "
                f"{expected_shape[2]}], got {tuple(x.shape)}."
            )
        patches = self.patch_embedding(x).flatten(start_dim=2).transpose(1, 2)
        class_tokens = self.class_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat((class_tokens, patches), dim=1)
        tokens = self.embedding_dropout(tokens + self.position_embedding)
        tokens = self.norm(self.blocks(tokens))
        return self.classifier(tokens[:, 0])

    def model_config(self) -> dict[str, Any]:
        """Return the constructor settings needed to recreate this architecture."""
        return {
            "model_type": "small_vit",
            "image_size": self.image_size,
            "patch_size": self.patch_size,
            "num_classes": self.num_classes,
            "in_channels": self.in_channels,
            "embed_dim": self.embed_dim,
            "depth": self.depth,
            "num_heads": self.num_heads,
            "mlp_ratio": self.mlp_ratio,
            "dropout": self.dropout_p,
        }
