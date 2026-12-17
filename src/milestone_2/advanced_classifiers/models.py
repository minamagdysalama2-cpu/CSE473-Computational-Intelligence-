"""From-scratch Milestone 2 image classifiers for 64x64 RGB Team T01 images."""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import nn

from src.common.data_contracts.contracts import IMAGE_SIZE, NUM_CHANNELS, NUM_CLASSES


def _init_conv_bn_linear(module: nn.Module) -> None:
    """Apply Kaiming / constant random initialization from scratch (zero pretrained weights)."""
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def _validate_image_classifier_args(num_classes: int, in_channels: int) -> None:
    if int(num_classes) <= 1:
        raise ValueError(f"num_classes must be > 1, got {num_classes}.")
    if int(in_channels) <= 0:
        raise ValueError(f"in_channels must be positive, got {in_channels}.")


def _make_divisible(v: float, divisor: int = 8) -> int:
    new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class ResidualBlock(nn.Module):
    """Two-convolution 3x3 residual block with optional stride-2 projection shortcut."""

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
        self.act = nn.ReLU(inplace=True)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


class ResidualCNN(nn.Module):
    """Residual CNN (~2.8M params): 3x3 stem + 4x2 residual stages -> GAP -> 10 logits."""

    def __init__(
        self,
        *,
        num_classes: int = NUM_CLASSES,
        in_channels: int = NUM_CHANNELS,
        stem_channels: int = 32,
        stage_channels: Sequence[int] = (32, 64, 128, 256),
        blocks_per_stage: Sequence[int] = (2, 2, 2, 2),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        _validate_image_classifier_args(num_classes, in_channels)
        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.stem_channels = int(stem_channels)
        self.stage_channels = tuple(int(c) for c in stage_channels)
        self.blocks_per_stage = tuple(int(b) for b in blocks_per_stage)
        self.dropout_rate = float(dropout)

        if self.stem_channels <= 0:
            raise ValueError(f"stem_channels must be positive, got {self.stem_channels}.")
        if not self.stage_channels or len(self.stage_channels) != len(self.blocks_per_stage):
            raise ValueError("stage_channels and blocks_per_stage must be non-empty and equal length.")
        if any(c <= 0 for c in self.stage_channels) or any(b <= 0 for b in self.blocks_per_stage):
            raise ValueError("All stage_channels and blocks_per_stage entries must be positive.")

        self.stem = nn.Sequential(
            nn.Conv2d(
                self.in_channels, self.stem_channels, kernel_size=3, stride=1, padding=1, bias=False
            ),
            nn.BatchNorm2d(self.stem_channels),
            nn.ReLU(inplace=True),
        )

        stages: list[nn.Module] = []
        cur_ch = self.stem_channels
        for stage_idx, (out_ch, n_blocks) in enumerate(zip(self.stage_channels, self.blocks_per_stage)):
            stride = 1 if stage_idx == 0 else 2
            blocks: list[nn.Module] = [ResidualBlock(cur_ch, out_ch, stride=stride)]
            blocks.extend(ResidualBlock(out_ch, out_ch, stride=1) for _ in range(n_blocks - 1))
            stages.append(nn.Sequential(*blocks))
            cur_ch = out_ch

        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=self.dropout_rate) if self.dropout_rate > 0.0 else nn.Identity()
        self.classifier = nn.Linear(cur_ch, self.num_classes)
        self.apply(_init_conv_bn_linear)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stages(h)
        h = self.pool(h).flatten(1)
        return self.classifier(self.dropout(h))

    def model_config(self) -> dict[str, Any]:
        return {
            "model_type": "residual_cnn",
            "num_classes": self.num_classes,
            "in_channels": self.in_channels,
            "stem_channels": self.stem_channels,
            "stage_channels": list(self.stage_channels),
            "blocks_per_stage": list(self.blocks_per_stage),
            "dropout": self.dropout_rate,
        }


class MBConvBlock(nn.Module):
    """Inverted residual MBConv block: 1x1 expand -> 3x3 depthwise -> 1x1 linear project."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        stride: int = 1,
        expand_ratio: int = 6,
    ) -> None:
        super().__init__()
        if stride not in (1, 2):
            raise ValueError(f"MBConvBlock stride must be 1 or 2, got {stride}.")
        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_residual = stride == 1 and in_channels == out_channels

        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers.extend(
                [
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True),
                ]
            )
        layers.extend(
            [
                nn.Conv2d(
                    hidden_dim,
                    hidden_dim,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    groups=hidden_dim,
                    bias=False,
                ),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_residual else out


DEFAULT_MBCONV_CFG: tuple[tuple[int, int, int, int], ...] = (
    # expand_ratio, out_channels, repeats, stride
    (1, 16, 1, 1),
    (6, 24, 2, 1),
    (6, 32, 3, 2),
    (6, 64, 3, 2),
    (6, 96, 2, 1),
    (6, 160, 2, 2),
)


class EfficientCNN(nn.Module):
    """Efficient MobileNetV2-style MBConv classifier (~0.9M params) for 64x64 RGB images."""

    def __init__(
        self,
        *,
        num_classes: int = NUM_CLASSES,
        in_channels: int = NUM_CHANNELS,
        stem_channels: int = 24,
        head_channels: int = 320,
        width_multiplier: float = 1.0,
        dropout: float = 0.2,
        stage_settings: Sequence[Sequence[int]] = DEFAULT_MBCONV_CFG,
    ) -> None:
        super().__init__()
        _validate_image_classifier_args(num_classes, in_channels)
        if float(width_multiplier) <= 0.0:
            raise ValueError(f"width_multiplier must be positive, got {width_multiplier}.")
        if not stage_settings:
            raise ValueError("stage_settings must be non-empty.")

        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.stem_channels = int(stem_channels)
        self.head_channels = int(head_channels)
        self.width_multiplier = float(width_multiplier)
        self.dropout_rate = float(dropout)
        self.stage_settings = [list(map(int, row)) for row in stage_settings]

        in_ch = _make_divisible(self.stem_channels * self.width_multiplier)
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, in_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU6(inplace=True),
        )

        blocks: list[nn.Module] = []
        for expand_ratio, out_c, repeats, stride in self.stage_settings:
            out_ch = _make_divisible(out_c * self.width_multiplier)
            for idx in range(repeats):
                s = stride if idx == 0 else 1
                blocks.append(MBConvBlock(in_ch, out_ch, stride=s, expand_ratio=expand_ratio))
                in_ch = out_ch
        self.blocks = nn.Sequential(*blocks)

        last_ch = _make_divisible(self.head_channels * max(1.0, self.width_multiplier))
        self.conv_head = nn.Sequential(
            nn.Conv2d(in_ch, last_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(last_ch),
            nn.ReLU6(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=self.dropout_rate) if self.dropout_rate > 0.0 else nn.Identity()
        self.classifier = nn.Linear(last_ch, self.num_classes)
        self.apply(_init_conv_bn_linear)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.blocks(h)
        h = self.conv_head(h)
        h = self.pool(h).flatten(1)
        return self.classifier(self.dropout(h))

    def model_config(self) -> dict[str, Any]:
        return {
            "model_type": "efficient_cnn",
            "num_classes": self.num_classes,
            "in_channels": self.in_channels,
            "stem_channels": self.stem_channels,
            "head_channels": self.head_channels,
            "width_multiplier": self.width_multiplier,
            "dropout": self.dropout_rate,
            "stage_settings": self.stage_settings,
        }


class TransformerEncoderBlock(nn.Module):
    """Pre-LN Transformer block: LN -> MultiheadSelfAttention -> skip -> LN -> GELU MLP -> skip."""

    def __init__(
        self,
        *,
        embed_dim: int,
        num_heads: int,
        mlp_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(tokens)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        tokens = tokens + self.drop1(attn_out)
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens


class SmallViT(nn.Module):
    """Compact Vision Transformer (~2.1M params): 8x8 patches (64 tokens), class token, 6 layers."""

    def __init__(
        self,
        *,
        image_size: int = IMAGE_SIZE,
        patch_size: int = 8,
        num_classes: int = NUM_CLASSES,
        in_channels: int = NUM_CHANNELS,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        mlp_ratio: float = 8.0 / 3.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        _validate_image_classifier_args(num_classes, in_channels)
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.dropout_rate = float(dropout)

        if self.image_size <= 0 or self.patch_size <= 0 or self.image_size % self.patch_size != 0:
            raise ValueError(
                f"image_size ({self.image_size}) must be divisible by patch_size ({self.patch_size})."
            )
        if self.embed_dim <= 0 or self.depth <= 0 or self.num_heads <= 0:
            raise ValueError("embed_dim, depth, and num_heads must be positive.")
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})."
            )
        if self.mlp_ratio <= 0.0:
            raise ValueError(f"mlp_ratio must be positive, got {self.mlp_ratio}.")

        num_patches = (self.image_size // self.patch_size) ** 2
        self.num_patches = num_patches
        mlp_dim = max(self.embed_dim, int(round(self.embed_dim * self.mlp_ratio)))

        self.patch_embed = nn.Conv2d(
            self.in_channels,
            self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_patches, self.embed_dim))
        self.pos_drop = nn.Dropout(self.dropout_rate)

        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    embed_dim=self.embed_dim,
                    num_heads=self.num_heads,
                    mlp_dim=mlp_dim,
                    dropout=self.dropout_rate,
                )
                for _ in range(self.depth)
            ]
        )
        self.norm = nn.LayerNorm(self.embed_dim)
        self.head = nn.Linear(self.embed_dim, self.num_classes)

        self.apply(_init_conv_bn_linear)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or tuple(x.shape[1:]) != (self.in_channels, self.image_size, self.image_size):
            raise ValueError(
                f"Expected input [B, {self.in_channels}, {self.image_size}, {self.image_size}], got {tuple(x.shape)}."
            )
        patches = self.patch_embed(x).flatten(2).transpose(1, 2)  # [B, num_patches, embed_dim]
        cls_tokens = self.cls_token.expand(patches.shape[0], -1, -1)
        tokens = torch.cat([cls_tokens, patches], dim=1) + self.pos_embed
        tokens = self.pos_drop(tokens)
        for block in self.blocks:
            tokens = block(tokens)
        cls_repr = self.norm(tokens[:, 0])
        return self.head(cls_repr)

    def model_config(self) -> dict[str, Any]:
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
            "dropout": self.dropout_rate,
        }


MODEL_BUILDERS: dict[str, Callable[..., nn.Module]] = {
    "residual_cnn": ResidualCNN,
    "efficient_cnn": EfficientCNN,
    "small_vit": SmallViT,
}


def build_advanced_classifier(model_config: Mapping[str, Any]) -> nn.Module:
    """Instantiate one Milestone 2 advanced classifier from a config mapping."""
    model_type = model_config.get("model_type")
    if not isinstance(model_type, str) or model_type not in MODEL_BUILDERS:
        raise ValueError(
            f"Unsupported model_type {model_type!r}; expected one of {sorted(MODEL_BUILDERS)}."
        )
    kwargs = {k: v for k, v in model_config.items() if k != "model_type"}
    return MODEL_BUILDERS[model_type](**kwargs)
