"""From-scratch advanced classifier architectures for Milestone 2."""

from __future__ import annotations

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
