"""Milestone 2 VAE-GAN architecture: Member 2's ConvVAE + from-scratch ConvDiscriminator.

Strict course policy:
- The discriminator is initialized and trained **entirely from scratch** (zero pretrained weights).
- Reuses Member 2's `ConvVAE` directly so the encoder/decoder match Milestone 1 identically.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn

from src.common.data_contracts.contracts import IMAGE_SIZE, NUM_CHANNELS
from src.common.utilities.device import get_device
from src.milestone_1.vae.evaluate import load_vae_from_checkpoint
from src.milestone_1.vae.model import ConvVAE, DEFAULT_ENCODER_CHANNELS


def _maybe_spectral_norm(module: nn.Module, enabled: bool) -> nn.Module:
    return nn.utils.spectral_norm(module) if enabled else module


class ConvDiscriminator(nn.Module):
    """Compact 4-stage from-scratch convolutional discriminator for 64x64 RGB images.

    Maps `[B, 3, 64, 64]` in `[0, 1]` -> real/fake logits `[B, 1]` and optional
    intermediate feature maps for from-scratch feature matching.
    """

    def __init__(
        self,
        *,
        in_channels: int = NUM_CHANNELS,
        image_size: int = IMAGE_SIZE,
        channels: Sequence[int] = DEFAULT_ENCODER_CHANNELS,
        use_spectral_norm: bool = True,
        leaky_relu_slope: float = 0.2,
    ) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError(
                f"Expected 4 downsampling stages for {image_size}x{image_size}, got {len(channels)}."
            )
        if image_size % 16 != 0:
            raise ValueError(f"image_size must be divisible by 16, got {image_size}.")

        self.in_channels = int(in_channels)
        self.image_size = int(image_size)
        self.channels = tuple(int(c) for c in channels)
        self.use_spectral_norm = bool(use_spectral_norm)
        self.leaky_relu_slope = float(leaky_relu_slope)
        self.spatial_bottleneck = self.image_size // 16

        blocks: list[nn.Module] = []
        prev_ch = self.in_channels
        for out_ch in self.channels:
            conv = _maybe_spectral_norm(
                nn.Conv2d(prev_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=True),
                self.use_spectral_norm,
            )
            blocks.append(
                nn.Sequential(
                    conv,
                    nn.LeakyReLU(self.leaky_relu_slope, inplace=True),
                )
            )
            prev_ch = out_ch

        self.blocks = nn.ModuleList(blocks)
        flat_dim = self.channels[-1] * (self.spatial_bottleneck ** 2)
        self.head = _maybe_spectral_norm(nn.Linear(flat_dim, 1), self.use_spectral_norm)

    def forward_with_features(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, list[torch.Tensor]]:
        """Return `(logits [B, 1], intermediate_feature_maps)` from our own from-scratch D."""
        # Center [0, 1] images to [-1, 1] inside D for zero-mean convolutional activations.
        h = x * 2.0 - 1.0
        features: list[torch.Tensor] = []
        for block in self.blocks:
            h = block(h)
            features.append(h)
        logits = self.head(h.flatten(start_dim=1))
        return logits, features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return real/fake logits of shape `[B, 1]`."""
        logits, _ = self.forward_with_features(x)
        return logits

    def model_config(self) -> dict[str, Any]:
        return {
            "in_channels": self.in_channels,
            "image_size": self.image_size,
            "channels": list(self.channels),
            "use_spectral_norm": self.use_spectral_norm,
            "leaky_relu_slope": self.leaky_relu_slope,
        }

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "ConvDiscriminator":
        return cls(
            in_channels=int(cfg.get("in_channels", NUM_CHANNELS)),
            image_size=int(cfg.get("image_size", IMAGE_SIZE)),
            channels=tuple(cfg.get("channels", DEFAULT_ENCODER_CHANNELS)),
            use_spectral_norm=bool(cfg.get("use_spectral_norm", True)),
            leaky_relu_slope=float(cfg.get("leaky_relu_slope", 0.2)),
        )


class VAEGAN(nn.Module):
    """Combined VAE + from-scratch Discriminator exposing the `VAEModelContract` interface."""

    def __init__(
        self,
        *,
        vae: Optional[ConvVAE] = None,
        discriminator: Optional[ConvDiscriminator] = None,
        latent_dim: int = 128,
        vae_channels: Sequence[int] = DEFAULT_ENCODER_CHANNELS,
        use_residual: bool = True,
        discriminator_cfg: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.vae = (
            vae
            if vae is not None
            else ConvVAE(
                latent_dim=latent_dim,
                channels=vae_channels,
                use_residual=use_residual,
            )
        )
        self.discriminator = (
            discriminator
            if discriminator is not None
            else ConvDiscriminator.from_config(discriminator_cfg or {})
        )
        self.latent_dim = self.vae.latent_dim

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.vae.encode(x)

    @staticmethod
    def reparameterize(
        mu: torch.Tensor,
        logvar: torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> torch.Tensor:
        return ConvVAE.reparameterize(mu, logvar, deterministic=deterministic)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.vae.decode(z)

    def forward(
        self,
        x: torch.Tensor,
        *,
        deterministic: bool | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.vae(x, deterministic=deterministic)

    def discriminate(self, x: torch.Tensor) -> torch.Tensor:
        return self.discriminator(x)

    def discriminate_with_features(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, list[torch.Tensor]]:
        return self.discriminator.forward_with_features(x)

    @torch.no_grad()
    def sample(self, num_samples: int, device: torch.device) -> torch.Tensor:
        return self.vae.sample(num_samples, device)

    def load_vae_weights_from_checkpoint(
        self,
        checkpoint_path: str | Path,
        *,
        device: Optional[torch.device] = None,
    ) -> dict[str, Any]:
        """Warm-start the VAE sub-module from Member 2's checkpoint (D stays from scratch)."""
        dev = device or get_device()
        loaded_vae, payload = load_vae_from_checkpoint(checkpoint_path, device=dev)
        self.vae.load_state_dict(loaded_vae.state_dict())
        return payload

    def model_config(self) -> dict[str, Any]:
        return {
            "vae": self.vae.model_config(),
            "discriminator": self.discriminator.model_config(),
        }

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "VAEGAN":
        vae_cfg = cfg.get("vae") or cfg.get("init_from_vae") or {}
        disc_cfg = cfg.get("discriminator") or {}
        vae = ConvVAE.from_config(vae_cfg)
        disc = ConvDiscriminator.from_config(disc_cfg)
        return cls(vae=vae, discriminator=disc)
