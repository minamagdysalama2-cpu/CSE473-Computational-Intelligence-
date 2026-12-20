"""Milestone 2 Step 4 VAE-GAN models with from-scratch 2.76M-weight ConvDiscriminator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn

from src.common.checkpointing import load_checkpoint
from src.common.data_contracts.contracts import IMAGE_SIZE, NUM_CHANNELS
from src.common.utilities.device import get_device
from src.milestone_1.vae.model import ConvVAE

DEFAULT_DISC_CHANNELS: Tuple[int, ...] = (64, 128, 256, 512)


class ConvDiscriminator(nn.Module):
    """From-scratch DCGAN-style discriminator matching Milestone 2 Slide 29 (~2.76M params).

    Architecture: 4x (4x4 stride-2 Conv2d -> LeakyReLU(0.2)) downsampling 64->32->16->8->4
    with channels 3->64->128->256->512, flattened [B, 8192] -> Linear(8192, 1) logit.
    """

    def __init__(
        self,
        *,
        in_channels: int = NUM_CHANNELS,
        image_size: int = IMAGE_SIZE,
        channels: Sequence[int] = DEFAULT_DISC_CHANNELS,
        leaky_slope: float = 0.2,
        use_spectral_norm: bool = True,
    ) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError(f"Expected 4 discriminator conv stages, got {len(channels)}.")
        if int(image_size) % 16 != 0:
            raise ValueError(f"image_size must be divisible by 16, got {image_size}.")

        self.in_channels = int(in_channels)
        self.image_size = int(image_size)
        self.channels = tuple(int(c) for c in channels)
        self.leaky_slope = float(leaky_slope)
        self.use_spectral_norm = bool(use_spectral_norm)

        def _maybe_sn(layer: nn.Module) -> nn.Module:
            return nn.utils.parametrizations.spectral_norm(layer) if self.use_spectral_norm else layer

        self.blocks = nn.ModuleList()
        prev_ch = self.in_channels
        for out_ch in self.channels:
            conv = _maybe_sn(
                nn.Conv2d(prev_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=True)
            )
            self.blocks.append(nn.Sequential(conv, nn.LeakyReLU(self.leaky_slope, inplace=True)))
            prev_ch = out_ch

        spatial_bottleneck = self.image_size // 16
        self.flat_dim = self.channels[-1] * (spatial_bottleneck ** 2)
        self.head = _maybe_sn(nn.Linear(self.flat_dim, 1))
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, list[torch.Tensor]]:
        """Return `(logits [B, 1], feature_maps)` where features are post-activation."""
        feats: list[torch.Tensor] = []
        h = x
        for block in self.blocks:
            h = block(h)
            feats.append(h)
        logits = self.head(h.flatten(1))
        return logits, feats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_features(x)
        return logits

    def model_config(self) -> dict[str, Any]:
        return {
            "in_channels": self.in_channels,
            "image_size": self.image_size,
            "channels": list(self.channels),
            "leaky_slope": self.leaky_slope,
            "use_spectral_norm": self.use_spectral_norm,
        }


class VAEGAN(nn.Module):
    """Joint Autoencoder + From-Scratch Discriminator wrapping Milestone 1 `ConvVAE`."""

    def __init__(
        self,
        vae: ConvVAE,
        discriminator: Optional[ConvDiscriminator] = None,
    ) -> None:
        super().__init__()
        self.vae = vae
        self.discriminator = discriminator or ConvDiscriminator(
            in_channels=vae.in_channels,
            image_size=vae.image_size,
        )
        self.latent_dim = vae.latent_dim

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.vae.encode(x)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return self.vae.reparameterize(mu, logvar)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.vae.decode(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.vae.forward(x)

    def discriminate(self, x: torch.Tensor) -> Tuple[torch.Tensor, list[torch.Tensor]]:
        return self.discriminator.forward_features(x)

    def model_config(self) -> dict[str, Any]:
        return {
            "vae": self.vae.model_config(),
            "discriminator": self.discriminator.model_config(),
        }

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "VAEGAN":
        vae_cfg = cfg.get("vae", cfg)
        disc_cfg = cfg.get("discriminator", {})
        vae = ConvVAE.from_config(vae_cfg)
        disc = ConvDiscriminator(
            in_channels=int(disc_cfg.get("in_channels", vae.in_channels)),
            image_size=int(disc_cfg.get("image_size", vae.image_size)),
            channels=tuple(disc_cfg.get("channels", DEFAULT_DISC_CHANNELS)),
            leaky_slope=float(disc_cfg.get("leaky_slope", 0.2)),
            use_spectral_norm=bool(disc_cfg.get("use_spectral_norm", True)),
        )
        return cls(vae=vae, discriminator=disc)


def load_vaegan_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: Optional[torch.device] = None,
    discard_discriminator: bool = False,
) -> Tuple[VAEGAN | ConvVAE, dict[str, Any]]:
    """Load a saved VAE-GAN checkpoint, optionally discarding the discriminator for generation."""
    dev = device or get_device()
    payload = load_checkpoint(checkpoint_path, map_location=dev)
    extra = payload.get("extra", {})
    model_cfg = extra.get("model_config") or {}
    vaegan = VAEGAN.from_config(model_cfg).to(dev)
    vaegan.load_state_dict(payload["model_state_dict"])
    vaegan.eval()
    if discard_discriminator:
        vaegan.vae.eval()
        return vaegan.vae, payload
    return vaegan, payload
