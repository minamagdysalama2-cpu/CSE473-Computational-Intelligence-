"""From-scratch Convolutional Discriminator and VAE-GAN wrapper for Milestone 2.

Architecture follows Milestone 2 Slide 32:
- Reuse Milestone 1 `ConvVAE` (`encoder` + `decoder`, `latent_dim=128`).
- `ConvDiscriminator` trained strictly from scratch (zero pretrained weights):
  four `4x4` stride-2 convolutions (`3 -> 64 -> 128 -> 256 -> 512`, `64 -> 32 -> 16 -> 8 -> 4`)
  with `LeakyReLU(0.2)`, flatten `8192 -> 1` linear logit (~2.76M weights).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

import torch
from torch import nn

from src.common.checkpointing import load_checkpoint
from src.common.data_contracts.contracts import IMAGE_SIZE, NUM_CHANNELS
from src.common.utilities.device import get_device
from src.common.utilities.paths import PathLike, resolve_path
from src.milestone_1.vae.model import ConvVAE

DEFAULT_DISC_CHANNELS: Tuple[int, ...] = (64, 128, 256, 512)


class ConvDiscriminator(nn.Module):
    """From-scratch 4-layer strided convolutional discriminator (~2.76M parameters).

    Contains zero pretrained weights and exposes intermediate post-activation feature maps
    for optional internal discriminator feature matching.
    """

    is_from_scratch: bool = True
    uses_pretrained_weights: bool = False

    def __init__(
        self,
        *,
        in_channels: int = NUM_CHANNELS,
        image_size: int = IMAGE_SIZE,
        channels: Sequence[int] = DEFAULT_DISC_CHANNELS,
        leaky_slope: float = 0.2,
        use_spectral_norm: bool = True,
        dropout: float = 0.0,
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
        self.dropout_p = float(dropout)

        def _wrap_sn(layer: nn.Module) -> nn.Module:
            if self.use_spectral_norm:
                return nn.utils.parametrizations.spectral_norm(layer)
            return layer

        self.blocks = nn.ModuleList()
        prev_ch = self.in_channels
        for out_ch in self.channels:
            conv = _wrap_sn(
                nn.Conv2d(prev_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=True)
            )
            layers: list[nn.Module] = [conv, nn.LeakyReLU(self.leaky_slope, inplace=False)]
            if self.dropout_p > 0.0:
                layers.append(nn.Dropout2d(p=self.dropout_p))
            self.blocks.append(nn.Sequential(*layers))
            prev_ch = out_ch

        spatial = self.image_size // 16
        self.flat_dim = self.channels[-1] * (spatial ** 2)
        self.head = _wrap_sn(nn.Linear(self.flat_dim, 1))
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, list[torch.Tensor]]:
        """Return `(logits [B, 1], intermediate_feature_maps)`."""
        features: list[torch.Tensor] = []
        h = x
        for block in self.blocks:
            h = block(h)
            features.append(h)
        logits = self.head(h.flatten(1))
        return logits, features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits

    def model_config(self) -> dict[str, Any]:
        return {
            "model_type": "conv_discriminator",
            "from_scratch": True,
            "pretrained_weights": None,
            "in_channels": self.in_channels,
            "image_size": self.image_size,
            "channels": list(self.channels),
            "leaky_slope": self.leaky_slope,
            "use_spectral_norm": self.use_spectral_norm,
            "dropout": self.dropout_p,
        }


class VAEGAN(nn.Module):
    """Joint Autoencoder (`ConvVAE`) + From-Scratch `ConvDiscriminator`."""

    is_from_scratch: bool = True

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
        self.in_channels = vae.in_channels
        self.image_size = vae.image_size
        self.latent_dim = vae.latent_dim

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.vae.encode(x)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return self.vae.reparameterize(mu, logvar)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.vae.decode(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.vae(x)

    def discriminate(self, x: torch.Tensor) -> Tuple[torch.Tensor, list[torch.Tensor]]:
        return self.discriminator.forward_with_features(x)

    def model_config(self) -> dict[str, Any]:
        return {
            "model_type": "vae_gan",
            "from_scratch_discriminator": True,
            "vae": self.vae.model_config(),
            "discriminator": self.discriminator.model_config(),
        }


def build_vaegan_from_config(cfg: dict[str, Any]) -> VAEGAN:
    """Instantiate `VAEGAN` from YAML configuration dictionary."""
    vae_sub = dict(cfg.get("vae", {}))
    disc_sub = dict(cfg.get("discriminator", {}))

    vae = ConvVAE(
        in_channels=int(vae_sub.get("in_channels", NUM_CHANNELS)),
        image_size=int(vae_sub.get("image_size", IMAGE_SIZE)),
        latent_dim=int(vae_sub.get("latent_dim", 128)),
        channels=tuple(vae_sub.get("channels", (32, 64, 128, 256))),
        use_residual=bool(vae_sub.get("use_residual", True)),
    )
    disc = ConvDiscriminator(
        in_channels=vae.in_channels,
        image_size=vae.image_size,
        channels=tuple(disc_sub.get("channels", DEFAULT_DISC_CHANNELS)),
        leaky_slope=float(disc_sub.get("leaky_slope", 0.2)),
        use_spectral_norm=bool(disc_sub.get("use_spectral_norm", True)),
        dropout=float(disc_sub.get("dropout", 0.0)),
    )
    return VAEGAN(vae=vae, discriminator=disc)


def load_vaegan_from_checkpoint(
    checkpoint_path: PathLike,
    *,
    device: Optional[torch.device] = None,
    discard_discriminator: bool = False,
) -> Tuple[nn.Module, dict[str, Any]]:
    """Load trained `VAEGAN` checkpoint; optionally discard discriminator and return `ConvVAE`."""
    ckpt = resolve_path(checkpoint_path)
    dev = device or get_device()
    payload = load_checkpoint(ckpt, map_location=dev)
    extra = payload.get("extra", {})
    saved_model_cfg = (
        extra.get("model_config")
        if isinstance(extra, dict) and isinstance(extra.get("model_config"), dict)
        else payload.get("config", {})
    )
    vaegan = build_vaegan_from_config(dict(saved_model_cfg)).to(dev)
    vaegan.load_state_dict(payload["model_state_dict"], strict=True)
    vaegan.eval()

    if discard_discriminator:
        vae_only = vaegan.vae
        vae_only.eval()
        return vae_only, payload
    return vaegan, payload
