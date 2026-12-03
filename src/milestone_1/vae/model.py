"""Convolutional Variational Autoencoder (VAE) from scratch for 64x64 RGB images."""

from __future__ import annotations

from typing import Any, Mapping, Sequence, Tuple

import torch
from torch import nn

from src.common.data_contracts.contracts import IMAGE_SIZE, NUM_CHANNELS

DEFAULT_ENCODER_CHANNELS: Tuple[int, ...] = (64, 128, 256, 512)
LOGVAR_MIN: float = -12.0
LOGVAR_MAX: float = 12.0


class _ResidualConvBlock(nn.Module):
    """Same-resolution residual refinement block with BatchNorm and SiLU."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class ConvVAEEncoder(nn.Module):
    """Convolutional encoder mapping `[B, 3, 64, 64]` in `[0, 1]` to `(mu, logvar)`."""

    def __init__(
        self,
        *,
        in_channels: int = NUM_CHANNELS,
        image_size: int = IMAGE_SIZE,
        channels: Sequence[int] = DEFAULT_ENCODER_CHANNELS,
        latent_dim: int = 64,
        use_residual: bool = True,
    ) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError(
                f"Expected 4 downsampling channel stages for {image_size}x{image_size} "
                f"(64->32->16->8->4), got {len(channels)}."
            )
        if image_size % 16 != 0:
            raise ValueError(f"image_size must be divisible by 16, got {image_size}")

        self.in_channels = int(in_channels)
        self.image_size = int(image_size)
        self.channels = tuple(int(c) for c in channels)
        self.latent_dim = int(latent_dim)
        self.spatial_bottleneck = self.image_size // 16
        self.flat_dim = self.channels[-1] * (self.spatial_bottleneck ** 2)

        stages: list[nn.Module] = []
        prev_ch = self.in_channels
        for out_ch in self.channels:
            stages.append(
                nn.Conv2d(prev_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False)
            )
            stages.append(nn.BatchNorm2d(out_ch))
            stages.append(nn.SiLU(inplace=True))
            if use_residual:
                stages.append(_ResidualConvBlock(out_ch))
            prev_ch = out_ch

        self.backbone = nn.Sequential(*stages)
        self.fc_mu = nn.Linear(self.flat_dim, self.latent_dim)
        self.fc_logvar = nn.Linear(self.flat_dim, self.latent_dim)

    def encode_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract flattened convolutional bottleneck features `[B, flat_dim]`."""
        return self.backbone(x).flatten(start_dim=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode batch `x` `[B, 3, 64, 64]` -> `(mu, logvar)` of shape `[B, latent_dim]`."""
        h = self.encode_features(x)
        mu = self.fc_mu(h)
        logvar = torch.clamp(self.fc_logvar(h), min=LOGVAR_MIN, max=LOGVAR_MAX)
        return mu, logvar


class ConvVAEDecoder(nn.Module):
    """Convolutional decoder mapping `[B, latent_dim]` back to `[B, 3, 64, 64]` in `[0, 1]`."""

    def __init__(
        self,
        *,
        out_channels: int = NUM_CHANNELS,
        image_size: int = IMAGE_SIZE,
        encoder_channels: Sequence[int] = DEFAULT_ENCODER_CHANNELS,
        latent_dim: int = 64,
        use_residual: bool = True,
    ) -> None:
        super().__init__()
        if len(encoder_channels) != 4:
            raise ValueError(
                f"Expected 4 channel stages, got {len(encoder_channels)}."
            )
        if image_size % 16 != 0:
            raise ValueError(f"image_size must be divisible by 16, got {image_size}")

        self.out_channels = int(out_channels)
        self.image_size = int(image_size)
        self.decoder_channels = tuple(int(c) for c in reversed(encoder_channels))
        self.latent_dim = int(latent_dim)
        self.spatial_bottleneck = self.image_size // 16
        self.flat_dim = self.decoder_channels[0] * (self.spatial_bottleneck ** 2)

        self.fc_in = nn.Sequential(
            nn.Linear(self.latent_dim, self.flat_dim),
            nn.SiLU(inplace=True),
        )

        # Upsample 4->8->16->32 using nearest-neighbor + 3x3 conv to avoid checkerboard artifacts.
        stages: list[nn.Module] = []
        in_ch = self.decoder_channels[0]
        for next_ch in self.decoder_channels[1:]:
            if use_residual:
                stages.append(_ResidualConvBlock(in_ch))
            stages.append(nn.Upsample(scale_factor=2, mode="nearest"))
            stages.append(
                nn.Conv2d(in_ch, next_ch, kernel_size=3, stride=1, padding=1, bias=False)
            )
            stages.append(nn.BatchNorm2d(next_ch))
            stages.append(nn.SiLU(inplace=True))
            in_ch = next_ch

        # Final 32->64 upsampling stage to RGB [0, 1]
        if use_residual:
            stages.append(_ResidualConvBlock(in_ch))
        stages.append(nn.Upsample(scale_factor=2, mode="nearest"))
        stages.append(
            nn.Conv2d(in_ch, in_ch // 2, kernel_size=3, stride=1, padding=1, bias=False)
        )
        stages.append(nn.BatchNorm2d(in_ch // 2))
        stages.append(nn.SiLU(inplace=True))
        stages.append(
            nn.Conv2d(in_ch // 2, self.out_channels, kernel_size=3, stride=1, padding=1)
        )
        stages.append(nn.Sigmoid())

        self.net = nn.Sequential(*stages)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent batch `z` `[B, latent_dim]` -> RGB image `[B, 3, 64, 64]` in `[0, 1]`."""
        h = self.fc_in(z)
        h = h.view(-1, self.decoder_channels[0], self.spatial_bottleneck, self.spatial_bottleneck)
        return self.net(h)


class ConvVAE(nn.Module):
    """Team T01 Convolutional VAE implementing `VAEModelContract`."""

    def __init__(
        self,
        *,
        latent_dim: int = 64,
        channels: Sequence[int] = DEFAULT_ENCODER_CHANNELS,
        image_size: int = IMAGE_SIZE,
        in_channels: int = NUM_CHANNELS,
        use_residual: bool = True,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.channels = tuple(int(c) for c in channels)
        self.image_size = int(image_size)
        self.in_channels = int(in_channels)
        self.use_residual = bool(use_residual)

        self.encoder = ConvVAEEncoder(
            in_channels=self.in_channels,
            image_size=self.image_size,
            channels=self.channels,
            latent_dim=self.latent_dim,
            use_residual=self.use_residual,
        )
        self.decoder = ConvVAEDecoder(
            out_channels=self.in_channels,
            image_size=self.image_size,
            encoder_channels=self.channels,
            latent_dim=self.latent_dim,
            use_residual=self.use_residual,
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode `[B, 3, 64, 64]` in `[0, 1]` -> `(mu, logvar)`."""
        return self.encoder(x)

    @staticmethod
    def reparameterize(
        mu: torch.Tensor,
        logvar: torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Sample `z = mu + std * eps`, or return `mu` directly when `deterministic=True`."""
        if deterministic:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode `[B, latent_dim]` -> `[B, 3, 64, 64]` in `[0, 1]`."""
        return self.decoder(z)

    def forward(
        self,
        x: torch.Tensor,
        *,
        deterministic: bool | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full VAE forward pass -> `(reconstruction, mu, logvar)`.

        Uses stochastic reparameterization in `train()` mode and deterministic `z = mu`
        in `eval()` mode unless `deterministic` is explicitly specified.
        """
        mu, logvar = self.encode(x)
        use_deterministic = (not self.training) if deterministic is None else bool(deterministic)
        z = self.reparameterize(mu, logvar, deterministic=use_deterministic)
        recon = self.decode(z)
        return recon, mu, logvar

    @torch.no_grad()
    def sample(self, num_samples: int, device: torch.device) -> torch.Tensor:
        """Generate `num_samples` unconditional images from `N(0, I)`."""
        self.eval()
        z = torch.randn(num_samples, self.latent_dim, device=device)
        return self.decode(z)

    def model_config(self) -> dict[str, Any]:
        """Return architecture hyperparameters needed to reconstruct this model."""
        return {
            "latent_dim": self.latent_dim,
            "channels": list(self.channels),
            "image_size": self.image_size,
            "in_channels": self.in_channels,
            "use_residual": self.use_residual,
        }

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "ConvVAE":
        """Instantiate `ConvVAE` from a configuration mapping."""
        return cls(
            latent_dim=int(cfg.get("latent_dim", 64)),
            channels=tuple(cfg.get("channels", DEFAULT_ENCODER_CHANNELS)),
            image_size=int(cfg.get("image_size", IMAGE_SIZE)),
            in_channels=int(cfg.get("in_channels", NUM_CHANNELS)),
            use_residual=bool(cfg.get("use_residual", True)),
        )
