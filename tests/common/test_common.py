"""Automated unit tests for shared Milestone 1 contracts and utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pytest
import torch
from torch import nn

from src.common.data_contracts import (
    VAEModelContract,
    validate_loader_batch,
    validate_storage_array,
)
from src.common.utilities import compute_sha256, set_global_seed


class _DummyVAE(nn.Module):
    def __init__(self, latent_dim: int = 8) -> None:
        super().__init__()
        self.enc = nn.Linear(3 * 64 * 64, latent_dim * 2)
        self.dec = nn.Linear(latent_dim, 3 * 64 * 64)
        self.latent_dim = latent_dim

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x.flatten(1))
        mu, logvar = h.chunk(2, dim=1)
        return mu, logvar

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.dec(z)).view(-1, 3, 64, 64)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        recon = self.decode(z)
        return recon, mu, logvar


def test_storage_and_loader_contracts() -> None:
    images = np.zeros((4, 64, 64, 3), dtype=np.uint8)
    labels = np.array([0, 1, 5, 9], dtype=np.int64)
    validate_storage_array(images, labels)

    with pytest.raises(ValueError, match="dtype must be uint8"):
        validate_storage_array(images.astype(np.float32), labels)

    with pytest.raises(ValueError, match="labels must be in"):
        validate_storage_array(images, np.array([0, 1, 5, 10], dtype=np.int64))

    batch_x = torch.rand(4, 3, 64, 64, dtype=torch.float32)
    batch_y = torch.tensor([0, 1, 2, 9], dtype=torch.int64)
    validate_loader_batch(batch_x, batch_y)

    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        validate_loader_batch(batch_x * 2.0, batch_y)


def test_vae_interface_contract_with_batch_of_four() -> None:
    vae = _DummyVAE(latent_dim=16)
    assert isinstance(vae, VAEModelContract)
    x = torch.rand(4, 3, 64, 64, dtype=torch.float32)
    recon, mu, logvar = vae(x)
    assert recon.shape == (4, 3, 64, 64)
    assert mu.shape == (4, 16)
    assert logvar.shape == (4, 16)


def test_global_seeding_reproducibility() -> None:
    set_global_seed(123)
    a_np = np.random.rand(5)
    a_th = torch.rand(5)

    set_global_seed(123)
    b_np = np.random.rand(5)
    b_th = torch.rand(5)

    assert np.allclose(a_np, b_np)
    assert torch.allclose(a_th, b_th)


def test_sha256_hashing(tmp_path: Path) -> None:
    f = tmp_path / "sample.bin"
    f.write_bytes(b"cse473-team-t01")
    h1 = compute_sha256(f)
    h2 = compute_sha256(f)
    assert len(h1) == 64
    assert h1 == h2
