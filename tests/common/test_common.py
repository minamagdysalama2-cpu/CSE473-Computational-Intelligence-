"""Automated unit tests for shared Milestone 1 contracts and utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.common.data_contracts import (
    ClassifierModelContract,
    VAEModelContract,
    validate_classifier_logits,
    validate_loader_batch,
    validate_storage_array,
)
from src.common.metrics import (
    benchmark_classifier_inference,
    count_parameters,
    evaluate_classifier_on_loader,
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


class _DummyClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(3 * 64 * 64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x.flatten(1))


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


def test_classifier_interface_and_logits_contract() -> None:
    model = _DummyClassifier()
    assert isinstance(model, ClassifierModelContract)

    logits = model(torch.rand(4, 3, 64, 64, dtype=torch.float32))
    assert logits.shape == (4, 10)
    validate_classifier_logits(logits, batch_size=4)

    with pytest.raises(ValueError, match="logits shape"):
        validate_classifier_logits(torch.rand(4, 9), batch_size=4)

    non_finite_logits = torch.rand(4, 10)
    non_finite_logits[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_classifier_logits(non_finite_logits, batch_size=4)


def test_classifier_resource_metrics() -> None:
    model = _DummyClassifier()
    expected_params = 10 * (3 * 64 * 64 + 1)
    assert count_parameters(model) == {
        "total_params": expected_params,
        "trainable_params": expected_params,
    }

    images = torch.rand(4, 3, 64, 64, dtype=torch.float32)
    labels = torch.tensor([0, 1, 2, 9], dtype=torch.int64)
    loader = DataLoader(TensorDataset(images, labels), batch_size=2)

    metrics = evaluate_classifier_on_loader(
        model,
        loader,
        device=torch.device("cpu"),
        num_classes=10,
    )
    assert metrics["num_samples"] == 4
    assert metrics["inference_time_sec"] > 0.0
    assert metrics["inference_ms_per_image"] > 0.0
    assert model.training


def test_classifier_inference_benchmark_has_warmup_and_repeated_measurements() -> None:
    model = _DummyClassifier()
    model.train()
    images = torch.rand(4, 3, 64, 64, dtype=torch.float32)

    report = benchmark_classifier_inference(
        model,
        images,
        device=torch.device("cpu"),
        warmup_steps=2,
        measured_steps=3,
    )

    assert report["warmup_steps"] == 2
    assert report["measured_steps"] == 3
    assert report["batch_size"] == 4
    assert len(report["measured_batch_seconds"]) == 3
    assert report["mean_batch_seconds"] > 0.0
    assert report["mean_ms_per_image"] > 0.0
    assert report["std_ms_per_image"] >= 0.0
    assert report["peak_gpu_memory_mb"] == 0.0
    assert report["parameter_counts"] == count_parameters(model)
    assert model.training


def test_tiny_classifier_training_step_with_shared_metrics_contract() -> None:
    model = _DummyClassifier()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    images = torch.rand(4, 3, 64, 64, dtype=torch.float32)
    labels = torch.tensor([0, 3, 6, 9], dtype=torch.int64)

    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    validate_classifier_logits(logits, batch_size=4)
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    optimizer.step()

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert all(
        parameter.grad is not None
        for parameter in model.parameters()
        if parameter.requires_grad
    )


@pytest.mark.parametrize(
    ("warmup_steps", "measured_steps"),
    [(0, 2), (2, 0)],
)
def test_classifier_inference_benchmark_rejects_empty_measurement_cycles(
    warmup_steps: int,
    measured_steps: int,
) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        benchmark_classifier_inference(
            _DummyClassifier(),
            torch.rand(1, 3, 64, 64),
            device=torch.device("cpu"),
            warmup_steps=warmup_steps,
            measured_steps=measured_steps,
        )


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
