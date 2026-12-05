"""Tests for Milestone 2 advanced classifier architectures."""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from src.common.data_contracts import validate_classifier_logits
from src.milestone_2.advanced_classifiers import EfficientCNN, ResidualCNN


def _small_residual_cnn() -> ResidualCNN:
    return ResidualCNN(
        stem_channels=8,
        stage_channels=(8, 16, 32),
        blocks_per_stage=(1, 1, 1),
    )


def _small_efficient_cnn() -> EfficientCNN:
    return EfficientCNN(width_multiplier=0.25, dropout=0.0)


def test_default_residual_cnn_accepts_project_image_shape() -> None:
    model = ResidualCNN().eval()
    images = torch.rand(1, 3, 64, 64, dtype=torch.float32)

    with torch.inference_mode():
        logits = model(images)

    assert logits.shape == (1, 10)
    assert torch.isfinite(logits).all()


def test_default_efficient_cnn_accepts_project_image_shape() -> None:
    model = EfficientCNN().eval()
    images = torch.rand(1, 3, 64, 64, dtype=torch.float32)

    with torch.inference_mode():
        logits = model(images)

    assert logits.shape == (1, 10)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("batch_size", [1, 4])
def test_efficient_cnn_output_contract(batch_size: int) -> None:
    model = _small_efficient_cnn().eval()
    images = torch.rand(batch_size, 3, 64, 64, dtype=torch.float32)

    with torch.inference_mode():
        logits = model(images)

    assert logits.shape == (batch_size, 10)
    assert torch.isfinite(logits).all()
    validate_classifier_logits(logits, batch_size=batch_size)


def test_efficient_cnn_supports_training_step() -> None:
    model = _small_efficient_cnn()
    images = torch.rand(4, 3, 64, 64, dtype=torch.float32)
    labels = torch.tensor([0, 3, 6, 9], dtype=torch.int64)

    loss = F.cross_entropy(model(images), labels)
    loss.backward()

    gradients = [parameter.grad for parameter in model.parameters()]
    assert all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients if gradient is not None)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"width_multiplier": 0.0}, "width_multiplier must be finite and positive"),
        ({"width_multiplier": float("inf")}, "width_multiplier must be finite"),
        ({"dropout": 1.0}, "dropout must be in"),
    ],
)
def test_efficient_cnn_rejects_invalid_configuration(
    kwargs: dict[str, float],
    error: str,
) -> None:
    with pytest.raises(ValueError, match=error):
        EfficientCNN(**kwargs)


@pytest.mark.parametrize("batch_size", [1, 4])
def test_residual_cnn_output_contract(batch_size: int) -> None:
    model = _small_residual_cnn()
    images = torch.rand(batch_size, 3, 64, 64, dtype=torch.float32)

    logits = model(images)

    assert logits.shape == (batch_size, 10)
    assert torch.isfinite(logits).all()
    validate_classifier_logits(logits, batch_size=batch_size)


def test_residual_cnn_supports_training_step() -> None:
    model = _small_residual_cnn()
    images = torch.rand(4, 3, 64, 64, dtype=torch.float32)
    labels = torch.tensor([0, 3, 6, 9], dtype=torch.int64)

    loss = F.cross_entropy(model(images), labels)
    loss.backward()

    gradients = [parameter.grad for parameter in model.parameters()]
    assert all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients if gradient is not None)


@pytest.mark.parametrize(
    ("stage_channels", "blocks_per_stage", "error"),
    [
        ((8, 16), (1,), "same number of entries"),
        ((8, 0), (1, 1), "stage_channels values must be positive"),
        ((8,), (0,), "blocks_per_stage values must be positive"),
    ],
)
def test_residual_cnn_rejects_invalid_stage_configuration(
    stage_channels: tuple[int, ...],
    blocks_per_stage: tuple[int, ...],
    error: str,
) -> None:
    with pytest.raises(ValueError, match=error):
        ResidualCNN(
            stem_channels=8,
            stage_channels=stage_channels,
            blocks_per_stage=blocks_per_stage,
        )
