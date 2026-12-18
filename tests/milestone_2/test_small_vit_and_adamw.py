"""Unit tests for Member 3 Milestone 2 Small ViT and ManualAdamW."""

from __future__ import annotations

import torch
from torch import nn

from src.milestone_2.advanced_classifiers.small_vit import SmallViT, build_small_vit
from src.milestone_2.optimizer_study.manual_adamw import ManualAdamW


def test_small_vit_forward_and_config_roundtrip() -> None:
    for patch_size in (8, 4):
        model = SmallViT(
            image_size=64,
            patch_size=patch_size,
            in_channels=3,
            num_classes=10,
            embed_dim=64,
            depth=2,
            num_heads=4,
            mlp_ratio=4.0,
            dropout=0.1,
        )
        x = torch.randn(4, 3, 64, 64)
        logits = model(x)
        assert logits.shape == (4, 10)
        assert torch.isfinite(logits).all()

        rebuilt = build_small_vit(model.model_config())
        assert rebuilt.model_config() == model.model_config()


def test_manual_adamw_matches_torch_adamw() -> None:
    torch.manual_seed(123)
    m_manual = nn.Sequential(nn.Linear(12, 24), nn.GELU(), nn.Linear(24, 10))
    m_torch = nn.Sequential(nn.Linear(12, 24), nn.GELU(), nn.Linear(24, 10))
    m_torch.load_state_dict(m_manual.state_dict())

    opt_manual = ManualAdamW(m_manual.parameters(), lr=1e-3, weight_decay=0.05)
    opt_torch = torch.optim.AdamW(m_torch.parameters(), lr=1e-3, weight_decay=0.05)
    criterion = nn.CrossEntropyLoss()

    for _ in range(25):
        x = torch.randn(16, 12)
        y = torch.randint(0, 10, (16,))

        opt_manual.zero_grad()
        criterion(m_manual(x), y).backward()
        opt_manual.step()

        opt_torch.zero_grad()
        criterion(m_torch(x), y).backward()
        opt_torch.step()

    max_diff = max(
        (pm - pt).abs().max().item()
        for pm, pt in zip(m_manual.parameters(), m_torch.parameters())
    )
    assert max_diff < 1e-6, f"ManualAdamW diverged from torch.optim.AdamW: max_diff={max_diff}"
