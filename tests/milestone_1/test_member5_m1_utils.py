"""Milestone 1 automated checks for Member 5 generation & visualization preparation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.common.utilities.paths import resolve_path
from src.milestone_1.data import load_all_splits, load_class_mapping
from src.milestone_1.evaluation.image_grids import (
    save_class_conditional_grid,
    save_prior_sample_grid,
    save_real_image_grid,
    save_reconstruction_grid,
    to_display_uint8_nhwc,
)
from src.milestone_1.vae.model import ConvVAE


def test_vae_decoder_contract_batch_of_random_latents() -> None:
    """Step 1: Verify Member 2's ConvVAE decode(z) contract [B, 3, 64, 64] in [0, 1]."""
    torch.manual_seed(42)
    vae = ConvVAE(latent_dim=128, channels=(8, 16, 32, 64), use_residual=False)
    vae.eval()

    z = torch.randn(4, 128)
    with torch.no_grad():
        decoded = vae.decode(z)

    assert decoded.dtype == torch.float32
    assert tuple(decoded.shape) == (4, 3, 64, 64)
    assert 0.0 <= float(decoded.min()) <= float(decoded.max()) <= 1.0

    # Display conversion produces uint8 RGB NHWC without mutating the training/eval tensor
    disp = to_display_uint8_nhwc(decoded)
    assert disp.dtype == np.uint8
    assert disp.shape == (4, 64, 64, 3)
    assert tuple(decoded.shape) == (4, 3, 64, 64)


def test_image_grids_explicit_layout_clamping_and_all_m1_grid_types(tmp_path: Path) -> None:
    """Step 2: Verify NCHW/NHWC handling, ambiguous-shape rejection, and all 4 grid PNG helpers."""
    nchw = torch.linspace(-0.2, 1.2, steps=4 * 3 * 64 * 64, dtype=torch.float32).view(4, 3, 64, 64)
    disp = to_display_uint8_nhwc(nchw)
    assert disp.shape == (4, 64, 64, 3)
    assert disp.dtype == np.uint8
    assert int(disp.min()) == 0 and int(disp.max()) == 255

    # Must reject ambiguous shapes rather than silently swapping channels
    with pytest.raises(ValueError, match="Ambiguous"):
        to_display_uint8_nhwc(np.zeros((2, 3, 3, 3), dtype=np.uint8))

    labels = np.array([0, 1, 2, 3], dtype=np.int64)
    real_png = save_real_image_grid(nchw, labels, tmp_path / "real_grid.png", nrow=2)
    prior_png = save_prior_sample_grid(nchw, tmp_path / "prior_grid.png", nrow=2)
    recon_png = save_reconstruction_grid(
        nchw, nchw.clamp(0.0, 1.0), tmp_path / "recon_grid.png", column_labels=["0", "1", "2", "3"]
    )
    cls_imgs = np.zeros((20, 64, 64, 3), dtype=np.uint8)
    cls_lbls = np.repeat(np.arange(10, dtype=np.int64), 2)
    cls_png = save_class_conditional_grid(
        cls_imgs, cls_lbls, tmp_path / "class_grid.png", samples_per_class=2
    )

    for png in (real_png, prior_png, recon_png, cls_png):
        assert png.is_file() and png.stat().st_size > 0


def test_val_comparison_manifest_matches_member2_and_frozen_val_split() -> None:
    """Step 3: Verify fixed VAL comparison manifest covers all 10 classes with zero split leakage."""
    manifest_path = resolve_path("results/milestone_1/val_comparison_manifest.json")
    meta_path = resolve_path("results/milestone_1/vae_analysis_metadata.json")
    assert manifest_path.is_file()
    assert meta_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    m2_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    mapping = load_class_mapping()
    splits = load_all_splits("data/splits")
    val_set = set(splits["val"].tolist())
    train_set = set(splits["train"].tolist())
    test_set = set(splits["test"].tolist())

    examples = manifest["val_reconstruction_examples"]
    assert len(examples) == 10
    assert [e["canonical_index"] for e in examples] == m2_meta["val_reconstruction_canonical_indices"]
    assert [e["label"] for e in examples] == list(range(10))

    for entry in examples:
        idx = int(entry["canonical_index"])
        lbl = int(entry["label"])
        assert idx in val_set
        assert idx not in train_set and idx not in test_set
        assert entry["class_name"] == mapping.label_to_name[lbl]
        assert entry["synset"] == mapping.classes[lbl].wordnet_id

    pairs = manifest["cross_class_interpolation_pairs"]
    assert [[p["index_a"], p["index_b"]] for p in pairs] == m2_meta["interpolation_canonical_pairs"]
    for pair in pairs:
        assert int(pair["index_a"]) in val_set
        assert int(pair["index_b"]) in val_set
        assert int(pair["label_a"]) != int(pair["label_b"])
