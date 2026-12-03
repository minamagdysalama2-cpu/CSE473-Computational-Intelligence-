"""Integration smoke tests for Milestone 1 VAE latent space analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.common.checkpointing import save_checkpoint
from src.milestone_1.latent_analysis import run_latent_analysis
from src.milestone_1.vae import ConvVAE


def test_run_latent_analysis_outputs_all_figures_and_metadata(tmp_path: Path) -> None:
    # Build 30 synthetic RGB images across all 10 classes (3 per class).
    rng = np.random.default_rng(7)
    images = rng.integers(0, 256, size=(30, 64, 64, 3), dtype=np.uint8)
    labels = np.array([i % 10 for i in range(30)], dtype=np.int64)

    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    np.save(splits_dir / "train_indices.npy", np.arange(0, 10, dtype=np.int64))
    np.save(splits_dir / "train_10pct_indices.npy", np.arange(0, 5, dtype=np.int64))
    np.save(splits_dir / "val_indices.npy", np.arange(10, 30, dtype=np.int64))
    np.save(splits_dir / "test_indices.npy", np.arange(0, 10, dtype=np.int64))

    model = ConvVAE(latent_dim=8, channels=(8, 16, 32, 32), use_residual=False)
    ckpt_path, _ = save_checkpoint(
        tmp_path / "vae_test_best.pt",
        model=model,
        epoch=5,
        global_step=25,
        config={"latent_dim": 8, "channels": [8, 16, 32, 32], "use_residual": False},
        extra={"model_config": model.model_config()},
    )

    meta = run_latent_analysis(
        ckpt_path,
        splits_dir=splits_dir,
        figures_dir=tmp_path / "figures",
        metadata_out=tmp_path / "vae_analysis_metadata.json",
        projection_method="tsne",
        num_traversal_dims=4,
        num_interpolation_pairs=3,
        seed=42,
        images=images,
        labels=labels,
        device_preference="cpu",
    )

    assert len(meta["val_reconstruction_canonical_indices"]) == 10
    assert len(meta["traversed_active_dims"]) == 4
    assert len(meta["interpolation_canonical_pairs"]) == 3
    assert "closest_centroid_pairs" in meta["overlap_analysis"]
    assert "most_confused_neighbor_pairs" in meta["overlap_analysis"]

    for fig_path in meta["figures"].values():
        p = Path(fig_path)
        assert p.is_file() and p.stat().st_size > 0
