"""Integration smoke tests for Milestone 1 VAE latent export and latent space analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.common.checkpointing import save_checkpoint
from src.milestone_1.latent_analysis import run_latent_analysis
from src.milestone_1.vae import ConvVAE, export_latent_representations


def _make_disjoint_fixture(tmp_path: Path) -> tuple[np.ndarray, np.ndarray, Path, Path]:
    rng = np.random.default_rng(7)
    images = rng.integers(0, 256, size=(40, 64, 64, 3), dtype=np.uint8)
    labels = np.array([i % 10 for i in range(40)], dtype=np.int64)

    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    np.save(splits_dir / "train_indices.npy", np.arange(0, 10, dtype=np.int64))
    np.save(splits_dir / "train_10pct_indices.npy", np.arange(0, 5, dtype=np.int64))
    np.save(splits_dir / "val_indices.npy", np.arange(10, 30, dtype=np.int64))
    np.save(splits_dir / "test_indices.npy", np.arange(30, 40, dtype=np.int64))

    model = ConvVAE(latent_dim=8, channels=(8, 16, 32, 32), use_residual=False)
    ckpt_path, _ = save_checkpoint(
        tmp_path / "vae_test_best.pt",
        model=model,
        epoch=5,
        global_step=25,
        config={"latent_dim": 8, "channels": [8, 16, 32, 32], "use_residual": False},
        extra={"model_config": model.model_config()},
    )
    return images, labels, splits_dir, ckpt_path


def test_export_latent_representations_matches_split_counts_and_order(tmp_path: Path) -> None:
    images, labels, splits_dir, ckpt_path = _make_disjoint_fixture(tmp_path)

    out_dir_1 = tmp_path / "latents_1"
    manifest_1 = export_latent_representations(
        ckpt_path,
        splits=("train", "train_10pct", "val", "test"),
        splits_dir=splits_dir,
        output_dir=out_dir_1,
        batch_size=4,
        images=images,
        labels=labels,
        device_preference="cpu",
    )
    assert Path(manifest_1["manifest_path"]).is_file()
    assert manifest_1["latent_dim"] == 8

    expected_splits = {
        "train": np.arange(0, 10, dtype=np.int64),
        "train_10pct": np.arange(0, 5, dtype=np.int64),
        "val": np.arange(10, 30, dtype=np.int64),
        "test": np.arange(30, 40, dtype=np.int64),
    }
    for split_name, expected_idx in expected_splits.items():
        data = np.load(out_dir_1 / f"{split_name}_latents.npz")
        assert data["mu"].shape == (len(expected_idx), 8)
        assert data["mu"].dtype == np.float32
        assert np.array_equal(data["canonical_indices"], expected_idx)
        assert np.array_equal(data["labels"], labels[expected_idx])

    # Second export must produce identical deterministic mu arrays
    out_dir_2 = tmp_path / "latents_2"
    export_latent_representations(
        ckpt_path,
        splits=("val",),
        splits_dir=splits_dir,
        output_dir=out_dir_2,
        batch_size=4,
        images=images,
        labels=labels,
        device_preference="cpu",
    )
    val_1 = np.load(out_dir_1 / "val_latents.npz")["mu"]
    val_2 = np.load(out_dir_2 / "val_latents.npz")["mu"]
    assert np.array_equal(val_1, val_2)


def test_run_latent_analysis_outputs_all_figures_and_metadata(tmp_path: Path) -> None:
    images, labels, splits_dir, ckpt_path = _make_disjoint_fixture(tmp_path)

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
