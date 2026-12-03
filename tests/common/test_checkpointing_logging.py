"""Unit tests for shared checkpointing, run logging, and VAE metrics."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

from src.common.checkpointing import load_checkpoint, save_checkpoint
from src.common.experiment_logging import create_run_record, load_run_record, save_run_record
from src.common.metrics import compute_active_units, evaluate_vae_on_loader
from src.common.utilities import set_global_seed
from src.milestone_1.vae import ConvVAE


def test_checkpoint_save_load_rng_and_registry(tmp_path: Path) -> None:
    set_global_seed(42)
    model = nn.Linear(8, 4)
    opt = optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(2, 8)
    loss = model(x).sum()
    loss.backward()
    opt.step()

    ckpt_path = tmp_path / "test_ckpt.pt"
    registry_path = tmp_path / "checkpoints.csv"
    saved_path, sha = save_checkpoint(
        ckpt_path,
        model=model,
        optimizer=opt,
        epoch=3,
        global_step=45,
        config={"latent_dim": 16},
        seed=42,
        metrics={"val_neg_elbo_beta1": 12.5},
        registry_path=registry_path,
        experiment_name="unit_test_run",
        milestone="milestone_1",
        owner="member_2",
        notes="smoke",
    )
    assert saved_path.is_file()
    assert len(sha) == 64

    # Advance RNG and mutate weights before restoring.
    expected_rand = torch.rand(4)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

    payload = load_checkpoint(
        saved_path,
        model=model,
        optimizer=opt,
        map_location="cpu",
        restore_rng=True,
    )
    assert payload["epoch"] == 3
    assert payload["global_step"] == 45
    assert torch.allclose(torch.rand(4), expected_rand)

    with registry_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["checkpoint"] == "test_ckpt.pt"
    assert rows[0]["sha256"] == sha


def test_run_record_schema_and_persistence(tmp_path: Path) -> None:
    template_path = Path("results/run_record_template.json")
    template_keys = set(json.loads(template_path.read_text(encoding="utf-8")).keys())

    rec = create_run_record(
        experiment_name="vae_smoke",
        milestone="milestone_1",
        owner="member_2",
        status="completed",
        seed=42,
        config={"latent_dim": 16, "beta": 1.0},
        training_time_sec=1.23,
        peak_gpu_memory_mb=0.0,
        final_metrics={"val_neg_elbo_beta1": 99.5},
        history=[{"epoch": 1, "val_neg_elbo_beta1": 99.5}],
        checkpoint_path="checkpoints/milestone_1/vae/vae_smoke_best.pt",
        notes="unit test",
    )
    assert template_keys.issubset(set(rec.keys()))

    saved = save_run_record(rec, runs_dir=tmp_path / "runs")
    loaded = load_run_record(saved)
    assert loaded["experiment_name"] == "vae_smoke"
    assert loaded["final_metrics"]["val_neg_elbo_beta1"] == 99.5


def test_compute_active_units_and_evaluate_vae_on_loader() -> None:
    # 2 active dims (high variance) and 2 collapsed dims (near-zero variance).
    mu = torch.tensor(
        [
            [2.0, -1.5, 0.001, 0.0],
            [-2.0, 1.5, -0.001, 0.0],
            [1.0, -0.5, 0.0, 0.0],
            [-1.0, 0.5, 0.001, 0.0],
        ],
        dtype=torch.float32,
    )
    active, variances = compute_active_units(mu, threshold=0.01)
    assert active == 2
    assert variances.shape == (4,)

    model = ConvVAE(latent_dim=8, channels=(8, 16, 32, 32), use_residual=False)
    imgs = torch.rand(6, 3, 64, 64, dtype=torch.float32)
    labels = torch.zeros(6, dtype=torch.int64)
    loader = DataLoader(TensorDataset(imgs, labels), batch_size=3)

    metrics = evaluate_vae_on_loader(model, loader, device=torch.device("cpu"))
    assert metrics["num_samples"] == 6
    assert metrics["latent_dim"] == 8
    assert abs(metrics["neg_elbo_beta1"] - (metrics["recon_loss"] + metrics["kl_divergence"])) < 1e-4
