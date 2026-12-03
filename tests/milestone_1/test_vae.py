"""Unit and smoke tests for Milestone 1 Convolutional VAE, config, training, and comparison."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from src.common.data_contracts import VAEModelContract
from src.common.utilities import load_yaml_config
from src.milestone_1.training import resolve_experiment_config, train_vae_experiment
from src.milestone_1.vae import (
    ConvVAE,
    compute_kl_beta,
    compute_vae_loss,
    run_one_batch_overfit_check,
)
from src.milestone_1.vae.compare_runs import (
    build_vae_comparison_table,
    plot_selected_vae_train_val_curves,
    plot_vae_training_curves,
    select_best_vae_run,
)
from src.milestone_1.vae.evaluate import load_vae_from_checkpoint


def _make_synthetic_dataset(n: int = 24, num_classes: int = 10) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    images = rng.integers(0, 256, size=(n, 64, 64, 3), dtype=np.uint8)
    labels = np.array([i % num_classes for i in range(n)], dtype=np.int64)
    return images, labels


def _write_synthetic_splits(splits_dir: Path, n: int = 24) -> None:
    splits_dir.mkdir(parents=True, exist_ok=True)
    np.save(splits_dir / "train_indices.npy", np.arange(0, 14, dtype=np.int64))
    np.save(splits_dir / "train_10pct_indices.npy", np.arange(0, 4, dtype=np.int64))
    np.save(splits_dir / "val_indices.npy", np.arange(14, 20, dtype=np.int64))
    np.save(splits_dir / "test_indices.npy", np.arange(20, n, dtype=np.int64))


def test_conv_vae_contract_shapes_range_and_gradients() -> None:
    vae = ConvVAE(latent_dim=16, channels=(8, 16, 32, 32), use_residual=True)
    assert isinstance(vae, VAEModelContract)

    x = torch.rand(4, 3, 64, 64, dtype=torch.float32)
    vae.train()
    recon, mu, logvar = vae(x)
    assert recon.shape == (4, 3, 64, 64)
    assert mu.shape == (4, 16)
    assert logvar.shape == (4, 16)
    assert float(recon.min().item()) >= 0.0
    assert float(recon.max().item()) <= 1.0

    # Reparameterization: deterministic equals mu, stochastic differs across draws
    z_det = vae.reparameterize(mu, logvar, deterministic=True)
    assert torch.equal(z_det, mu)
    z_s1 = vae.reparameterize(mu, logvar, deterministic=False)
    z_s2 = vae.reparameterize(mu, logvar, deterministic=False)
    assert not torch.allclose(z_s1, z_s2)

    loss, stats = compute_vae_loss(recon, x, mu, logvar, beta=0.5, recon_loss_type="mse")
    assert torch.isfinite(loss)
    assert abs(stats["neg_elbo_beta1"] - (stats["recon_loss"] + stats["kl_divergence"])) < 1e-4

    loss.backward()
    # Verify gradients reach BOTH latent heads (fc_mu and fc_logvar)
    assert vae.encoder.fc_mu.weight.grad is not None
    assert vae.encoder.fc_logvar.weight.grad is not None
    assert float(vae.encoder.fc_mu.weight.grad.abs().sum().item()) > 0.0
    assert float(vae.encoder.fc_logvar.weight.grad.abs().sum().item()) > 0.0

    # Eval mode must be deterministic across repeated encode() and forward() calls
    vae.eval()
    with torch.no_grad():
        mu1, lv1 = vae.encode(x)
        mu2, lv2 = vae.encode(x)
        r1, _, _ = vae(x)
        r2, _, _ = vae(x)
    assert torch.equal(mu1, mu2)
    assert torch.equal(lv1, lv2)
    assert torch.equal(r1, r2)

    samples = vae.sample(3, device=torch.device("cpu"))
    assert samples.shape == (3, 3, 64, 64)
    assert float(samples.min().item()) >= 0.0 and float(samples.max().item()) <= 1.0


def test_kl_warmup_schedule() -> None:
    assert compute_kl_beta(1, target_beta=2.0, warmup_epochs=0) == 2.0
    assert compute_kl_beta(1, target_beta=2.0, warmup_epochs=4) == 0.5
    assert compute_kl_beta(2, target_beta=2.0, warmup_epochs=4) == 1.0
    assert compute_kl_beta(4, target_beta=2.0, warmup_epochs=4) == 2.0
    assert compute_kl_beta(8, target_beta=2.0, warmup_epochs=4) == 2.0


def test_one_batch_overfit_check(tmp_path: Path) -> None:
    torch.manual_seed(0)
    batch = torch.rand(4, 3, 64, 64, dtype=torch.float32)
    tiny_vae = ConvVAE(latent_dim=16, channels=(8, 16, 32, 32), use_residual=False)
    grid_path = tmp_path / "overfit_grid.png"
    res = run_one_batch_overfit_check(
        batch,
        model=tiny_vae,
        steps=25,
        lr=3e-3,
        beta=0.05,
        device_preference="cpu",
        save_grid_path=grid_path,
    )
    assert res["final_loss"] < res["initial_loss"]
    assert grid_path.is_file() and grid_path.stat().st_size > 0


def test_vae_yaml_defines_six_controlled_experiments() -> None:
    cfg = load_yaml_config("configs/milestone_1/vae.yaml")
    exps = cfg["experiments"]
    assert len(exps) == 6

    latent_dims = {e["latent_dim"] for e in exps.values()}
    betas = {e["beta"] for e in exps.values()}
    warmups = {e["kl_warmup_epochs"] for e in exps.values()}

    assert len(latent_dims) >= 3  # default + 2 alternative latent sizes
    assert 1.0 in betas and len(betas) >= 3  # beta=1 plus 2 alternative beta values
    assert 0 in warmups and any(w > 0 for w in warmups)  # KL warm-up comparison


def test_train_resume_evaluate_and_compare_runs_smoke(tmp_path: Path) -> None:
    images, labels = _make_synthetic_dataset(24)
    splits_dir = tmp_path / "splits"
    _write_synthetic_splits(splits_dir, 24)

    base_cfg = resolve_experiment_config("configs/milestone_1/vae.yaml", "vae_default")
    base_cfg.update(
        {
            "channels": [8, 16, 32, 32],
            "use_residual": False,
            "latent_dim": 8,
            "epochs": 2,
            "batch_size": 4,
            "kl_warmup_epochs": 1,
            "num_workers": 0,
            "pin_memory": False,
            "splits_dir": str(splits_dir),
            "checkpoint_dir": str(tmp_path / "ckpts"),
            "runs_dir": str(tmp_path / "runs"),
            "checkpoints_registry": str(tmp_path / "checkpoints.csv"),
            "save_every_epochs": 1,
        }
    )

    rec1 = train_vae_experiment(
        base_cfg,
        images=images,
        labels=labels,
        device_preference="cpu",
        register_checkpoints=True,
    )
    assert rec1["status"] == "completed"
    assert len(rec1["history"]) == 2
    assert Path(rec1["checkpoint_path"]).is_file()
    assert len(rec1["checkpoint_sha256"]) == 64

    # Resume for 1 additional epoch from last checkpoint and verify cumulative time & SHA
    last_ckpt = tmp_path / "ckpts" / "vae_default_last.pt"
    resumed_cfg = dict(base_cfg, epochs=3)
    rec1_resumed = train_vae_experiment(
        resumed_cfg,
        images=images,
        labels=labels,
        resume_from=last_ckpt,
        device_preference="cpu",
        register_checkpoints=True,
    )
    assert len(rec1_resumed["history"]) == 3
    assert rec1_resumed["training_time_sec"] >= rec1["training_time_sec"]
    assert len(rec1_resumed["checkpoint_sha256"]) == 64

    loaded_vae, _ = load_vae_from_checkpoint(rec1_resumed["checkpoint_path"], device=torch.device("cpu"))
    assert isinstance(loaded_vae, VAEModelContract)
    assert loaded_vae.latent_dim == 8

    # Second quick run to test table & curve comparison
    cfg2 = dict(base_cfg, experiment_name="vae_beta_4_0", beta=4.0, epochs=3)
    rec2 = train_vae_experiment(
        cfg2,
        images=images,
        labels=labels,
        device_preference="cpu",
        register_checkpoints=True,
    )

    best = select_best_vae_run([rec1_resumed, rec2], min_active_units=0)
    table_csv = build_vae_comparison_table(
        [rec1_resumed, rec2],
        output_csv=tmp_path / "table_1_2.csv",
        selected_experiment_name=str(best["experiment_name"]),
    )
    curves_png = plot_vae_training_curves(
        [rec1_resumed, rec2],
        output_path=tmp_path / "curves.png",
    )
    sel_curves_png = plot_selected_vae_train_val_curves(
        best,
        output_path=tmp_path / "selected_train_val_curves.png",
    )
    assert table_csv.is_file()
    assert curves_png.is_file() and curves_png.stat().st_size > 0
    assert sel_curves_png.is_file() and sel_curves_png.stat().st_size > 0
    assert best["experiment_name"] in {"vae_default", "vae_beta_4_0"}

    with table_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    selected_rows = [r for r in rows if r["selected"] == "True"]
    assert len(selected_rows) == 1
    assert selected_rows[0]["experiment_name"] == best["experiment_name"]
