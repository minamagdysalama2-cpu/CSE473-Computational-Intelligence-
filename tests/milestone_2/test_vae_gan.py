"""Unit tests for Milestone 2 VAE-GAN model, D/G step isolation, training, resume, and tables."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from torch import optim

from src.common.checkpointing import save_checkpoint
from src.milestone_1.vae.model import ConvVAE
from src.milestone_2.vae_gan.model import ConvDiscriminator, VAEGAN
from src.milestone_2.vae_gan.sample import run_vae_gan_evaluation_and_export
from src.milestone_2.vae_gan.train import (
    load_vae_gan_from_checkpoint,
    train_vae_gan,
    train_vae_gan_step,
)


def _tiny_vae_gan() -> VAEGAN:
    vae = ConvVAE(latent_dim=16, channels=(8, 16, 32, 64), use_residual=False)
    disc = ConvDiscriminator(channels=(8, 16, 32, 64), use_spectral_norm=True)
    return VAEGAN(vae=vae, discriminator=disc)


def test_conv_discriminator_shape_and_gradients() -> None:
    disc = ConvDiscriminator(channels=(8, 16, 32, 64), use_spectral_norm=True)
    x = torch.rand(4, 3, 64, 64, requires_grad=True)
    logits, feats = disc.forward_with_features(x)

    assert tuple(logits.shape) == (4, 1)
    assert len(feats) == 4
    loss = logits.mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in disc.parameters())


def test_vae_gan_strict_d_and_g_parameter_update_isolation() -> None:
    """Confirm D step never updates VAE weights and G step never updates D weights."""
    torch.manual_seed(42)
    model = _tiny_vae_gan()
    opt_g = optim.Adam(model.vae.parameters(), lr=1e-3)
    opt_d = optim.Adam(model.discriminator.parameters(), lr=1e-3)
    batch = torch.rand(4, 3, 64, 64)

    vae_before = {k: v.detach().clone() for k, v in model.vae.state_dict().items()}
    disc_before = {k: v.detach().clone() for k, v in model.discriminator.state_dict().items()}

    # 1. D-only step
    d_stats = train_vae_gan_step(
        model,
        batch,
        opt_g=opt_g,
        opt_d=opt_d,
        update_d=True,
        update_g=False,
    )
    assert "d_loss" in d_stats
    for k, v in model.vae.state_dict().items():
        assert torch.equal(v, vae_before[k]), f"VAE param {k} unexpectedly changed during D step!"
    assert any(
        not torch.equal(v, disc_before[k])
        for k, v in model.discriminator.state_dict().items()
        if v.is_floating_point()
    ), "Discriminator weights did not update during D step."

    # 2. G-only step
    vae_mid = {k: v.detach().clone() for k, v in model.vae.state_dict().items()}
    disc_mid = {k: v.detach().clone() for k, v in model.discriminator.state_dict().items()}

    g_stats = train_vae_gan_step(
        model,
        batch,
        opt_g=opt_g,
        opt_d=opt_d,
        update_d=False,
        update_g=True,
    )
    assert "total_g_loss" in g_stats
    # Note: SpectralNorm updates running buffers `weight_u`/`weight_v` during forward even when frozen;
    # trainable parameter tensors must remain strictly identical.
    for name, param in model.discriminator.named_parameters():
        assert torch.equal(param.detach(), disc_mid[name]), (
            f"Discriminator trainable param {name} unexpectedly changed during G step!"
        )
        assert param.requires_grad is True
    assert any(
        not torch.equal(v, vae_mid[k])
        for k, v in model.vae.state_dict().items()
        if v.is_floating_point()
    ), "VAE weights did not update during G step."


def test_vae_gan_train_resume_and_evaluation_end_to_end(tmp_path: Path) -> None:
    """Smoke-test 2-epoch train + 1-epoch resume + Table 2.3/2.4 + Member 3 handoff."""
    rng = np.random.default_rng(7)
    # 10 classes * 12 samples = 120 images (8 train, 2 val, 2 test per class; 2 train_10pct per class)
    images = rng.integers(0, 256, size=(120, 64, 64, 3), dtype=np.uint8)
    labels = np.repeat(np.arange(10, dtype=np.int64), 12)

    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True)
    np.save(processed_dir / "images_uint8.npy", images)
    np.save(processed_dir / "labels.npy", labels)

    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True)
    train_idx, train_10_idx, val_idx, test_idx = [], [], [], []
    for c in range(10):
        base = c * 12
        train_idx.extend(range(base, base + 8))
        train_10_idx.extend(range(base, base + 2))
        val_idx.extend(range(base + 8, base + 10))
        test_idx.extend(range(base + 10, base + 12))
    np.save(splits_dir / "train_indices.npy", np.array(train_idx, dtype=np.int64))
    np.save(splits_dir / "train_10pct_indices.npy", np.array(train_10_idx, dtype=np.int64))
    np.save(splits_dir / "val_indices.npy", np.array(val_idx, dtype=np.int64))
    np.save(splits_dir / "test_indices.npy", np.array(test_idx, dtype=np.int64))

    # Save a tiny Milestone 1 VAE checkpoint for warm-start & comparison
    tiny_vae = ConvVAE(latent_dim=16, channels=(8, 16, 32, 64), use_residual=False)
    m1_ckpt = tmp_path / "m1_vae_best.pt"
    save_checkpoint(
        m1_ckpt,
        model=tiny_vae,
        epoch=1,
        global_step=1,
        config={"latent_dim": 16, "channels": [8, 16, 32, 64], "use_residual": False},
        extra={"model_config": tiny_vae.model_config()},
    )

    cfg = {
        "data": {
            "processed_dir": str(processed_dir),
            "splits_dir": str(splits_dir),
            "num_workers": 0,
            "pin_memory": False,
            "analysis_metadata": str(tmp_path / "nonexistent_meta.json"),
        },
        "init_from_vae": {
            "checkpoint_path": str(m1_ckpt),
            "latent_dim": 16,
            "channels": [8, 16, 32, 64],
            "use_residual": False,
        },
        "discriminator": {
            "in_channels": 3,
            "channels": [8, 16, 32, 64],
            "use_spectral_norm": True,
            "leaky_relu_slope": 0.2,
        },
        "training": {
            "seed": 42,
            "epochs": 2,
            "batch_size": 16,
            "use_amp": False,
            "lr_generator": 2e-4,
            "lr_discriminator": 1e-4,
            "betas": [0.5, 0.999],
            "weight_decay": 0.0,
            "grad_clip_norm": 1.0,
            "d_steps_per_g_step": 1,
            "real_label_smoothing": 0.9,
            "recon_loss_type": "mse",
            "beta_kl": 1.0,
            "lambda_recon": 1.0,
            "lambda_adv": 1.0,
            "lambda_fm": 2.0,
            "use_prior_fakes_in_d": True,
            "fid_eval_every_epochs": 1,
            "fid_eval_num_samples": 16,
            "save_every_epochs": 1,
            "checkpoint_dir": str(tmp_path / "ckpt_gan"),
            "runs_dir": str(tmp_path / "runs"),
            "checkpoints_registry": str(tmp_path / "checkpoints.csv"),
        },
        "generation": {
            "seed": 42,
            "fid_kid_num_samples": 20,
            "synthetic_export_100pct_per_class": 10,
            "synthetic_export_10pct_per_class": 4,
            "output_root": str(tmp_path / "generated"),
            "figures_dir": str(tmp_path / "figures"),
            "tables_dir": str(tmp_path / "tables"),
        },
    }

    fake_fids = [180.0, 150.0, 130.0]

    def _mock_fid(_model: VAEGAN, epoch: int) -> float:
        return fake_fids[min(epoch - 1, len(fake_fids) - 1)]

    res1 = train_vae_gan(
        cfg,
        device_preference="cpu",
        compute_fid_fn=_mock_fid,
        experiment_name="smoke_vae_gan",
    )
    assert res1["status"] == "completed"
    assert len(res1["history"]) == 2
    assert Path(res1["best_checkpoint"]).is_file()
    assert Path(res1["last_checkpoint"]).is_file()
    assert Path(res1["run_record_path"]).is_file()

    # Resume to epoch 3
    res2 = train_vae_gan(
        cfg,
        resume_from=res1["last_checkpoint"],
        epochs_override=3,
        device_preference="cpu",
        compute_fid_fn=_mock_fid,
        experiment_name="smoke_vae_gan",
    )
    assert len(res2["history"]) == 3
    assert res2["final_metrics"]["best_epoch"] == 3

    reloaded, payload = load_vae_gan_from_checkpoint(res2["best_checkpoint"], device=torch.device("cpu"))
    assert reloaded.latent_dim == 16
    assert payload["epoch"] == 3

    # End-to-end evaluation & Table 2.3 / Table 2.4 export (skipping Inception download on CPU test)
    eval_res = run_vae_gan_evaluation_and_export(
        cfg,
        vae_checkpoint=m1_ckpt,
        vae_gan_checkpoint=res2["best_checkpoint"],
        vae_generation_run_json=None,
        vae_gan_run_json=res2["run_record_path"],
        vae_train_run_json=None,
        skip_fid_kid=True,
        device_preference="cpu",
    )
    t23 = Path(eval_res["table_2_3_path"])
    t24 = Path(eval_res["table_2_4_path"])
    assert t23.is_file()
    assert t24.is_file()

    with t23.open("r", encoding="utf-8") as fh:
        rows_23 = list(csv.DictReader(fh))
    assert len(rows_23) == 4
    with t24.open("r", encoding="utf-8") as fh:
        rows_24 = list(csv.DictReader(fh))
    assert len(rows_24) == 2
    assert eval_res["handoff_validation"]["train_100pct_ratio_1_total_samples"] == 160
    assert eval_res["handoff_validation"]["train_10pct_ratio_1_total_samples"] == 40
    for fig_path in eval_res["figures"].values():
        assert fig_path is not None and Path(fig_path).is_file()
