"""Tests for Milestone 2 Step 4 VAE-GAN (2.76M discriminator, alternating steps, comparison)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.common.checkpointing import save_checkpoint
from src.common.metrics import count_parameters
from src.milestone_1.data.splits import DatasetSplits, save_splits
from src.milestone_1.vae.model import ConvVAE
from src.milestone_2.vae_gan import (
    ConvDiscriminator,
    VAEGAN,
    compute_discriminator_loss,
    compute_vae_gan_generator_loss,
    load_vaegan_from_checkpoint,
)
from src.milestone_2.vae_gan.compare import compare_vae_and_vaegan
from src.milestone_2.vae_gan.train import train_vae_gan


def test_conv_discriminator_param_count_and_losses() -> None:
    disc = ConvDiscriminator()
    params = count_parameters(disc)["total_params"]
    # Slide 29 exact architecture: 4 conv stages 64->128->256->512 + Linear(8192, 1) ~= 2.76M
    assert 2_700_000 <= params <= 2_820_000

    real = torch.rand(4, 3, 64, 64)
    fake = torch.rand(4, 3, 64, 64)
    r_logits, r_feats = disc.forward_features(real)
    f_logits, f_feats = disc.forward_features(fake)
    assert r_logits.shape == (4, 1)
    assert len(r_feats) == 4

    d_loss, d_stats = compute_discriminator_loss(r_logits, f_logits)
    assert torch.isfinite(d_loss) and d_stats["d_loss"] > 0.0

    mu = torch.randn(4, 16)
    logvar = torch.zeros(4, 16)
    g_loss, g_stats = compute_vae_gan_generator_loss(
        fake, real, mu, logvar, f_logits, real_features=r_feats, recon_features=f_feats
    )
    assert torch.isfinite(g_loss) and g_stats["fm_loss"] >= 0.0


def test_vaegan_train_and_compare_smoke(tmp_path: Path) -> None:
    rng = np.random.default_rng(31)
    n_per_class = 5
    images = rng.integers(0, 256, size=(10 * n_per_class, 64, 64, 3), dtype=np.uint8)
    labels = np.repeat(np.arange(10, dtype=np.int64), n_per_class)

    proc = tmp_path / "processed"
    proc.mkdir()
    np.save(proc / "images_uint8.npy", images)
    np.save(proc / "labels.npy", labels)

    splits = tmp_path / "splits"
    save_splits(
        DatasetSplits(
            train=np.concatenate([np.arange(c * n_per_class, c * n_per_class + 3) for c in range(10)]),
            train_10pct=np.concatenate([np.arange(c * n_per_class, c * n_per_class + 2) for c in range(10)]),
            val=np.concatenate([np.arange(c * n_per_class + 3, c * n_per_class + 4) for c in range(10)]),
            test=np.concatenate([np.arange(c * n_per_class + 4, c * n_per_class + 5) for c in range(10)]),
            seed=42,
            val_fraction=0.1,
            train_label_efficiency_fraction=0.1,
        ),
        labels=labels,
        splits_dir=splits,
    )

    vae = ConvVAE(latent_dim=16, channels=(8, 16, 32, 64), use_residual=False)
    m1_ckpt = tmp_path / "m1_vae.pt"
    save_checkpoint(
        m1_ckpt,
        model=vae,
        epoch=1,
        global_step=1,
        config={"recon_loss_type": "mse"},
        seed=42,
        extra={"model_config": vae.model_config()},
    )

    cfg = {
        "owner": "member_2",
        "experiment_name": "m2_vaegan_smoke",
        "seed": 42,
        "epochs": 1,
        "batch_size": 10,
        "use_amp": False,
        "processed_dir": str(proc),
        "splits_dir": str(splits),
        "checkpoint_dir": str(tmp_path / "ckpts"),
        "runs_dir": str(tmp_path / "runs"),
        "figures_dir": str(tmp_path / "figs"),
        "vae_model": vae.model_config(),
        "discriminator": {"channels": [8, 16, 32, 64], "use_spectral_norm": True},
        "losses": {"lambda_recon": 1.0, "beta_kl": 1.0, "lambda_adv": 1.0, "lambda_fm": 2.0},
        "optimizer": {"lr_g": 2e-4, "lr_d": 1e-4, "betas": [0.5, 0.999]},
    }
    rec = train_vae_gan(cfg, images=images, labels=labels, device_preference="cpu")
    assert rec["status"] == "completed"
    vg_ckpt = Path(rec["checkpoint_path"])
    assert vg_ckpt.is_file()

    # Verify discarding discriminator returns ConvVAE for generation
    gen_only, _ = load_vaegan_from_checkpoint(vg_ckpt, device=torch.device("cpu"), discard_discriminator=True)
    assert isinstance(gen_only, ConvVAE)

    manifest = {
        "val_reconstruction_examples": [
            {"canonical_index": int(c * n_per_class + 3), "label": c, "class_name": f"cls_{c}"}
            for c in range(10)
        ]
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    comp = compare_vae_and_vaegan(
        vae_checkpoint=m1_ckpt,
        vaegan_checkpoint=vg_ckpt,
        manifest_path=manifest_path,
        processed_dir=proc,
        splits_dir=splits,
        figures_dir=tmp_path / "figs",
        tables_dir=tmp_path / "tables",
        output_root=tmp_path / "generated",
        num_fid_samples=20,
        skip_fid_kid=True,
        device_preference="cpu",
    )
    assert Path(comp["reconstructions_figure"]).is_file()
    assert Path(comp["table_path"]).is_file()
    assert (tmp_path / "generated" / "m2_vaegan_conditional_10pct" / "images_uint8.npy").is_file()
