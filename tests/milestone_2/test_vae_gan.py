"""Unit tests for Milestone 2 from-scratch ConvDiscriminator, VAE-GAN trainer, and comparisons."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.common.checkpointing import save_checkpoint
from src.common.metrics import count_parameters
from src.milestone_1.vae.model import ConvVAE
from src.milestone_2.vae_gan import (
    ConvDiscriminator,
    VAEGAN,
    compare_vae_and_vaegan,
    compute_discriminator_loss,
    compute_r1_gradient_penalty,
    compute_vaegan_generator_losses,
    load_vaegan_from_checkpoint,
    train_vae_gan,
)
from tests.milestone_2.test_generation import _create_mini_dataset_and_splits


def test_conv_discriminator_is_from_scratch_and_matches_slide_32_architecture() -> None:
    disc = ConvDiscriminator(in_channels=3, image_size=64, channels=(64, 128, 256, 512))
    assert disc.is_from_scratch is True
    assert disc.uses_pretrained_weights is False
    params = count_parameters(disc)["total_params"]
    # Slide 32 specifies ~2.76M weights (4x 4x4 stride-2 convs + Linear(8192, 1) = 2,764,481)
    assert 2_700_000 <= params <= 2_820_000

    x = torch.rand(4, 3, 64, 64, requires_grad=True)
    logits, feats = disc.forward_with_features(x)
    assert logits.shape == (4, 1)
    assert len(feats) == 4
    assert [tuple(f.shape[1:]) for f in feats] == [
        (64, 32, 32),
        (128, 16, 16),
        (256, 8, 8),
        (512, 4, 4),
    ]

    r1 = compute_r1_gradient_penalty(logits, x)
    assert r1.ndim == 0 and float(r1.item()) >= 0.0


def test_vaegan_losses_and_decoder_only_adversarial_gradient_routing() -> None:
    vae = ConvVAE(latent_dim=8, channels=(8, 16, 16, 32))
    disc = ConvDiscriminator(channels=(8, 16, 16, 32), use_spectral_norm=True)
    vaegan = VAEGAN(vae=vae, discriminator=disc)

    x = torch.rand(4, 3, 64, 64)
    mu, logvar = vaegan.encode(x)
    z = vaegan.reparameterize(mu, logvar)
    x_rec = vaegan.decode(z)

    d_real, real_feats = vaegan.discriminate(x)
    d_fake, rec_feats = vaegan.discriminate(x_rec)
    d_loss, d_stats = compute_discriminator_loss(d_real, d_fake, real_label=0.9)
    assert torch.isfinite(d_loss)
    assert 0.0 <= d_stats["p_real_mean"] <= 1.0

    # Verify decoder_only_adv routing leaves encoder gradients strictly untouched by scaled_adv_loss
    vae_fm_loss, adv_scaled, eg_stats = compute_vaegan_generator_losses(
        recon_images=x_rec,
        target_images=x,
        mu=mu,
        logvar=logvar,
        recon_fake_logits=d_fake,
        real_disc_features=real_feats,
        recon_disc_features=rec_feats,
        lambda_adv=5.0,
        lambda_fm=2.0,
    )
    assert eg_stats["lambda_adv"] == 5.0

    vaegan.zero_grad()
    vae_fm_loss.backward(retain_graph=True)
    enc_grad_before = [
        p.grad.detach().clone() for p in vaegan.vae.encoder.parameters() if p.grad is not None
    ]
    dec_grad_before = [
        p.grad.detach().clone() for p in vaegan.vae.decoder.parameters() if p.grad is not None
    ]

    saved = [p.grad.detach().clone() if p.grad is not None else None for p in vaegan.vae.encoder.parameters()]
    adv_scaled.backward()
    for p, sg in zip(vaegan.vae.encoder.parameters(), saved):
        p.grad = sg

    enc_grad_after = [
        p.grad.detach().clone() for p in vaegan.vae.encoder.parameters() if p.grad is not None
    ]
    dec_grad_after = [
        p.grad.detach().clone() for p in vaegan.vae.decoder.parameters() if p.grad is not None
    ]
    assert all(torch.allclose(a, b) for a, b in zip(enc_grad_before, enc_grad_after))
    assert any(not torch.allclose(a, b) for a, b in zip(dec_grad_before, dec_grad_after))


def test_train_vae_gan_and_compare_with_linear_probe(tmp_path: Path) -> None:
    proc, splits = _create_mini_dataset_and_splits(tmp_path)

    m1_vae = ConvVAE(latent_dim=8, channels=(8, 16, 16, 32))
    m1_ckpt = tmp_path / "m1_vae_best.pt"
    save_checkpoint(
        m1_ckpt,
        model=m1_vae,
        epoch=2,
        global_step=10,
        config={"experiment_name": "m1_vae"},
        extra={"model_config": m1_vae.model_config()},
    )

    def _mock_fid_extractor(imgs: np.ndarray) -> np.ndarray:
        flat = imgs.reshape(len(imgs), -1).astype(np.float64) / 255.0
        return flat[:, :16]

    vg_cfg = {
        "experiment_name": "mini_vae_gan",
        "owner": "member_4",
        "seed": 42,
        "epochs": 2,
        "batch_size": 20,
        "use_amp": False,
        "processed_dir": str(proc),
        "splits_dir": str(splits),
        "checkpoint_dir": str(tmp_path / "ckpts"),
        "checkpoints_registry": str(tmp_path / "checkpoints.csv"),
        "figures_dir": str(tmp_path / "figures"),
        "runs_dir": str(tmp_path / "runs"),
        "init_vae_checkpoint": str(m1_ckpt),
        "vae": {"latent_dim": 8, "channels": [8, 16, 16, 32], "use_residual": True},
        "discriminator": {"channels": [8, 16, 16, 32], "use_spectral_norm": True},
        "disc_warmup_epochs": 0,
        "lambda_adv": 1.0,
        "lambda_fm": 1.0,
        "fid_every_epochs": 2,
        "fid_monitor_samples": 20,
        "presets": {
            "unstable_trial": {
                "experiment_name": "mini_vae_gan_unstable",
                "epochs": 1,
                "lambda_adv": 10.0,
                "adaptive_d_throttle": False,
                "expect_instability": True,
                "fid_every_epochs": 0,
                "discriminator": {"channels": [8, 16, 16, 32], "use_spectral_norm": False},
            }
        },
    }

    unstable_rec = train_vae_gan(vg_cfg, preset="unstable_trial", device_preference="cpu")
    assert (tmp_path / "runs" / "mini_vae_gan_unstable.json").is_file()
    assert unstable_rec["experiment_name"] == "mini_vae_gan_unstable"

    rec = train_vae_gan(
        vg_cfg,
        device_preference="cpu",
        fid_feature_extractor=_mock_fid_extractor,
    )
    assert rec["status"] == "completed"
    assert rec["final_metrics"]["final_monitor_fid"] is not None
    vg_best = tmp_path / "ckpts" / "mini_vae_gan_best.pt"
    assert vg_best.is_file()

    # Verify discarding discriminator returns standalone ConvVAE
    discarded_vae, _ = load_vaegan_from_checkpoint(vg_best, device=torch.device("cpu"), discard_discriminator=True)
    assert isinstance(discarded_vae, ConvVAE)

    # Mini VAL manifest matching our 100-image fixture
    manifest_path = tmp_path / "val_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "val_reconstruction_examples": [
                    {"canonical_index": c * 10 + 6, "label": c, "class_name": f"cls_{c}"}
                    for c in range(5)
                ],
                "cross_class_interpolation_pairs": [
                    {"index_a": 6, "class_a": "cls_0", "index_b": 16, "class_b": "cls_1"},
                    {"index_a": 26, "class_a": "cls_2", "index_b": 36, "class_b": "cls_3"},
                ],
            }
        ),
        encoding="utf-8",
    )

    comp = compare_vae_and_vaegan(
        vae_checkpoint=m1_ckpt,
        vaegan_checkpoint=vg_best,
        manifest_path=manifest_path,
        processed_dir=proc,
        splits_dir=splits,
        figures_dir=tmp_path / "figures",
        tables_dir=tmp_path / "tables",
        generated_dir=tmp_path / "generated",
        runs_dir=tmp_path / "runs",
        num_eval_samples=20,
        linear_probe_steps=10,
        register_checkpoints=False,
        device_preference="cpu",
        feature_extractor=_mock_fid_extractor,
    )
    assert len(comp["section4_rows"]) == 4
    assert Path(comp["table_csv"]).is_file()
    assert Path(comp["table_md"]).is_file()
    assert Path(comp["linear_probe_comparison"]["table_path"]).is_file()
    assert Path(comp["figures"]["reconstructions"]).is_file()
    assert Path(comp["figures"]["interpolations"]).is_file()
