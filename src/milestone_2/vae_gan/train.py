"""Milestone 2 Step 4 training loop for Autoencoder + From-Scratch Discriminator (VAE-GAN)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import optim

from src.common.checkpointing import load_checkpoint, save_checkpoint
from src.common.experiment_logging import create_run_record, save_run_record
from src.common.metrics import evaluate_vae_on_loader
from src.common.utilities import (
    ensure_dir,
    get_device,
    get_hardware_info,
    get_peak_gpu_memory_mb,
    load_yaml_config,
    reset_peak_gpu_memory,
    resolve_path,
    set_global_seed,
)
from src.milestone_1.data import create_dataloader, load_canonical_arrays
from src.milestone_1.vae.evaluate import load_vae_from_checkpoint
from src.milestone_1.vae.model import ConvVAE
from src.milestone_2.vae_gan.losses import (
    compute_discriminator_loss,
    compute_vae_gan_generator_loss,
)
from src.milestone_2.vae_gan.model import ConvDiscriminator, VAEGAN


def _set_requires_grad(module: torch.nn.Module, flag: bool) -> None:
    for param in module.parameters():
        param.requires_grad_(flag)


def plot_vaegan_training_curves(
    history: Sequence[Mapping[str, Any]],
    *,
    output_path: str | Path = "results/milestone_2/figures/m2_vaegan_training_curves.png",
) -> Path:
    """Plot generator/discriminator/reconstruction losses and D accuracies across epochs."""
    epochs = [int(row["epoch"]) for row in history]
    d_loss = [float(row["train_d_loss"]) for row in history]
    g_adv = [float(row["train_g_adv_loss"]) for row in history]
    recon = [float(row["train_recon_loss"]) for row in history]
    d_acc = [0.5 * (float(row["d_real_acc"]) + float(row["d_fake_acc"])) for row in history]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    axes[0].plot(epochs, d_loss, label="D Loss")
    axes[0].plot(epochs, g_adv, label="G Adv Loss")
    axes[0].set_title("Adversarial Losses")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, recon, color="tab:green", label="Train Recon MSE")
    axes[1].set_title("Reconstruction Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    axes[2].plot(epochs, d_acc, color="tab:purple", label="Mean D Accuracy")
    axes[2].axhline(0.5, linestyle="--", color="gray", linewidth=1.0, label="Nash eq. (0.5)")
    axes[2].set_title("Discriminator Stability")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].grid(alpha=0.25)
    axes[2].legend()

    fig.suptitle("Milestone 2 Step 4 — VAE-GAN Training & Stability Monitor", fontweight="bold")
    fig.tight_layout()
    out = resolve_path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def train_vae_gan(
    config: Mapping[str, Any],
    *,
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    init_vae_checkpoint: Optional[str | Path] = None,
    resume_from: Optional[str | Path] = None,
    device_preference: Optional[str] = None,
) -> dict[str, Any]:
    """Train encoder+decoder+from-scratch discriminator using alternating updates."""
    cfg = dict(config)
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)
    dev = get_device(device_preference)
    amp_enabled = bool(cfg.get("use_amp", True) and dev.type == "cuda")

    if images is None or labels is None:
        images, labels = load_canonical_arrays(cfg.get("processed_dir", "data/processed"))

    batch_size = int(cfg.get("batch_size", 128))
    num_workers = int(cfg.get("num_workers", 0))
    pin_memory = bool(cfg.get("pin_memory", False)) and dev.type == "cuda"

    train_loader = create_dataloader(
        split="train",
        batch_size=batch_size,
        images=images,
        labels=labels,
        splits_dir=cfg.get("splits_dir", "data/splits"),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        seed=seed,
    )
    val_loader = create_dataloader(
        split="val",
        batch_size=batch_size,
        images=images,
        labels=labels,
        splits_dir=cfg.get("splits_dir", "data/splits"),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    vae_cfg = cfg.get("vae_model", {})
    disc_cfg = cfg.get("discriminator", {})
    if init_vae_checkpoint is not None:
        vae, _ = load_vae_from_checkpoint(init_vae_checkpoint, device=dev)
    else:
        vae = ConvVAE.from_config(vae_cfg).to(dev)
    disc = ConvDiscriminator(
        in_channels=vae.in_channels,
        image_size=vae.image_size,
        channels=tuple(disc_cfg.get("channels", (64, 128, 256, 512))),
        leaky_slope=float(disc_cfg.get("leaky_slope", 0.2)),
        use_spectral_norm=bool(disc_cfg.get("use_spectral_norm", True)),
    ).to(dev)
    model = VAEGAN(vae=vae, discriminator=disc).to(dev)

    loss_cfg = cfg.get("losses", {})
    lambda_recon = float(loss_cfg.get("lambda_recon", 1.0))
    beta_kl = float(loss_cfg.get("beta_kl", 1.0))
    lambda_adv = float(loss_cfg.get("lambda_adv", 2.0))
    lambda_fm = float(loss_cfg.get("lambda_fm", 5.0))
    recon_loss_type = str(loss_cfg.get("recon_loss_type", "mse")).lower()
    real_smoothing = float(loss_cfg.get("real_label_smoothing", 0.9))

    opt_cfg = cfg.get("optimizer", {})
    betas = tuple(float(b) for b in opt_cfg.get("betas", (0.5, 0.999)))
    opt_g = optim.Adam(
        model.vae.parameters(),
        lr=float(opt_cfg.get("lr_g", 2e-4)),
        betas=(betas[0], betas[1]),
    )
    opt_d = optim.Adam(
        model.discriminator.parameters(),
        lr=float(opt_cfg.get("lr_d", 1e-4)),
        betas=(betas[0], betas[1]),
    )

    scaler_g = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    scaler_d = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    epochs = int(cfg.get("epochs", 40))
    grad_clip_norm = float(cfg.get("grad_clip_norm", 5.0))
    d_steps_per_g = int(cfg.get("d_steps_per_g", 1))
    use_prior_fake_for_d = bool(loss_cfg.get("use_prior_fake_for_d", True))

    run_name = str(cfg.get("experiment_name", "m2_vae_gan"))
    ckpt_dir = resolve_path(cfg.get("checkpoint_dir", "checkpoints/milestone_2/vae_gan"))
    runs_dir = resolve_path(cfg.get("runs_dir", "results/runs"))
    figures_dir = resolve_path(cfg.get("figures_dir", "results/milestone_2/figures"))
    best_ckpt_path = ckpt_dir / f"{run_name}_best.pt"
    last_ckpt_path = ckpt_dir / f"{run_name}_last.pt"

    start_epoch = 1
    global_step = 0
    best_val_recon = float("inf")
    best_ckpt_sha = ""
    history: list[dict[str, Any]] = []
    prior_time_sec = 0.0

    if resume_from is not None:
        payload = load_checkpoint(resume_from, model=model, map_location=dev, restore_rng=True)
        start_epoch = int(payload.get("epoch", 0)) + 1
        global_step = int(payload.get("global_step", 0))
        extra = payload.get("extra", {})
        history = list(extra.get("history", []))
        best_val_recon = float(extra.get("best_val_recon", float("inf")))
        best_ckpt_sha = str(extra.get("best_ckpt_sha", ""))
        prior_time_sec = float(extra.get("cumulative_time_sec", 0.0))
        if "opt_g_state_dict" in extra:
            opt_g.load_state_dict(extra["opt_g_state_dict"])
        if "opt_d_state_dict" in extra:
            opt_d.load_state_dict(extra["opt_d_state_dict"])

    reset_peak_gpu_memory(dev)
    t0 = time.perf_counter()
    stability_warnings: list[str] = []

    try:
        for epoch in range(start_epoch, epochs + 1):
            model.train()
            sums = {
                "d_loss": 0.0,
                "d_real_acc": 0.0,
                "d_fake_acc": 0.0,
                "g_total_loss": 0.0,
                "recon_loss": 0.0,
                "kl_loss": 0.0,
                "g_adv_loss": 0.0,
                "fm_loss": 0.0,
            }
            n_batches = 0

            for real_x, _ in train_loader:
                real_x = real_x.to(dev, non_blocking=True)
                bs = int(real_x.shape[0])

                # --- Step A: Update Discriminator ---
                _set_requires_grad(model.discriminator, True)
                for _ in range(d_steps_per_g):
                    opt_d.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                            recon_det, _, _ = model.vae(real_x)
                            z_prior = torch.randn(bs, model.latent_dim, device=dev)
                            prior_det = model.vae.decode(z_prior) if use_prior_fake_for_d else None
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                        d_real_logits, _ = model.discriminate(real_x)
                        d_fake_recon_logits, _ = model.discriminate(recon_det)
                        d_fake_prior_logits = (
                            model.discriminate(prior_det)[0] if prior_det is not None else None
                        )
                    d_loss, d_stats = compute_discriminator_loss(
                        d_real_logits,
                        d_fake_recon_logits,
                        d_fake_prior_logits=d_fake_prior_logits,
                        real_label_smoothing=real_smoothing,
                    )
                    if not torch.isfinite(d_loss):
                        raise FloatingPointError(f"Non-finite D loss at epoch {epoch}, step {global_step}.")
                    scaler_d.scale(d_loss).backward()
                    if grad_clip_norm > 0:
                        scaler_d.unscale_(opt_d)
                        torch.nn.utils.clip_grad_norm_(model.discriminator.parameters(), grad_clip_norm)
                    scaler_d.step(opt_d)
                    scaler_d.update()

                # --- Step B: Update Encoder + Decoder (Discriminator frozen) ---
                _set_requires_grad(model.discriminator, False)
                opt_g.zero_grad(set_to_none=True)
                z_prior_g = torch.randn(bs, model.latent_dim, device=dev)
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                    recon_x, mu, logvar = model.vae(real_x)
                    prior_x = model.vae.decode(z_prior_g) if use_prior_fake_for_d else None
                    _, real_feats = model.discriminate(real_x)
                    d_recon_logits, recon_feats = model.discriminate(recon_x)
                    d_prior_logits = model.discriminate(prior_x)[0] if prior_x is not None else None

                g_loss, g_stats = compute_vae_gan_generator_loss(
                    recon_x,
                    real_x,
                    mu,
                    logvar,
                    d_recon_logits,
                    d_prior_logits=d_prior_logits,
                    real_features=real_feats,
                    recon_features=recon_feats,
                    lambda_recon=lambda_recon,
                    beta_kl=beta_kl,
                    lambda_adv=lambda_adv,
                    lambda_fm=lambda_fm,
                    recon_loss_type=recon_loss_type,  # type: ignore[arg-type]
                )
                if not torch.isfinite(g_loss):
                    raise FloatingPointError(f"Non-finite G loss at epoch {epoch}, step {global_step}.")
                scaler_g.scale(g_loss).backward()
                if grad_clip_norm > 0:
                    scaler_g.unscale_(opt_g)
                    torch.nn.utils.clip_grad_norm_(model.vae.parameters(), grad_clip_norm)
                scaler_g.step(opt_g)
                scaler_g.update()

                global_step += 1
                n_batches += 1
                for k, v in d_stats.items():
                    if k in sums:
                        sums[k] += v
                for k, v in g_stats.items():
                    if k in sums:
                        sums[k] += v

            # Epoch validation & diversity (mode-collapse) telemetry.
            model.eval()
            val_metrics = evaluate_vae_on_loader(
                model.vae,
                val_loader,
                device=dev,
                recon_loss_type=recon_loss_type,  # type: ignore[arg-type]
            )
            with torch.no_grad():
                probe_z = torch.randn(min(32, batch_size), model.latent_dim, device=dev)
                probe_imgs = model.vae.decode(probe_z)
                sample_pixel_std = float(probe_imgs.std(dim=0).mean().item())

            avg = {k: round(v / max(n_batches, 1), 6) for k, v in sums.items()}
            if avg["d_real_acc"] > 0.95 and avg["d_fake_acc"] > 0.95:
                stability_warnings.append(
                    f"epoch {epoch}: discriminator overpowering (acc real={avg['d_real_acc']:.2f}, fake={avg['d_fake_acc']:.2f})"
                )
            if sample_pixel_std < 0.03:
                stability_warnings.append(
                    f"epoch {epoch}: low across-sample diversity std={sample_pixel_std:.4f} (possible collapse)"
                )

            row = {
                "epoch": epoch,
                "step": global_step,
                "train_d_loss": avg["d_loss"],
                "train_g_total_loss": avg["g_total_loss"],
                "train_g_adv_loss": avg["g_adv_loss"],
                "train_fm_loss": avg["fm_loss"],
                "train_recon_loss": avg["recon_loss"],
                "train_kl_loss": avg["kl_loss"],
                "d_real_acc": avg["d_real_acc"],
                "d_fake_acc": avg["d_fake_acc"],
                "val_recon_error": val_metrics["recon_loss"],
                "val_kl_divergence": val_metrics["kl_divergence"],
                "val_active_units": val_metrics["active_units"],
                "prior_diversity_std": round(sample_pixel_std, 6),
            }
            history.append(row)

            val_recon = float(val_metrics["recon_loss"])
            if val_recon < best_val_recon:
                best_val_recon = val_recon
                _, best_ckpt_sha = save_checkpoint(
                    best_ckpt_path,
                    model=model,
                    epoch=epoch,
                    global_step=global_step,
                    config=cfg,
                    seed=seed,
                    metrics=row,
                    extra={
                        "model_config": model.model_config(),
                        "history": history,
                        "best_val_recon": best_val_recon,
                    },
                )

            save_checkpoint(
                last_ckpt_path,
                model=model,
                epoch=epoch,
                global_step=global_step,
                config=cfg,
                seed=seed,
                metrics=row,
                extra={
                    "model_config": model.model_config(),
                    "history": history,
                    "best_val_recon": best_val_recon,
                    "best_ckpt_sha": best_ckpt_sha,
                    "cumulative_time_sec": prior_time_sec + (time.perf_counter() - t0),
                    "opt_g_state_dict": opt_g.state_dict(),
                    "opt_d_state_dict": opt_d.state_dict(),
                },
            )

        plot_vaegan_training_curves(
            history, output_path=figures_dir / f"{run_name}_training_curves.png"
        )
        total_sec = prior_time_sec + (time.perf_counter() - t0)
        peak_mb = get_peak_gpu_memory_mb(dev)
        final_row = history[-1]
        final_metrics = {
            "best_val_recon_error": best_val_recon,
            "final_val_recon_error": final_row["val_recon_error"],
            "final_val_kl_divergence": final_row["val_kl_divergence"],
            "final_val_active_units": final_row["val_active_units"],
            "final_d_real_acc": final_row["d_real_acc"],
            "final_d_fake_acc": final_row["d_fake_acc"],
            "final_prior_diversity_std": final_row["prior_diversity_std"],
            "stability_warnings": stability_warnings[-10:],
        }
        record = create_run_record(
            experiment_name=run_name,
            milestone="milestone_2",
            owner=str(cfg.get("owner", "member_2")),
            status="completed",
            seed=seed,
            config=cfg,
            training_time_sec=total_sec,
            peak_gpu_memory_mb=peak_mb,
            final_metrics=final_metrics,
            history=history,
            checkpoint_path=str(best_ckpt_path),
            checkpoint_sha256=best_ckpt_sha,
            hardware={**get_hardware_info(dev), "use_amp": amp_enabled},
            notes="; ".join(stability_warnings[:5]) if stability_warnings else "",
        )
        save_run_record(record, runs_dir=runs_dir)
        return record
    except Exception as exc:
        fail_record = create_run_record(
            experiment_name=run_name,
            milestone="milestone_2",
            owner=str(cfg.get("owner", "member_2")),
            status="failed",
            seed=seed,
            config=cfg,
            training_time_sec=prior_time_sec + (time.perf_counter() - t0),
            peak_gpu_memory_mb=get_peak_gpu_memory_mb(dev),
            final_metrics={"best_val_recon_error": best_val_recon},
            history=history,
            notes=f"Failed cleanly at epoch {len(history) + 1}: {exc!r}",
        )
        save_run_record(fail_record, runs_dir=runs_dir)
        raise


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train Milestone 2 Step 4 VAE-GAN from scratch.")
    parser.add_argument("--config", type=str, default="configs/milestone_2/vae_gan.yaml")
    parser.add_argument("--init-vae", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    cfg = load_yaml_config(args.config)
    rec = train_vae_gan(
        cfg,
        init_vae_checkpoint=args.init_vae,
        resume_from=args.resume,
        device_preference=args.device,
    )
    print(json.dumps(rec["final_metrics"], indent=2))


if __name__ == "__main__":
    main()
