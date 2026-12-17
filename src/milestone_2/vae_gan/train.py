"""Alternating VAE-GAN training loop with stability monitoring, periodic FID, and failed-run logging."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import optim

from src.common.checkpointing import load_checkpoint, save_checkpoint
from src.common.experiment_logging import create_run_record, save_run_record
from src.common.metrics import count_parameters, evaluate_vae_on_loader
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
from src.milestone_1.data import create_dataloader, load_canonical_arrays, load_split_indices
from src.milestone_1.evaluation.image_grids import to_display_uint8_nhwc
from src.milestone_1.vae.losses import compute_kl_beta
from src.milestone_2.generation.metrics import InceptionPool3Extractor, compute_fid_and_kid
from src.milestone_2.vae_gan.losses import (
    compute_discriminator_loss,
    compute_r1_gradient_penalty,
    compute_vaegan_generator_losses,
)
from src.milestone_2.vae_gan.model import build_vaegan_from_config


def plot_vaegan_training_curves(
    history: Sequence[Mapping[str, Any]],
    *,
    output_path: str | Path,
    title: str = "Milestone 2 VAE-GAN Adversarial Training Dynamics",
) -> Path:
    """Plot 4-panel training diagnostics: D/G losses, P(real)/P(fake), VAL recon/KL, and FID/diversity."""
    epochs = [int(r["epoch"]) for r in history]
    d_loss = [float(r["train_d_loss"]) for r in history]
    g_adv = [float(r["train_g_adv_raw"]) for r in history]
    fm_loss = [float(r["train_fm_raw"]) for r in history]
    p_real = [float(r["p_real_mean"]) for r in history]
    p_fake = [float(r["p_fake_mean"]) for r in history]
    val_pix = [float(r["val_recon_mse_per_pixel"]) for r in history]
    val_kl = [float(r["val_kl_divergence"]) for r in history]
    div_std = [float(r["prior_sample_pixel_std"]) for r in history]

    fid_epochs = [int(r["epoch"]) for r in history if r.get("monitor_fid") is not None]
    fid_vals = [float(r["monitor_fid"]) for r in history if r.get("monitor_fid") is not None]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2))

    # Panel 1: Adversarial & Feature-Matching Losses
    axes[0, 0].plot(epochs, d_loss, marker="o", markersize=3.5, label="D Loss (BCE)")
    axes[0, 0].plot(epochs, g_adv, marker="s", markersize=3.5, label="G Adv Loss (raw)")
    axes[0, 0].plot(epochs, fm_loss, marker="^", markersize=3.5, label="Disc Feature Matching (L1)")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].set_title("Discriminator, Generator & Feature-Matching Losses")
    axes[0, 0].grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8.5)

    # Panel 2: Discriminator Output Probabilities (Early Dominance Check)
    axes[0, 1].plot(epochs, p_real, marker="o", markersize=3.5, label="Mean P(real) = σ(D(x))")
    axes[0, 1].plot(epochs, p_fake, marker="s", markersize=3.5, label="Mean P(fake) = σ(D(x̂))")
    axes[0, 1].axhline(0.5, color="gray", linestyle="--", linewidth=1.0, label="Equilibrium (0.5)")
    axes[0, 1].set_ylim(-0.02, 1.02)
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Probability")
    axes[0, 1].set_title("Discriminator Balance & Dominance Monitor")
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].legend(fontsize=8.5)

    # Panel 3: VAL Per-Pixel Reconstruction MSE & KL Divergence
    ax_pix = axes[1, 0]
    ax_kl = ax_pix.twinx()
    l1 = ax_pix.plot(epochs, val_pix, color="#1f77b4", marker="o", markersize=3.5, label="VAL MSE / pixel")
    l2 = ax_kl.plot(epochs, val_kl, color="#ff7f0e", marker="s", markersize=3.5, linestyle="--", label="VAL KL")
    ax_pix.set_xlabel("Epoch")
    ax_pix.set_ylabel("VAL Per-Pixel MSE (in [0, 1])", color="#1f77b4")
    ax_kl.set_ylabel("VAL KL Divergence (nats)", color="#ff7f0e")
    ax_pix.set_title("VAL Reconstruction Fidelity & Latent Regularization")
    ax_pix.grid(alpha=0.25)
    lines = l1 + l2
    ax_pix.legend(lines, [ln.get_label() for ln in lines], fontsize=8.5, loc="best")

    # Panel 4: Periodic FID during VAE-GAN training (+ Prior Diversity Std)
    ax_div = axes[1, 1]
    if fid_vals:
        ax_div.plot(fid_epochs, fid_vals, color="#2ca02c", marker="D", markersize=4.5, label="Monitor FID (vs TRAIN)")
        ax_div.set_ylabel("Monitor FID (lower is better)", color="#2ca02c")
        ax_div2 = ax_div.twinx()
        ax_div2.plot(
            epochs, div_std, color="#9467bd", linestyle=":", marker=".", label="Prior Pixel Diversity σ"
        )
        ax_div2.set_ylabel("Prior Sample Diversity σ", color="#9467bd")
        ax_div.set_title("FID & Sample Diversity During VAE-GAN Training")
    else:
        ax_div.plot(epochs, div_std, color="#9467bd", marker="o", markersize=3.5, label="Prior Pixel Diversity σ")
        ax_div.axhline(0.03, color="crimson", linestyle="--", linewidth=1.0, label="Mode-Collapse Floor")
        ax_div.set_ylabel("Prior Sample Diversity σ")
        ax_div.set_title("Mode-Collapse Diversity Monitor During Training")
        ax_div.legend(fontsize=8.5)
    ax_div.set_xlabel("Epoch")
    ax_div.grid(alpha=0.25)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

    out = resolve_path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def resolve_vaegan_experiment_config(
    raw_cfg: Mapping[str, Any],
    preset: Optional[str] = None,
) -> dict[str, Any]:
    """Merge shared defaults with an optional named preset (`stable` or `unstable_trial`)."""
    merged = {k: v for k, v in raw_cfg.items() if k != "presets"}
    presets = raw_cfg.get("presets", {})
    if preset:
        if not isinstance(presets, Mapping) or preset not in presets:
            avail = ", ".join(sorted(presets.keys())) if isinstance(presets, Mapping) else "none"
            raise KeyError(f"Unknown VAE-GAN preset {preset!r}. Available: {avail}")
        sub = dict(presets[preset])
        for key, val in sub.items():
            if isinstance(val, Mapping) and isinstance(merged.get(key), Mapping):
                nested = dict(merged[key])
                nested.update(val)
                merged[key] = nested
            else:
                merged[key] = val
    return merged


def train_vae_gan(
    config: Mapping[str, Any],
    *,
    preset: Optional[str] = None,
    init_vae_checkpoint: Optional[str | Path] = None,
    resume_from: Optional[str | Path] = None,
    device_preference: Optional[str] = None,
    register_checkpoints: bool = True,
    fid_feature_extractor: Optional[Callable[..., np.ndarray] | InceptionPool3Extractor] = None,
) -> dict[str, Any]:
    """Train from-scratch `ConvDiscriminator` + `ConvVAE` (`VAEGAN`) and log run record.

    Logs both stable runs and collapsed/dominated diagnostic trials cleanly to `results/runs/`.
    """
    cfg = resolve_vaegan_experiment_config(config, preset=preset)
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    run_name = str(cfg.get("experiment_name", "m2_vae_gan"))
    owner = str(cfg.get("owner", "member_4"))
    epochs = int(cfg.get("epochs", 30))
    batch_size = int(cfg.get("batch_size", 128))
    recon_loss_type = str(cfg.get("recon_loss_type", "mse"))
    lambda_recon = float(cfg.get("lambda_recon", 1.0))
    target_beta = float(cfg.get("beta", 1.0))
    kl_warmup_epochs = int(cfg.get("kl_warmup_epochs", 0))
    disc_warmup_epochs = int(cfg.get("disc_warmup_epochs", 0))
    lambda_adv = float(cfg.get("lambda_adv", 1.5))
    lambda_fm = float(cfg.get("lambda_fm", 2.0))
    real_label = float(cfg.get("real_label_smoothing", 0.9))
    include_prior_fakes = bool(cfg.get("include_prior_fakes", True))
    decoder_only_adv = bool(cfg.get("decoder_only_adv", True))
    r1_gamma = float(cfg.get("r1_gamma", 0.0))
    r1_every_steps = max(1, int(cfg.get("r1_every_steps", 16)))

    adaptive_d_throttle = bool(cfg.get("adaptive_d_throttle", True))
    d_dominance_acc_threshold = float(cfg.get("d_dominance_acc_threshold", 0.95))
    d_loss_floor = float(cfg.get("d_loss_floor", 0.12))
    collapse_std_floor = float(cfg.get("collapse_std_floor", 0.03))
    abort_on_collapse = bool(cfg.get("abort_on_collapse", False))

    lr_enc = float(cfg.get("lr_encoder", cfg.get("lr_vae", 1.5e-4)))
    lr_dec = float(cfg.get("lr_decoder", cfg.get("lr_vae", 1.5e-4)))
    lr_disc = float(cfg.get("lr_discriminator", 1.5e-4))
    betas = tuple(float(b) for b in cfg.get("adam_betas", (0.5, 0.999)))
    grad_clip_norm = float(cfg.get("grad_clip_norm", 5.0))
    use_amp_cfg = bool(cfg.get("use_amp", True))

    fid_every_epochs = int(cfg.get("fid_every_epochs", 0))
    fid_monitor_samples = int(cfg.get("fid_monitor_samples", 1000))

    processed_dir = resolve_path(cfg.get("processed_dir", "data/processed"))
    splits_dir = resolve_path(cfg.get("splits_dir", "data/splits"))
    checkpoint_dir = resolve_path(cfg.get("checkpoint_dir", "checkpoints/milestone_2/vae_gan"))
    figures_dir = resolve_path(cfg.get("figures_dir", "results/milestone_2/figures"))
    runs_dir = resolve_path(cfg.get("runs_dir", "results/runs"))
    registry_path = (
        resolve_path(cfg.get("checkpoints_registry", "results/checkpoints.csv"))
        if register_checkpoints
        else None
    )

    dev = get_device(device_preference or cfg.get("device"))
    amp_enabled = bool(use_amp_cfg and dev.type == "cuda")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True

    model = build_vaegan_from_config(cfg).to(dev)
    vae_init_path = init_vae_checkpoint or cfg.get("init_vae_checkpoint")
    if vae_init_path and resume_from is None:
        resolved_init = resolve_path(vae_init_path)
        if resolved_init.is_file():
            vae_payload = load_checkpoint(resolved_init, map_location=dev)
            model.vae.load_state_dict(vae_payload["model_state_dict"], strict=True)
        elif bool(cfg.get("strict_init_vae", False)):
            raise FileNotFoundError(f"Initial Milestone 1 VAE checkpoint not found: {resolved_init}")

    opt_enc = optim.Adam(model.vae.encoder.parameters(), lr=lr_enc, betas=betas)
    opt_dec = optim.Adam(model.vae.decoder.parameters(), lr=lr_dec, betas=betas)
    opt_d = optim.Adam(model.discriminator.parameters(), lr=lr_disc, betas=betas)
    scaler_eg = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    scaler_d = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    images, labels = load_canonical_arrays(processed_dir)
    train_idx = load_split_indices(splits_dir, "train")
    real_train_u8 = images[train_idx]

    train_loader = create_dataloader(
        "train",
        batch_size=batch_size,
        images=images,
        labels=labels,
        splits_dir=splits_dir,
        shuffle=True,
        seed=seed,
        pin_memory=dev.type == "cuda",
    )
    val_loader = create_dataloader(
        "val",
        batch_size=batch_size,
        images=images,
        labels=labels,
        splits_dir=splits_dir,
        shuffle=False,
        pin_memory=dev.type == "cuda",
    )

    start_epoch = 1
    global_step = 0
    history: list[dict[str, Any]] = []
    stability_alerts: list[str] = []
    best_score = float("inf")
    best_ckpt_path = checkpoint_dir / f"{run_name}_best.pt"
    last_ckpt_path = checkpoint_dir / f"{run_name}_last.pt"
    best_ckpt_sha = ""
    prior_elapsed = 0.0

    if resume_from is not None and resolve_path(resume_from).is_file():
        payload = load_checkpoint(resume_from, model=model, map_location=dev, restore_rng=True)
        start_epoch = int(payload.get("epoch", 0)) + 1
        global_step = int(payload.get("global_step", 0))
        extra = payload.get("extra", {})
        if isinstance(extra, Mapping):
            history = list(extra.get("history", []))
            best_score = float(extra.get("best_score", float("inf")))
            best_ckpt_sha = str(extra.get("best_ckpt_sha", ""))
            prior_elapsed = float(extra.get("cumulative_time_sec", 0.0))
            if extra.get("opt_enc_state_dict"):
                opt_enc.load_state_dict(extra["opt_enc_state_dict"])
            if extra.get("opt_dec_state_dict"):
                opt_dec.load_state_dict(extra["opt_dec_state_dict"])
            if extra.get("opt_d_state_dict"):
                opt_d.load_state_dict(extra["opt_d_state_dict"])

    cached_real_fid_feats: Optional[np.ndarray] = None
    extractor_instance = fid_feature_extractor

    reset_peak_gpu_memory(dev)
    t0 = time.perf_counter()

    try:
        for epoch in range(start_epoch, epochs + 1):
            model.train()
            eff_beta = compute_kl_beta(epoch, target_beta=target_beta, warmup_epochs=kl_warmup_epochs)
            adv_active = epoch > disc_warmup_epochs
            eff_lambda_adv = lambda_adv if adv_active else 0.0
            eff_lambda_fm = lambda_fm if adv_active else 0.0

            running: dict[str, float] = {
                "d_loss": 0.0,
                "g_adv_raw": 0.0,
                "fm_raw": 0.0,
                "recon_loss": 0.0,
                "recon_mse_per_pixel": 0.0,
                "kl_divergence": 0.0,
                "p_real_mean": 0.0,
                "p_fake_mean": 0.0,
                "d_real_acc": 0.0,
                "d_fake_acc": 0.0,
                "d_updates": 0.0,
            }
            num_batches = 0
            last_d_stats = {
                "d_loss": 0.693,
                "p_real_mean": 0.5,
                "p_fake_mean": 0.5,
                "d_real_acc": 0.5,
                "d_fake_acc": 0.5,
            }

            for real_x, _ in train_loader:
                real_x = real_x.to(dev, non_blocking=True)
                bsz = int(real_x.shape[0])
                global_step += 1
                num_batches += 1

                # --- Step A: Encode & Decode ---
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                    mu, logvar = model.encode(real_x)
                    z_post = model.reparameterize(mu, logvar)
                    x_recon = model.decode(z_post)
                    if include_prior_fakes:
                        z_prior = torch.randn((bsz, model.latent_dim), device=dev, dtype=real_x.dtype)
                        x_prior = model.decode(z_prior)
                    else:
                        x_prior = None

                # --- Step B: Discriminator Update (when active & not throttled) ---
                should_step_d = adv_active
                if (
                    should_step_d
                    and adaptive_d_throttle
                    and num_batches > 1
                    and (
                        (
                            last_d_stats["d_real_acc"] > d_dominance_acc_threshold
                            and last_d_stats["d_fake_acc"] > d_dominance_acc_threshold
                        )
                        or last_d_stats["d_loss"] < d_loss_floor
                    )
                ):
                    should_step_d = False

                if adv_active:
                    need_r1 = r1_gamma > 0.0 and (global_step % r1_every_steps == 0) and should_step_d
                    real_in = real_x.detach().requires_grad_(need_r1)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                        d_real_logits, _ = model.discriminate(real_in)
                        d_rec_logits, _ = model.discriminate(x_recon.detach())
                        d_pri_logits = (
                            model.discriminate(x_prior.detach())[0] if x_prior is not None else None
                        )
                    r1_pen = (
                        compute_r1_gradient_penalty(d_real_logits.float(), real_in) if need_r1 else None
                    )
                    d_loss, d_stats = compute_discriminator_loss(
                        d_real_logits,
                        d_rec_logits,
                        prior_fake_logits=d_pri_logits,
                        real_label=real_label,
                        r1_penalty=r1_pen,
                        r1_gamma=r1_gamma * r1_every_steps if need_r1 else 0.0,
                    )
                    if not torch.isfinite(d_loss):
                        raise FloatingPointError(f"Non-finite discriminator loss at step {global_step}.")

                    if should_step_d:
                        opt_d.zero_grad(set_to_none=True)
                        scaler_d.scale(d_loss).backward()
                        scaler_d.unscale_(opt_d)
                        torch.nn.utils.clip_grad_norm_(model.discriminator.parameters(), grad_clip_norm)
                        scaler_d.step(opt_d)
                        scaler_d.update()
                        running["d_updates"] += 1.0
                    last_d_stats = d_stats
                else:
                    d_stats = last_d_stats

                # --- Step C: Encoder + Decoder Update (Discriminator parameters frozen) ---
                for p in model.discriminator.parameters():
                    p.requires_grad_(False)
                try:
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                        if adv_active:
                            _, real_feats = model.discriminate(real_x)
                            g_rec_logits, rec_feats = model.discriminate(x_recon)
                            g_pri_logits = (
                                model.discriminate(x_prior)[0] if x_prior is not None else None
                            )
                        else:
                            g_rec_logits = torch.zeros((bsz, 1), device=dev)
                            g_pri_logits = None
                            real_feats = None
                            rec_feats = None

                    vae_fm_loss, adv_loss_scaled, eg_stats = compute_vaegan_generator_losses(
                        recon_images=x_recon,
                        target_images=real_x,
                        mu=mu,
                        logvar=logvar,
                        recon_fake_logits=g_rec_logits,
                        prior_fake_logits=g_pri_logits,
                        real_disc_features=real_feats,
                        recon_disc_features=rec_feats,
                        recon_loss_type=recon_loss_type,  # type: ignore[arg-type]
                        lambda_recon=lambda_recon,
                        beta=eff_beta,
                        lambda_adv=eff_lambda_adv,
                        lambda_fm=eff_lambda_fm,
                    )
                    if not torch.isfinite(vae_fm_loss + adv_loss_scaled):
                        raise FloatingPointError(f"Non-finite generator/VAE loss at step {global_step}.")

                    opt_enc.zero_grad(set_to_none=True)
                    opt_dec.zero_grad(set_to_none=True)

                    if decoder_only_adv and eff_lambda_adv > 0.0:
                        # Route recon + KL + feature matching to BOTH encoder and decoder,
                        # and route raw GAN adversarial loss strictly to decoder parameters.
                        scaler_eg.scale(vae_fm_loss).backward(retain_graph=True)
                        saved_enc_grads = [
                            p.grad.detach().clone() if p.grad is not None else None
                            for p in model.vae.encoder.parameters()
                        ]
                        scaler_eg.scale(adv_loss_scaled).backward()
                        for p, saved_g in zip(model.vae.encoder.parameters(), saved_enc_grads):
                            p.grad = saved_g
                    else:
                        scaler_eg.scale(vae_fm_loss + adv_loss_scaled).backward()

                    scaler_eg.unscale_(opt_enc)
                    scaler_eg.unscale_(opt_dec)
                    torch.nn.utils.clip_grad_norm_(model.vae.encoder.parameters(), grad_clip_norm)
                    torch.nn.utils.clip_grad_norm_(model.vae.decoder.parameters(), grad_clip_norm)
                    scaler_eg.step(opt_enc)
                    scaler_eg.step(opt_dec)
                    scaler_eg.update()
                finally:
                    for p in model.discriminator.parameters():
                        p.requires_grad_(True)

                running["d_loss"] += d_stats["d_loss"]
                running["p_real_mean"] += d_stats["p_real_mean"]
                running["p_fake_mean"] += d_stats["p_fake_mean"]
                running["d_real_acc"] += d_stats["d_real_acc"]
                running["d_fake_acc"] += d_stats["d_fake_acc"]
                running["g_adv_raw"] += eg_stats["g_adv_loss_raw"]
                running["fm_raw"] += eg_stats["fm_loss_raw"]
                running["recon_loss"] += eg_stats["recon_loss"]
                running["recon_mse_per_pixel"] += eg_stats["recon_mse_per_pixel"]
                running["kl_divergence"] += eg_stats["kl_divergence"]

            denom = float(max(num_batches, 1))
            val_metrics = evaluate_vae_on_loader(
                model.vae,
                val_loader,
                device=dev,
                recon_loss_type=recon_loss_type,  # type: ignore[arg-type]
                use_amp=amp_enabled,
            )

            # Mode-collapse & diversity probe on 64 fixed prior samples
            with torch.no_grad():
                model.eval()
                gen_rng = torch.Generator(device="cpu").manual_seed(seed + 777)
                z_probe = torch.randn((64, model.latent_dim), generator=gen_rng).to(dev)
                x_probe = model.decode(z_probe).float().clamp(0.0, 1.0)
                # Std across sample index (axis=0), averaged over pixels -> detects identical collapsed outputs!
                inter_sample_std = float(x_probe.std(dim=0).mean().item())

            # Optional periodic FID evaluation during VAE-GAN training
            monitor_fid: Optional[float] = None
            monitor_kid: Optional[float] = None
            if fid_every_epochs > 0 and (epoch % fid_every_epochs == 0 or epoch == epochs):
                if extractor_instance is None:
                    extractor_instance = InceptionPool3Extractor(device=dev)
                n_sub = min(fid_monitor_samples, len(real_train_u8))
                real_sub = real_train_u8[:n_sub]
                if cached_real_fid_feats is None:
                    if hasattr(extractor_instance, "extract_images"):
                        cached_real_fid_feats = extractor_instance.extract_images(
                            real_sub, batch_size=64, device=dev
                        )
                    else:
                        cached_real_fid_feats = extractor_instance(real_sub)
                with torch.no_grad():
                    z_fid = torch.randn((n_sub, model.latent_dim), device=dev)
                    gen_batches = []
                    for s in range(0, n_sub, batch_size):
                        gen_batches.append(
                            to_display_uint8_nhwc(
                                model.decode(z_fid[s : s + batch_size]).clamp(0.0, 1.0),
                                layout="nchw",
                                value_range="unit",
                            )
                        )
                    gen_fid_u8 = np.concatenate(gen_batches, axis=0)
                fid_res = compute_fid_and_kid(
                    real_sub,
                    gen_fid_u8,
                    feature_extractor=extractor_instance,
                    cached_real_features=cached_real_fid_feats,
                    seed=seed + epoch,
                    device=dev,
                )
                monitor_fid = float(fid_res["fid"])
                monitor_kid = float(fid_res["kid_mean"])

            mean_p_real = running["p_real_mean"] / denom
            mean_p_fake = running["p_fake_mean"] / denom
            mean_d_loss = running["d_loss"] / denom

            if adv_active and (mean_p_real > 0.96 and mean_p_fake < 0.04):
                stability_alerts.append(
                    f"Epoch {epoch}: Discriminator dominance detected "
                    f"(P(real)={mean_p_real:.3f}, P(fake)={mean_p_fake:.3f}, D_loss={mean_d_loss:.3f})."
                )
            if inter_sample_std < collapse_std_floor:
                alert = (
                    f"Epoch {epoch}: Mode collapse detected (inter-sample pixel std={inter_sample_std:.4f} "
                    f"< {collapse_std_floor})."
                )
                stability_alerts.append(alert)
                if abort_on_collapse:
                    raise RuntimeError(alert)

            epoch_row: dict[str, Any] = {
                "epoch": epoch,
                "global_step": global_step,
                "effective_beta": round(eff_beta, 4),
                "lambda_adv": round(eff_lambda_adv, 4),
                "lambda_fm": round(eff_lambda_fm, 4),
                "train_d_loss": round(mean_d_loss, 5),
                "train_g_adv_raw": round(running["g_adv_raw"] / denom, 5),
                "train_fm_raw": round(running["fm_raw"] / denom, 5),
                "train_recon_loss": round(running["recon_loss"] / denom, 4),
                "train_recon_mse_per_pixel": round(running["recon_mse_per_pixel"] / denom, 6),
                "train_kl_divergence": round(running["kl_divergence"] / denom, 4),
                "p_real_mean": round(mean_p_real, 5),
                "p_fake_mean": round(mean_p_fake, 5),
                "d_real_acc": round(running["d_real_acc"] / denom, 5),
                "d_fake_acc": round(running["d_fake_acc"] / denom, 5),
                "d_step_ratio": round(running["d_updates"] / denom, 4),
                "val_recon_loss": val_metrics["recon_loss"],
                "val_recon_mse_per_pixel": val_metrics["recon_mse_per_pixel"],
                "val_kl_divergence": val_metrics["kl_divergence"],
                "val_neg_elbo_beta1": val_metrics["neg_elbo_beta1"],
                "val_active_units": val_metrics["active_units"],
                "prior_sample_pixel_std": round(inter_sample_std, 6),
                "monitor_fid": monitor_fid,
                "monitor_kid": monitor_kid,
            }
            history.append(epoch_row)

            # Selection score uses monitor_fid if available, else VAL neg_elbo_beta1 once adv is active
            score = (
                monitor_fid
                if monitor_fid is not None
                else float(val_metrics["neg_elbo_beta1"])
            )
            if (adv_active or epochs <= disc_warmup_epochs) and score <= best_score:
                best_score = score
                _, best_ckpt_sha = save_checkpoint(
                    best_ckpt_path,
                    model=model,
                    epoch=epoch,
                    global_step=global_step,
                    config=cfg,
                    seed=seed,
                    metrics=epoch_row,
                    extra={
                        "model_config": model.model_config(),
                        "history": history,
                        "best_score": best_score,
                    },
                    registry_path=registry_path,
                    experiment_name=run_name,
                    milestone="milestone_2",
                    owner=owner,
                    notes=f"Best VAE-GAN checkpoint (epoch {epoch})",
                )

            save_checkpoint(
                last_ckpt_path,
                model=model,
                epoch=epoch,
                global_step=global_step,
                config=cfg,
                seed=seed,
                metrics=epoch_row,
                extra={
                    "model_config": model.model_config(),
                    "history": history,
                    "best_score": best_score,
                    "best_ckpt_sha": best_ckpt_sha,
                    "cumulative_time_sec": prior_elapsed + (time.perf_counter() - t0),
                    "opt_enc_state_dict": opt_enc.state_dict(),
                    "opt_dec_state_dict": opt_dec.state_dict(),
                    "opt_d_state_dict": opt_d.state_dict(),
                },
            )

        curves_path = plot_vaegan_training_curves(
            history,
            output_path=figures_dir / f"{run_name}_training_curves.png",
            title=f"VAE-GAN Training Dynamics — {run_name}",
        )
        total_elapsed = prior_elapsed + (time.perf_counter() - t0)
        peak_mb = get_peak_gpu_memory_mb(dev)
        last_row = history[-1]

        # Mark explicitly configured unstable trials that suffered dominance/collapse for honest reporting
        is_unstable_preset = bool(cfg.get("expect_instability", False))
        status = (
            "failed_unstable"
            if (is_unstable_preset and len(stability_alerts) > 0)
            else "completed"
        )
        final_metrics = {
            "best_selection_score": round(best_score, 6),
            "final_val_recon_mse_per_pixel": last_row["val_recon_mse_per_pixel"],
            "final_val_recon_loss": last_row["val_recon_loss"],
            "final_val_kl_divergence": last_row["val_kl_divergence"],
            "final_val_active_units": last_row["val_active_units"],
            "final_p_real_mean": last_row["p_real_mean"],
            "final_p_fake_mean": last_row["p_fake_mean"],
            "final_prior_sample_pixel_std": last_row["prior_sample_pixel_std"],
            "final_monitor_fid": last_row["monitor_fid"],
            "vae_params": count_parameters(model.vae),
            "discriminator_params": count_parameters(model.discriminator),
            "stability_alert_count": len(stability_alerts),
            "stability_alerts": stability_alerts[:10],
            "training_curves_figure": str(curves_path),
        }
        record = create_run_record(
            experiment_name=run_name,
            milestone="milestone_2",
            owner=owner,
            status=status,
            seed=seed,
            config=cfg,
            training_time_sec=total_elapsed,
            peak_gpu_memory_mb=peak_mb,
            final_metrics=final_metrics,
            history=history,
            checkpoint_path=str(best_ckpt_path if best_ckpt_path.is_file() else last_ckpt_path),
            checkpoint_sha256=best_ckpt_sha,
            hardware={**get_hardware_info(dev), "use_amp": amp_enabled},
            notes="; ".join(stability_alerts[:4]) if stability_alerts else "Stable adversarial convergence.",
        )
        save_run_record(record, runs_dir=runs_dir)
        return record
    except Exception as exc:
        if history:
            plot_vaegan_training_curves(
                history,
                output_path=figures_dir / f"{run_name}_failed_curves.png",
                title=f"Failed / Collapsed VAE-GAN Run — {run_name}",
            )
        fail_rec = create_run_record(
            experiment_name=run_name,
            milestone="milestone_2",
            owner=owner,
            status="failed",
            seed=seed,
            config=cfg,
            training_time_sec=prior_elapsed + (time.perf_counter() - t0),
            peak_gpu_memory_mb=get_peak_gpu_memory_mb(dev),
            final_metrics={
                "failed_at_epoch": len(history) + 1,
                "stability_alerts": stability_alerts[:10],
            },
            history=history,
            hardware={**get_hardware_info(dev), "use_amp": amp_enabled},
            notes=f"Failed run logged cleanly: {exc!r}",
        )
        save_run_record(fail_rec, runs_dir=runs_dir)
        raise


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train Milestone 2 from-scratch VAE-GAN (Member 4)."
    )
    parser.add_argument("--config", type=str, default="configs/milestone_2/vae_gan.yaml")
    parser.add_argument("--preset", type=str, default=None, help="Optional preset: stable | unstable_trial")
    parser.add_argument("--init-vae", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    raw_cfg = load_yaml_config(args.config)
    rec = train_vae_gan(
        raw_cfg,
        preset=args.preset,
        init_vae_checkpoint=args.init_vae,
        resume_from=args.resume,
        device_preference=args.device,
    )
    print(json.dumps(rec["final_metrics"], indent=2))


if __name__ == "__main__":
    main()
