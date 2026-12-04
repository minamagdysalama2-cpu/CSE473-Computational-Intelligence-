"""Resumable Milestone 2 VAE-GAN training loop with strict D/G update separation.

Key stability & reproducibility guarantees:
- Separate optimizers (`opt_g` for VAE encoder+decoder, `opt_d` for from-scratch Discriminator).
- Strict detached fakes in D step; D parameters frozen (`requires_grad_(False)`) during G step.
- FP16 AMP forward pass with `float32` loss calculations to prevent overflow.
- Periodic FID logging during training (`>= 2,048` generated images per evaluation point).
- Resumable checkpoints saving both `opt_g`, `opt_d`, RNG states, history, and wall-clock time.
- Logs failed / collapsed runs transparently to `results/runs/` per course rules.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import optim

from src.common.checkpointing import (
    capture_rng_states,
    register_checkpoint,
    restore_rng_states,
)
from src.common.experiment_logging import create_run_record, save_run_record
from src.common.metrics import evaluate_vae_on_loader
from src.common.utilities.config import load_yaml_config
from src.common.utilities.device import get_device
from src.common.utilities.hashing import compute_sha256
from src.common.utilities.paths import PathLike, ensure_dir, resolve_path
from src.common.utilities.seed import set_global_seed
from src.milestone_1.data import create_dataloader, load_canonical_arrays, load_split_indices
from src.milestone_2.generation.metrics import (
    InceptionFeatureExtractor,
    compute_fid_from_features,
)
from src.milestone_2.generation.model import VAEGeneratorWrapper
from src.milestone_2.vae_gan.losses import (
    compute_discriminator_loss,
    compute_vae_gan_generator_loss,
)
from src.milestone_2.vae_gan.model import VAEGAN

FidEvalFn = Callable[[VAEGAN, int], float]


def save_vae_gan_checkpoint(
    path: PathLike,
    *,
    model: VAEGAN,
    opt_g: optim.Optimizer,
    opt_d: optim.Optimizer,
    epoch: int,
    global_step: int,
    config: Mapping[str, Any],
    seed: int,
    metrics: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
    cumulative_time_sec: float,
    best_selection_score: float,
    scaler_g: Optional[torch.amp.GradScaler] = None,
    scaler_d: Optional[torch.amp.GradScaler] = None,
    registry_path: Optional[PathLike] = None,
    experiment_name: str = "m2_vae_gan",
    notes: str = "",
) -> Tuple[Path, str]:
    """Save a resumable VAE-GAN checkpoint with both G and D optimizer states."""
    target = resolve_path(path)
    ensure_dir(target.parent)
    payload: dict[str, Any] = {
        "epoch": int(epoch),
        "global_step": int(global_step),
        "seed": int(seed),
        "config": dict(config),
        "model_config": model.model_config(),
        "metrics": dict(metrics),
        "history": [dict(row) for row in history],
        "cumulative_time_sec": float(cumulative_time_sec),
        "best_selection_score": float(best_selection_score),
        "model_state_dict": model.state_dict(),
        "vae_state_dict": model.vae.state_dict(),
        "discriminator_state_dict": model.discriminator.state_dict(),
        "opt_g_state_dict": opt_g.state_dict(),
        "opt_d_state_dict": opt_d.state_dict(),
        "scaler_g_state_dict": scaler_g.state_dict() if scaler_g is not None else None,
        "scaler_d_state_dict": scaler_d.state_dict() if scaler_d is not None else None,
        "rng_states": capture_rng_states(),
    }
    torch.save(payload, target)
    sha256 = compute_sha256(target)

    if registry_path is not None:
        register_checkpoint(
            target,
            experiment_name=experiment_name,
            milestone="milestone_2",
            owner="member_5",
            epoch=epoch,
            global_step=global_step,
            registry_path=registry_path,
            notes=notes,
        )
    return target, sha256


def load_vae_gan_from_checkpoint(
    checkpoint_path: PathLike,
    *,
    device: Optional[torch.device] = None,
) -> Tuple[VAEGAN, dict[str, Any]]:
    """Reconstruct a `VAEGAN` from a saved checkpoint onto `device`."""
    dev = device or get_device()
    resolved = resolve_path(checkpoint_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"VAE-GAN checkpoint not found: {resolved}")
    payload = torch.load(resolved, map_location=dev, weights_only=False)
    model_cfg = payload.get("model_config") or payload.get("config") or {}
    model = VAEGAN.from_config(model_cfg).to(dev)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def _set_requires_grad(module: torch.nn.Module, flag: bool) -> None:
    for param in module.parameters():
        param.requires_grad_(flag)


def train_vae_gan_step(
    model: VAEGAN,
    real_images: torch.Tensor,
    *,
    opt_g: optim.Optimizer,
    opt_d: optim.Optimizer,
    scaler_g: Optional[torch.amp.GradScaler] = None,
    scaler_d: Optional[torch.amp.GradScaler] = None,
    use_amp: bool = False,
    d_steps_per_g_step: int = 1,
    real_label_smoothing: float = 0.9,
    lambda_recon: float = 1.0,
    beta_kl: float = 1.0,
    lambda_adv: float = 2.0,
    lambda_fm: float = 5.0,
    recon_loss_type: str = "mse",
    use_prior_fakes_in_d: bool = True,
    grad_clip_norm: float = 1.0,
    update_d: bool = True,
    update_g: bool = True,
) -> dict[str, float]:
    """Execute one strictly separated D-then-G VAE-GAN training step on a mini-batch."""
    device = real_images.device
    amp_enabled = bool(use_amp and device.type == "cuda")
    batch_size = int(real_images.shape[0])

    d_stats: dict[str, float] = {}
    g_stats: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Step 1: Update Discriminator ONLY (detached fakes, VAE untouched)
    # ------------------------------------------------------------------
    if update_d:
        _set_requires_grad(model.discriminator, True)
        for _ in range(max(1, int(d_steps_per_g_step))):
            opt_d.zero_grad(set_to_none=True)
            was_vae_training = model.vae.training
            model.vae.eval()
            with torch.no_grad():
                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                    recon_detached, _, _ = model.vae(real_images, deterministic=False)
                    prior_detached = None
                    if use_prior_fakes_in_d:
                        z_prior = torch.randn(batch_size, model.latent_dim, device=device)
                        prior_detached = model.vae.decode(z_prior)
            model.vae.train(was_vae_training)

            # Explicit detach guard guaranteeing zero gradient path into VAE during D step
            recon_detached = recon_detached.detach()
            if prior_detached is not None:
                prior_detached = prior_detached.detach()

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                d_real_logits = model.discriminator(real_images)
                d_fake_recon_logits = model.discriminator(recon_detached)
                d_fake_prior_logits = (
                    model.discriminator(prior_detached) if prior_detached is not None else None
                )

            d_loss, d_stats = compute_discriminator_loss(
                d_real_logits,
                d_fake_recon_logits,
                d_fake_prior_logits=d_fake_prior_logits,
                real_label_smoothing=real_label_smoothing,
            )

            if scaler_d is not None and amp_enabled:
                scaler_d.scale(d_loss).backward()
                if grad_clip_norm > 0.0:
                    scaler_d.unscale_(opt_d)
                    torch.nn.utils.clip_grad_norm_(model.discriminator.parameters(), grad_clip_norm)
                scaler_d.step(opt_d)
                scaler_d.update()
            else:
                d_loss.backward()
                if grad_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.discriminator.parameters(), grad_clip_norm)
                opt_d.step()

    # ------------------------------------------------------------------
    # Step 2: Update VAE Encoder + Decoder ONLY (Discriminator frozen)
    # ------------------------------------------------------------------
    if update_g:
        _set_requires_grad(model.discriminator, False)
        opt_g.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            recon, mu, logvar = model.vae(real_images, deterministic=False)
            d_recon_logits, recon_feats = model.discriminator.forward_with_features(recon)

            d_prior_logits = None
            if use_prior_fakes_in_d:
                z_prior = torch.randn(batch_size, model.latent_dim, device=device)
                prior_fake = model.vae.decode(z_prior)
                d_prior_logits = model.discriminator(prior_fake)

            real_feats = None
            if float(lambda_fm) > 0.0:
                with torch.no_grad():
                    _, real_feats = model.discriminator.forward_with_features(real_images)

        total_g_loss, g_stats = compute_vae_gan_generator_loss(
            recon,
            real_images,
            mu,
            logvar,
            d_recon_logits,
            d_prior_logits=d_prior_logits,
            real_features=real_feats,
            recon_features=recon_feats if float(lambda_fm) > 0.0 else None,
            lambda_recon=lambda_recon,
            beta_kl=beta_kl,
            lambda_adv=lambda_adv,
            lambda_fm=lambda_fm,
            recon_loss_type=recon_loss_type,  # type: ignore[arg-type]
        )

        if scaler_g is not None and amp_enabled:
            scaler_g.scale(total_g_loss).backward()
            if grad_clip_norm > 0.0:
                scaler_g.unscale_(opt_g)
                torch.nn.utils.clip_grad_norm_(model.vae.parameters(), grad_clip_norm)
            scaler_g.step(opt_g)
            scaler_g.update()
        else:
            total_g_loss.backward()
            if grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.vae.parameters(), grad_clip_norm)
            opt_g.step()

        _set_requires_grad(model.discriminator, True)

    merged: dict[str, float] = {}
    merged.update(d_stats)
    merged.update(g_stats)
    return merged


def train_vae_gan(
    config: Mapping[str, Any],
    *,
    init_vae_checkpoint: Optional[PathLike] = None,
    resume_from: Optional[PathLike] = None,
    epochs_override: Optional[int] = None,
    device_preference: Optional[str] = None,
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    compute_fid_fn: Optional[FidEvalFn] = None,
    enable_periodic_fid: bool = True,
    experiment_name: str = "m2_vae_gan",
) -> dict[str, Any]:
    """Train a resumable Milestone 2 VAE-GAN model and record full metrics & checkpoints."""
    dev = get_device(device_preference)
    data_cfg = config.get("data", {})
    processed_dir = data_cfg.get("processed_dir", "data/processed")
    splits_dir = data_cfg.get("splits_dir", "data/splits")
    num_workers = int(data_cfg.get("num_workers", 0))
    pin_memory = bool(data_cfg.get("pin_memory", True)) and dev.type == "cuda"

    train_cfg = config.get("training", {})
    seed = int(train_cfg.get("seed", 42))
    total_epochs = int(epochs_override if epochs_override is not None else train_cfg.get("epochs", 40))
    batch_size = int(train_cfg.get("batch_size", 128))
    use_amp = bool(train_cfg.get("use_amp", True)) and dev.type == "cuda"
    lr_g = float(train_cfg.get("lr_generator", 2e-4))
    lr_d = float(train_cfg.get("lr_discriminator", 1e-4))
    betas_raw = train_cfg.get("betas", [0.5, 0.999])
    betas = (float(betas_raw[0]), float(betas_raw[1]))
    weight_decay = float(train_cfg.get("weight_decay", 0.0))
    grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0))
    d_steps_per_g = int(train_cfg.get("d_steps_per_g_step", 1))
    real_label_smoothing = float(train_cfg.get("real_label_smoothing", 0.9))
    recon_loss_type = str(train_cfg.get("recon_loss_type", "mse"))
    beta_kl = float(train_cfg.get("beta_kl", 1.0))
    lambda_recon = float(train_cfg.get("lambda_recon", 1.0))
    lambda_adv = float(train_cfg.get("lambda_adv", 2.0))
    lambda_fm = float(train_cfg.get("lambda_fm", 5.0))
    use_prior_fakes = bool(train_cfg.get("use_prior_fakes_in_d", True))
    fid_eval_every = int(train_cfg.get("fid_eval_every_epochs", 10))
    fid_eval_samples = int(train_cfg.get("fid_eval_num_samples", 2048))
    save_every = int(train_cfg.get("save_every_epochs", 10))

    ckpt_dir = ensure_dir(resolve_path(train_cfg.get("checkpoint_dir", "checkpoints/milestone_2/vae_gan")))
    runs_dir = resolve_path(train_cfg.get("runs_dir", "results/runs"))
    registry_path = train_cfg.get("checkpoints_registry", "results/checkpoints.csv")

    set_global_seed(seed)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    if images is None or labels is None:
        images, labels = load_canonical_arrays(processed_dir)

    train_loader = create_dataloader(
        split="train",
        batch_size=batch_size,
        images=images,
        labels=labels,
        splits_dir=splits_dir,
        shuffle=True,
        seed=seed,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = create_dataloader(
        split="val",
        batch_size=batch_size,
        images=images,
        labels=labels,
        splits_dir=splits_dir,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = VAEGAN.from_config(config).to(dev)
    opt_g = optim.Adam(model.vae.parameters(), lr=lr_g, betas=betas, weight_decay=weight_decay)
    opt_d = optim.Adam(model.discriminator.parameters(), lr=lr_d, betas=betas, weight_decay=weight_decay)
    scaler_g = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    start_epoch = 1
    global_step = 0
    history: list[dict[str, Any]] = []
    cumulative_time_sec = 0.0
    best_selection_score = float("inf")
    best_epoch = 0

    if resume_from is not None:
        resumed = torch.load(resolve_path(resume_from), map_location=dev, weights_only=False)
        model.load_state_dict(resumed["model_state_dict"])
        opt_g.load_state_dict(resumed["opt_g_state_dict"])
        opt_d.load_state_dict(resumed["opt_d_state_dict"])
        if scaler_g is not None and resumed.get("scaler_g_state_dict") is not None:
            scaler_g.load_state_dict(resumed["scaler_g_state_dict"])
        if scaler_d is not None and resumed.get("scaler_d_state_dict") is not None:
            scaler_d.load_state_dict(resumed["scaler_d_state_dict"])
        restore_rng_states(resumed.get("rng_states"))
        start_epoch = int(resumed.get("epoch", 0)) + 1
        global_step = int(resumed.get("global_step", 0))
        history = list(resumed.get("history", []))
        cumulative_time_sec = float(resumed.get("cumulative_time_sec", 0.0))
        best_selection_score = float(resumed.get("best_selection_score", float("inf")))
        best_epoch = int(resumed.get("epoch", 0))
    else:
        warm_ckpt = init_vae_checkpoint or config.get("init_from_vae", {}).get("checkpoint_path")
        if warm_ckpt is not None and resolve_path(warm_ckpt).is_file():
            model.load_vae_weights_from_checkpoint(warm_ckpt, device=dev)

    # Lazy Inception-v3 cache for periodic FID against TRAIN during training
    inception_extractor: Optional[InceptionFeatureExtractor] = None
    cached_real_feats: Optional[np.ndarray] = None
    train_indices = load_split_indices(splits_dir, "train")

    def _default_periodic_fid(cur_model: VAEGAN, cur_epoch: int) -> float:
        nonlocal inception_extractor, cached_real_feats
        if inception_extractor is None:
            inception_extractor = InceptionFeatureExtractor(device=dev)
        if cached_real_feats is None:
            cached_real_feats = inception_extractor.extract_images(
                images[train_indices], batch_size=64
            )
        wrapper = VAEGeneratorWrapper(cur_model, latent_dim=cur_model.latent_dim)
        fake_imgs, _ = wrapper.sample_prior(
            fid_eval_samples, seed=seed + cur_epoch, batch_size=batch_size, device=dev
        )
        fake_feats = inception_extractor.extract_images(fake_imgs, batch_size=64)
        return compute_fid_from_features(cached_real_feats, fake_feats)

    fid_evaluator = compute_fid_fn if compute_fid_fn is not None else _default_periodic_fid

    best_ckpt_path = ckpt_dir / f"{experiment_name}_best.pt"
    last_ckpt_path = ckpt_dir / f"{experiment_name}_last.pt"
    best_sha = ""
    status = "completed"
    failure_reason = ""

    session_start = time.perf_counter()
    for epoch in range(start_epoch, total_epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        accum: dict[str, list[float]] = {
            "d_loss": [],
            "d_real_loss": [],
            "d_fake_loss": [],
            "d_real_logit_mean": [],
            "d_fake_logit_mean": [],
            "d_real_acc": [],
            "d_fake_acc": [],
            "total_g_loss": [],
            "recon_loss": [],
            "kl_divergence": [],
            "g_adv_loss": [],
            "fm_loss": [],
        }

        collapsed = False
        for batch_imgs, _ in train_loader:
            batch_imgs = batch_imgs.to(dev, non_blocking=pin_memory)
            step_stats = train_vae_gan_step(
                model,
                batch_imgs,
                opt_g=opt_g,
                opt_d=opt_d,
                scaler_g=scaler_g,
                scaler_d=scaler_d,
                use_amp=use_amp,
                d_steps_per_g_step=d_steps_per_g,
                real_label_smoothing=real_label_smoothing,
                lambda_recon=lambda_recon,
                beta_kl=beta_kl,
                lambda_adv=lambda_adv,
                lambda_fm=lambda_fm,
                recon_loss_type=recon_loss_type,
                use_prior_fakes_in_d=use_prior_fakes,
                grad_clip_norm=grad_clip_norm,
            )
            global_step += 1
            for k, v in step_stats.items():
                if not math.isfinite(v):
                    collapsed = True
                if k in accum:
                    accum[k].append(v)
            if collapsed:
                break

        if collapsed:
            status = "failed_nan_collapse"
            failure_reason = f"Non-finite loss encountered at epoch {epoch}, global_step {global_step}."
            break

        val_metrics = evaluate_vae_on_loader(
            model.vae, val_loader, device=dev, recon_loss_type=recon_loss_type  # type: ignore[arg-type]
        )

        periodic_fid: Optional[float] = None
        should_eval_fid = (
            enable_periodic_fid
            and fid_eval_every > 0
            and (epoch % fid_eval_every == 0 or epoch == total_epochs)
        )
        if should_eval_fid:
            periodic_fid = float(fid_evaluator(model, epoch))

        ep_time = time.perf_counter() - ep_start
        total_time_now = cumulative_time_sec + (time.perf_counter() - session_start)

        row: dict[str, Any] = {
            "epoch": epoch,
            "global_step": global_step,
            "epoch_time_sec": round(ep_time, 3),
            "val_recon_mse_per_pixel": float(val_metrics["recon_mse_per_pixel"]),
            "val_neg_elbo_beta1": float(val_metrics["neg_elbo_beta1"]),
            "val_kl_divergence": float(val_metrics["kl_divergence"]),
            "val_active_units": int(val_metrics["active_units"]),
            "periodic_fid_train": periodic_fid,
        }
        for k, vals in accum.items():
            row[k] = float(np.mean(vals)) if vals else 0.0
        history.append(row)

        # Checkpoint selection: prefer periodic FID if evaluated, else VAL recon MSE/pixel
        selection_score = (
            periodic_fid if periodic_fid is not None else float(val_metrics["recon_mse_per_pixel"])
        )
        if selection_score < best_selection_score or not best_ckpt_path.is_file():
            best_selection_score = selection_score
            best_epoch = epoch
            _, best_sha = save_vae_gan_checkpoint(
                best_ckpt_path,
                model=model,
                opt_g=opt_g,
                opt_d=opt_d,
                epoch=epoch,
                global_step=global_step,
                config=config,
                seed=seed,
                metrics=row,
                history=history,
                cumulative_time_sec=total_time_now,
                best_selection_score=best_selection_score,
                scaler_g=scaler_g,
                scaler_d=scaler_d,
                registry_path=registry_path,
                experiment_name=experiment_name,
                notes=f"Best VAE-GAN checkpoint (epoch {epoch}, score={best_selection_score:.4f})",
            )

        if epoch % max(1, save_every) == 0 or epoch == total_epochs:
            save_vae_gan_checkpoint(
                last_ckpt_path,
                model=model,
                opt_g=opt_g,
                opt_d=opt_d,
                epoch=epoch,
                global_step=global_step,
                config=config,
                seed=seed,
                metrics=row,
                history=history,
                cumulative_time_sec=total_time_now,
                best_selection_score=best_selection_score,
                scaler_g=scaler_g,
                scaler_d=scaler_d,
                registry_path=None,
                experiment_name=experiment_name,
            )

    total_elapsed = cumulative_time_sec + (time.perf_counter() - session_start)
    peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(dev) / (1024**2)) if dev.type == "cuda" else 0.0
    )

    last_row = history[-1] if history else {}
    final_metrics: dict[str, Any] = {
        "best_epoch": int(best_epoch),
        "best_selection_score": float(best_selection_score) if math.isfinite(best_selection_score) else None,
        "final_epoch": int(last_row.get("epoch", 0)),
        "final_d_loss": last_row.get("d_loss"),
        "final_total_g_loss": last_row.get("total_g_loss"),
        "final_val_recon_mse_per_pixel": last_row.get("val_recon_mse_per_pixel"),
        "final_val_active_units": last_row.get("val_active_units"),
        "final_periodic_fid_train": last_row.get("periodic_fid_train"),
        "failure_reason": failure_reason,
    }

    record = create_run_record(
        experiment_name=experiment_name,
        milestone="milestone_2",
        owner="member_5",
        status=status,
        seed=seed,
        config=dict(config),
        training_time_sec=total_elapsed,
        peak_gpu_memory_mb=peak_mem_mb,
        final_metrics=final_metrics,
        history=history,
        checkpoint_path=str(best_ckpt_path) if best_ckpt_path.is_file() else "",
        checkpoint_sha256=best_sha,
        notes=(
            failure_reason
            if failure_reason
            else "Milestone 2 VAE-GAN with from-scratch SpectralNorm ConvDiscriminator (no pretrained training losses)."
        ),
    )
    record_path = save_run_record(record, runs_dir=runs_dir, filename=f"{experiment_name}.json")
    return {
        "status": status,
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "best_checkpoint_sha256": best_sha,
        "run_record_path": str(record_path),
        "final_metrics": final_metrics,
        "history": history,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train Milestone 2 VAE-GAN from scratch D + ConvVAE.")
    parser.add_argument("--config", type=str, default="configs/milestone_2/vae_gan.yaml")
    parser.add_argument("--init-vae-checkpoint", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--experiment-name", type=str, default="m2_vae_gan")
    parser.add_argument("--skip-periodic-fid", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    cfg = load_yaml_config(args.config)
    result = train_vae_gan(
        cfg,
        init_vae_checkpoint=args.init_vae_checkpoint,
        resume_from=args.resume,
        epochs_override=args.epochs,
        device_preference=args.device,
        enable_periodic_fid=not args.skip_periodic_fid,
        experiment_name=args.experiment_name,
    )
    summary = {k: v for k, v in result.items() if k != "history"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
