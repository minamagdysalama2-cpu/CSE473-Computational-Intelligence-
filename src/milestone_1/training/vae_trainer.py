"""Reproducible training pipeline for Milestone 1 Convolutional VAE experiments."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import optim

from src.common.checkpointing import load_checkpoint, save_checkpoint
from src.common.experiment_logging import create_run_record, load_run_record, save_run_record
from src.common.metrics import evaluate_vae_on_loader
from src.common.utilities import (
    compute_sha256,
    get_device,
    get_hardware_info,
    get_peak_gpu_memory_mb,
    load_yaml_config,
    reset_peak_gpu_memory,
    resolve_path,
    set_global_seed,
)
from src.milestone_1.data import create_dataloader, load_canonical_arrays
from src.milestone_1.vae import ConvVAE, compute_kl_beta, compute_vae_loss


def resolve_experiment_config(
    config_path: str | Path,
    run_name: str,
) -> dict[str, Any]:
    """Merge shared defaults and experiment-specific overrides from `vae.yaml`."""
    raw = load_yaml_config(config_path)
    experiments = raw.get("experiments", {})
    if run_name not in experiments:
        available = ", ".join(sorted(experiments.keys()))
        raise KeyError(
            f"Run {run_name!r} not found in {config_path}. Available: {available}"
        )

    merged: dict[str, Any] = {}
    merged.update(raw.get("data", {}))
    merged.update(raw.get("defaults", {}))
    merged.update(experiments[run_name])
    merged["experiment_name"] = run_name
    merged["owner"] = str(raw.get("owner", "member_2"))
    merged["milestone"] = str(raw.get("milestone", "milestone_1"))
    return merged


def _build_optimizer(model: ConvVAE, cfg: Mapping[str, Any]) -> optim.Optimizer:
    name = str(cfg.get("optimizer", "adamw")).lower()
    lr = float(cfg.get("learning_rate", 3e-4))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    if name == "adamw":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer {name!r}; expected 'adamw' or 'adam'.")


def train_vae_experiment(
    cfg: Mapping[str, Any],
    *,
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    resume_from: Optional[str | Path] = None,
    device_preference: Optional[str] = None,
    register_checkpoints: bool = True,
) -> dict[str, Any]:
    """Train one controlled VAE configuration and write checkpoints + JSON run record."""
    run_name = str(cfg["experiment_name"])
    owner = str(cfg.get("owner", "member_2"))
    milestone = str(cfg.get("milestone", "milestone_1"))
    seed = int(cfg.get("seed", 42))
    epochs = int(cfg.get("epochs", 50))
    batch_size = int(cfg.get("batch_size", 128))
    target_beta = float(cfg.get("beta", 1.0))
    warmup_epochs = int(cfg.get("kl_warmup_epochs", 0))
    recon_loss_type = str(cfg.get("recon_loss_type", "mse")).lower()
    active_threshold = float(cfg.get("active_unit_threshold", 0.01))
    grad_clip_norm = cfg.get("grad_clip_norm", 1.0)
    save_every = int(cfg.get("save_every_epochs", 10))
    log_every = int(cfg.get("log_every_epochs", 10))
    requested_amp = bool(cfg.get("use_amp", True))

    processed_dir = cfg.get("processed_dir", "data/processed")
    splits_dir = cfg.get("splits_dir", "data/splits")
    num_workers = int(cfg.get("num_workers", 0))
    pin_memory = bool(cfg.get("pin_memory", False))
    checkpoint_dir = resolve_path(cfg.get("checkpoint_dir", "checkpoints/milestone_1/vae"))
    runs_dir = resolve_path(cfg.get("runs_dir", "results/runs"))
    registry_path = (
        resolve_path(cfg.get("checkpoints_registry", "results/checkpoints.csv"))
        if register_checkpoints
        else None
    )

    set_global_seed(seed)
    device = get_device(device_preference)
    use_amp = requested_amp and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    hardware_info = get_hardware_info(device)
    hardware_info["use_amp"] = use_amp
    use_pin_memory = pin_memory and device.type == "cuda"

    if images is None or labels is None:
        images, labels = load_canonical_arrays(processed_dir)

    # VAE is trained purely unsupervised on TRAIN (labels are ignored in loss).
    train_loader = create_dataloader(
        split="train",
        batch_size=batch_size,
        images=images,
        labels=labels,
        splits_dir=splits_dir,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        seed=seed,
    )
    val_loader = create_dataloader(
        split="val",
        batch_size=batch_size,
        images=images,
        labels=labels,
        splits_dir=splits_dir,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )

    model = ConvVAE.from_config(cfg).to(device)
    optimizer = _build_optimizer(model, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    global_step = 0
    history: list[dict[str, Any]] = []
    best_val_elbo = math.inf
    best_epoch = 0
    best_ckpt_path = checkpoint_dir / f"{run_name}_best.pt"
    last_ckpt_path = checkpoint_dir / f"{run_name}_last.pt"
    best_ckpt_sha = ""
    prior_training_time_sec = 0.0
    prior_peak_mem_mb = 0.0

    if resume_from is not None:
        payload = load_checkpoint(
            resume_from,
            model=model,
            optimizer=optimizer,
            map_location=device,
            restore_rng=True,
        )
        start_epoch = int(payload.get("epoch", 0)) + 1
        global_step = int(payload.get("global_step", 0))
        extra = payload.get("extra", {})
        history = list(extra.get("history", []))
        best_val_elbo = float(extra.get("best_val_elbo", math.inf))
        best_epoch = int(extra.get("best_epoch", 0))
        best_ckpt_sha = str(extra.get("best_ckpt_sha", ""))
        prior_training_time_sec = float(extra.get("cumulative_time_sec", 0.0))
        prior_peak_mem_mb = float(extra.get("peak_gpu_memory_mb", 0.0))

        # Fall back to prior JSON run record if resuming a checkpoint saved before tracking cumulative time
        existing_run_json = runs_dir / f"{run_name}.json"
        if prior_training_time_sec <= 0.0 and existing_run_json.is_file():
            prev_rec = load_run_record(existing_run_json)
            prior_training_time_sec = float(prev_rec.get("training_time_sec", 0.0))
            prior_peak_mem_mb = max(
                prior_peak_mem_mb, float(prev_rec.get("peak_gpu_memory_mb", 0.0))
            )
            if not best_ckpt_sha:
                best_ckpt_sha = str(prev_rec.get("checkpoint_sha256", ""))

    reset_peak_gpu_memory(device)
    start_time = time.perf_counter()

    try:
        for epoch in range(start_epoch, epochs + 1):
            model.train()
            effective_beta = compute_kl_beta(
                epoch,
                target_beta=target_beta,
                warmup_epochs=warmup_epochs,
            )

            train_samples = 0
            sum_loss = 0.0
            sum_recon = 0.0
            sum_kl = 0.0
            sum_elbo = 0.0

            for batch in train_loader:
                x = batch[0].to(device, non_blocking=True)
                bs = int(x.shape[0])

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    recon, mu, logvar = model(x)

                # Always compute VAE loss & exp(logvar) in float32 for numerical stability
                loss, batch_stats = compute_vae_loss(
                    recon.float(),
                    x.float(),
                    mu.float(),
                    logvar.float(),
                    beta=effective_beta,
                    recon_loss_type=recon_loss_type,  # type: ignore[arg-type]
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite VAE training loss encountered at epoch {epoch}, step {global_step}."
                    )

                scaler.scale(loss).backward()
                if grad_clip_norm is not None and float(grad_clip_norm) > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm))
                scaler.step(optimizer)
                scaler.update()

                global_step += 1
                train_samples += bs
                sum_loss += batch_stats["loss"] * bs
                sum_recon += batch_stats["recon_loss"] * bs
                sum_kl += batch_stats["kl_divergence"] * bs
                sum_elbo += batch_stats["neg_elbo_beta1"] * bs

            val_metrics = evaluate_vae_on_loader(
                model,
                val_loader,
                device=device,
                recon_loss_type=recon_loss_type,  # type: ignore[arg-type]
                active_unit_threshold=active_threshold,
                use_amp=use_amp,
            )

            epoch_row = {
                "epoch": epoch,
                "global_step": global_step,
                "effective_beta": round(effective_beta, 6),
                "train_loss": round(sum_loss / max(train_samples, 1), 6),
                "train_recon_loss": round(sum_recon / max(train_samples, 1), 6),
                "train_kl_divergence": round(sum_kl / max(train_samples, 1), 6),
                "train_neg_elbo_beta1": round(sum_elbo / max(train_samples, 1), 6),
                "val_recon_loss": val_metrics["recon_loss"],
                "val_recon_mse_per_pixel": val_metrics["recon_mse_per_pixel"],
                "val_kl_divergence": val_metrics["kl_divergence"],
                "val_neg_elbo_beta1": val_metrics["neg_elbo_beta1"],
                "val_active_units": val_metrics["active_units"],
            }
            history.append(epoch_row)

            if log_every > 0 and (epoch == 1 or epoch % log_every == 0 or epoch == epochs):
                elapsed_now = prior_training_time_sec + (time.perf_counter() - start_time)
                print(
                    f"  [{run_name}] epoch {epoch:02d}/{epochs} | "
                    f"val_recon={val_metrics['recon_loss']:.2f} | "
                    f"val_kl={val_metrics['kl_divergence']:.2f} | "
                    f"neg_elbo={val_metrics['neg_elbo_beta1']:.2f} | "
                    f"AU={val_metrics['active_units']}/{val_metrics['latent_dim']} | "
                    f"elapsed={elapsed_now:.1f}s",
                    flush=True,
                )

            # Select best checkpoint after KL warm-up completes (or from any epoch if warmup >= epochs).
            eligible_for_best = (epoch >= warmup_epochs) or (warmup_epochs >= epochs)
            if eligible_for_best and val_metrics["neg_elbo_beta1"] < best_val_elbo:
                best_val_elbo = float(val_metrics["neg_elbo_beta1"])
                best_epoch = epoch
                _, best_ckpt_sha = save_checkpoint(
                    best_ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    global_step=global_step,
                    config=cfg,
                    seed=seed,
                    metrics=val_metrics,
                    extra={
                        "model_config": model.model_config(),
                        "best_epoch": best_epoch,
                        "best_val_elbo": best_val_elbo,
                    },
                    include_rng_states=True,
                    registry_path=registry_path,
                    experiment_name=run_name,
                    milestone=milestone,
                    owner=owner,
                    notes=f"Best VAL neg_elbo_beta1={best_val_elbo:.4f} at epoch {epoch}",
                )

            if (save_every > 0 and epoch % save_every == 0) or epoch == epochs:
                running_total_time = prior_training_time_sec + (time.perf_counter() - start_time)
                running_peak_mem = max(prior_peak_mem_mb, get_peak_gpu_memory_mb(device))
                save_checkpoint(
                    last_ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    global_step=global_step,
                    config=cfg,
                    seed=seed,
                    metrics=val_metrics,
                    extra={
                        "model_config": model.model_config(),
                        "history": history,
                        "best_epoch": best_epoch,
                        "best_val_elbo": best_val_elbo,
                        "best_ckpt_sha": best_ckpt_sha,
                        "cumulative_time_sec": round(running_total_time, 4),
                        "peak_gpu_memory_mb": round(running_peak_mem, 4),
                    },
                    include_rng_states=True,
                    registry_path=None,
                )

        elapsed_sec = prior_training_time_sec + (time.perf_counter() - start_time)
        peak_mem_mb = max(prior_peak_mem_mb, get_peak_gpu_memory_mb(device))

        # Evaluate the saved best checkpoint cleanly on VAL for final record consistency.
        if best_ckpt_path.is_file():
            load_checkpoint(best_ckpt_path, model=model, map_location=device)
            if not best_ckpt_sha:
                best_ckpt_sha = compute_sha256(best_ckpt_path)
        final_val_metrics = evaluate_vae_on_loader(
            model,
            val_loader,
            device=device,
            recon_loss_type=recon_loss_type,  # type: ignore[arg-type]
            active_unit_threshold=active_threshold,
        )
        final_metrics = {
            "best_epoch": best_epoch,
            "total_epochs": epochs,
            "val_recon_loss": final_val_metrics["recon_loss"],
            "val_recon_mse": final_val_metrics["recon_mse"],
            "val_recon_mse_per_pixel": final_val_metrics["recon_mse_per_pixel"],
            "val_recon_bce": final_val_metrics["recon_bce"],
            "val_kl_divergence": final_val_metrics["kl_divergence"],
            "val_neg_elbo_beta1": final_val_metrics["neg_elbo_beta1"],
            "val_active_units": final_val_metrics["active_units"],
            "val_active_units_ratio": final_val_metrics["active_units_ratio"],
            "latent_dim": final_val_metrics["latent_dim"],
        }

        record = create_run_record(
            experiment_name=run_name,
            milestone=milestone,
            owner=owner,
            status="completed",
            seed=seed,
            config=cfg,
            training_time_sec=elapsed_sec,
            peak_gpu_memory_mb=peak_mem_mb,
            final_metrics=final_metrics,
            history=history,
            checkpoint_path=str(best_ckpt_path),
            checkpoint_sha256=best_ckpt_sha,
            hardware=hardware_info,
            notes=str(cfg.get("description", "")),
        )
        record_path = save_run_record(record, runs_dir=runs_dir)
        record["run_record_path"] = str(record_path)
        return record

    except Exception as exc:
        elapsed_sec = prior_training_time_sec + (time.perf_counter() - start_time)
        peak_mem_mb = max(prior_peak_mem_mb, get_peak_gpu_memory_mb(device))
        failed_record = create_run_record(
            experiment_name=run_name,
            milestone=milestone,
            owner=owner,
            status="failed",
            seed=seed,
            config=cfg,
            training_time_sec=elapsed_sec,
            peak_gpu_memory_mb=peak_mem_mb,
            final_metrics={},
            history=history,
            checkpoint_path=str(last_ckpt_path) if last_ckpt_path.is_file() else "",
            hardware=hardware_info,
            notes=f"Failed with {type(exc).__name__}: {exc}",
        )
        save_run_record(failed_record, runs_dir=runs_dir)
        raise


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train Milestone 1 ConvVAE experiments.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/milestone_1/vae.yaml",
        help="Path to VAE YAML configuration file.",
    )
    parser.add_argument(
        "--run",
        type=str,
        default=None,
        help="Single experiment key under `experiments:` to execute.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all six controlled experiments defined in the YAML config.",
    )
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional batch size override.")
    parser.add_argument("--processed-dir", type=str, default=None, help="Override processed data dir.")
    parser.add_argument("--splits-dir", type=str, default=None, help="Override splits dir.")
    parser.add_argument("--device", type=str, default=None, help="Explicit device ('cuda' or 'cpu').")
    args = parser.parse_args(argv)

    if not args.all and not args.run:
        parser.error("Specify either --run <experiment_name> or --all.")

    raw = load_yaml_config(args.config)
    run_names = list(raw["experiments"].keys()) if args.all else [args.run]
    if args.all and args.resume:
        parser.error("--resume can only be used with a single --run, not --all.")

    first_cfg = resolve_experiment_config(args.config, run_names[0])
    processed_dir = args.processed_dir or first_cfg.get("processed_dir", "data/processed")
    images, labels = load_canonical_arrays(processed_dir)

    for run_name in run_names:
        cfg = resolve_experiment_config(args.config, run_name)
        if args.epochs is not None:
            cfg["epochs"] = int(args.epochs)
        if args.batch_size is not None:
            cfg["batch_size"] = int(args.batch_size)
        if args.processed_dir is not None:
            cfg["processed_dir"] = args.processed_dir
        if args.splits_dir is not None:
            cfg["splits_dir"] = args.splits_dir

        print(f"=== Running {run_name} (D={cfg['latent_dim']}, beta={cfg['beta']}, warmup={cfg['kl_warmup_epochs']}) ===")
        rec = train_vae_experiment(
            cfg,
            images=images,
            labels=labels,
            resume_from=args.resume,
            device_preference=args.device,
        )
        m = rec["final_metrics"]
        print(
            f"[DONE] {run_name}: val_recon={m['val_recon_loss']:.3f}, "
            f"val_kl={m['val_kl_divergence']:.3f}, neg_elbo={m['val_neg_elbo_beta1']:.3f}, "
            f"active_units={m['val_active_units']}/{m['latent_dim']}, "
            f"time={rec['training_time_sec']:.1f}s, peak_gpu={rec['peak_gpu_memory_mb']:.1f}MB"
        )


if __name__ == "__main__":
    main()
