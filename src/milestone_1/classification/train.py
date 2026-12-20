"""Shared step-budget classification trainer for Milestone 1 & reusable by Milestone 2."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import nn, optim
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.common.checkpointing import load_checkpoint, save_checkpoint
from src.common.experiment_logging import create_run_record, load_run_record, save_run_record
from src.common.metrics import count_parameters, evaluate_classifier_on_loader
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
from src.milestone_1.classification.dataset import (
    create_image_classification_dataloader,
    create_latent_dataloader,
    ensure_cached_latents,
)
from src.milestone_1.classification.models import build_classifier_from_config
from src.milestone_1.data.dataset import load_canonical_arrays


def resolve_classifier_config(
    config_path: Path | str,
    model_name: str,
) -> dict[str, Any]:
    """Merge shared protocol, data/vae defaults, and model-specific overrides from `classification.yaml`."""
    raw = load_yaml_config(config_path)
    models = raw.get("models", {})
    if model_name not in models:
        available = ", ".join(sorted(models.keys()))
        raise KeyError(f"Model {model_name!r} not found in {config_path}. Available: {available}")

    merged: dict[str, Any] = {}
    merged.update(raw.get("data", {}))
    merged.update(raw.get("training_protocol", {}))
    merged["augmentation"] = dict(raw.get("augmentation", {}))
    merged["selected_vae"] = dict(raw.get("selected_vae", {}))
    merged.update(models[model_name])
    merged["model_name"] = model_name
    merged["experiment_name"] = model_name
    merged["owner"] = str(raw.get("owner", "member_3"))
    merged["milestone"] = str(raw.get("milestone", "milestone_1"))
    merged["num_classes"] = int(raw.get("num_classes", 10))
    return merged


def build_classifier_optimizer(
    model: nn.Module,
    cfg: Mapping[str, Any],
) -> optim.Optimizer:
    """Build optimizer over trainable parameters (`requires_grad=True`)."""
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("Model has no trainable parameters.")

    opt_name = str(cfg.get("optimizer", "adamw")).lower()
    lr = float(cfg.get("learning_rate", 3e-4))
    weight_decay = float(cfg.get("weight_decay", 1e-4))

    if opt_name == "adamw":
        return optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if opt_name == "adam":
        betas = (float(cfg.get("beta1", 0.9)), float(cfg.get("beta2", 0.999)))
        return optim.Adam(params, lr=lr, betas=betas, weight_decay=weight_decay)
    if opt_name == "sgd":
        momentum = float(cfg.get("momentum", 0.9))
        nesterov = bool(cfg.get("nesterov", True))
        return optim.SGD(
            params, lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=weight_decay
        )
    if opt_name == "rmsprop":
        momentum = float(cfg.get("momentum", 0.0))
        return optim.RMSprop(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    if opt_name == "nadam":
        betas = (float(cfg.get("beta1", 0.9)), float(cfg.get("beta2", 0.999)))
        return optim.NAdam(params, lr=lr, betas=betas, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer {opt_name!r}.")


def build_classifier_scheduler(
    optimizer: optim.Optimizer,
    cfg: Mapping[str, Any],
    *,
    max_steps: int,
) -> Optional[optim.lr_scheduler.LRScheduler]:
    """Build step-level learning-rate scheduler if configured."""
    sched_name = str(cfg.get("scheduler", "none")).lower()
    if sched_name in ("none", "", "null"):
        return None
    if sched_name == "cosine":
        eta_min = float(cfg.get("min_lr", 1e-6))
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, int(max_steps)), eta_min=eta_min
        )
    raise ValueError(f"Unsupported scheduler {sched_name!r}; expected 'cosine' or 'none'.")


def _infinite_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def train_classifier(
    *,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: optim.Optimizer,
    max_steps: int,
    config: Mapping[str, Any],
    scheduler: Optional[Any] = None,
    eval_every_steps: int = 100,
    early_stopping_patience: int = 8,
    early_stopping_min_delta: float = 0.0005,
    grad_clip_norm: Optional[float] = 1.0,
    use_amp: bool = True,
    save_every_steps: int = 500,
    resume_from: Optional[str | Path] = None,
    device: Optional[torch.device] = None,
    register_checkpoints: bool = True,
    extra_final_metrics: Optional[Mapping[str, Any]] = None,
    notes: Optional[str] = None,
) -> dict[str, Any]:
    """Train a classifier for a fixed maximum step budget with VAL macro-F1 early stopping.

    Never reads or evaluates the TEST split during training or model selection.
    """
    if max_steps <= 0:
        raise ValueError(f"max_steps must be positive, got {max_steps}.")
    if len(train_loader) == 0:
        raise ValueError("train_loader must not be empty.")
    if len(val_loader) == 0:
        raise ValueError("val_loader must not be empty.")

    cfg = dict(config)
    run_name = str(cfg["experiment_name"])
    owner = str(cfg.get("owner", "member_3"))
    milestone = str(cfg.get("milestone", "milestone_1"))
    seed = int(cfg.get("seed", 42))
    num_classes = int(cfg.get("num_classes", 10))

    checkpoint_dir = resolve_path(cfg.get("checkpoint_dir", "checkpoints/milestone_1/classifiers"))
    runs_dir = resolve_path(cfg.get("runs_dir", "results/runs"))
    registry_path = (
        resolve_path(cfg.get("checkpoints_registry", "results/checkpoints.csv"))
        if register_checkpoints
        else None
    )

    dev = device or get_device()
    model = model.to(dev)
    amp_enabled = bool(use_amp and dev.type == "cuda")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True

    hardware_info = get_hardware_info(dev)
    hardware_info["use_amp"] = amp_enabled
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    param_counts = count_parameters(model)

    model_cfg = (
        model.model_config() if hasattr(model, "model_config") else {"model_type": type(model).__name__}
    )

    global_step = 0
    history: list[dict[str, Any]] = []
    best_val_macro_f1 = -1.0
    best_val_acc = 0.0
    best_step = 0
    patience_counter = 0
    best_ckpt_path = checkpoint_dir / f"{run_name}_best.pt"
    last_ckpt_path = checkpoint_dir / f"{run_name}_last.pt"
    best_ckpt_sha = ""
    prior_training_time_sec = 0.0
    prior_peak_mem_mb = 0.0
    stopped_early = False

    if resume_from is not None:
        payload = load_checkpoint(
            resume_from,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            map_location=dev,
            restore_rng=True,
        )
        global_step = int(payload.get("global_step", 0))
        extra = payload.get("extra", {})
        history = list(extra.get("history", []))
        best_val_macro_f1 = float(extra.get("best_val_macro_f1", -1.0))
        best_val_acc = float(extra.get("best_val_acc", 0.0))
        best_step = int(extra.get("best_step", 0))
        patience_counter = int(extra.get("patience_counter", 0))
        best_ckpt_sha = str(extra.get("best_ckpt_sha", ""))
        prior_training_time_sec = float(extra.get("cumulative_time_sec", 0.0))
        prior_peak_mem_mb = float(extra.get("peak_gpu_memory_mb", 0.0))

        existing_run_json = runs_dir / f"{run_name}.json"
        if prior_training_time_sec <= 0.0 and existing_run_json.is_file():
            prev_rec = load_run_record(existing_run_json)
            prior_training_time_sec = float(prev_rec.get("training_time_sec", 0.0))
            prior_peak_mem_mb = max(
                prior_peak_mem_mb, float(prev_rec.get("peak_gpu_memory_mb", 0.0))
            )
            if not best_ckpt_sha:
                best_ckpt_sha = str(prev_rec.get("checkpoint_sha256", ""))

    reset_peak_gpu_memory(dev)
    start_time = time.perf_counter()

    batch_iter = _infinite_loader(train_loader)
    window_loss_sum = 0.0
    window_correct = 0
    window_samples = 0

    try:
        while global_step < max_steps:
            model.train()
            batch = next(batch_iter)
            inputs = batch[0].to(dev, non_blocking=True)
            targets = batch[1].to(dev, non_blocking=True, dtype=torch.int64)
            bs = int(targets.shape[0])

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                logits = model(inputs)
            logits_fp32 = logits.float()
            loss = F.cross_entropy(logits_fp32, targets)

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite training loss in {run_name} at step {global_step}."
                )

            scaler.scale(loss).backward()
            if grad_clip_norm is not None and float(grad_clip_norm) > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    float(grad_clip_norm),
                )
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()

            global_step += 1
            with torch.no_grad():
                preds = logits_fp32.argmax(dim=1)
                window_correct += int((preds == targets).sum().item())
                window_loss_sum += float(loss.item()) * bs
                window_samples += bs

            should_eval = (global_step % eval_every_steps == 0) or (global_step == max_steps)
            if should_eval:
                train_loss = window_loss_sum / max(window_samples, 1)
                train_acc = window_correct / max(window_samples, 1)
                window_loss_sum = 0.0
                window_correct = 0
                window_samples = 0

                val_eval = evaluate_classifier_on_loader(
                    model,
                    val_loader,
                    device=dev,
                    num_classes=num_classes,
                    use_amp=amp_enabled,
                )
                val_f1 = float(val_eval["macro_f1"])
                val_acc = float(val_eval["top1_accuracy"])
                val_loss = float(val_eval["loss"])

                row = {
                    "step": global_step,
                    "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
                    "train_loss": round(train_loss, 6),
                    "train_top1_accuracy": round(train_acc, 6),
                    "val_loss": val_loss,
                    "val_top1_accuracy": val_acc,
                    "val_macro_f1": val_f1,
                }
                history.append(row)

                improved = val_f1 > (best_val_macro_f1 + float(early_stopping_min_delta))
                if improved:
                    best_val_macro_f1 = val_f1
                    best_val_acc = val_acc
                    best_step = global_step
                    patience_counter = 0
                    _, best_ckpt_sha = save_checkpoint(
                        best_ckpt_path,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=0,
                        global_step=global_step,
                        config=cfg,
                        seed=seed,
                        metrics={
                            "val_loss": val_loss,
                            "val_top1_accuracy": val_acc,
                            "val_macro_f1": val_f1,
                        },
                        extra={
                            "model_config": model_cfg,
                            "best_step": best_step,
                            "best_val_macro_f1": best_val_macro_f1,
                            "best_val_acc": best_val_acc,
                        },
                        include_rng_states=True,
                        registry_path=registry_path,
                        experiment_name=run_name,
                        milestone=milestone,
                        owner=owner,
                        notes=f"Best VAL macro_f1={best_val_macro_f1:.4f} (acc={best_val_acc:.4f}) at step {global_step}",
                    )
                else:
                    patience_counter += 1

                if early_stopping_patience > 0 and patience_counter >= early_stopping_patience:
                    stopped_early = True

            if (
                (save_every_steps > 0 and global_step % save_every_steps == 0)
                or global_step == max_steps
                or stopped_early
            ):
                running_time = prior_training_time_sec + (time.perf_counter() - start_time)
                running_mem = max(prior_peak_mem_mb, get_peak_gpu_memory_mb(dev))
                save_checkpoint(
                    last_ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=0,
                    global_step=global_step,
                    config=cfg,
                    seed=seed,
                    metrics=history[-1] if history else {},
                    extra={
                        "model_config": model_cfg,
                        "history": history,
                        "best_step": best_step,
                        "best_val_macro_f1": best_val_macro_f1,
                        "best_val_acc": best_val_acc,
                        "best_ckpt_sha": best_ckpt_sha,
                        "patience_counter": patience_counter,
                        "cumulative_time_sec": round(running_time, 4),
                        "peak_gpu_memory_mb": round(running_mem, 4),
                    },
                    include_rng_states=True,
                    registry_path=None,
                )

            if stopped_early:
                break

        elapsed_sec = prior_training_time_sec + (time.perf_counter() - start_time)
        peak_mem_mb = max(prior_peak_mem_mb, get_peak_gpu_memory_mb(dev))

        if best_ckpt_path.is_file():
            load_checkpoint(best_ckpt_path, model=model, map_location=dev)
            if not best_ckpt_sha:
                best_ckpt_sha = compute_sha256(best_ckpt_path)

        final_val = evaluate_classifier_on_loader(
            model,
            val_loader,
            device=dev,
            num_classes=num_classes,
            use_amp=amp_enabled,
        )

        final_metrics: dict[str, Any] = {
            "best_step": best_step,
            "total_steps_executed": global_step,
            "max_steps_budget": max_steps,
            "stopped_early": stopped_early,
            "total_params": param_counts["total_params"],
            "trainable_params": param_counts["trainable_params"],
            "val_loss": final_val["loss"],
            "val_top1_accuracy": final_val["top1_accuracy"],
            "val_macro_f1": final_val["macro_f1"],
            "val_inference_time_sec": final_val["inference_time_sec"],
            "val_inference_ms_per_image": final_val["inference_ms_per_image"],
            "val_per_class_counts": final_val["per_class_counts"],
            "val_confusion_matrix": final_val["confusion_matrix"].tolist(),
        }
        if extra_final_metrics:
            final_metrics.update(extra_final_metrics)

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
            notes=notes if notes is not None else str(cfg.get("description", "")),
        )
        record_path = save_run_record(record, runs_dir=runs_dir)
        record["run_record_path"] = str(record_path)
        return record

    except Exception as exc:
        elapsed_sec = prior_training_time_sec + (time.perf_counter() - start_time)
        peak_mem_mb = max(prior_peak_mem_mb, get_peak_gpu_memory_mb(dev))
        failed_record = create_run_record(
            experiment_name=run_name,
            milestone=milestone,
            owner=owner,
            status="failed",
            seed=seed,
            config=cfg,
            training_time_sec=elapsed_sec,
            peak_gpu_memory_mb=peak_mem_mb,
            final_metrics={"total_steps_executed": global_step, **param_counts},
            history=history,
            checkpoint_path=str(last_ckpt_path) if last_ckpt_path.is_file() else "",
            hardware=hardware_info,
            notes=f"Failed with {type(exc).__name__}: {exc}",
        )
        save_run_record(failed_record, runs_dir=runs_dir)
        raise


def run_classification_experiment(
    cfg: Mapping[str, Any],
    *,
    train_split: str = "train",
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    resume_from: Optional[str | Path] = None,
    device_preference: Optional[str] = None,
    register_checkpoints: bool = True,
) -> dict[str, Any]:
    """High-level runner for one Milestone 1 classification configuration."""
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)
    device = get_device(device_preference)

    input_type = str(cfg.get("input_type", "image")).lower()
    batch_size = int(cfg.get("batch_size", 128))
    num_workers = int(cfg.get("num_workers", 0))
    pin_memory = bool(cfg.get("pin_memory", True)) and device.type == "cuda"
    splits_dir = cfg.get("splits_dir", "data/splits")
    processed_dir = cfg.get("processed_dir", "data/processed")
    latents_dir = cfg.get("latents_dir", "data/processed/vae_latents")
    vae_meta = cfg.get("selected_vae", {})

    if input_type == "latent":
        ensure_cached_latents(
            splits=(train_split, "val"),
            latents_dir=latents_dir,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            vae_checkpoint=vae_meta.get("checkpoint_path"),
            expected_latent_dim=int(cfg.get("latent_dim", vae_meta.get("latent_dim", 128))),
            batch_size=batch_size,
            device_preference=device_preference,
        )
        train_loader = create_latent_dataloader(
            train_split,
            batch_size=batch_size,
            latents_dir=latents_dir,
            splits_dir=splits_dir,
            expected_latent_dim=int(cfg.get("latent_dim", 128)),
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            seed=seed,
        )
        val_loader = create_latent_dataloader(
            "val",
            batch_size=batch_size,
            latents_dir=latents_dir,
            splits_dir=splits_dir,
            expected_latent_dim=int(cfg.get("latent_dim", 128)),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
    elif input_type == "image":
        if images is None or labels is None:
            images, labels = load_canonical_arrays(processed_dir)
        train_loader = create_image_classification_dataloader(
            train_split,
            batch_size=batch_size,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            images=images,
            labels=labels,
            augmentation_cfg=cfg.get("augmentation", {}),
            apply_augmentation=True,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            seed=seed,
        )
        val_loader = create_image_classification_dataloader(
            "val",
            batch_size=batch_size,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            images=images,
            labels=labels,
            apply_augmentation=False,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
    else:
        raise ValueError(f"Unsupported input_type {input_type!r}; expected 'latent' or 'image'.")

    model = build_classifier_from_config(cfg, vae_cfg=vae_meta, device=device)
    optimizer = build_classifier_optimizer(model, cfg)
    max_steps = int(cfg.get("max_steps", 3000))
    scheduler = build_classifier_scheduler(optimizer, cfg, max_steps=max_steps)

    return train_classifier(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        max_steps=max_steps,
        config=cfg,
        scheduler=scheduler,
        eval_every_steps=int(cfg.get("eval_every_steps", 100)),
        early_stopping_patience=int(cfg.get("early_stopping_patience", 8)),
        early_stopping_min_delta=float(cfg.get("early_stopping_min_delta", 0.0005)),
        grad_clip_norm=cfg.get("grad_clip_norm", 1.0),
        use_amp=bool(cfg.get("use_amp", True)),
        save_every_steps=int(cfg.get("save_every_steps", 500)),
        resume_from=resume_from,
        device=device,
        register_checkpoints=register_checkpoints,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train Milestone 1 baseline classifiers.")
    parser.add_argument("--config", type=str, default="configs/milestone_1/classification.yaml")
    parser.add_argument("--run", type=str, default=None, help="Single model key in `models:`.")
    parser.add_argument("--all", action="store_true", help="Run all five M1 baseline classifiers.")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional step budget override.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional batch size override.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    parser.add_argument("--processed-dir", type=str, default=None)
    parser.add_argument("--splits-dir", type=str, default=None)
    parser.add_argument("--latents-dir", type=str, default=None)
    parser.add_argument("--vae-checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    if not args.all and not args.run:
        parser.error("Specify either --run <model_name> or --all.")

    raw = load_yaml_config(args.config)
    model_names = list(raw["models"].keys()) if args.all else [args.run]
    if args.all and args.resume:
        parser.error("--resume can only be used with a single --run, not --all.")

    images: Optional[np.ndarray] = None
    labels: Optional[np.ndarray] = None

    for name in model_names:
        cfg = resolve_classifier_config(args.config, name)
        if args.max_steps is not None:
            cfg["max_steps"] = int(args.max_steps)
        if args.batch_size is not None:
            cfg["batch_size"] = int(args.batch_size)
        if args.seed is not None:
            cfg["seed"] = int(args.seed)
        if args.processed_dir is not None:
            cfg["processed_dir"] = args.processed_dir
        if args.splits_dir is not None:
            cfg["splits_dir"] = args.splits_dir
        if args.latents_dir is not None:
            cfg["latents_dir"] = args.latents_dir
        if args.vae_checkpoint is not None:
            cfg["selected_vae"]["checkpoint_path"] = args.vae_checkpoint
            if cfg.get("load_vae_encoder_weights"):
                cfg["pretrained_vae_checkpoint"] = args.vae_checkpoint

        if cfg.get("input_type") == "image" and (images is None or labels is None):
            images, labels = load_canonical_arrays(cfg["processed_dir"])

        print(f"=== Training Milestone 1 classifier: {name} ===")
        rec = run_classification_experiment(
            cfg,
            train_split="train",
            images=images,
            labels=labels,
            resume_from=args.resume,
            device_preference=args.device,
        )
        m = rec["final_metrics"]
        print(
            f"[DONE] {name}: val_acc={m['val_top1_accuracy']:.4f}, "
            f"val_macro_f1={m['val_macro_f1']:.4f}, best_step={m['best_step']}, "
            f"params={m['trainable_params']}/{m['total_params']}, "
            f"time={rec['training_time_sec']:.1f}s"
        )


if __name__ == "__main__":
    main()
