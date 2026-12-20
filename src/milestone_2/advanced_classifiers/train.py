"""Milestone 2 Step 1 classifier training workflow (reuses Milestone 1 protocol)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch

from src.common.experiment_logging import save_run_record
from src.common.metrics import benchmark_classifier_inference, count_parameters
from src.common.utilities import get_device, load_yaml_config, resolve_path, set_global_seed
from src.milestone_1.classification.dataset import create_image_classification_dataloader
from src.milestone_1.classification.train import (
    build_classifier_optimizer,
    build_classifier_scheduler,
    train_classifier,
)
from src.milestone_1.data.dataset import load_canonical_arrays
from src.milestone_2.advanced_classifiers.models import build_advanced_classifier


def resolve_advanced_classifier_config(
    config_path: str | Path,
    model_name: str,
    *,
    trial_index: Optional[int] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Merge shared protocol, model config, and optional trial overrides."""
    raw = load_yaml_config(config_path)
    models = raw.get("models")
    if not isinstance(models, Mapping) or model_name not in models:
        avail = sorted(models.keys()) if isinstance(models, Mapping) else []
        raise KeyError(f"Model {model_name!r} not found in {config_path}. Available: {avail}")

    entry = models[model_name]
    if not isinstance(entry, Mapping) or not isinstance(entry.get("model_config"), Mapping):
        raise ValueError(f"Model {model_name!r} must define a `model_config` mapping.")

    cfg: dict[str, Any] = {}
    for section in ("data", "training_protocol"):
        sec = raw.get(section, {})
        if not isinstance(sec, Mapping):
            raise ValueError(f"Config section {section!r} must be a mapping.")
        cfg.update(sec)

    cfg.update({k: v for k, v in entry.items() if k != "model_config"})
    cfg["augmentation"] = dict(raw.get("augmentation", {}))
    cfg["model_config"] = dict(entry["model_config"])
    cfg["model_name"] = model_name
    cfg["owner"] = str(raw.get("owner", "member_2"))
    cfg["milestone"] = str(raw.get("milestone", "milestone_2"))
    cfg["num_classes"] = int(raw.get("num_classes", 10))

    max_trials = int(cfg.get("max_hyperparameter_trials", 4))
    if trial_index is not None:
        if int(trial_index) < 1 or int(trial_index) > max_trials:
            raise ValueError(
                f"trial_index={trial_index} exceeds Slide budget max_hyperparameter_trials={max_trials}."
            )
        cfg["trial_index"] = int(trial_index)

    if overrides:
        for k, v in overrides.items():
            if k == "model_config" and isinstance(v, Mapping):
                cfg["model_config"].update(v)
            else:
                cfg[k] = v

    seed = int(cfg.get("seed", 42))
    suffix = f"_trial{trial_index}" if trial_index is not None else ""
    cfg["experiment_name"] = str(
        cfg.get("experiment_name") or f"m2_{model_name}_seed{seed}{suffix}"
    )
    return cfg


def validate_trial_count(model_name: str, num_trials: int, max_trials: int = 4) -> None:
    """Enforce the per-classifier 100%-label hyperparameter trial limit."""
    if int(num_trials) > int(max_trials):
        raise ValueError(
            f"{model_name!r} requested {num_trials} trials, exceeding limit {max_trials}."
        )


def run_advanced_classifier(
    config: Mapping[str, Any],
    *,
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    device_preference: Optional[str] = None,
    resume_from: Optional[str | Path] = None,
    benchmark_batch_size: int = 16,
) -> dict[str, Any]:
    """Train one Milestone 2 classifier from scratch on TRAIN, selecting by VAL macro-F1."""
    cfg = dict(config)
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)
    device = get_device(device_preference)

    if images is None or labels is None:
        images, labels = load_canonical_arrays(cfg.get("processed_dir", "data/processed"))

    batch_size = int(cfg.get("batch_size", 128))
    num_workers = int(cfg.get("num_workers", 0))
    pin_memory = bool(cfg.get("pin_memory", False)) and device.type == "cuda"

    train_loader = create_image_classification_dataloader(
        "train",
        batch_size=batch_size,
        processed_dir=cfg.get("processed_dir", "data/processed"),
        splits_dir=cfg.get("splits_dir", "data/splits"),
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
        processed_dir=cfg.get("processed_dir", "data/processed"),
        splits_dir=cfg.get("splits_dir", "data/splits"),
        images=images,
        labels=labels,
        apply_augmentation=False,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = build_advanced_classifier(cfg["model_config"]).to(device)
    optimizer = build_classifier_optimizer(model, cfg)
    max_steps = int(cfg.get("max_steps", 3000))
    scheduler = build_classifier_scheduler(optimizer, cfg, max_steps=max_steps)

    record = train_classifier(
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
        register_checkpoints=bool(cfg.get("register_checkpoints", True)),
    )

    bench_n = min(int(benchmark_batch_size), int(images.shape[0]))
    bench_batch = (
        torch.from_numpy(np.ascontiguousarray(images[:bench_n])).permute(0, 3, 1, 2).float() / 255.0
    )
    bench = benchmark_classifier_inference(
        model,
        bench_batch,
        device=device,
        warmup_steps=2,
        measured_steps=5,
        use_amp=bool(cfg.get("use_amp", True)),
        num_classes=int(cfg.get("num_classes", 10)),
    )
    counts = count_parameters(model)
    record.setdefault("final_metrics", {})
    record["final_metrics"]["total_params"] = counts["total_params"]
    record["final_metrics"]["trainable_params"] = counts["trainable_params"]
    record["final_metrics"]["inference_ms_per_image"] = bench["mean_ms_per_image"]

    runs_dir = resolve_path(cfg.get("runs_dir", "results/runs"))
    save_run_record(record, runs_dir=runs_dir)
    return record


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train Milestone 2 Step 1 advanced classifiers.")
    parser.add_argument("--config", type=str, default="configs/milestone_2/advanced_classifiers.yaml")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["residual_cnn", "efficient_cnn", "small_vit"],
        help="Model names defined in advanced_classifiers.yaml.",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args(argv)

    summaries: list[dict[str, Any]] = []
    for model_name in args.models:
        cfg = resolve_advanced_classifier_config(args.config, model_name)
        rec = run_advanced_classifier(
            cfg,
            device_preference=args.device,
            resume_from=args.resume if len(args.models) == 1 else None,
        )
        fm = rec.get("final_metrics", {})
        summaries.append(
            {
                "model": model_name,
                "experiment_name": rec["experiment_name"],
                "val_top1_accuracy": fm.get("val_top1_accuracy"),
                "val_macro_f1": fm.get("val_macro_f1"),
                "total_params": fm.get("total_params"),
                "training_time_sec": rec.get("training_time_sec"),
            }
        )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
