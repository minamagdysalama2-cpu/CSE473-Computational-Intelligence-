"""Train Milestone 2 advanced classifiers with the shared classification protocol."""

from __future__ import annotations

import argparse
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
from torch import nn

from src.common.utilities import get_device, load_yaml_config, set_global_seed
from src.milestone_1.classification.dataset import create_image_classification_dataloader
from src.milestone_1.classification.train import (
    build_classifier_optimizer,
    build_classifier_scheduler,
    train_classifier,
)
from src.milestone_1.data.dataset import load_canonical_arrays
from src.milestone_2.advanced_classifiers.models import EfficientCNN, ResidualCNN, SmallViT

MODEL_BUILDERS: dict[str, Callable[..., nn.Module]] = {
    "residual_cnn": ResidualCNN,
    "efficient_cnn": EfficientCNN,
    "small_vit": SmallViT,
}


def resolve_advanced_config(config_path: str, model_name: str) -> dict[str, Any]:
    """Merge shared data/training settings with one advanced model configuration."""
    raw = load_yaml_config(config_path)
    models = raw.get("models")
    if not isinstance(models, Mapping) or model_name not in models:
        available = ", ".join(sorted(models)) if isinstance(models, Mapping) else ""
        raise KeyError(
            f"Model {model_name!r} not found in {config_path}. Available: {available}"
        )

    model_entry = models[model_name]
    if not isinstance(model_entry, Mapping):
        raise ValueError(f"Configuration for model {model_name!r} must be a mapping.")
    model_config = model_entry.get("model_config")
    if not isinstance(model_config, Mapping):
        raise ValueError(f"Model {model_name!r} must define a model_config mapping.")

    config: dict[str, Any] = {}
    for section in ("data", "training_protocol"):
        values = raw.get(section, {})
        if not isinstance(values, Mapping):
            raise ValueError(f"Configuration section {section!r} must be a mapping.")
        config.update(values)
    config.update({key: value for key, value in model_entry.items() if key != "model_config"})

    augmentation = raw.get("augmentation", {})
    if not isinstance(augmentation, Mapping):
        raise ValueError("Configuration section 'augmentation' must be a mapping.")
    config["augmentation"] = dict(augmentation)
    config["model_config"] = dict(model_config)
    config["model_name"] = model_name
    config["experiment_name"] = str(
        config.get("experiment_name", f"advanced_{model_name}_seed{config.get('seed', 42)}")
    )
    config["owner"] = str(raw.get("owner", "member_4"))
    config["milestone"] = str(raw.get("milestone", "milestone_2"))
    config["num_classes"] = int(raw.get("num_classes", 10))
    return config


def build_advanced_classifier(model_config: Mapping[str, Any]) -> nn.Module:
    """Construct an advanced classifier from its serialized model configuration."""
    model_type = model_config.get("model_type")
    if not isinstance(model_type, str) or model_type not in MODEL_BUILDERS:
        supported = ", ".join(sorted(MODEL_BUILDERS))
        raise ValueError(f"Unsupported model_type {model_type!r}; expected one of {supported}.")
    constructor_args = {key: value for key, value in model_config.items() if key != "model_type"}
    return MODEL_BUILDERS[model_type](**constructor_args)


def run_advanced_classifier(
    config: Mapping[str, Any],
    *,
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    device_preference: Optional[str] = None,
    resume_from: Optional[str] = None,
) -> dict[str, Any]:
    """Train one advanced classifier, evaluating and early-stopping on VAL only."""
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

    model = build_advanced_classifier(cfg["model_config"])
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
        register_checkpoints=True,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train one or all Milestone 2 advanced classifiers."
    )
    parser.add_argument(
        "--config",
        default="configs/milestone_2/advanced_classifiers.yaml",
        help="Path to the advanced-classifier YAML configuration.",
    )
    parser.add_argument(
        "--model",
        choices=(*MODEL_BUILDERS, "all"),
        default="all",
        help="Model to train; 'all' runs the three configured models sequentially.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional PyTorch device, such as 'cuda' or 'cpu'. Defaults to automatic selection.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Optional checkpoint path; only valid when training one model.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Optional persistent directory for checkpoints, such as a mounted Google Drive path.",
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="Optional persistent directory for JSON run records.",
    )
    args = parser.parse_args(argv)
    if args.resume and args.model == "all":
        parser.error("--resume can only be used with a single --model.")

    model_names = tuple(MODEL_BUILDERS) if args.model == "all" else (args.model,)
    images, labels = load_canonical_arrays()
    for model_name in model_names:
        config = resolve_advanced_config(args.config, model_name)
        if args.checkpoint_dir:
            config["checkpoint_dir"] = args.checkpoint_dir
        if args.runs_dir:
            config["runs_dir"] = args.runs_dir
        record = run_advanced_classifier(
            config,
            images=images,
            labels=labels,
            device_preference=args.device,
            resume_from=args.resume,
        )
        metrics = record["final_metrics"]
        print(
            f"{model_name}: VAL macro-F1={metrics['val_macro_f1']:.4f}, "
            f"VAL accuracy={metrics['val_top1_accuracy']:.4f}, "
            f"checkpoint={record['checkpoint_path']}"
        )


if __name__ == "__main__":
    main()
