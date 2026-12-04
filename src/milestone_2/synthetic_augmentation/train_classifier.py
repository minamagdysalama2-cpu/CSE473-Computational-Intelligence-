"""Milestone 2 synthetic-augmentation classifier training across ratios and label fractions."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import nn

from src.common.experiment_logging import load_run_record
from src.common.utilities import get_device, load_yaml_config, resolve_path, set_global_seed
from src.milestone_1.classification.dataset import create_image_classification_dataloader
from src.milestone_1.classification.models import build_classifier_from_config
from src.milestone_1.classification.train import (
    build_classifier_optimizer,
    build_classifier_scheduler,
    resolve_classifier_config,
    train_classifier,
)
from src.milestone_1.data.dataset import load_canonical_arrays
from src.milestone_2.synthetic_augmentation.build_dataset import create_augmented_dataloader


def _format_ratio_tag(ratio: float) -> str:
    return str(ratio).replace(".", "_")


def _load_m4_classifier_factory(factory_spec: str) -> Callable[[Mapping[str, Any]], nn.Module]:
    """Import a callable `module.path:fn_name` supplied by Member 4 for the best optimizer-study classifier."""
    if ":" not in factory_spec:
        raise ValueError(
            f"Expected `module.path:function_name` for --m4-factory, got {factory_spec!r}."
        )
    mod_name, fn_name = factory_spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name)
    if not callable(fn):
        raise TypeError(f"{factory_spec!r} is not callable.")
    return fn


def run_synthetic_augmentation_experiment(
    *,
    classifier_family: str,
    label_setting: str,
    ratio: float,
    seed: int,
    aug_config_path: str | Path = "configs/milestone_2/synthetic_augmentation.yaml",
    m4_factory: Optional[str] = None,
    m4_config_overrides: Optional[Mapping[str, Any]] = None,
    real_images: Optional[np.ndarray] = None,
    real_labels: Optional[np.ndarray] = None,
    synthetic_archive_path: Optional[str | Path] = None,
    max_steps: Optional[int] = None,
    reuse_existing_ratio0: bool = True,
    device_preference: Optional[str] = None,
) -> dict[str, Any]:
    """Train one `(classifier_family, label_setting, ratio, seed)` run using M1 step-budget protocol."""
    aug_cfg = load_yaml_config(aug_config_path)
    base_cls_path = aug_cfg.get("base_classification_config", "configs/milestone_1/classification.yaml")
    label_cfg = aug_cfg["label_settings"][label_setting]
    real_split = str(label_cfg["split"])

    if classifier_family == "finetuned_vae_encoder":
        cfg = resolve_classifier_config(base_cls_path, "finetuned_vae_encoder")
    elif classifier_family == "best_optimizer_study_classifier":
        cfg = resolve_classifier_config(base_cls_path, "supervised_baseline")
        if m4_config_overrides:
            cfg.update(m4_config_overrides)
    else:
        raise ValueError(
            f"Unknown classifier_family {classifier_family!r}; expected "
            "'finetuned_vae_encoder' or 'best_optimizer_study_classifier'."
        )

    ratio_tag = _format_ratio_tag(ratio)
    exp_name = f"m2_aug_{classifier_family}_{label_setting}_r{ratio_tag}_seed{seed}"
    cfg["experiment_name"] = exp_name
    cfg["milestone"] = "milestone_2"
    cfg["owner"] = "member_3"
    cfg["seed"] = int(seed)
    cfg["label_setting"] = label_setting
    cfg["real_split"] = real_split
    cfg["synthetic_ratio"] = float(ratio)
    cfg["checkpoint_dir"] = aug_cfg["outputs"]["checkpoint_dir"]
    cfg["runs_dir"] = aug_cfg["outputs"]["runs_dir"]
    if max_steps is not None:
        cfg["max_steps"] = int(max_steps)

    # Reuse exact earlier ratio-0 run when available (e.g. M1 10%/100% finetuned_vae_encoder)
    if reuse_existing_ratio0 and float(ratio) == 0.0:
        runs_dir = resolve_path(cfg["runs_dir"])
        candidate_names = [exp_name]
        if classifier_family == "finetuned_vae_encoder":
            if label_setting == "100pct" and int(seed) == 42:
                candidate_names.append("finetuned_vae_encoder")
            elif label_setting == "10pct":
                candidate_names.append(f"finetuned_vae_encoder_10pct_seed{seed}")
        for cand in candidate_names:
            cand_path = runs_dir / f"{cand}.json"
            if cand_path.is_file():
                rec = load_run_record(cand_path)
                if rec.get("status") == "completed":
                    return rec

    set_global_seed(int(seed))
    device = get_device(device_preference)
    processed_dir = aug_cfg["data"]["processed_dir"]
    splits_dir = aug_cfg["data"]["splits_dir"]

    if real_images is None or real_labels is None:
        real_images, real_labels = load_canonical_arrays(processed_dir)

    if float(ratio) > 0.0:
        syn_path = synthetic_archive_path or aug_cfg["data"].get(f"synthetic_{label_setting}_path")
    else:
        syn_path = None

    train_loader, dataset_summary = create_augmented_dataloader(
        real_split=real_split,
        ratio=float(ratio),
        batch_size=int(cfg.get("batch_size", 128)),
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        real_images=real_images,
        real_labels=real_labels,
        synthetic_archive_path=syn_path,
        augmentation_cfg=cfg.get("augmentation", {}),
        shuffle=True,
        num_workers=int(cfg.get("num_workers", 0)),
        pin_memory=bool(cfg.get("pin_memory", True)) and device.type == "cuda",
        seed=int(seed),
    )
    val_loader = create_image_classification_dataloader(
        "val",
        batch_size=int(cfg.get("batch_size", 128)),
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        images=real_images,
        labels=real_labels,
        apply_augmentation=False,
        shuffle=False,
    )

    if classifier_family == "finetuned_vae_encoder":
        model = build_classifier_from_config(cfg, vae_cfg=cfg.get("selected_vae"), device=device)
    else:
        if not m4_factory:
            raise ValueError(
                "Training `best_optimizer_study_classifier` requires `--m4-factory module:fn` "
                "from Member 4's selected advanced classifier."
            )
        factory = _load_m4_classifier_factory(m4_factory)
        model = factory(cfg).to(device)

    optimizer = build_classifier_optimizer(model, cfg)
    budget = int(cfg.get("max_steps", 3000))
    scheduler = build_classifier_scheduler(optimizer, cfg, max_steps=budget)

    return train_classifier(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        max_steps=budget,
        config=cfg,
        scheduler=scheduler,
        eval_every_steps=int(cfg.get("eval_every_steps", 100)),
        early_stopping_patience=int(cfg.get("early_stopping_patience", 8)),
        early_stopping_min_delta=float(cfg.get("early_stopping_min_delta", 0.0005)),
        grad_clip_norm=cfg.get("grad_clip_norm", 1.0),
        use_amp=bool(cfg.get("use_amp", True)),
        save_every_steps=int(cfg.get("save_every_steps", 500)),
        device=device,
        extra_final_metrics={"dataset_summary": dataset_summary},
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train Milestone 2 synthetic-augmentation classifiers.")
    parser.add_argument("--config", type=str, default="configs/milestone_2/synthetic_augmentation.yaml")
    parser.add_argument(
        "--classifier",
        type=str,
        default="finetuned_vae_encoder",
        choices=["finetuned_vae_encoder", "best_optimizer_study_classifier", "all"],
    )
    parser.add_argument("--label-setting", type=str, default="all", choices=["10pct", "100pct", "all"])
    parser.add_argument("--m4-factory", type=str, default=None, help="Callable `module:fn` for M4 classifier.")
    parser.add_argument("--synthetic-10pct", type=str, default=None)
    parser.add_argument("--synthetic-100pct", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    aug_cfg = load_yaml_config(args.config)
    families = list(aug_cfg["classifiers"]) if args.classifier == "all" else [args.classifier]
    settings = ["10pct", "100pct"] if args.label_setting == "all" else [args.label_setting]
    ratios = [float(r) for r in aug_cfg["ratios"]]

    real_images, real_labels = load_canonical_arrays(aug_cfg["data"]["processed_dir"])
    for family in families:
        for setting in settings:
            seeds = [int(s) for s in aug_cfg["label_settings"][setting]["seeds"]]
            syn_path = (
                args.synthetic_10pct if setting == "10pct" else args.synthetic_100pct
            )
            for ratio in ratios:
                for seed in seeds:
                    rec = run_synthetic_augmentation_experiment(
                        classifier_family=family,
                        label_setting=setting,
                        ratio=ratio,
                        seed=seed,
                        aug_config_path=args.config,
                        m4_factory=args.m4_factory,
                        real_images=real_images,
                        real_labels=real_labels,
                        synthetic_archive_path=syn_path,
                        max_steps=args.max_steps,
                        device_preference=args.device,
                    )
                    fm = rec["final_metrics"]
                    print(
                        f"[DONE] {rec['experiment_name']}: "
                        f"val_acc={fm.get('val_top1_accuracy', 0.0):.4f}, "
                        f"val_macro_f1={fm.get('val_macro_f1', 0.0):.4f}"
                    )


if __name__ == "__main__":
    main()
