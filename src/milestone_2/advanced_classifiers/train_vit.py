"""Member 3 Milestone 2 Pipeline: Small ViT Architecture Trials, Selection & TEST Evaluation.

Follows Team T01's exact Milestone 1 classification protocol:
- Fixed 64x64 RGB ImageNet-10 splits (TRAIN / VAL / TEST)
- Random initialization (NO pretrained weights)
- M1 training augmentation applied to TRAIN only
- Identical batch_size=128, max_steps=3000, eval_every_steps=100, early stopping on VAL macro-F1
- TEST split is evaluated ONCE ONLY on the single best Small ViT selected strictly on VAL macro-F1
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import optim

from src.common.experiment_logging import load_run_record, save_run_record
from src.common.metrics import count_parameters, evaluate_classifier_on_loader
from src.common.utilities import (
    compute_sha256,
    ensure_dir,
    get_device,
    load_yaml_config,
    resolve_path,
    set_global_seed,
)
from src.milestone_1.classification.dataset import create_image_classification_dataloader
from src.milestone_1.classification.train import build_classifier_optimizer, train_classifier
from src.milestone_1.data.class_mapping import load_class_mapping
from src.milestone_1.data.dataset import load_canonical_arrays
from src.milestone_2.advanced_classifiers.small_vit import (
    build_small_vit,
    draw_small_vit_architecture_diagram,
    load_small_vit_from_checkpoint,
)

VIT_TRIAL_TABLE_COLUMNS = (
    "trial_name",
    "status",
    "selected_best_vit",
    "patch_size",
    "embed_dim",
    "num_heads",
    "depth",
    "mlp_dim",
    "dropout",
    "learning_rate",
    "weight_decay",
    "val_macro_f1",
    "val_top1_accuracy",
    "test_macro_f1",
    "test_top1_accuracy",
    "best_step",
    "total_params",
    "training_time_sec",
    "inference_ms_per_image",
    "peak_gpu_memory_mb",
    "checkpoint_path",
    "checkpoint_sha256",
    "notes",
)


def build_warmup_cosine_scheduler(
    optimizer: optim.Optimizer,
    *,
    max_steps: int,
    warmup_steps: int = 200,
    min_lr_ratio: float = 0.01,
) -> optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay to `min_lr_ratio * base_lr`."""
    total = max(1, int(max_steps))
    warmup = max(0, min(int(warmup_steps), total - 1))

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, total - warmup))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def resolve_vit_trial_config(
    config_path: str | Path,
    trial_name: str,
) -> dict[str, Any]:
    """Merge shared M2 Small ViT protocol with one named trial's overrides."""
    raw = load_yaml_config(config_path)
    trials = raw.get("trials", {})
    if trial_name not in trials:
        available = ", ".join(trials.keys())
        raise KeyError(f"Trial {trial_name!r} not found in {config_path}. Available: {available}")

    trial_entry = trials[trial_name]
    cfg: dict[str, Any] = {}
    cfg.update(raw.get("data", {}))
    cfg.update(raw.get("training_protocol", {}))
    cfg["augmentation"] = dict(raw.get("augmentation", {}))
    for k, v in trial_entry.items():
        if k != "model_config":
            cfg[k] = v
    cfg["model_config"] = dict(trial_entry["model_config"])
    cfg["model_type"] = "small_vit"
    cfg["experiment_name"] = trial_name
    cfg["owner"] = str(raw.get("owner", "member_3"))
    cfg["milestone"] = str(raw.get("milestone", "milestone_2"))
    cfg["num_classes"] = int(raw.get("num_classes", 10))
    return cfg


def run_single_vit_trial(
    cfg: Mapping[str, Any],
    *,
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    device_preference: Optional[str] = None,
) -> dict[str, Any]:
    """Train one Small ViT trial on TRAIN, early-stopping and selecting on VAL only."""
    config = dict(cfg)
    seed = int(config.get("seed", 42))
    set_global_seed(seed)
    device = get_device(device_preference)

    if images is None or labels is None:
        images, labels = load_canonical_arrays(config.get("processed_dir", "data/processed"))

    batch_size = int(config.get("batch_size", 128))
    num_workers = int(config.get("num_workers", 2))
    pin_memory = bool(config.get("pin_memory", True)) and device.type == "cuda"

    train_loader = create_image_classification_dataloader(
        "train",
        batch_size=batch_size,
        processed_dir=config.get("processed_dir", "data/processed"),
        splits_dir=config.get("splits_dir", "data/splits"),
        images=images,
        labels=labels,
        augmentation_cfg=config.get("augmentation", {}),
        apply_augmentation=True,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        seed=seed,
    )
    val_loader = create_image_classification_dataloader(
        "val",
        batch_size=batch_size,
        processed_dir=config.get("processed_dir", "data/processed"),
        splits_dir=config.get("splits_dir", "data/splits"),
        images=images,
        labels=labels,
        apply_augmentation=False,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = build_small_vit(config["model_config"])
    optimizer = build_classifier_optimizer(model, config)
    max_steps = int(config.get("max_steps", 3000))
    warmup_steps = int(config.get("warmup_steps", 200))
    base_lr = float(config.get("learning_rate", 3e-4))
    min_lr = float(config.get("min_lr", 1e-6))
    min_lr_ratio = min(1.0, max(0.0, min_lr / max(base_lr, 1e-12)))
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        max_steps=max_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=min_lr_ratio,
    )

    return train_classifier(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        max_steps=max_steps,
        config=config,
        scheduler=scheduler,
        eval_every_steps=int(config.get("eval_every_steps", 100)),
        early_stopping_patience=int(config.get("early_stopping_patience", 8)),
        early_stopping_min_delta=float(config.get("early_stopping_min_delta", 0.0005)),
        grad_clip_norm=config.get("grad_clip_norm", 1.0),
        use_amp=bool(config.get("use_amp", True)),
        save_every_steps=int(config.get("save_every_steps", 500)),
        device=device,
        register_checkpoints=True,
        notes=str(config.get("notes", "")),
    )


def evaluate_vit_checkpoint_on_split(
    checkpoint_path: str | Path,
    *,
    split: str = "test",
    processed_dir: str | Path = "data/processed",
    splits_dir: str | Path = "data/splits",
    batch_size: int = 128,
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    device_preference: Optional[str] = None,
    update_run_json: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Load a Small ViT checkpoint and evaluate it once on `split`."""
    device = get_device(device_preference)
    ckpt_resolved = resolve_path(checkpoint_path)
    model, payload = load_small_vit_from_checkpoint(ckpt_resolved, device=device)
    cfg = payload.get("config", {})
    param_counts = count_parameters(model)

    if images is None or labels is None:
        images, labels = load_canonical_arrays(processed_dir)
    loader = create_image_classification_dataloader(
        split,
        batch_size=batch_size,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        images=images,
        labels=labels,
        apply_augmentation=False,
        shuffle=False,
    )

    use_amp = bool(cfg.get("use_amp", True)) and device.type == "cuda"
    metrics = evaluate_classifier_on_loader(
        model,
        loader,
        device=device,
        num_classes=int(cfg.get("num_classes", 10)),
        use_amp=use_amp,
    )
    metrics["checkpoint"] = str(ckpt_resolved)
    metrics["checkpoint_sha256"] = compute_sha256(ckpt_resolved)
    metrics["split"] = split
    metrics["global_step"] = int(payload.get("global_step", 0))
    metrics.update(param_counts)

    if update_run_json is not None:
        rec = load_run_record(update_run_json)
        fm = dict(rec.get("final_metrics", {}))
        fm[f"{split}_loss"] = metrics["loss"]
        fm[f"{split}_top1_accuracy"] = metrics["top1_accuracy"]
        fm[f"{split}_macro_f1"] = metrics["macro_f1"]
        fm[f"{split}_inference_time_sec"] = metrics["inference_time_sec"]
        fm[f"{split}_inference_ms_per_image"] = metrics["inference_ms_per_image"]
        fm[f"{split}_per_class_f1"] = metrics.get("per_class_f1", [])
        fm[f"{split}_confusion_matrix"] = metrics["confusion_matrix"].tolist()
        rec["final_metrics"] = fm
        save_run_record(
            rec,
            runs_dir=resolve_path(update_run_json).parent,
            filename=resolve_path(update_run_json).name,
        )

    return metrics


def select_best_vit_trial(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Select the winning Small ViT trial strictly by VAL macro-F1."""
    completed = [
        r
        for r in records
        if r.get("status") == "completed" and "val_macro_f1" in r.get("final_metrics", {})
    ]
    if not completed:
        raise ValueError("No completed Small ViT trial run records found.")
    return max(completed, key=lambda r: float(r["final_metrics"]["val_macro_f1"]))


def build_vit_trials_table(
    records: Sequence[dict[str, Any]],
    *,
    selected_trial_name: Optional[str] = None,
    output_csv: str | Path = "results/tables/table_2_1_vit_trials.csv",
) -> Path:
    """Write the Small ViT architecture trial log table directly from JSON run records."""
    out_path = resolve_path(output_csv)
    ensure_dir(out_path.parent)

    best_name = selected_trial_name
    if best_name is None:
        best_name = str(select_best_vit_trial(records)["experiment_name"])

    rows: list[dict[str, Any]] = []
    for rec in records:
        cfg = rec.get("config", {})
        mc = cfg.get("model_config", {})
        fm = rec.get("final_metrics", {})
        name = str(rec.get("experiment_name", ""))
        embed_dim = int(mc.get("embed_dim", 0))
        mlp_dim = int(round(embed_dim * float(mc.get("mlp_ratio", 4.0))))
        inf_ms = fm.get("test_inference_ms_per_image", fm.get("val_inference_ms_per_image", ""))

        rows.append(
            {
                "trial_name": name,
                "status": rec.get("status", ""),
                "selected_best_vit": name == best_name,
                "patch_size": mc.get("patch_size", ""),
                "embed_dim": embed_dim,
                "num_heads": mc.get("num_heads", ""),
                "depth": mc.get("depth", ""),
                "mlp_dim": mlp_dim,
                "dropout": mc.get("dropout", ""),
                "learning_rate": cfg.get("learning_rate", ""),
                "weight_decay": cfg.get("weight_decay", ""),
                "val_macro_f1": fm.get("val_macro_f1", ""),
                "val_top1_accuracy": fm.get("val_top1_accuracy", ""),
                "test_macro_f1": fm.get("test_macro_f1", ""),
                "test_top1_accuracy": fm.get("test_top1_accuracy", ""),
                "best_step": fm.get("best_step", ""),
                "total_params": fm.get("total_params", ""),
                "training_time_sec": rec.get("training_time_sec", ""),
                "inference_ms_per_image": inf_ms,
                "peak_gpu_memory_mb": rec.get("peak_gpu_memory_mb", ""),
                "checkpoint_path": rec.get("checkpoint_path", ""),
                "checkpoint_sha256": rec.get("checkpoint_sha256", ""),
                "notes": rec.get("notes", cfg.get("notes", "")),
            }
        )

    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=VIT_TRIAL_TABLE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def plot_vit_learning_curves(
    records: Sequence[dict[str, Any]],
    *,
    output_path: str | Path = "results/figures/m2_vit_learning_curves.png",
) -> Path:
    """Plot TRAIN/VAL loss and VAL macro-F1 learning curves across Small ViT trials."""
    completed = [r for r in records if r.get("history")]
    if not completed:
        raise ValueError("No Small ViT records with history found.")

    out_path = resolve_path(output_path)
    ensure_dir(out_path.parent)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    panels = [
        ("train_loss", "TRAIN Cross-Entropy Loss"),
        ("val_loss", "VAL Cross-Entropy Loss"),
        ("val_macro_f1", "VAL Macro-F1"),
    ]
    for ax, (key, title) in zip(axes, panels):
        for rec in completed:
            hist = rec["history"]
            steps = [int(h["step"]) for h in hist if key in h]
            vals = [float(h[key]) for h in hist if key in h]
            if steps:
                ax.plot(steps, vals, linewidth=2.0, label=str(rec["experiment_name"]))
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Training Step")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Value")
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("Milestone 2 — Small ViT Architecture Trials Learning Curves", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_vit_test_confusion_matrix(
    confusion_matrix: np.ndarray,
    *,
    class_names: Optional[Sequence[str]] = None,
    title: str = "Best Small ViT — TEST Confusion Matrix (500 images)",
    output_path: str | Path = "results/figures/m2_vit_test_confusion_matrix.png",
) -> Path:
    """Plot TEST confusion matrix and annotate per-class accuracy."""
    cm = np.asarray(confusion_matrix, dtype=np.int64)
    if class_names is None:
        mapping = load_class_mapping()
        class_names = [mapping[i]["name"] for i in range(cm.shape[0])]

    out_path = resolve_path(output_path)
    ensure_dir(out_path.parent)

    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(int(cm[i, j])),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    ax.set_ylabel("True Class", fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_all_vit_trials(
    config_path: str | Path = "configs/milestone_2/vit_classifier.yaml",
    *,
    device_preference: Optional[str] = None,
    evaluate_best_on_test: bool = True,
) -> dict[str, Any]:
    """Execute all configured Small ViT trials, select best on VAL, and evaluate best once on TEST."""
    raw = load_yaml_config(config_path)
    trial_names = list(raw.get("trials", {}).keys())
    max_trials = int(raw.get("training_protocol", {}).get("max_hyperparameter_trials", 4))
    if len(trial_names) > max_trials:
        raise ValueError(
            f"Config defines {len(trial_names)} trials, exceeding max_hyperparameter_trials={max_trials}."
        )

    processed_dir = raw.get("data", {}).get("processed_dir", "data/processed")
    splits_dir = raw.get("data", {}).get("splits_dir", "data/splits")
    runs_dir = resolve_path(raw.get("training_protocol", {}).get("runs_dir", "results/runs"))

    images, labels = load_canonical_arrays(processed_dir)
    records: list[dict[str, Any]] = []

    for name in trial_names:
        cfg = resolve_vit_trial_config(config_path, name)
        print(f"\n=== Training Small ViT Trial: {name} ===")
        rec = run_single_vit_trial(
            cfg,
            images=images,
            labels=labels,
            device_preference=device_preference,
        )
        fm = rec["final_metrics"]
        print(
            f"[DONE] {name}: VAL macro-F1={fm['val_macro_f1']:.4f}, "
            f"VAL acc={fm['val_top1_accuracy']:.4f}, params={fm['total_params']:,}, "
            f"time={rec['training_time_sec']:.1f}s"
        )
        records.append(rec)

    best_rec = select_best_vit_trial(records)
    best_name = str(best_rec["experiment_name"])
    print(
        f"\n>>> Selected Best Small ViT (by VAL macro-F1): {best_name} "
        f"(VAL macro-F1={best_rec['final_metrics']['val_macro_f1']:.4f})"
    )

    test_metrics = None
    if evaluate_best_on_test:
        best_json = runs_dir / f"{best_name}.json"
        test_metrics = evaluate_vit_checkpoint_on_split(
            best_rec["checkpoint_path"],
            split="test",
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            batch_size=int(raw.get("training_protocol", {}).get("batch_size", 128)),
            images=images,
            labels=labels,
            device_preference=device_preference,
            update_run_json=best_json,
        )
        # Reload updated best record so CSV includes TEST metrics
        best_rec = load_run_record(best_json)
        records = [best_rec if r["experiment_name"] == best_name else r for r in records]
        print(
            f"[TEST ONCE] {best_name}: TEST top-1 acc={test_metrics['top1_accuracy']:.4f}, "
            f"TEST macro-F1={test_metrics['macro_f1']:.4f}"
        )
        plot_vit_test_confusion_matrix(
            test_metrics["confusion_matrix"],
            title=f"Best Small ViT ({best_name}) — TEST Confusion Matrix",
        )

    table_path = build_vit_trials_table(records, selected_trial_name=best_name)
    curves_path = plot_vit_learning_curves(records)
    diagram_path = draw_small_vit_architecture_diagram(
        best_rec["config"]["model_config"],
        total_params=int(best_rec["final_metrics"].get("total_params", 0)),
    )

    return {
        "best_trial_name": best_name,
        "best_record": best_rec,
        "test_metrics": test_metrics,
        "table_path": str(table_path),
        "curves_path": str(curves_path),
        "diagram_path": str(diagram_path),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run Member 3 Milestone 2 Small ViT trials.")
    parser.add_argument(
        "--config",
        default="configs/milestone_2/vit_classifier.yaml",
        help="Path to Small ViT trials YAML config.",
    )
    parser.add_argument("--device", default=None, help="Device preference ('cuda' or 'cpu').")
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Skip final single TEST evaluation on the winning Small ViT.",
    )
    args = parser.parse_args(argv)
    summary = run_all_vit_trials(
        args.config,
        device_preference=args.device,
        evaluate_best_on_test=not args.skip_test,
    )
    print("\nSummary artifacts generated:")
    for k in ("best_trial_name", "table_path", "curves_path", "diagram_path"):
        print(f"  {k}: {summary[k]}")


if __name__ == "__main__":
    main()
