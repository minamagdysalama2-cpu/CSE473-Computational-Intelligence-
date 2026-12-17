"""Milestone 2 Step 2 five-optimizer study, 3-seed replication, and one-time TEST evaluation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.common.checkpointing import load_checkpoint
from src.common.experiment_logging import create_run_record, save_run_record
from src.common.metrics import evaluate_classifier_on_loader
from src.common.utilities import ensure_dir, get_device, load_yaml_config, resolve_path, set_global_seed
from src.milestone_1.classification.dataset import create_image_classification_dataloader
from src.milestone_1.data.class_mapping import load_class_mapping
from src.milestone_1.data.dataset import load_canonical_arrays
from src.milestone_2.advanced_classifiers.models import build_advanced_classifier
from src.milestone_2.advanced_classifiers.train import run_advanced_classifier

OPTIMIZER_NAMES: tuple[str, ...] = ("sgd", "rmsprop", "adam", "nadam", "adamw")


def compute_steps_to_90pct_best_val_acc(
    history: Sequence[Mapping[str, Any]],
    *,
    fraction: float = 0.90,
) -> Optional[int]:
    """Return the first step reaching `fraction * max(val_top1_accuracy)`, or None if empty."""
    if not history:
        return None
    best_acc = max(float(row["val_top1_accuracy"]) for row in history)
    target = float(fraction) * best_acc
    for row in history:
        if float(row["val_top1_accuracy"]) >= target:
            return int(row["step"])
    return int(history[-1]["step"])


def aggregate_seed_runs(seed_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute mean and std metrics across multi-seed runs for the winning optimizer config."""
    if not seed_records:
        raise ValueError("seed_records must be non-empty.")

    val_accs = [float(r["final_metrics"]["val_top1_accuracy"]) for r in seed_records]
    val_f1s = [float(r["final_metrics"]["val_macro_f1"]) for r in seed_records]
    train_times = [float(r["training_time_sec"]) for r in seed_records]
    steps_90 = [
        float(s)
        for r in seed_records
        if (s := compute_steps_to_90pct_best_val_acc(r.get("history", []))) is not None
    ]

    best_seed_record = max(
        seed_records,
        key=lambda r: (
            float(r["final_metrics"]["val_macro_f1"]),
            float(r["final_metrics"]["val_top1_accuracy"]),
        ),
    )

    cfg0 = seed_records[0]["config"]
    return {
        "optimizer": cfg0["optimizer"],
        "learning_rate": float(cfg0["learning_rate"]),
        "seeds": [int(r["seed"]) for r in seed_records],
        "num_seeds": len(seed_records),
        "val_top1_accuracy_mean": round(float(np.mean(val_accs)), 6),
        "val_top1_accuracy_std": round(float(np.std(val_accs, ddof=0)), 6),
        "val_macro_f1_mean": round(float(np.mean(val_f1s)), 6),
        "val_macro_f1_std": round(float(np.std(val_f1s, ddof=0)), 6),
        "steps_to_90pct_mean": round(float(np.mean(steps_90)), 2) if steps_90 else None,
        "steps_to_90pct_std": round(float(np.std(steps_90, ddof=0)), 2) if steps_90 else None,
        "training_time_sec_mean": round(float(np.mean(train_times)), 3),
        "training_time_sec_std": round(float(np.std(train_times, ddof=0)), 3),
        "best_seed": int(best_seed_record["seed"]),
        "best_checkpoint_path": str(best_seed_record.get("checkpoint_path", "")),
        "best_checkpoint_sha256": str(best_seed_record.get("checkpoint_sha256", "")),
    }


def save_optimizer_table(
    grid_records: Sequence[Mapping[str, Any]],
    *,
    output_csv: str | Path = "results/milestone_2/tables/table_2_2_optimizers.csv",
) -> Path:
    """Write Table 2.2 optimizer sweep results to CSV."""
    rows: list[dict[str, Any]] = []
    for rec in grid_records:
        cfg = rec["config"]
        fm = rec["final_metrics"]
        steps_90 = compute_steps_to_90pct_best_val_acc(rec.get("history", []))
        rows.append(
            {
                "experiment_name": rec.get("experiment_name"),
                "optimizer": cfg.get("optimizer"),
                "learning_rate": cfg.get("learning_rate"),
                "seed": rec.get("seed"),
                "val_top1_accuracy": fm.get("val_top1_accuracy"),
                "val_macro_f1": fm.get("val_macro_f1"),
                "val_loss": fm.get("val_loss"),
                "best_step": fm.get("best_step"),
                "steps_to_90pct_best_val_acc": steps_90,
                "training_time_sec": rec.get("training_time_sec"),
                "peak_gpu_memory_mb": rec.get("peak_gpu_memory_mb"),
            }
        )

    out = resolve_path(output_csv)
    ensure_dir(out.parent)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out


def plot_optimizer_lr_sensitivity(
    grid_records: Sequence[Mapping[str, Any]],
    *,
    output_path: str | Path = "results/milestone_2/figures/m2_optimizer_val_acc_vs_lr.png",
) -> Path:
    """Plot VAL Top-1 accuracy vs learning rate (log-scale) for all five optimizers."""
    grouped: dict[str, list[tuple[float, float, float]]] = {}
    for rec in grid_records:
        opt = str(rec["config"]["optimizer"]).lower()
        lr = float(rec["config"]["learning_rate"])
        acc = float(rec["final_metrics"]["val_top1_accuracy"])
        f1 = float(rec["final_metrics"]["val_macro_f1"])
        grouped.setdefault(opt, []).append((lr, acc, f1))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for opt, pts in grouped.items():
        pts_sorted = sorted(pts, key=lambda t: t[0])
        lrs = [p[0] for p in pts_sorted]
        accs = [p[1] for p in pts_sorted]
        f1s = [p[2] for p in pts_sorted]
        axes[0].plot(lrs, accs, marker="o", label=opt)
        axes[1].plot(lrs, f1s, marker="s", label=opt)

    for ax, ylabel, title in (
        (axes[0], "VAL Top-1 Accuracy", "VAL Accuracy vs. Learning Rate"),
        (axes[1], "VAL Macro-F1", "VAL Macro-F1 vs. Learning Rate"),
    ):
        ax.set_xscale("log")
        ax.set_xlabel("Learning Rate (log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend()

    fig.suptitle("Milestone 2 Step 2 — Five-Optimizer LR Sweep (VAL Only)", fontweight="bold")
    fig.tight_layout()
    out = resolve_path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_seed_training_curves(
    seed_records: Sequence[Mapping[str, Any]],
    *,
    output_path: str | Path = "results/milestone_2/figures/m2_best_optimizer_curves.png",
) -> Path:
    """Plot VAL macro-F1 and loss curves across the 3 seeds of the winning optimizer."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    opt_name = str(seed_records[0]["config"]["optimizer"])
    lr = float(seed_records[0]["config"]["learning_rate"])

    for rec in seed_records:
        hist = rec.get("history", [])
        if not hist:
            continue
        steps = [int(row["step"]) for row in hist]
        val_acc = [float(row["val_top1_accuracy"]) for row in hist]
        val_loss = [float(row["val_loss"]) for row in hist]
        axes[0].plot(steps, val_acc, marker="o", markersize=3.0, label=f"seed {rec['seed']}")
        axes[1].plot(steps, val_loss, marker="o", markersize=3.0, label=f"seed {rec['seed']}")

    axes[0].set_title(f"{opt_name} (lr={lr:g}) — VAL Accuracy")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("VAL Accuracy")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].set_title(f"{opt_name} (lr={lr:g}) — VAL Loss")
    axes[1].set_xlabel("Training Step")
    axes[1].set_ylabel("VAL Loss")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    out = resolve_path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def evaluate_best_optimizer_on_test(
    checkpoint_path: str | Path,
    *,
    processed_dir: str | Path = "data/processed",
    splits_dir: str | Path = "data/splits",
    batch_size: int = 128,
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    device_preference: Optional[str] = None,
    output_json: str | Path = "results/runs/m2_best_classifier_test.json",
    confusion_figure: str | Path = "results/milestone_2/figures/m2_best_classifier_test_confusion_matrix.png",
) -> dict[str, Any]:
    """One-time final TEST evaluation of the single Step 2 selected classifier checkpoint."""
    device = get_device(device_preference)
    payload = load_checkpoint(checkpoint_path, map_location=device)
    cfg = payload.get("config", {})
    model_cfg = cfg.get("model_config") or payload.get("extra", {}).get("model_config")
    if not isinstance(model_cfg, Mapping):
        raise ValueError("Checkpoint missing `model_config` needed to reconstruct classifier.")

    model = build_advanced_classifier(model_cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    if images is None or labels is None:
        images, labels = load_canonical_arrays(processed_dir)

    test_loader = create_image_classification_dataloader(
        "test",
        batch_size=int(batch_size),
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        images=images,
        labels=labels,
        apply_augmentation=False,
        shuffle=False,
    )
    metrics = evaluate_classifier_on_loader(model, test_loader, device=device)

    cm = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    class_names = load_class_mapping().class_names
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(class_names)))
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(
        f"Best M2 Classifier TEST Confusion Matrix "
        f"(Acc={metrics['top1_accuracy']:.3f}, F1={metrics['macro_f1']:.3f})"
    )
    fig.tight_layout()
    cm_path = resolve_path(confusion_figure)
    ensure_dir(cm_path.parent)
    fig.savefig(cm_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "checkpoint_path": str(checkpoint_path),
        "model_name": cfg.get("model_name"),
        "optimizer": cfg.get("optimizer"),
        "learning_rate": cfg.get("learning_rate"),
        "seed": payload.get("seed"),
        "split": "test",
        "test_top1_accuracy": metrics["top1_accuracy"],
        "test_macro_f1": metrics["macro_f1"],
        "test_loss": metrics["loss"],
        "inference_ms_per_image": metrics["inference_ms_per_image"],
        "confusion_matrix": cm.tolist(),
        "per_class_counts": metrics["per_class_counts"],
        "confusion_figure": str(cm_path),
    }
    json_path = resolve_path(output_json)
    ensure_dir(json_path.parent)
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_optimizer_study(
    study_config_path: str | Path,
    selected_classifier_path: str | Path,
    *,
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    device_preference: Optional[str] = None,
    evaluate_test: bool = False,
) -> dict[str, Any]:
    """Execute the 5-optimizer x 3-LR sweep and 3-seed replication on the selected classifier."""
    raw_study = load_yaml_config(study_config_path)
    selected = load_yaml_config(selected_classifier_path)

    base_proto: dict[str, Any] = {}
    base_proto.update(selected.get("training_protocol", {}))
    base_proto.update(raw_study.get("data", {}))
    base_proto.update(raw_study.get("training_protocol", {}))
    base_proto["augmentation"] = dict(selected.get("augmentation", {}))
    base_proto["model_config"] = dict(selected["model_config"])
    base_proto["model_name"] = str(selected["selected_model"])
    base_proto["owner"] = str(raw_study.get("owner", "member_2"))
    base_proto["milestone"] = "milestone_2"

    optimizers_cfg = raw_study.get("optimizers", {})
    base_seed = int(base_proto.get("seed", 42))
    rep_seeds = [int(s) for s in raw_study.get("replication_seeds", [42, 123, 456])]

    if images is None or labels is None:
        images, labels = load_canonical_arrays(base_proto.get("processed_dir", "data/processed"))

    grid_records: list[dict[str, Any]] = []
    for opt_name, opt_spec in optimizers_cfg.items():
        lrs = [float(v) for v in opt_spec["learning_rates"]]
        extra_opt = {k: v for k, v in opt_spec.items() if k != "learning_rates"}
        for lr in lrs:
            cfg = dict(base_proto)
            cfg.update(extra_opt)
            cfg["optimizer"] = str(opt_name).lower()
            cfg["learning_rate"] = lr
            cfg["seed"] = base_seed
            lr_tag = f"{lr:.0e}".replace("-", "m").replace("+", "p")
            cfg["experiment_name"] = f"m2_opt_{opt_name}_lr_{lr_tag}_seed{base_seed}"
            set_global_seed(base_seed)
            rec = run_advanced_classifier(
                cfg, images=images, labels=labels, device_preference=device_preference
            )
            grid_records.append(rec)

    best_grid_rec = max(
        grid_records,
        key=lambda r: (
            float(r["final_metrics"]["val_macro_f1"]),
            float(r["final_metrics"]["val_top1_accuracy"]),
        ),
    )

    best_opt = str(best_grid_rec["config"]["optimizer"])
    best_lr = float(best_grid_rec["config"]["learning_rate"])
    seed_records: list[dict[str, Any]] = [best_grid_rec]
    for s in rep_seeds:
        if s == int(best_grid_rec["seed"]):
            continue
        cfg = dict(best_grid_rec["config"])
        cfg["seed"] = s
        lr_tag = f"{best_lr:.0e}".replace("-", "m").replace("+", "p")
        cfg["experiment_name"] = f"m2_opt_{best_opt}_lr_{lr_tag}_seed{s}"
        set_global_seed(s)
        seed_records.append(
            run_advanced_classifier(
                cfg, images=images, labels=labels, device_preference=device_preference
            )
        )

    agg = aggregate_seed_runs(seed_records)
    artifacts = raw_study.get("artifacts", {})
    table_path = save_optimizer_table(
        grid_records,
        output_csv=artifacts.get("table_out", "results/milestone_2/tables/table_2_2_optimizers.csv"),
    )
    lr_fig = plot_optimizer_lr_sensitivity(
        grid_records,
        output_path=artifacts.get(
            "lr_figure_out", "results/milestone_2/figures/m2_optimizer_val_acc_vs_lr.png"
        ),
    )
    seed_fig = plot_seed_training_curves(
        seed_records,
        output_path=artifacts.get(
            "seed_figure_out", "results/milestone_2/figures/m2_best_optimizer_curves.png"
        ),
    )

    summary_out = resolve_path(
        artifacts.get("summary_out", "results/milestone_2/optimizer_study_summary.json")
    )
    ensure_dir(summary_out.parent)
    result: dict[str, Any] = {
        "best_setting": agg,
        "table_path": str(table_path),
        "lr_figure_path": str(lr_fig),
        "seed_figure_path": str(seed_fig),
    }

    if evaluate_test and agg["best_checkpoint_path"]:
        test_json_out = artifacts.get("test_json_out", "results/runs/m2_best_classifier_test.json")
        test_cm_fig = artifacts.get(
            "test_confusion_figure_out",
            "results/milestone_2/figures/m2_best_classifier_test_confusion_matrix.png",
        )
        test_res = evaluate_best_optimizer_on_test(
            agg["best_checkpoint_path"],
            processed_dir=base_proto.get("processed_dir", "data/processed"),
            splits_dir=base_proto.get("splits_dir", "data/splits"),
            batch_size=int(base_proto.get("batch_size", 128)),
            images=images,
            labels=labels,
            device_preference=device_preference,
            output_json=test_json_out,
            confusion_figure=test_cm_fig,
        )
        result["test_evaluation"] = test_res

    summary_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    runs_dir = resolve_path(base_proto.get("runs_dir", "results/runs"))
    save_run_record(
        create_run_record(
            experiment_name="m2_optimizer_study_summary",
            milestone="milestone_2",
            owner=base_proto["owner"],
            status="completed",
            seed=base_seed,
            config={"study_config": str(study_config_path), "selected_classifier": str(selected_classifier_path)},
            training_time_sec=sum(float(r["training_time_sec"]) for r in grid_records),
            peak_gpu_memory_mb=max((float(r["peak_gpu_memory_mb"]) for r in grid_records), default=0.0),
            final_metrics=agg,
            checkpoint_path=agg.get("best_checkpoint_path", ""),
            checkpoint_sha256=agg.get("best_checkpoint_sha256", ""),
        ),
        runs_dir=runs_dir,
    )
    return result


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 2 Step 2 five-optimizer study.")
    parser.add_argument("--config", type=str, default="configs/milestone_2/optimizer_study.yaml")
    parser.add_argument(
        "--selected-classifier",
        type=str,
        default="configs/milestone_2/selected_classifier.yaml",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args(argv)

    summary = run_optimizer_study(
        args.config,
        args.selected_classifier,
        device_preference=args.device,
        evaluate_test=bool(args.evaluate_test),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
