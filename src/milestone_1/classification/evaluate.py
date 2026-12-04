"""Evaluation, checkpoint reproduction, Table 1.3 generation, and Milestone 1 figures."""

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

from src.common.data_contracts.contracts import ALLOWED_SPLITS, NUM_CLASSES
from src.common.experiment_logging import load_run_record, save_run_record
from src.common.metrics import count_parameters, evaluate_classifier_on_loader
from src.common.utilities import compute_sha256, ensure_dir, get_device, load_yaml_config, resolve_path
from src.milestone_1.classification.dataset import (
    create_image_classification_dataloader,
    create_latent_dataloader,
)
from src.milestone_1.classification.models import (
    LinearProbe,
    MLPProbe,
    load_classifier_from_checkpoint,
)
from src.milestone_1.data.class_mapping import load_class_mapping
from src.milestone_1.data.dataset import load_canonical_arrays
from src.milestone_1.data.splits import load_split_indices

TABLE_1_3_COLUMNS = (
    "experiment_name",
    "model_type",
    "is_pretrained_reference",
    "selected_non_pretrained",
    "status",
    "val_top1_accuracy",
    "val_macro_f1",
    "test_top1_accuracy",
    "test_macro_f1",
    "total_params",
    "trainable_params",
    "training_time_sec",
    "inference_ms_per_image",
    "peak_gpu_memory_mb",
    "checkpoint_path",
    "checkpoint_sha256",
)


def evaluate_classifier_checkpoint(
    checkpoint_path: str | Path,
    *,
    split: str = "val",
    processed_dir: str | Path = "data/processed",
    splits_dir: str | Path = "data/splits",
    latents_dir: str | Path = "data/processed/vae_latents",
    batch_size: int = 128,
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    device_preference: Optional[str] = None,
    update_run_json: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Load any Milestone 1 classifier checkpoint and evaluate it on `split` (`val` or `test`)."""
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"Invalid split {split!r}. Must be one of {ALLOWED_SPLITS}.")

    device = get_device(device_preference)
    ckpt_resolved = resolve_path(checkpoint_path)
    model, payload = load_classifier_from_checkpoint(ckpt_resolved, device=device)
    cfg = payload.get("config", {})
    param_counts = count_parameters(model)

    is_latent_model = isinstance(model, (LinearProbe, MLPProbe))
    if is_latent_model:
        loader = create_latent_dataloader(
            split=split,
            batch_size=batch_size,
            latents_dir=latents_dir,
            splits_dir=splits_dir,
            expected_latent_dim=getattr(model, "latent_dim", None),
            shuffle=False,
        )
    else:
        if images is None or labels is None:
            images, labels = load_canonical_arrays(processed_dir)
        loader = create_image_classification_dataloader(
            split=split,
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
        num_classes=int(cfg.get("num_classes", NUM_CLASSES)),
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
        fm[f"{split}_per_class_counts"] = metrics["per_class_counts"]
        fm[f"{split}_confusion_matrix"] = metrics["confusion_matrix"].tolist()
        rec["final_metrics"] = fm
        save_run_record(
            rec,
            runs_dir=resolve_path(update_run_json).parent,
            filename=resolve_path(update_run_json).name,
        )

    return metrics


def load_classification_run_records(
    *,
    config_path: str | Path = "configs/milestone_1/classification.yaml",
    runs_dir: str | Path = "results/runs",
) -> list[dict[str, Any]]:
    """Load run JSON records matching the baseline model keys in `classification.yaml`."""
    cfg = load_yaml_config(config_path)
    model_names = list(cfg.get("models", {}).keys())
    r_dir = resolve_path(runs_dir)
    records: list[dict[str, Any]] = []
    for name in model_names:
        candidate = r_dir / f"{name}.json"
        if candidate.is_file():
            records.append(load_run_record(candidate))
    return records


def select_best_non_pretrained_classifier(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Select the best non-pretrained Milestone 1 classifier strictly by VAL macro-F1."""
    candidates = [
        r
        for r in records
        if r.get("status") == "completed"
        and not bool(r.get("config", {}).get("is_pretrained_reference", False))
        and "val_macro_f1" in r.get("final_metrics", {})
    ]
    if not candidates:
        raise ValueError("No completed non-pretrained Milestone 1 classifier runs found.")
    return max(candidates, key=lambda r: float(r["final_metrics"]["val_macro_f1"]))


def build_table_1_3(
    records: Sequence[dict[str, Any]],
    *,
    output_csv: str | Path = "results/tables/table_1_3_classifiers.csv",
    selected_experiment_name: Optional[str] = None,
) -> Path:
    """Generate Table 1.3 CSV directly from JSON run records."""
    out_path = resolve_path(output_csv)
    ensure_dir(out_path.parent)

    chosen_name = selected_experiment_name
    if chosen_name is None:
        try:
            chosen_name = str(select_best_non_pretrained_classifier(records)["experiment_name"])
        except ValueError:
            chosen_name = None

    rows: list[dict[str, Any]] = []
    for rec in records:
        cfg = rec.get("config", {})
        fm = rec.get("final_metrics", {})
        exp_name = str(rec.get("experiment_name", ""))
        inf_ms = fm.get(
            "test_inference_ms_per_image",
            fm.get("val_inference_ms_per_image", ""),
        )
        rows.append(
            {
                "experiment_name": exp_name,
                "model_type": cfg.get("model_type", ""),
                "is_pretrained_reference": bool(cfg.get("is_pretrained_reference", False)),
                "selected_non_pretrained": (exp_name == chosen_name) if chosen_name else False,
                "status": rec.get("status", ""),
                "val_top1_accuracy": fm.get("val_top1_accuracy", ""),
                "val_macro_f1": fm.get("val_macro_f1", ""),
                "test_top1_accuracy": fm.get("test_top1_accuracy", ""),
                "test_macro_f1": fm.get("test_macro_f1", ""),
                "total_params": fm.get("total_params", ""),
                "trainable_params": fm.get("trainable_params", ""),
                "training_time_sec": rec.get("training_time_sec", ""),
                "inference_ms_per_image": inf_ms,
                "peak_gpu_memory_mb": rec.get("peak_gpu_memory_mb", ""),
                "checkpoint_path": rec.get("checkpoint_path", ""),
                "checkpoint_sha256": rec.get("checkpoint_sha256", ""),
            }
        )

    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TABLE_1_3_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def plot_classifier_learning_curves(
    records: Sequence[dict[str, Any]],
    *,
    output_path: str | Path = "results/figures/m1_classifier_learning_curves.png",
) -> Path:
    """Plot TRAIN and VAL accuracy/loss/macro-F1 learning curves for M1 classifiers."""
    completed = [r for r in records if r.get("history")]
    if not completed:
        raise ValueError("No classifier run records with step history found to plot.")

    out_path = resolve_path(output_path)
    ensure_dir(out_path.parent)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    panels = [
        ("val_loss", "VAL Cross-Entropy Loss"),
        ("val_top1_accuracy", "VAL Top-1 Accuracy"),
        ("val_macro_f1", "VAL Macro-F1"),
    ]

    for ax, (metric_key, title) in zip(axes, panels):
        for rec in completed:
            hist = rec["history"]
            steps = [int(h["step"]) for h in hist]
            vals = [float(h[metric_key]) for h in hist]
            label = str(rec["experiment_name"])
            if rec.get("config", {}).get("is_pretrained_reference"):
                label += " (ref)"
            ax.plot(steps, vals, linewidth=1.8, label=label)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Training Step")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Value")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        fontsize=8.5,
        frameon=True,
        bbox_to_anchor=(0.5, -0.14),
    )
    fig.suptitle("Milestone 1 — Classifier Validation Learning Curves", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93), h_pad=1.6)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def find_most_confused_pair(
    confusion_matrix: np.ndarray,
    *,
    class_names: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Identify the most confused unordered class pair `(i, j)` with largest symmetric error."""
    cm = np.asarray(confusion_matrix, dtype=np.int64)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"Expected square confusion matrix, got shape {cm.shape}.")

    n = cm.shape[0]
    if class_names is None:
        try:
            class_names = load_class_mapping().class_names
        except Exception:
            class_names = tuple(str(i) for i in range(n))

    best_i, best_j, best_sym = 0, 1, -1
    for i in range(n):
        for j in range(i + 1, n):
            sym = int(cm[i, j] + cm[j, i])
            if sym > best_sym:
                best_sym = sym
                best_i, best_j = i, j

    off_diag = cm.copy()
    np.fill_diagonal(off_diag, -1)
    dir_true, dir_pred = np.unravel_index(int(np.argmax(off_diag)), cm.shape)

    return {
        "pair_indices": (int(best_i), int(best_j)),
        "pair_names": (str(class_names[best_i]), str(class_names[best_j])),
        "total_pair_confusions": int(best_sym),
        "i_as_j": int(cm[best_i, best_j]),
        "j_as_i": int(cm[best_j, best_i]),
        "top_directed": {
            "true_idx": int(dir_true),
            "pred_idx": int(dir_pred),
            "true_name": str(class_names[dir_true]),
            "pred_name": str(class_names[dir_pred]),
            "count": int(cm[dir_true, dir_pred]),
        },
    }


def plot_confusion_matrix_figure(
    confusion_matrix: np.ndarray,
    *,
    class_names: Optional[Sequence[str]] = None,
    title: str = "Best Non-Pretrained Classifier — TEST Confusion Matrix",
    output_path: str | Path = "results/figures/m1_best_classifier_test_confusion_matrix.png",
) -> Path:
    """Plot a 10x10 confusion matrix with fixed Team T01 class order and integer counts."""
    cm = np.asarray(confusion_matrix, dtype=np.int64)
    if class_names is None:
        try:
            class_names = load_class_mapping().class_names
        except Exception:
            class_names = tuple(str(i) for i in range(cm.shape[0]))

    out_path = resolve_path(output_path)
    ensure_dir(out_path.parent)

    fig, ax = plt.subplots(figsize=(8.8, 7.6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(class_names, fontsize=8.5)
    ax.set_xlabel("Predicted Label", fontsize=10, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=11.5, fontweight="bold")

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=8,
            )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93), h_pad=1.6)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_most_confused_pair_examples(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    images: np.ndarray,
    split_indices: np.ndarray,
    pair_info: Mapping[str, Any],
    *,
    class_names: Optional[Sequence[str]] = None,
    max_examples: int = 8,
    output_path: str | Path = "results/figures/m1_most_confused_pair_examples.png",
) -> Path:
    """Plot misclassified TEST examples between the most confused pair of classes."""
    i, j = pair_info["pair_indices"]
    if class_names is None:
        class_names = load_class_mapping().class_names

    err_mask = ((y_true == i) & (y_pred == j)) | ((y_true == j) & (y_pred == i))
    err_positions = np.where(err_mask)[0][:max_examples]
    if err_positions.size == 0:
        # Fall back to showing representative samples from both classes if 0 errors occurred.
        err_positions = np.concatenate(
            [np.where(y_true == i)[0][: max_examples // 2], np.where(y_true == j)[0][: max_examples // 2]]
        )

    out_path = resolve_path(output_path)
    ensure_dir(out_path.parent)

    n_show = int(len(err_positions))
    cols = min(4, max(1, n_show))
    rows = int(np.ceil(n_show / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.8 * rows))
    axes_arr = np.atleast_1d(axes).ravel()

    for ax_idx, ax in enumerate(axes_arr):
        if ax_idx >= n_show:
            ax.axis("off")
            continue
        pos = int(err_positions[ax_idx])
        canon_idx = int(split_indices[pos])
        ax.imshow(images[canon_idx])
        ax.set_title(
            f"True: {class_names[int(y_true[pos])]}\nPred: {class_names[int(y_pred[pos])]}",
            fontsize=8.5,
        )
        ax.axis("off")

    name_i, name_j = pair_info["pair_names"]
    fig.suptitle(
        f"Most Confused Pair on TEST: {name_i} vs {name_j} "
        f"({pair_info['total_pair_confusions']} confusions)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93), h_pad=1.6)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def resolve_checkpoint_from_registry(
    experiment_name: str,
    *,
    registry_path: str | Path = "results/checkpoints.csv",
    checkpoint_dir: str | Path = "checkpoints/milestone_1/classifiers",
) -> Path:
    """Look up a checkpoint filename from `results/checkpoints.csv` and locate it locally."""
    reg = resolve_path(registry_path)
    if not reg.is_file():
        raise FileNotFoundError(f"Checkpoint registry not found: {reg}")
    with reg.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("experiment_name") == experiment_name:
                ckpt_file = resolve_path(checkpoint_dir) / row["checkpoint"]
                if not ckpt_file.is_file():
                    raise FileNotFoundError(
                        f"Checkpoint {ckpt_file} listed in {reg} is not present locally "
                        f"(cloud_location={row.get('cloud_location', '')})."
                    )
                actual_sha = compute_sha256(ckpt_file)
                expected_sha = row.get("sha256", "")
                if expected_sha and actual_sha != expected_sha:
                    raise ValueError(
                        f"SHA-256 mismatch for {ckpt_file}: expected {expected_sha}, got {actual_sha}."
                    )
                return ckpt_file
    raise KeyError(f"Experiment {experiment_name!r} not found in {reg}.")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Milestone 1 classifier checkpoints and build Table 1.3 & figures."
    )
    parser.add_argument("--config", type=str, default="configs/milestone_1/classification.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to a .pt checkpoint.")
    parser.add_argument("--experiment", type=str, default=None, help="Lookup checkpoint via checkpoints.csv.")
    parser.add_argument("--split", type=str, default="val", choices=list(ALLOWED_SPLITS))
    parser.add_argument("--run-json", type=str, default=None, help="Optional run JSON to update.")
    parser.add_argument("--build-tables", action="store_true", help="Build Table 1.3 and figures.")
    parser.add_argument(
        "--eval-test",
        action="store_true",
        help="Evaluate final models once on TEST when building Table 1.3 (only after selection is fixed!).",
    )
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--splits-dir", type=str, default="data/splits")
    parser.add_argument("--latents-dir", type=str, default="data/processed/vae_latents")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    if args.checkpoint or args.experiment:
        ckpt_path = (
            Path(args.checkpoint)
            if args.checkpoint
            else resolve_checkpoint_from_registry(args.experiment)
        )
        metrics = evaluate_classifier_checkpoint(
            ckpt_path,
            split=args.split,
            processed_dir=args.processed_dir,
            splits_dir=args.splits_dir,
            latents_dir=args.latents_dir,
            batch_size=args.batch_size,
            device_preference=args.device,
            update_run_json=args.run_json,
        )
        summary = {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in metrics.items()
            if k not in ("y_true", "y_pred", "logits")
        }
        print(json.dumps(summary, indent=2))
        return

    if args.build_tables:
        records = load_classification_run_records(config_path=args.config, runs_dir=args.runs_dir)
        if not records:
            raise FileNotFoundError(f"No Milestone 1 classifier run JSONs found in {args.runs_dir}.")

        images, labels = load_canonical_arrays(args.processed_dir)
        if args.eval_test:
            for rec in records:
                if rec.get("status") != "completed":
                    continue
                ckpt = rec.get("checkpoint_path")
                if not ckpt or not Path(ckpt).is_file():
                    continue
                run_json = resolve_path(args.runs_dir) / f"{rec['experiment_name']}.json"
                evaluate_classifier_checkpoint(
                    ckpt,
                    split="test",
                    processed_dir=args.processed_dir,
                    splits_dir=args.splits_dir,
                    latents_dir=args.latents_dir,
                    batch_size=args.batch_size,
                    images=images,
                    labels=labels,
                    device_preference=args.device,
                    update_run_json=run_json,
                )
            records = load_classification_run_records(config_path=args.config, runs_dir=args.runs_dir)

        best = select_best_non_pretrained_classifier(records)
        table_path = build_table_1_3(
            records,
            selected_experiment_name=str(best["experiment_name"]),
        )
        curves_path = plot_classifier_learning_curves(records)
        print(f"Table 1.3 saved      : {table_path}")
        print(f"Learning curves saved: {curves_path}")
        print(
            f"Best non-pretrained  : {best['experiment_name']} "
            f"(VAL macro_f1={best['final_metrics']['val_macro_f1']:.4f})"
        )

        best_ckpt = best.get("checkpoint_path")
        if best_ckpt and Path(best_ckpt).is_file() and (
            args.eval_test or "test_confusion_matrix" in best.get("final_metrics", {})
        ):
            test_eval = evaluate_classifier_checkpoint(
                best_ckpt,
                split="test",
                processed_dir=args.processed_dir,
                splits_dir=args.splits_dir,
                latents_dir=args.latents_dir,
                batch_size=args.batch_size,
                images=images,
                labels=labels,
                device_preference=args.device,
            )
            cm = test_eval["confusion_matrix"]
            cm_path = plot_confusion_matrix_figure(
                cm,
                title=f"Best M1 Classifier ({best['experiment_name']}) — TEST Confusion Matrix",
            )
            pair_info = find_most_confused_pair(cm)
            test_indices = load_split_indices(args.splits_dir, "test")
            pair_path = plot_most_confused_pair_examples(
                test_eval["y_true"],
                test_eval["y_pred"],
                images,
                test_indices,
                pair_info,
            )
            print(f"TEST CM saved        : {cm_path}")
            print(f"Confused pair saved  : {pair_path}")
            print(f"Most confused pair   : {json.dumps(pair_info)}")
        return

    parser.error("Specify --checkpoint <path>, --experiment <name>, or --build-tables.")


if __name__ == "__main__":
    main()
