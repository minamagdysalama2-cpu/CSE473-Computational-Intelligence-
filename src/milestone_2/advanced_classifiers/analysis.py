"""Compare Milestone 2 Step 1 advanced classifiers and freeze the VAL-selected winner."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from src.common.experiment_logging import load_run_record
from src.common.utilities import compute_sha256, ensure_dir, find_repo_root, resolve_path

EXPECTED_MODELS: tuple[str, ...] = ("residual_cnn", "efficient_cnn", "small_vit")


def _portable_path(path: str | Path) -> str:
    resolved = resolve_path(path)
    root = find_repo_root()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return str(resolved)


def select_best_advanced_classifier(
    records: Sequence[Mapping[str, Any]],
    *,
    require_all_models: bool = True,
) -> Mapping[str, Any]:
    """Select the completed run with the highest VAL macro-F1 (tie-broken by VAL accuracy)."""
    if not records:
        raise ValueError("No classifier run records supplied.")

    seen_models: set[str] = set()
    valid: list[Mapping[str, Any]] = []
    for rec in records:
        cfg = rec.get("config", {})
        model_name = str(cfg.get("model_name", ""))
        if not model_name:
            raise ValueError("Run record missing `config.model_name`.")
        if rec.get("status") != "completed":
            raise ValueError(f"Run for {model_name!r} is not completed (status={rec.get('status')!r}).")
        fm = rec.get("final_metrics", {})
        f1 = float(fm.get("val_macro_f1", float("nan")))
        if not math.isfinite(f1):
            raise ValueError(f"Run for {model_name!r} has non-finite val_macro_f1.")
        seen_models.add(model_name)
        valid.append(rec)

    if require_all_models:
        missing = sorted(set(EXPECTED_MODELS) - seen_models)
        if missing:
            raise ValueError(f"Missing completed classifier runs for: {missing}.")

    return max(
        valid,
        key=lambda r: (
            float(r["final_metrics"]["val_macro_f1"]),
            float(r["final_metrics"].get("val_top1_accuracy", 0.0)),
        ),
    )


def save_classifier_comparison_table(
    records: Sequence[Mapping[str, Any]],
    *,
    output_csv: str | Path = "results/milestone_2/tables/table_2_1_classifiers.csv",
    frozen_config_path: str | Path = "configs/milestone_2/selected_classifier.yaml",
    verify_checkpoints: bool = True,
    require_all_models: bool = True,
) -> tuple[Path, Path]:
    """Write Table 2.1 classifier comparison CSV and freeze `selected_classifier.yaml`."""
    best = select_best_advanced_classifier(records, require_all_models=require_all_models)

    rows: list[dict[str, Any]] = []
    for rec in records:
        cfg = rec["config"]
        fm = rec["final_metrics"]
        ckpt_path = str(rec.get("checkpoint_path", ""))
        ckpt_sha = str(rec.get("checkpoint_sha256", ""))
        if verify_checkpoints and ckpt_path:
            resolved_ckpt = resolve_path(ckpt_path)
            if not resolved_ckpt.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {resolved_ckpt}")
            if len(ckpt_sha) == 64 and compute_sha256(resolved_ckpt).lower() != ckpt_sha.lower():
                raise ValueError(f"Checkpoint SHA-256 mismatch for {cfg['model_name']!r}.")
        rows.append(
            {
                "experiment_name": rec.get("experiment_name", cfg.get("experiment_name")),
                "model": cfg.get("model_name"),
                "val_top1_accuracy": fm.get("val_top1_accuracy"),
                "val_macro_f1": fm.get("val_macro_f1"),
                "val_loss": fm.get("val_loss"),
                "total_params": fm.get("total_params"),
                "best_step": fm.get("best_step"),
                "training_time_sec": rec.get("training_time_sec"),
                "peak_gpu_memory_mb": rec.get("peak_gpu_memory_mb"),
                "inference_ms_per_image": fm.get("inference_ms_per_image"),
                "checkpoint_path": _portable_path(ckpt_path) if ckpt_path else "",
                "checkpoint_sha256": ckpt_sha,
            }
        )

    csv_path = resolve_path(output_csv)
    ensure_dir(csv_path.parent)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    best_cfg = best["config"]
    best_fm = best["final_metrics"]
    frozen = {
        "owner": best.get("owner", "member_2"),
        "milestone": "milestone_2",
        "selection_metric": "val_macro_f1",
        "selected_model": best_cfg["model_name"],
        "selected_experiment_name": best.get("experiment_name", best_cfg.get("experiment_name")),
        "checkpoint_path": _portable_path(best["checkpoint_path"]) if best.get("checkpoint_path") else "",
        "checkpoint_sha256": best.get("checkpoint_sha256", ""),
        "val_macro_f1": best_fm.get("val_macro_f1"),
        "val_top1_accuracy": best_fm.get("val_top1_accuracy"),
        "model_config": dict(best_cfg["model_config"]),
        "augmentation": dict(best_cfg.get("augmentation", {})),
        "training_protocol": {
            k: best_cfg[k]
            for k in (
                "seed",
                "batch_size",
                "max_steps",
                "eval_every_steps",
                "early_stopping_metric",
                "early_stopping_patience",
                "early_stopping_min_delta",
                "grad_clip_norm",
                "use_amp",
                "scheduler",
                "min_lr",
                "processed_dir",
                "splits_dir",
                "num_workers",
                "pin_memory",
            )
            if k in best_cfg
        },
    }
    frozen_path = resolve_path(frozen_config_path)
    ensure_dir(frozen_path.parent)
    frozen_path.write_text(yaml.safe_dump(frozen, sort_keys=False), encoding="utf-8")
    return csv_path, frozen_path


def plot_classifier_training_curves(
    records: Sequence[Mapping[str, Any]],
    *,
    output_path: str | Path = "results/milestone_2/figures/m2_classifier_curves.png",
) -> Path:
    """Plot training loss and VAL macro-F1 curves across the Step 1 classifier models."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax_loss, ax_f1 = axes

    for rec in records:
        hist = rec.get("history", [])
        if not hist:
            continue
        label = str(rec.get("config", {}).get("model_name") or rec.get("experiment_name"))
        steps = [int(row["step"]) for row in hist]
        val_loss = [float(row["val_loss"]) for row in hist]
        val_f1 = [float(row["val_macro_f1"]) for row in hist]
        ax_loss.plot(steps, val_loss, marker="o", markersize=3.5, label=label)
        ax_f1.plot(steps, val_f1, marker="o", markersize=3.5, label=label)

    ax_loss.set_title("Validation Cross-Entropy Loss vs. Step")
    ax_loss.set_xlabel("Training Step")
    ax_loss.set_ylabel("VAL Loss")
    ax_loss.grid(alpha=0.25)
    ax_loss.legend()

    ax_f1.set_title("Validation Macro-F1 vs. Step")
    ax_f1.set_xlabel("Training Step")
    ax_f1.set_ylabel("VAL Macro-F1")
    ax_f1.grid(alpha=0.25)
    ax_f1.legend()

    fig.suptitle("Milestone 2 Step 1 — Advanced Classifier Comparison (VAL Only)", fontweight="bold")
    fig.tight_layout()
    out = resolve_path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Analyze Milestone 2 Step 1 classifier runs.")
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Paths to completed Step 1 JSON run records.",
    )
    parser.add_argument(
        "--table-out",
        type=str,
        default="results/milestone_2/tables/table_2_1_classifiers.csv",
    )
    parser.add_argument(
        "--selected-out",
        type=str,
        default="configs/milestone_2/selected_classifier.yaml",
    )
    parser.add_argument(
        "--figure-out",
        type=str,
        default="results/milestone_2/figures/m2_classifier_curves.png",
    )
    parser.add_argument("--no-verify-checkpoints", action="store_true")
    args = parser.parse_args(argv)

    records = [load_run_record(p) for p in args.runs]
    csv_path, frozen_path = save_classifier_comparison_table(
        records,
        output_csv=args.table_out,
        frozen_config_path=args.selected_out,
        verify_checkpoints=not args.no_verify_checkpoints,
    )
    fig_path = plot_classifier_training_curves(records, output_path=args.figure_out)
    print(f"Saved table: {csv_path}\nSaved selected config: {frozen_path}\nSaved figure: {fig_path}")


if __name__ == "__main__":
    main()
