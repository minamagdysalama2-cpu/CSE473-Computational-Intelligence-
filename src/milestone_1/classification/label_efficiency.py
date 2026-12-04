"""Milestone 1 fixed 10%-label efficiency runner, 3-seed aggregation, and Table 1.4 builder."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common.experiment_logging import load_run_record
from src.common.utilities import compute_sha256, ensure_dir, load_yaml_config, resolve_path
from src.milestone_1.classification.evaluate import evaluate_classifier_checkpoint
from src.milestone_1.classification.train import resolve_classifier_config, run_classification_experiment
from src.milestone_1.data.class_mapping import load_class_mapping
from src.milestone_1.data.dataset import load_canonical_arrays
from src.milestone_1.data.splits import SPLIT_FILENAMES, load_split_indices

TABLE_1_4_COLUMNS = (
    "model_name",
    "val_acc_100pct",
    "val_macro_f1_100pct",
    "test_acc_100pct",
    "test_macro_f1_100pct",
    "val_acc_10pct_mean",
    "val_acc_10pct_std",
    "val_macro_f1_10pct_mean",
    "val_macro_f1_10pct_std",
    "test_acc_10pct_mean",
    "test_acc_10pct_std",
    "test_macro_f1_10pct_mean",
    "test_macro_f1_10pct_std",
    "num_10pct_seeds",
)


def summarize_10pct_subset(
    *,
    splits_dir: str | Path = "data/splits",
    processed_dir: str | Path = "data/processed",
    labels: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Inspect and hash Member 1's fixed stratified 10%-label TRAIN subset."""
    split_file = resolve_path(splits_dir) / SPLIT_FILENAMES["train_10pct"]
    indices = load_split_indices(splits_dir, "train_10pct")
    subset_sha256 = compute_sha256(split_file)

    if labels is None:
        _, labels = load_canonical_arrays(processed_dir)
    subset_labels = labels[indices]
    mapping = load_class_mapping()
    per_class = {
        mapping.get_name(c.label): int(np.sum(subset_labels == c.label))
        for c in mapping.classes
    }
    return {
        "split_file": str(split_file),
        "split_sha256": subset_sha256,
        "total_images": int(len(indices)),
        "per_class_counts": per_class,
    }


def _mean_std(values: Sequence[float]) -> tuple[Any, Any]:
    if not values:
        return "", ""
    arr = np.asarray(values, dtype=np.float64)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return round(float(arr.mean()), 6), round(std, 6)


def build_table_1_4(
    *,
    label_eff_config: str | Path = "configs/milestone_1/label_efficiency.yaml",
    runs_dir: str | Path = "results/runs",
    output_csv: Optional[str | Path] = None,
) -> Path:
    """Build Table 1.4 CSV comparing 100%-label vs 3-seed 10%-label runs from JSON records."""
    le_cfg = load_yaml_config(label_eff_config)
    models = list(le_cfg.get("models", []))
    seeds = [int(s) for s in le_cfg.get("seeds", [42, 123, 456])]
    r_dir = resolve_path(runs_dir)
    out_path = resolve_path(
        output_csv or le_cfg.get("outputs", {}).get("table_csv", "results/tables/table_1_4_label_efficiency.csv")
    )
    ensure_dir(out_path.parent)

    rows: list[dict[str, Any]] = []
    for model_name in models:
        full_path = r_dir / f"{model_name}.json"
        full_fm = load_run_record(full_path).get("final_metrics", {}) if full_path.is_file() else {}

        val_accs: list[float] = []
        val_f1s: list[float] = []
        test_accs: list[float] = []
        test_f1s: list[float] = []

        for seed in seeds:
            run_path = r_dir / f"{model_name}_10pct_seed{seed}.json"
            if not run_path.is_file():
                continue
            rec = load_run_record(run_path)
            if rec.get("status") != "completed":
                continue
            fm = rec.get("final_metrics", {})
            if "val_top1_accuracy" in fm:
                val_accs.append(float(fm["val_top1_accuracy"]))
            if "val_macro_f1" in fm:
                val_f1s.append(float(fm["val_macro_f1"]))
            if "test_top1_accuracy" in fm:
                test_accs.append(float(fm["test_top1_accuracy"]))
            if "test_macro_f1" in fm:
                test_f1s.append(float(fm["test_macro_f1"]))

        va_m, va_s = _mean_std(val_accs)
        vf_m, vf_s = _mean_std(val_f1s)
        ta_m, ta_s = _mean_std(test_accs)
        tf_m, tf_s = _mean_std(test_f1s)

        rows.append(
            {
                "model_name": model_name,
                "val_acc_100pct": full_fm.get("val_top1_accuracy", ""),
                "val_macro_f1_100pct": full_fm.get("val_macro_f1", ""),
                "test_acc_100pct": full_fm.get("test_top1_accuracy", ""),
                "test_macro_f1_100pct": full_fm.get("test_macro_f1", ""),
                "val_acc_10pct_mean": va_m,
                "val_acc_10pct_std": va_s,
                "val_macro_f1_10pct_mean": vf_m,
                "val_macro_f1_10pct_std": vf_s,
                "test_acc_10pct_mean": ta_m,
                "test_acc_10pct_std": ta_s,
                "test_macro_f1_10pct_mean": tf_m,
                "test_macro_f1_10pct_std": tf_s,
                "num_10pct_seeds": len(val_f1s),
            }
        )

    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TABLE_1_4_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def plot_label_efficiency(
    table_csv: str | Path = "results/tables/table_1_4_label_efficiency.csv",
    *,
    output_path: str | Path = "results/figures/m1_label_efficiency.png",
) -> Path:
    """Plot 100% vs 10% label accuracy and macro-F1 with 3-seed error bars."""
    t_path = resolve_path(table_csv)
    if not t_path.is_file():
        raise FileNotFoundError(f"Table 1.4 CSV not found: {t_path}")

    with t_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"No rows in {t_path}.")

    out_path = resolve_path(output_path)
    ensure_dir(out_path.parent)

    names = [r["model_name"] for r in rows]
    x = np.arange(len(names))
    width = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    panels = [
        ("val_acc_100pct", "val_acc_10pct_mean", "val_acc_10pct_std", "VAL Top-1 Accuracy"),
        ("val_macro_f1_100pct", "val_macro_f1_10pct_mean", "val_macro_f1_10pct_std", "VAL Macro-F1"),
    ]

    for ax, (col_100, col_10_m, col_10_s, title) in zip(axes, panels):
        y100 = [float(r[col_100]) if r[col_100] != "" else 0.0 for r in rows]
        y10 = [float(r[col_10_m]) if r[col_10_m] != "" else 0.0 for r in rows]
        s10 = [float(r[col_10_s]) if r[col_10_s] != "" else 0.0 for r in rows]

        ax.bar(x - width / 2, y100, width, label="100% Labels", alpha=0.9)
        ax.bar(x + width / 2, y10, width, yerr=s10, capsize=4, label="10% Labels (3 seeds)", alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()

    fig.suptitle("Milestone 1 — Label Efficiency (100% vs 10% Fixed Stratified Subset)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_label_efficiency_study(
    *,
    label_eff_config: str | Path = "configs/milestone_1/label_efficiency.yaml",
    eval_test: bool = False,
    max_steps: Optional[int] = None,
    processed_dir: Optional[str] = None,
    splits_dir: Optional[str] = None,
    latents_dir: Optional[str] = None,
    vae_checkpoint: Optional[str] = None,
    device_preference: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Run all 10%-label experiments across 3 seeds reusing 100%-label hyperparameters unchanged."""
    le_cfg = load_yaml_config(label_eff_config)
    base_cfg_path = le_cfg.get("base_config", "configs/milestone_1/classification.yaml")
    models = list(le_cfg.get("models", []))
    seeds = [int(s) for s in le_cfg.get("seeds", [42, 123, 456])]

    first_cfg = resolve_classifier_config(base_cfg_path, models[0])
    p_dir = processed_dir or first_cfg["processed_dir"]
    s_dir = splits_dir or first_cfg["splits_dir"]
    images, labels = load_canonical_arrays(p_dir)

    subset_info = summarize_10pct_subset(splits_dir=s_dir, processed_dir=p_dir, labels=labels)
    print(
        f"Fixed 10% subset ({subset_info['total_images']} images, "
        f"sha256={subset_info['split_sha256'][:12]}...): {subset_info['per_class_counts']}"
    )

    records: list[dict[str, Any]] = []
    for model_name in models:
        for seed in seeds:
            cfg = resolve_classifier_config(base_cfg_path, model_name)
            cfg["seed"] = seed
            cfg["experiment_name"] = f"{model_name}_10pct_seed{seed}"
            cfg["label_fraction"] = 0.10
            cfg["train_10pct_indices_sha256"] = subset_info["split_sha256"]
            cfg["train_10pct_per_class_counts"] = subset_info["per_class_counts"]
            if max_steps is not None:
                cfg["max_steps"] = int(max_steps)
            if processed_dir is not None:
                cfg["processed_dir"] = processed_dir
            if splits_dir is not None:
                cfg["splits_dir"] = splits_dir
            if latents_dir is not None:
                cfg["latents_dir"] = latents_dir
            if vae_checkpoint is not None:
                cfg["selected_vae"]["checkpoint_path"] = vae_checkpoint
                if cfg.get("load_vae_encoder_weights"):
                    cfg["pretrained_vae_checkpoint"] = vae_checkpoint

            print(f"=== Running 10%-label {model_name} (seed={seed}) ===")
            rec = run_classification_experiment(
                cfg,
                train_split="train_10pct",
                images=images,
                labels=labels,
                device_preference=device_preference,
            )
            if eval_test and rec.get("checkpoint_path"):
                evaluate_classifier_checkpoint(
                    rec["checkpoint_path"],
                    split="test",
                    processed_dir=cfg["processed_dir"],
                    splits_dir=cfg["splits_dir"],
                    latents_dir=cfg["latents_dir"],
                    images=images,
                    labels=labels,
                    device_preference=device_preference,
                    update_run_json=rec["run_record_path"],
                )
                rec = load_run_record(rec["run_record_path"])
            records.append(rec)

    return records


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 1 10%-label efficiency study & build Table 1.4.")
    parser.add_argument("--config", type=str, default="configs/milestone_1/label_efficiency.yaml")
    parser.add_argument("--run", action="store_true", help="Run all 10%-label 3-seed experiments.")
    parser.add_argument("--build-tables", action="store_true", help="Build Table 1.4 and plot from run JSONs.")
    parser.add_argument("--eval-test", action="store_true", help="Evaluate fixed 10% checkpoints on TEST.")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--processed-dir", type=str, default=None)
    parser.add_argument("--splits-dir", type=str, default=None)
    parser.add_argument("--latents-dir", type=str, default=None)
    parser.add_argument("--vae-checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    if args.run:
        run_label_efficiency_study(
            label_eff_config=args.config,
            eval_test=args.eval_test,
            max_steps=args.max_steps,
            processed_dir=args.processed_dir,
            splits_dir=args.splits_dir,
            latents_dir=args.latents_dir,
            vae_checkpoint=args.vae_checkpoint,
            device_preference=args.device,
        )

    if args.build_tables or args.run:
        le_cfg = load_yaml_config(args.config)
        table_path = build_table_1_4(label_eff_config=args.config)
        fig_path = plot_label_efficiency(
            table_path,
            output_path=le_cfg.get("outputs", {}).get("figure_png", "results/figures/m1_label_efficiency.png"),
        )
        print(f"Table 1.4 saved: {table_path}")
        print(f"Figure saved   : {fig_path}")
        return

    parser.error("Specify --run and/or --build-tables.")


if __name__ == "__main__":
    main()
