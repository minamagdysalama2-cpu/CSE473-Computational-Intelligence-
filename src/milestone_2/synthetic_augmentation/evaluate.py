"""Milestone 2 synthetic-augmentation evaluation, Table 2.5 builder, and ratio comparison plots."""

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
from src.common.utilities import ensure_dir, load_yaml_config, resolve_path
from src.milestone_1.classification.evaluate import evaluate_classifier_checkpoint
from src.milestone_1.data.dataset import load_canonical_arrays
from src.milestone_2.synthetic_augmentation.train_classifier import _format_ratio_tag

TABLE_2_5_COLUMNS = (
    "classifier_family",
    "label_setting",
    "synthetic_ratio",
    "val_acc_mean",
    "val_acc_std",
    "val_macro_f1_mean",
    "val_macro_f1_std",
    "test_acc_mean",
    "test_acc_std",
    "test_macro_f1_mean",
    "test_macro_f1_std",
    "num_seeds",
)


def _mean_std(values: Sequence[float]) -> tuple[Any, Any]:
    if not values:
        return "", ""
    arr = np.asarray(values, dtype=np.float64)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return round(float(arr.mean()), 6), round(std, 6)


def _resolve_aug_run_record(
    runs_dir: Path,
    classifier_family: str,
    label_setting: str,
    ratio: float,
    seed: int,
) -> Optional[dict[str, Any]]:
    ratio_tag = _format_ratio_tag(ratio)
    candidates = [f"m2_aug_{classifier_family}_{label_setting}_r{ratio_tag}_seed{seed}"]
    if float(ratio) == 0.0 and classifier_family == "finetuned_vae_encoder":
        if label_setting == "100pct" and int(seed) == 42:
            candidates.append("finetuned_vae_encoder")
        elif label_setting == "10pct":
            candidates.append(f"finetuned_vae_encoder_10pct_seed{seed}")

    for name in candidates:
        p = runs_dir / f"{name}.json"
        if p.is_file():
            rec = load_run_record(p)
            if rec.get("status") == "completed":
                rec["_resolved_json_path"] = str(p)
                return rec
    return None


def build_table_2_5(
    *,
    aug_config_path: str | Path = "configs/milestone_2/synthetic_augmentation.yaml",
    runs_dir: Optional[str | Path] = None,
    output_csv: Optional[str | Path] = None,
) -> Path:
    """Build Table 2.5 comparing real-only vs synthetic-augmented performance from JSON run records."""
    aug_cfg = load_yaml_config(aug_config_path)
    r_dir = resolve_path(runs_dir or aug_cfg["outputs"]["runs_dir"])
    out_path = resolve_path(output_csv or aug_cfg["outputs"]["table_csv"])
    ensure_dir(out_path.parent)

    rows: list[dict[str, Any]] = []
    for family in aug_cfg["classifiers"]:
        for setting in ("10pct", "100pct"):
            seeds = [int(s) for s in aug_cfg["label_settings"][setting]["seeds"]]
            for ratio in aug_cfg["ratios"]:
                val_accs, val_f1s, test_accs, test_f1s = [], [], [], []
                for seed in seeds:
                    rec = _resolve_aug_run_record(r_dir, family, setting, float(ratio), seed)
                    if rec is None:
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
                        "classifier_family": family,
                        "label_setting": setting,
                        "synthetic_ratio": float(ratio),
                        "val_acc_mean": va_m,
                        "val_acc_std": va_s,
                        "val_macro_f1_mean": vf_m,
                        "val_macro_f1_std": vf_s,
                        "test_acc_mean": ta_m,
                        "test_acc_std": ta_s,
                        "test_macro_f1_mean": tf_m,
                        "test_macro_f1_std": tf_s,
                        "num_seeds": len(val_f1s),
                    }
                )

    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TABLE_2_5_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def plot_accuracy_vs_synthetic_ratio(
    table_csv: str | Path = "results/tables/table_2_5_augmentation.csv",
    *,
    metric_prefix: str = "val_acc",
    output_path: str | Path = "results/figures/m2_accuracy_vs_synthetic_ratio.png",
) -> Path:
    """Plot accuracy/macro-F1 vs synthetic ratio separated by 10% and 100% label settings."""
    t_path = resolve_path(table_csv)
    if not t_path.is_file():
        raise FileNotFoundError(f"Table 2.5 CSV not found: {t_path}")
    with t_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"No rows found in {t_path}.")

    out_path = resolve_path(output_path)
    ensure_dir(out_path.parent)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    for ax, setting in zip(axes, ("10pct", "100pct")):
        sub = [r for r in rows if r["label_setting"] == setting and r[f"{metric_prefix}_mean"] != ""]
        families = sorted({r["classifier_family"] for r in sub})
        for fam in families:
            fam_rows = sorted(
                [r for r in sub if r["classifier_family"] == fam],
                key=lambda r: float(r["synthetic_ratio"]),
            )
            xs = [float(r["synthetic_ratio"]) for r in fam_rows]
            ys = [float(r[f"{metric_prefix}_mean"]) for r in fam_rows]
            es = [
                float(r[f"{metric_prefix}_std"]) if r[f"{metric_prefix}_std"] != "" else 0.0
                for r in fam_rows
            ]
            ax.errorbar(xs, ys, yerr=es, marker="o", capsize=4, linewidth=1.8, label=fam)

        ax.set_title(f"Label Setting: {setting}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Synthetic-to-Real Ratio")
        ax.set_xticks([0.0, 0.25, 0.5, 1.0])
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[0].set_ylabel("Accuracy / Score")
    fig.suptitle("Milestone 2 — Performance vs Synthetic-Data Ratio", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate M2 synthetic augmentation and build Table 2.5.")
    parser.add_argument("--config", type=str, default="configs/milestone_2/synthetic_augmentation.yaml")
    parser.add_argument("--eval-test", action="store_true", help="Evaluate finished augmentation checkpoints on TEST.")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    aug_cfg = load_yaml_config(args.config)
    r_dir = resolve_path(aug_cfg["outputs"]["runs_dir"])

    if args.eval_test:
        images, labels = load_canonical_arrays(aug_cfg["data"]["processed_dir"])
        for family in aug_cfg["classifiers"]:
            for setting in ("10pct", "100pct"):
                seeds = [int(s) for s in aug_cfg["label_settings"][setting]["seeds"]]
                for ratio in aug_cfg["ratios"]:
                    for seed in seeds:
                        rec = _resolve_aug_run_record(r_dir, family, setting, float(ratio), seed)
                        if rec is None:
                            continue
                        ckpt = rec.get("checkpoint_path")
                        if not ckpt or not Path(ckpt).is_file():
                            continue
                        evaluate_classifier_checkpoint(
                            ckpt,
                            split="test",
                            processed_dir=aug_cfg["data"]["processed_dir"],
                            splits_dir=aug_cfg["data"]["splits_dir"],
                            images=images,
                            labels=labels,
                            device_preference=args.device,
                            update_run_json=rec["_resolved_json_path"],
                        )

    table_path = build_table_2_5(aug_config_path=args.config)
    fig_path = plot_accuracy_vs_synthetic_ratio(
        table_path,
        metric_prefix="test_acc" if args.eval_test else "val_acc",
        output_path=aug_cfg["outputs"]["figure_png"],
    )
    print(f"Table 2.5 saved: {table_path}")
    print(f"Figure saved   : {fig_path}")


if __name__ == "__main__":
    main()
