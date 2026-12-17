"""Milestone 2 Step 5 synthetic-data augmentation study at 10% labels (ratio 0 vs 1)."""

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

from src.common.checkpointing import load_checkpoint
from src.common.metrics import evaluate_classifier_on_loader
from src.common.utilities import ensure_dir, get_device, load_yaml_config, resolve_path, set_global_seed
from src.milestone_1.classification.dataset import (
    build_common_image_augmentation,
    create_image_classification_dataloader,
)
from src.milestone_1.classification.train import (
    build_classifier_optimizer,
    build_classifier_scheduler,
    train_classifier,
)
from src.milestone_1.data.dataset import load_canonical_arrays
from src.milestone_2.advanced_classifiers.models import build_advanced_classifier
from src.milestone_2.synthetic_augmentation.dataset import create_augmented_train_dataloader


def aggregate_ratio_runs(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate VAL/TEST metrics (mean +/- std over seeds) grouped by synthetic ratio."""
    by_ratio: dict[float, list[Mapping[str, Any]]] = {}
    for rec in records:
        r_val = float(rec["config"]["synthetic_ratio"])
        by_ratio.setdefault(r_val, []).append(rec)

    rows: list[dict[str, Any]] = []
    for ratio in sorted(by_ratio.keys()):
        grp = by_ratio[ratio]
        val_acc = [float(r["final_metrics"]["val_top1_accuracy"]) for r in grp]
        val_f1 = [float(r["final_metrics"]["val_macro_f1"]) for r in grp]
        test_acc = [
            float(r["final_metrics"]["test_top1_accuracy"])
            for r in grp
            if "test_top1_accuracy" in r["final_metrics"]
        ]
        test_f1 = [
            float(r["final_metrics"]["test_macro_f1"])
            for r in grp
            if "test_macro_f1" in r["final_metrics"]
        ]
        row: dict[str, Any] = {
            "ratio": ratio,
            "num_seeds": len(grp),
            "val_top1_accuracy_mean": round(float(np.mean(val_acc)), 6),
            "val_top1_accuracy_std": round(float(np.std(val_acc, ddof=0)), 6),
            "val_macro_f1_mean": round(float(np.mean(val_f1)), 6),
            "val_macro_f1_std": round(float(np.std(val_f1, ddof=0)), 6),
        }
        if test_acc:
            row["test_top1_accuracy_mean"] = round(float(np.mean(test_acc)), 6)
            row["test_top1_accuracy_std"] = round(float(np.std(test_acc, ddof=0)), 6)
            row["test_macro_f1_mean"] = round(float(np.mean(test_f1)), 6)
            row["test_macro_f1_std"] = round(float(np.std(test_f1, ddof=0)), 6)
        rows.append(row)
    return rows


def plot_accuracy_vs_synthetic_ratio(
    summary_rows: Sequence[Mapping[str, Any]],
    *,
    output_path: str | Path = "results/milestone_2/figures/m2_accuracy_vs_synthetic_ratio.png",
) -> Path:
    """Plot mean +/- std VAL accuracy and macro-F1 across synthetic ratios."""
    ratios = [float(r["ratio"]) for r in summary_rows]
    accs = [float(r["val_top1_accuracy_mean"]) for r in summary_rows]
    acc_stds = [float(r["val_top1_accuracy_std"]) for r in summary_rows]
    f1s = [float(r["val_macro_f1_mean"]) for r in summary_rows]
    f1_stds = [float(r["val_macro_f1_std"]) for r in summary_rows]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.errorbar(ratios, accs, yerr=acc_stds, marker="o", capsize=4, label="VAL Top-1 Accuracy")
    ax.errorbar(ratios, f1s, yerr=f1_stds, marker="s", capsize=4, label="VAL Macro-F1")
    ax.set_xlabel("Synthetic-to-Real Ratio")
    ax.set_ylabel("Score (mean +/- std over seeds)")
    ax.set_title("Milestone 2 Step 5 — 10%-Label Augmentation Impact (VAL Only)")
    ax.set_xticks(ratios)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()

    out = resolve_path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def run_synthetic_augmentation_study(
    *,
    selected_classifier_path: str | Path,
    synthetic_dir: Optional[str | Path],
    split: str = "train_10pct",
    ratios: Sequence[float] = (0.0, 1.0),
    seeds: Sequence[int] = (42, 123, 456),
    optimizer_name: Optional[str] = None,
    learning_rate: Optional[float] = None,
    max_steps: Optional[int] = None,
    eval_every_steps: Optional[int] = None,
    processed_dir: str | Path = "data/processed",
    splits_dir: str | Path = "data/splits",
    tables_dir: str | Path = "results/milestone_2/tables",
    figures_dir: str | Path = "results/milestone_2/figures",
    checkpoint_dir: str | Path = "checkpoints/milestone_2/synthetic_augmentation",
    runs_dir: str | Path = "results/runs",
    evaluate_test: bool = False,
    device_preference: Optional[str] = None,
    register_checkpoints: bool = True,
) -> dict[str, Any]:
    """Train the winning classifier at `ratios` (e.g. 0 vs 1 at 10% labels) over 3 seeds."""
    if split not in ("train", "train_10pct"):
        raise ValueError(f"Split must be 'train' or 'train_10pct', got {split!r}.")

    selected = load_yaml_config(selected_classifier_path)
    proto = dict(selected.get("training_protocol", {}))
    aug_cfg = dict(selected.get("augmentation", {}))
    model_cfg = dict(selected["model_config"])
    model_name = str(selected["selected_model"])
    dev = get_device(device_preference)

    images, labels = load_canonical_arrays(processed_dir)
    batch_size = int(proto.get("batch_size", 128))
    step_budget = int(max_steps if max_steps is not None else proto.get("max_steps", 3000))
    eval_step = int(eval_every_steps if eval_every_steps is not None else proto.get("eval_every_steps", 100))

    val_loader = create_image_classification_dataloader(
        "val",
        batch_size=batch_size,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        images=images,
        labels=labels,
        apply_augmentation=False,
        shuffle=False,
    )
    test_loader = (
        create_image_classification_dataloader(
            "test",
            batch_size=batch_size,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            images=images,
            labels=labels,
            apply_augmentation=False,
            shuffle=False,
        )
        if evaluate_test
        else None
    )

    transform = build_common_image_augmentation(aug_cfg)
    records: list[dict[str, Any]] = []

    for ratio in ratios:
        ratio_f = float(ratio)
        ratio_tag = str(ratio_f).replace(".", "p")
        for seed in seeds:
            seed_i = int(seed)
            set_global_seed(seed_i)
            train_loader = create_augmented_train_dataloader(
                split,
                ratio=ratio_f,
                synthetic_dir=synthetic_dir if ratio_f > 0.0 else None,
                processed_dir=processed_dir,
                splits_dir=splits_dir,
                batch_size=batch_size,
                num_workers=0,
                seed=seed_i,
                transform=transform,
                pin_memory=dev.type == "cuda",
            )

            cfg = dict(proto)
            cfg.update(
                {
                    "owner": str(selected.get("owner", "member_2")),
                    "milestone": "milestone_2",
                    "model_name": model_name,
                    "model_config": model_cfg,
                    "augmentation": aug_cfg,
                    "split": split,
                    "synthetic_ratio": ratio_f,
                    "synthetic_dir": str(synthetic_dir) if synthetic_dir and ratio_f > 0.0 else "",
                    "seed": seed_i,
                    "optimizer": str(optimizer_name or proto.get("optimizer", "adamw")),
                    "learning_rate": float(learning_rate or proto.get("learning_rate", 3e-4)),
                    "checkpoint_dir": str(checkpoint_dir),
                    "runs_dir": str(runs_dir),
                    "experiment_name": f"m2_synth_{split}_r{ratio_tag}_seed{seed_i}",
                }
            )
            model = build_advanced_classifier(model_cfg).to(dev)
            optimizer = build_classifier_optimizer(model, cfg)
            scheduler = build_classifier_scheduler(optimizer, cfg, max_steps=step_budget)

            rec = train_classifier(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer,
                max_steps=step_budget,
                config=cfg,
                scheduler=scheduler,
                eval_every_steps=eval_step,
                early_stopping_patience=int(proto.get("early_stopping_patience", 8)),
                early_stopping_min_delta=float(proto.get("early_stopping_min_delta", 0.0005)),
                grad_clip_norm=proto.get("grad_clip_norm", 1.0),
                use_amp=bool(proto.get("use_amp", True)),
                save_every_steps=int(proto.get("save_every_steps", 500)),
                device=dev,
                register_checkpoints=register_checkpoints,
            )

            if test_loader is not None and rec.get("checkpoint_path"):
                payload = load_checkpoint(rec["checkpoint_path"], map_location=dev)
                best_model = build_advanced_classifier(model_cfg).to(dev)
                best_model.load_state_dict(payload["model_state_dict"])
                test_eval = evaluate_classifier_on_loader(best_model, test_loader, device=dev)
                rec["final_metrics"]["test_top1_accuracy"] = test_eval["top1_accuracy"]
                rec["final_metrics"]["test_macro_f1"] = test_eval["macro_f1"]
                rec["final_metrics"]["test_loss"] = test_eval["loss"]

            records.append(rec)

    summary_rows = aggregate_ratio_runs(records)
    tbl_path = resolve_path(tables_dir) / "table_2_5_synthetic_augmentation.csv"
    ensure_dir(tbl_path.parent)
    with tbl_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    fig_path = plot_accuracy_vs_synthetic_ratio(
        summary_rows,
        output_path=resolve_path(figures_dir) / "m2_accuracy_vs_synthetic_ratio.png",
    )
    return {
        "summary_rows": summary_rows,
        "table_path": str(tbl_path),
        "figure_path": str(fig_path),
        "num_runs": len(records),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 2 Step 5 synthetic augmentation study.")
    parser.add_argument(
        "--selected-classifier",
        type=str,
        default="configs/milestone_2/selected_classifier.yaml",
    )
    parser.add_argument("--synthetic-dir", type=str, default=None)
    parser.add_argument("--split", type=str, default="train_10pct", choices=["train", "train_10pct"])
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.0, 1.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--optimizer", type=str, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    res = run_synthetic_augmentation_study(
        selected_classifier_path=args.selected_classifier,
        synthetic_dir=args.synthetic_dir,
        split=args.split,
        ratios=args.ratios,
        seeds=args.seeds,
        optimizer_name=args.optimizer,
        learning_rate=args.lr,
        max_steps=args.max_steps,
        evaluate_test=bool(args.evaluate_test),
        device_preference=args.device,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
