"""Dataset audit visualizations and Table 1.1 CSV export for Milestone 1."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common.utilities.paths import PathLike, ensure_dir, resolve_path
from src.milestone_1.data.class_mapping import ClassMapping, load_class_mapping
from src.milestone_1.data.dataset import load_canonical_arrays
from src.milestone_1.data.splits import load_all_splits


def plot_class_sample_grid(
    images: np.ndarray,
    labels: np.ndarray,
    *,
    indices: Optional[np.ndarray] = None,
    class_mapping: Optional[ClassMapping] = None,
    samples_per_class: int = 8,
    seed: int = 42,
    save_path: Optional[PathLike] = None,
) -> Path:
    """Plot a grid showing `samples_per_class` processed images per class with row annotations."""
    mapping = class_mapping or load_class_mapping()
    pool = np.arange(len(images)) if indices is None else np.asarray(indices, dtype=np.int64)
    rng = np.random.default_rng(seed)

    n_rows = mapping.num_classes
    n_cols = samples_per_class
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(1.6 * n_cols + 2.4, 1.55 * n_rows),
        squeeze=False,
    )

    for row_idx, spec in enumerate(mapping.classes):
        cls_pool = pool[labels[pool] == spec.label]
        if len(cls_pool) >= n_cols:
            chosen = rng.choice(cls_pool, size=n_cols, replace=False)
        else:
            chosen = cls_pool

        for col_idx in range(n_cols):
            ax = axes[row_idx, col_idx]
            if col_idx < len(chosen):
                ax.imshow(images[int(chosen[col_idx])])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            if col_idx == 0:
                ax.set_ylabel(
                    f"{spec.label}: {spec.name}\n({spec.wordnet_id})",
                    rotation=0,
                    ha="right",
                    va="center",
                    fontsize=9,
                    labelpad=10,
                )

    fig.suptitle(
        "CSE473 Team T01 — Processed 64x64 RGB Samples per Class",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=(0.14, 0.0, 1.0, 0.985))

    out_path = resolve_path(save_path or "results/figures/m1_dataset_sample_grid.png")
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_split_counts(
    labels: np.ndarray,
    splits: Dict[str, np.ndarray],
    *,
    class_mapping: Optional[ClassMapping] = None,
    save_path: Optional[PathLike] = None,
) -> Path:
    """Plot grouped bar chart of TRAIN, VAL, and TEST counts for all ten classes."""
    mapping = class_mapping or load_class_mapping()
    x = np.arange(mapping.num_classes)
    width = 0.25

    train_counts = [int(np.sum(labels[splits["train"]] == c.label)) for c in mapping.classes]
    val_counts = [int(np.sum(labels[splits["val"]] == c.label)) for c in mapping.classes]
    test_counts = [int(np.sum(labels[splits["test"]] == c.label)) for c in mapping.classes]
    x_labels = [f"{c.label}: {c.name}" for c in mapping.classes]

    fig, ax = plt.subplots(figsize=(12, 5.2))
    bars_train = ax.bar(x - width, train_counts, width, label=f"TRAIN (n={sum(train_counts)})")
    bars_val = ax.bar(x, val_counts, width, label=f"VAL (n={sum(val_counts)})")
    bars_test = ax.bar(x + width, test_counts, width, label=f"TEST (n={sum(test_counts)})")

    for bars in (bars_train, bars_val, bars_test):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h)}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_ylabel("Number of Images")
    ax.set_title("CSE473 Team T01 — Image Counts per Class and Split")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=25, ha="right")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    out_path = resolve_path(save_path or "results/figures/m1_dataset_split_counts.png")
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _load_rejected_summary(rejected_csv_path: Path) -> Dict[int, Counter]:
    per_label: Dict[int, Counter] = {}
    if not rejected_csv_path.is_file():
        return per_label
    with rejected_csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            lbl = int(row["label"])
            reason = row.get("reason", "unknown").strip() or "unknown"
            per_label.setdefault(lbl, Counter())[reason] += 1
    return per_label


def export_dataset_audit_table(
    labels: np.ndarray,
    splits: Dict[str, np.ndarray],
    *,
    rejected_csv_path: PathLike = "data/processed/rejected_files.csv",
    class_mapping: Optional[ClassMapping] = None,
    save_path: Optional[PathLike] = None,
) -> Path:
    """Export Table 1.1 dataset summary CSV with split counts and rejection reasons."""
    mapping = class_mapping or load_class_mapping()
    rejected_by_label = _load_rejected_summary(resolve_path(rejected_csv_path))

    out_path = resolve_path(save_path or "results/tables/table_1_1_dataset.csv")
    ensure_dir(out_path.parent)

    fieldnames = [
        "label",
        "wordnet_id",
        "class_name",
        "train_count",
        "train_10pct_count",
        "val_count",
        "test_count",
        "total_converted",
        "rejected_count",
        "rejected_reasons",
    ]
    rows: List[Dict[str, object]] = []
    totals = Counter()

    for spec in mapping.classes:
        tr = int(np.sum(labels[splits["train"]] == spec.label))
        tr10 = int(np.sum(labels[splits["train_10pct"]] == spec.label))
        va = int(np.sum(labels[splits["val"]] == spec.label))
        te = int(np.sum(labels[splits["test"]] == spec.label))
        conv = tr + va + te
        rej_counter = rejected_by_label.get(spec.label, Counter())
        rej_cnt = int(sum(rej_counter.values()))
        reasons_str = "; ".join(f"{r} ({n})" for r, n in sorted(rej_counter.items())) or "none"

        rows.append(
            {
                "label": spec.label,
                "wordnet_id": spec.wordnet_id,
                "class_name": spec.name,
                "train_count": tr,
                "train_10pct_count": tr10,
                "val_count": va,
                "test_count": te,
                "total_converted": conv,
                "rejected_count": rej_cnt,
                "rejected_reasons": reasons_str,
            }
        )
        totals["train"] += tr
        totals["train_10pct"] += tr10
        totals["val"] += va
        totals["test"] += te
        totals["total_converted"] += conv
        totals["rejected"] += rej_cnt

    rows.append(
        {
            "label": "TOTAL",
            "wordnet_id": "-",
            "class_name": "All 10 classes",
            "train_count": totals["train"],
            "train_10pct_count": totals["train_10pct"],
            "val_count": totals["val"],
            "test_count": totals["test"],
            "total_converted": totals["total_converted"],
            "rejected_count": totals["rejected"],
            "rejected_reasons": "-",
        }
    )

    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return out_path


def run_dataset_audit_plots(
    *,
    processed_dir: PathLike = "data/processed",
    splits_dir: PathLike = "data/splits",
    figures_dir: PathLike = "results/figures",
    tables_dir: PathLike = "results/tables",
    classes_config: Optional[PathLike] = None,
    samples_per_class: int = 8,
    seed: int = 42,
) -> Dict[str, Path]:
    """Generate all Milestone 1 dataset audit plots and Table 1.1 CSV."""
    mapping = load_class_mapping(classes_config)
    images, labels = load_canonical_arrays(processed_dir)
    splits = load_all_splits(splits_dir)

    fig_dir = ensure_dir(resolve_path(figures_dir))
    tbl_dir = ensure_dir(resolve_path(tables_dir))

    grid_path = plot_class_sample_grid(
        images,
        labels,
        indices=splits["train"],
        class_mapping=mapping,
        samples_per_class=samples_per_class,
        seed=seed,
        save_path=fig_dir / "m1_dataset_sample_grid.png",
    )
    counts_path = plot_split_counts(
        labels,
        splits,
        class_mapping=mapping,
        save_path=fig_dir / "m1_dataset_split_counts.png",
    )
    table_path = export_dataset_audit_table(
        labels,
        splits,
        rejected_csv_path=resolve_path(processed_dir) / "rejected_files.csv",
        class_mapping=mapping,
        save_path=tbl_dir / "table_1_1_dataset.csv",
    )
    return {
        "sample_grid": grid_path,
        "split_counts": counts_path,
        "table_1_1": table_path,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Milestone 1 dataset audit figures and table.")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--figures-dir", default="results/figures")
    parser.add_argument("--tables-dir", default="results/tables")
    parser.add_argument("--samples-per-class", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    outputs = run_dataset_audit_plots(
        processed_dir=args.processed_dir,
        splits_dir=args.splits_dir,
        figures_dir=args.figures_dir,
        tables_dir=args.tables_dir,
        samples_per_class=args.samples_per_class,
        seed=args.seed,
    )
    for name, path in outputs.items():
        print(f"Saved {name}: {path}")


if __name__ == "__main__":
    main()
