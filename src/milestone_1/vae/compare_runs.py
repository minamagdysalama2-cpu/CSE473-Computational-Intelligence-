"""Aggregate the six VAE run records into Table 1.2 CSV, curves figure, and best-model selection."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.common.experiment_logging import load_run_record
from src.common.utilities import ensure_dir, load_yaml_config, resolve_path

TABLE_1_2_COLUMNS = (
    "experiment_name",
    "selected",
    "status",
    "latent_dim",
    "beta",
    "kl_warmup_epochs",
    "best_epoch",
    "val_recon_loss",
    "val_recon_mse_per_pixel",
    "val_kl_divergence",
    "val_neg_elbo_beta1",
    "val_active_units",
    "val_active_units_ratio",
    "training_time_sec",
    "peak_gpu_memory_mb",
    "checkpoint_path",
)


def load_vae_experiment_records(
    *,
    config_path: str | Path = "configs/milestone_1/vae.yaml",
    runs_dir: str | Path = "results/runs",
) -> list[dict[str, Any]]:
    """Load run JSON records matching the experiment names in `vae.yaml`."""
    cfg = load_yaml_config(config_path)
    run_names = list(cfg.get("experiments", {}).keys())
    r_dir = resolve_path(runs_dir)

    records: list[dict[str, Any]] = []
    for name in run_names:
        candidate = r_dir / f"{name}.json"
        if candidate.is_file():
            records.append(load_run_record(candidate))
    return records


def build_vae_comparison_table(
    records: Sequence[dict[str, Any]],
    *,
    output_csv: str | Path = "results/tables/table_1_2_vae_experiments.csv",
    selected_experiment_name: Optional[str] = None,
) -> Path:
    """Write Table 1.2 comparing all VAE runs from their JSON records, marking the selected VAE."""
    out_path = resolve_path(output_csv)
    ensure_dir(out_path.parent)

    chosen_name = selected_experiment_name
    if chosen_name is None:
        try:
            chosen_name = str(select_best_vae_run(records, min_active_units=1)["experiment_name"])
        except ValueError:
            try:
                chosen_name = str(select_best_vae_run(records, min_active_units=0)["experiment_name"])
            except ValueError:
                chosen_name = None

    rows: list[dict[str, Any]] = []
    for rec in records:
        cfg = rec.get("config", {})
        metrics = rec.get("final_metrics", {})
        exp_name = str(rec.get("experiment_name", ""))
        rows.append(
            {
                "experiment_name": exp_name,
                "selected": exp_name == chosen_name if chosen_name is not None else False,
                "status": rec.get("status", ""),
                "latent_dim": cfg.get("latent_dim", ""),
                "beta": cfg.get("beta", ""),
                "kl_warmup_epochs": cfg.get("kl_warmup_epochs", ""),
                "best_epoch": metrics.get("best_epoch", ""),
                "val_recon_loss": metrics.get("val_recon_loss", ""),
                "val_recon_mse_per_pixel": metrics.get("val_recon_mse_per_pixel", ""),
                "val_kl_divergence": metrics.get("val_kl_divergence", ""),
                "val_neg_elbo_beta1": metrics.get("val_neg_elbo_beta1", ""),
                "val_active_units": metrics.get("val_active_units", ""),
                "val_active_units_ratio": metrics.get("val_active_units_ratio", ""),
                "training_time_sec": rec.get("training_time_sec", ""),
                "peak_gpu_memory_mb": rec.get("peak_gpu_memory_mb", ""),
                "checkpoint_path": rec.get("checkpoint_path", ""),
            }
        )

    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TABLE_1_2_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def plot_vae_training_curves(
    records: Sequence[dict[str, Any]],
    *,
    output_path: str | Path = "results/figures/m1_vae_training_curves.png",
) -> Path:
    """Plot VAL reconstruction, KL divergence, and negative ELBO (beta=1) curves across runs."""
    out_path = resolve_path(output_path)
    ensure_dir(out_path.parent)

    completed = [r for r in records if r.get("history")]
    if not completed:
        raise ValueError("No VAE run records with epoch history found to plot.")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    panels = [
        ("val_recon_loss", "VAL Reconstruction Loss"),
        ("val_kl_divergence", "VAL KL Divergence"),
        ("val_neg_elbo_beta1", "VAL Negative ELBO (beta=1)"),
    ]

    for ax, (metric_key, title) in zip(axes, panels):
        for rec in completed:
            hist = rec["history"]
            epochs = [int(h["epoch"]) for h in hist]
            vals = [float(h[metric_key]) for h in hist]
            cfg = rec.get("config", {})
            label = (
                f"{rec['experiment_name']} "
                f"(D={cfg.get('latent_dim')}, b={cfg.get('beta')}, w={cfg.get('kl_warmup_epochs')})"
            )
            ax.plot(epochs, vals, linewidth=1.8, label=label)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Loss / Nats")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        fontsize=8.5,
        frameon=True,
        bbox_to_anchor=(0.5, -0.14),
    )
    fig.suptitle("Milestone 1 — Controlled VAE Experiment Curves (VAL)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_selected_vae_train_val_curves(
    selected_record: dict[str, Any],
    *,
    output_path: str | Path = "results/figures/m1_vae_selected_train_val_curves.png",
) -> Path:
    """Plot TRAIN vs VAL reconstruction and KL divergence curves for the selected VAE."""
    hist = selected_record.get("history", [])
    if not hist:
        raise ValueError("Selected VAE run record contains no epoch history to plot.")

    out_path = resolve_path(output_path)
    ensure_dir(out_path.parent)

    epochs = [int(h["epoch"]) for h in hist]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, [float(h["train_recon_loss"]) for h in hist], linewidth=1.8, label="TRAIN")
    axes[0].plot(epochs, [float(h["val_recon_loss"]) for h in hist], linewidth=1.8, linestyle="--", label="VAL")
    axes[0].set_title("Reconstruction Loss (TRAIN vs VAL)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Summed MSE per Image")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [float(h["train_kl_divergence"]) for h in hist], linewidth=1.8, label="TRAIN")
    axes[1].plot(epochs, [float(h["val_kl_divergence"]) for h in hist], linewidth=1.8, linestyle="--", label="VAL")
    axes[1].set_title("KL Divergence (TRAIN vs VAL)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("KL (Nats)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    exp_name = selected_record.get("experiment_name", "selected_vae")
    fig.suptitle(f"Milestone 1 — Selected VAE ({exp_name}) Training Curves", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def select_best_vae_run(
    records: Sequence[dict[str, Any]],
    *,
    min_active_units: int = 1,
) -> dict[str, Any]:
    """Select the final VAE run by lowest VAL `neg_elbo_beta1` with non-collapsed latent units."""
    candidates = [
        r
        for r in records
        if r.get("status") == "completed"
        and r.get("final_metrics", {}).get("val_active_units", 0) >= min_active_units
        and "val_neg_elbo_beta1" in r.get("final_metrics", {})
    ]
    if not candidates:
        raise ValueError(
            "No completed VAE runs satisfy min_active_units criterion for selection."
        )
    return min(candidates, key=lambda r: float(r["final_metrics"]["val_neg_elbo_beta1"]))


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Build VAE comparison table and training curves.")
    parser.add_argument("--config", type=str, default="configs/milestone_1/vae.yaml")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--table-out", type=str, default="results/tables/table_1_2_vae_experiments.csv")
    parser.add_argument("--fig-out", type=str, default="results/figures/m1_vae_training_curves.png")
    parser.add_argument(
        "--selected-fig-out",
        type=str,
        default="results/figures/m1_vae_selected_train_val_curves.png",
    )
    args = parser.parse_args(argv)

    records = load_vae_experiment_records(config_path=args.config, runs_dir=args.runs_dir)
    if not records:
        raise FileNotFoundError(f"No VAE run records found under {args.runs_dir}.")

    best = select_best_vae_run(records)
    table_path = build_vae_comparison_table(
        records,
        output_csv=args.table_out,
        selected_experiment_name=str(best["experiment_name"]),
    )
    fig_path = plot_vae_training_curves(records, output_path=args.fig_out)
    sel_fig_path = plot_selected_vae_train_val_curves(best, output_path=args.selected_fig_out)
    print(f"Table saved          : {table_path}")
    print(f"Comparison fig saved : {fig_path}")
    print(f"Selected fig saved   : {sel_fig_path}")
    print(
        f"Selected VAE         : {best['experiment_name']} "
        f"(VAL neg_elbo_beta1={best['final_metrics']['val_neg_elbo_beta1']:.4f}, "
        f"active_units={best['final_metrics']['val_active_units']})"
    )


if __name__ == "__main__":
    main()
