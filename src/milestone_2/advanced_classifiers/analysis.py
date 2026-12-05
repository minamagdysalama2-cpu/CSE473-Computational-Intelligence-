"""Compare completed advanced-classifier runs and freeze the VAL-selected model."""

from __future__ import annotations

import argparse
import csv
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

import yaml

from src.common.experiment_logging import load_run_record
from src.common.utilities import compute_sha256, ensure_dir, find_repo_root, resolve_path

EXPECTED_MODELS = ("residual_cnn", "efficient_cnn", "small_vit")
DEFAULT_RUN_NAMES = {
    name: f"advanced_{name}_seed42.json"
    for name in EXPECTED_MODELS
}


def select_best_advanced_classifier(
    records: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any]:
    """Return the highest-VAL-macro-F1 completed run, requiring one run per model."""
    by_model: dict[str, Mapping[str, Any]] = {}
    for record in records:
        config = record.get("config")
        model_name = config.get("model_name") if isinstance(config, Mapping) else None
        if model_name not in EXPECTED_MODELS:
            raise ValueError(f"Unexpected advanced classifier run model_name={model_name!r}.")
        if model_name in by_model:
            raise ValueError(f"Multiple runs supplied for model {model_name!r}.")
        if record.get("status") != "completed":
            raise ValueError(f"Run for model {model_name!r} is not completed.")

        metrics = record.get("final_metrics")
        if not isinstance(metrics, Mapping):
            raise ValueError(f"Run for model {model_name!r} has no final metrics.")
        try:
            score = float(metrics["val_macro_f1"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Run for model {model_name!r} has no valid VAL macro-F1."
            ) from exc
        if not math.isfinite(score):
            raise ValueError(f"Run for model {model_name!r} has non-finite VAL macro-F1.")
        by_model[model_name] = record

    missing = sorted(set(EXPECTED_MODELS) - set(by_model))
    if missing:
        raise ValueError(f"Missing completed runs for: {', '.join(missing)}.")
    return max(
        (by_model[name] for name in EXPECTED_MODELS),
        key=lambda item: float(item["final_metrics"]["val_macro_f1"]),
    )


def _portable_checkpoint_path(checkpoint_path: str) -> str:
    resolved = resolve_path(checkpoint_path)
    root = find_repo_root()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return str(resolved)


def save_selection_artifacts(
    records: Sequence[Mapping[str, Any]],
    *,
    tables_dir: str | Path = "results/milestone_2/tables",
    frozen_config_path: str | Path = "configs/milestone_2/selected_classifier.yaml",
) -> tuple[Path, Path]:
    """Write the three-model comparison and exact VAL-selected checkpoint configuration."""
    best = select_best_advanced_classifier(records)
    rows: list[dict[str, Any]] = []
    for model_name in EXPECTED_MODELS:
        record = next(
            item
            for item in records
            if item["config"]["model_name"] == model_name
        )
        metrics = record["final_metrics"]
        checkpoint_path = str(record.get("checkpoint_path", ""))
        checkpoint_sha256 = str(record.get("checkpoint_sha256", ""))
        if not checkpoint_path or len(checkpoint_sha256) != 64:
            raise ValueError(f"Run for model {model_name!r} lacks checkpoint path or SHA-256.")
        resolved_checkpoint = resolve_path(checkpoint_path)
        if not resolved_checkpoint.is_file():
            raise FileNotFoundError(
                f"Checkpoint for model {model_name!r} not found: {resolved_checkpoint}"
            )
        if compute_sha256(resolved_checkpoint).lower() != checkpoint_sha256.lower():
            raise ValueError(f"Checkpoint SHA-256 mismatch for model {model_name!r}.")
        rows.append(
            {
                "model": model_name,
                "val_macro_f1": metrics["val_macro_f1"],
                "val_accuracy": metrics["val_top1_accuracy"],
                "parameters": metrics["total_params"],
                "best_step": metrics["best_step"],
                "training_time_sec": record["training_time_sec"],
                "checkpoint_path": _portable_checkpoint_path(str(resolved_checkpoint)),
                "checkpoint_sha256": checkpoint_sha256,
                "run_record": str(
                    record.get(
                        "run_record_path",
                        Path(str(record["config"]["runs_dir"]))
                        / f"{record['config']['experiment_name']}.json",
                    )
                ),
            }
        )

    tables_path = ensure_dir(resolve_path(tables_dir)) / "advanced_classifier_comparison.csv"
    with tables_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    best_config = best["config"]
    frozen = {
        "owner": "member_4",
        "milestone": "milestone_2",
        "selection_metric": "val_macro_f1",
        "selected_model": best_config["model_name"],
        "model_config": dict(best_config["model_config"]),
        "training_config": {
            key: best_config[key]
            for key in (
                "seed",
                "batch_size",
                "max_steps",
                "eval_every_steps",
                "early_stopping_metric",
                "early_stopping_patience",
                "early_stopping_min_delta",
                "grad_clip_norm",
                "use_amp",
                "num_workers",
                "pin_memory",
                "optimizer",
                "learning_rate",
                "weight_decay",
                "scheduler",
                "min_lr",
                "augmentation",
                "processed_dir",
                "splits_dir",
                "num_classes",
            )
            if key in best_config
        },
        "data_splits": {
            "train": "train",
            "validation": "val",
            "test_used_for_selection": False,
        },
        "validation_metrics": {
            "macro_f1": best["final_metrics"]["val_macro_f1"],
            "accuracy": best["final_metrics"]["val_top1_accuracy"],
            "best_step": best["final_metrics"]["best_step"],
        },
        "checkpoint_path": _portable_checkpoint_path(str(resolve_path(best["checkpoint_path"]))),
        "checkpoint_sha256": best["checkpoint_sha256"],
        "run_record": best.get("run_record_path", ""),
    }
    frozen_path = resolve_path(frozen_config_path)
    ensure_dir(frozen_path.parent)
    with frozen_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(frozen, handle, sort_keys=False, allow_unicode=True)
    return tables_path, frozen_path


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Select the best advanced classifier using VAL macro-F1."
    )
    parser.add_argument(
        "--runs-dir",
        default="results/runs",
        help="Directory containing the three completed advanced-classifier run records.",
    )
    parser.add_argument(
        "--tables-dir",
        default="results/milestone_2/tables",
        help="Directory for the model-comparison CSV.",
    )
    parser.add_argument(
        "--frozen-config",
        default="configs/milestone_2/selected_classifier.yaml",
        help="Output path for the selected-model handoff configuration.",
    )
    args = parser.parse_args(argv)
    runs_dir = resolve_path(args.runs_dir)
    records = [
        load_run_record(runs_dir / DEFAULT_RUN_NAMES[model_name])
        for model_name in EXPECTED_MODELS
    ]
    tables_path, frozen_path = save_selection_artifacts(
        records,
        tables_dir=args.tables_dir,
        frozen_config_path=args.frozen_config,
    )
    best = select_best_advanced_classifier(records)
    print(
        f"Selected {best['config']['model_name']} by VAL macro-F1 "
        f"({best['final_metrics']['val_macro_f1']:.4f})."
    )
    print(f"Comparison table: {tables_path}")
    print(f"Frozen config: {frozen_path}")


if __name__ == "__main__":
    main()
