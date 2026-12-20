"""Tests for Milestone 2 Step 2 five-optimizer study and ManualAdamW numerical equivalence."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.milestone_1.data.splits import DatasetSplits, save_splits
from src.milestone_2.optimizer_study import (
    ManualAdamW,
    aggregate_seed_runs,
    compute_steps_to_90pct_best_val_acc,
    run_optimizer_study,
    run_optimizer_setting_sweeps,
    run_optimizer_seed_replications,
    verify_manual_adamw_against_torch,
)


def test_optimizer_study_config_matches_project_protocol() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    config_path = repo_root / "configs" / "milestone_2" / "optimizer_study.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    optimizers = config["optimizers"]
    optimizer_classes = {
        "sgd": torch.optim.SGD,
        "rmsprop": torch.optim.RMSprop,
        "adam": torch.optim.Adam,
        "nadam": torch.optim.NAdam,
        "adamw": torch.optim.AdamW,
    }

    assert set(optimizers) == set(optimizer_classes)
    for name, spec in optimizers.items():
        learning_rates = np.asarray(spec["learning_rates"], dtype=np.float64)
        assert learning_rates.size == 5
        log_steps = np.diff(np.log10(learning_rates))
        assert np.all(log_steps > 0)
        assert float(np.ptp(log_steps)) < 0.06

        parameter = torch.nn.Parameter(torch.zeros(1))
        defaults = optimizer_classes[name]([parameter]).defaults
        assert float(spec["weight_decay"]) == float(defaults["weight_decay"])

    assert float(optimizers["sgd"]["momentum"]) == 0.9
    assert optimizers["sgd"]["nesterov"] is True
    assert config["training_protocol"]["runs_dir"] == (
        "results/runs/optimizer_study_full_grid"
    )
    assert config["training_protocol"]["checkpoint_dir"] == (
        "checkpoints/milestone_2/optimizer_study_full_grid"
    )
    assert config["training_protocol"]["checkpoints_registry"] == (
        "results/checkpoints_optimizer_study_full_grid.csv"
    )


def test_manual_adamw_matches_torch_adamw_to_rounding_error() -> None:
    res_f64 = verify_manual_adamw_against_torch(
        num_steps=20, lr=1e-3, weight_decay=1e-2, dtype=torch.float64, seed=42
    )
    assert res_f64["max_param_abs_diff"] < 1e-12
    assert res_f64["max_loss_abs_diff"] < 1e-12

    res_f32 = verify_manual_adamw_against_torch(
        num_steps=20, lr=3e-4, weight_decay=1e-3, dtype=torch.float32, seed=123
    )
    assert res_f32["max_param_abs_diff"] < 1e-6
    assert res_f32["final_loss_manual"] < res_f32["initial_loss_manual"]

    # Confirm ManualAdamW directly works inside standard PyTorch step loop
    w = torch.nn.Parameter(torch.tensor([2.0, -3.0]))
    opt = ManualAdamW([w], lr=0.1, weight_decay=0.05)
    loss = (w ** 2).sum()
    loss.backward()
    opt.step()
    assert torch.all(torch.isfinite(w))


def test_steps_to_90pct_and_seed_aggregation() -> None:
    history = [
        {"step": 100, "val_top1_accuracy": 0.40},
        {"step": 200, "val_top1_accuracy": 0.65},
        {"step": 300, "val_top1_accuracy": 0.80},
    ]
    # 0.9 * 0.80 = 0.72 -> reached at step 300
    assert compute_steps_to_90pct_best_val_acc(history) == 300

    agg = aggregate_seed_runs(
        [
            {
                "seed": 42,
                "config": {"optimizer": "adamw", "learning_rate": 3e-4},
                "final_metrics": {"val_top1_accuracy": 0.70, "val_macro_f1": 0.68},
                "training_time_sec": 10.0,
                "history": history,
                "checkpoint_path": "a.pt",
                "checkpoint_sha256": "a" * 64,
            },
            {
                "seed": 123,
                "config": {"optimizer": "adamw", "learning_rate": 3e-4},
                "final_metrics": {"val_top1_accuracy": 0.74, "val_macro_f1": 0.72},
                "training_time_sec": 12.0,
                "history": history,
                "checkpoint_path": "b.pt",
                "checkpoint_sha256": "b" * 64,
            },
        ]
    )
    assert agg["best_seed"] == 123
    assert abs(agg["val_top1_accuracy_mean"] - 0.72) < 1e-6


def test_optimizer_study_five_optimizers_and_test_eval_smoke(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    n_per_class = 8
    images = rng.integers(0, 256, size=(10 * n_per_class, 64, 64, 3), dtype=np.uint8)
    labels = np.repeat(np.arange(10, dtype=np.int64), n_per_class)
    proc = tmp_path / "processed"
    proc.mkdir()
    np.save(proc / "images_uint8.npy", images)
    np.save(proc / "labels.npy", labels)

    splits = tmp_path / "splits"
    splits_obj = DatasetSplits(
        train=np.concatenate([np.arange(c * n_per_class, c * n_per_class + 5) for c in range(10)]),
        train_10pct=np.arange(0, 10 * n_per_class, n_per_class, dtype=np.int64),
        val=np.concatenate([np.arange(c * n_per_class + 5, c * n_per_class + 6) for c in range(10)]),
        test=np.concatenate([np.arange(c * n_per_class + 6, c * n_per_class + 8) for c in range(10)]),
        seed=42,
        val_fraction=0.1,
        train_label_efficiency_fraction=0.1,
    )
    save_splits(splits_obj, labels=labels, splits_dir=splits)

    selected_cfg = {
        "selected_model": "efficient_cnn",
        "model_config": {
            "model_type": "efficient_cnn",
            "num_classes": 10,
            "in_channels": 3,
            "stem_channels": 8,
            "head_channels": 16,
            "width_multiplier": 0.5,
            "dropout": 0.0,
            "stage_settings": [[1, 8, 1, 1], [2, 16, 1, 2]],
        },
        "augmentation": {"random_horizontal_flip_p": 0.0, "random_crop_padding": 0},
        "training_protocol": {
            "seed": 42,
            "batch_size": 10,
            "max_steps": 1,
            "eval_every_steps": 1,
            "use_amp": False,
            "scheduler": "none",
        },
    }
    selected_path = tmp_path / "selected.yaml"
    selected_path.write_text(yaml.safe_dump(selected_cfg), encoding="utf-8")

    study_cfg = {
        "owner": "member_2",
        "data": {"processed_dir": str(proc), "splits_dir": str(splits), "num_workers": 0, "pin_memory": False},
        "training_protocol": {
            "seed": 42,
            "batch_size": 10,
            "max_steps": 1,
            "eval_every_steps": 1,
            "use_amp": False,
            "register_checkpoints": False,
            "checkpoint_dir": str(tmp_path / "ckpts"),
            "runs_dir": str(tmp_path / "runs"),
            "checkpoints_registry": str(tmp_path / "checkpoints.csv"),
        },
        "replication_seeds": [42, 123],
        "optimizers": {
            name: {"learning_rates": [0.001, 0.01]}
            for name in ("sgd", "rmsprop", "adam", "nadam", "adamw")
        },
        "setting_sweeps": {
            "sgd": {"parameter": "momentum", "values": [0.8, 0.95]},
            "rmsprop": {"parameter": "momentum", "values": [0.5, 0.9]},
            "adam": {"parameter": "beta2", "values": [0.99, 0.9999]},
            "nadam": {"parameter": "beta2", "values": [0.99, 0.9999]},
            "adamw": {"parameter": "weight_decay", "values": [0.00001, 0.001]},
        },
        "artifacts": {
            "table_out": str(tmp_path / "table_2_2.csv"),
            "lr_figure_out": str(tmp_path / "lr.png"),
            "seed_figure_out": str(tmp_path / "seed.png"),
            "summary_out": str(tmp_path / "summary.json"),
            "seed_replication_table_out": str(tmp_path / "replication_table.csv"),
            "seed_replication_summary_out": str(tmp_path / "replication_summary.json"),
            "setting_sweep_table_out": str(tmp_path / "setting_sweep_table.csv"),
            "setting_sweep_summary_out": str(tmp_path / "setting_sweep_summary.json"),
            "test_json_out": str(tmp_path / "test_eval.json"),
            "test_confusion_figure_out": str(tmp_path / "test_cm.png"),
        },
    }
    study_path = tmp_path / "study.yaml"
    study_path.write_text(yaml.safe_dump(study_cfg), encoding="utf-8")

    res = run_optimizer_study(
        study_path, selected_path, images=images, labels=labels, device_preference="cpu", evaluate_test=True
    )
    assert Path(res["table_path"]).is_file()
    assert Path(res["lr_figure_path"]).is_file()
    assert Path(res["seed_figure_path"]).is_file()
    assert "test_evaluation" in res
    with Path(res["table_path"]).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10

    replication_output = tmp_path / "persistent"
    for run_path in (tmp_path / "runs").glob("m2_opt_sgd_*_seed42.json"):
        run_record = json.loads(run_path.read_text(encoding="utf-8"))
        checkpoint = Path(run_record["checkpoint_path"])
        if checkpoint.is_file():
            checkpoint.unlink()

    setting_sweep = run_optimizer_setting_sweeps(
        study_path,
        selected_path,
        images=images,
        labels=labels,
        device_preference="cpu",
        output_dir=replication_output,
    )
    assert set(setting_sweep["per_optimizer"]) == {"sgd", "rmsprop", "adam", "nadam", "adamw"}
    assert Path(setting_sweep["table_path"]).is_file()
    with Path(setting_sweep["table_path"]).open("r", encoding="utf-8") as f:
        setting_rows = list(csv.DictReader(f))
    assert len(setting_rows) == 15
    for optimizer_name in ("sgd", "rmsprop", "adam", "nadam", "adamw"):
        optimizer_rows = [row for row in setting_rows if row["optimizer"] == optimizer_name]
        selected_rows = [row for row in optimizer_rows if row["selected"] == "True"]
        assert len(selected_rows) == 1
        assert float(selected_rows[0]["val_macro_f1"]) == max(
            float(row["val_macro_f1"]) for row in optimizer_rows
        )

    replication = run_optimizer_seed_replications(
        study_path,
        selected_path,
        images=images,
        labels=labels,
        device_preference="cpu",
        output_dir=replication_output,
    )
    assert set(replication["per_optimizer"]) == {"sgd", "rmsprop", "adam", "nadam", "adamw"}
    assert replication["best_optimizer"] in replication["per_optimizer"]
    assert Path(replication["table_path"]).is_file()
    assert Path(replication["summary_path"]).is_file()
    with Path(replication["table_path"]).open("r", encoding="utf-8") as f:
        replication_rows = list(csv.DictReader(f))
    assert len(replication_rows) == 5
    assert all(row["seeds"] == "42;123" for row in replication_rows)
    run_count = len(list((replication_output / "results" / "runs").glob("*.json")))
    assert run_count in (14, 15)
    assert all(
        item["selected_experiment_name"] in {
            candidate["experiment_name"]
            for candidate in setting_sweep["per_optimizer"][name]["candidates"]
        }
        for name, item in replication["per_optimizer"].items()
    )
    repeated = run_optimizer_seed_replications(
        study_path,
        selected_path,
        images=images,
        labels=labels,
        device_preference="cpu",
        output_dir=replication_output,
    )
    assert repeated["best_optimizer"] == replication["best_optimizer"]
    assert len(list((replication_output / "results" / "runs").glob("*.json"))) == run_count
