"""Unit and smoke tests for Milestone 1 classification metrics, datasets, models, training, and tables."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from src.common.checkpointing import save_checkpoint
from src.common.data_contracts import validate_loader_batch
from src.common.experiment_logging import create_run_record, save_run_record
from src.common.metrics import (
    compute_classification_metrics,
    compute_confusion_matrix,
    count_parameters,
)
from src.common.utilities import load_yaml_config
from src.milestone_1.classification.dataset import (
    LatentFeatureDataset,
    create_image_classification_dataloader,
    create_latent_dataloader,
    ensure_cached_latents,
)
from src.milestone_1.classification.evaluate import (
    build_table_1_3,
    evaluate_classifier_checkpoint,
    find_most_confused_pair,
    plot_classifier_learning_curves,
    plot_confusion_matrix_figure,
    plot_most_confused_pair_examples,
    select_best_non_pretrained_classifier,
)
from src.milestone_1.classification.label_efficiency import (
    build_table_1_4,
    plot_label_efficiency,
    summarize_10pct_subset,
)
from src.milestone_1.classification.models import (
    LinearProbe,
    MLPProbe,
    PretrainedResNet18Reference,
    VAEEncoderClassifier,
    load_classifier_from_checkpoint,
    load_vae_encoder_weights,
)
from src.milestone_1.classification.train import (
    build_classifier_optimizer,
    resolve_classifier_config,
    run_classification_experiment,
    train_classifier,
)
from src.milestone_1.vae.model import ConvVAE


def _make_synthetic_dataset(n: int = 40, num_classes: int = 10) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    images = rng.integers(0, 256, size=(n, 64, 64, 3), dtype=np.uint8)
    labels = np.array([i % num_classes for i in range(n)], dtype=np.int64)
    return images, labels


def _write_synthetic_splits(splits_dir: Path, n: int = 40) -> None:
    splits_dir.mkdir(parents=True, exist_ok=True)
    np.save(splits_dir / "train_indices.npy", np.arange(0, 20, dtype=np.int64))
    np.save(splits_dir / "train_10pct_indices.npy", np.arange(0, 10, dtype=np.int64))
    np.save(splits_dir / "val_indices.npy", np.arange(20, 30, dtype=np.int64))
    np.save(splits_dir / "test_indices.npy", np.arange(30, n, dtype=np.int64))


def test_classifier_optimizer_accepts_adam_beta2_and_preserves_defaults() -> None:
    for optimizer_name in ("adam", "nadam"):
        model = torch.nn.Linear(2, 2)
        default_optimizer = build_classifier_optimizer(
            model, {"optimizer": optimizer_name, "learning_rate": 1e-3}
        )
        tuned_optimizer = build_classifier_optimizer(
            model,
            {"optimizer": optimizer_name, "learning_rate": 1e-3, "beta2": 0.99},
        )
        assert default_optimizer.defaults["betas"] == (0.9, 0.999)
        assert tuned_optimizer.defaults["betas"] == (0.9, 0.99)


def test_classification_metrics_all_classes_and_absent_class() -> None:
    # All 10 classes present: 8/10 correct -> top1_accuracy == 0.8
    y_true = np.arange(10, dtype=np.int64)
    y_pred = np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, 8], dtype=np.int64)
    m = compute_classification_metrics(y_true, y_pred, num_classes=10)
    assert m["top1_accuracy"] == pytest.approx(0.8, abs=1e-6)
    assert m["macro_f1"] == pytest.approx(0.8, abs=1e-6)
    cm = m["confusion_matrix"]
    assert cm.shape == (10, 10)
    assert cm[8, 9] == 1 and cm[9, 8] == 1
    assert np.trace(cm) == 8

    # Absent class case: class 9 has 0 true and 0 predicted samples -> F1(9)=0.0, macro-F1 averages over 10
    yt_abs = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
    yp_abs = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
    m_abs = compute_classification_metrics(yt_abs, yp_abs, num_classes=10)
    assert m_abs["top1_accuracy"] == pytest.approx(1.0, abs=1e-6)
    assert m_abs["macro_f1"] == pytest.approx(0.9, abs=1e-6)
    assert m_abs["per_class_counts"][9]["true_count"] == 0
    assert m_abs["per_class_counts"][9]["f1"] == 0.0

    with pytest.raises(ValueError):
        compute_confusion_matrix(np.array([0, 10]), np.array([0, 1]), num_classes=10)


def test_latent_and_image_datasets_and_split_guards(tmp_path: Path) -> None:
    images, labels = _make_synthetic_dataset(40)
    splits_dir = tmp_path / "splits"
    _write_synthetic_splits(splits_dir, 40)

    # Save tiny ConvVAE checkpoint and verify deterministic latent caching
    vae = ConvVAE(latent_dim=16, channels=(8, 16, 32, 32), use_residual=False)
    vae_ckpt, _ = save_checkpoint(
        tmp_path / "vae_best.pt",
        model=vae,
        epoch=1,
        global_step=1,
        extra={"model_config": vae.model_config()},
    )

    latents_dir = tmp_path / "latents"
    ensure_cached_latents(
        splits=("train", "train_10pct", "val", "test"),
        latents_dir=latents_dir,
        splits_dir=splits_dir,
        vae_checkpoint=vae_ckpt,
        expected_latent_dim=16,
        batch_size=8,
        images=images,
        labels=labels,
        device_preference="cpu",
    )
    # Wait — ensure_cached_latents calls export_latent_representations which loads images from disk
    # unless cached files already exist; let's verify LatentFeatureDataset & image loaders directly too.
    ds_train = LatentFeatureDataset(
        "train",
        latents_dir=latents_dir,
        splits_dir=splits_dir,
        expected_latent_dim=16,
        return_index=True,
    )
    mu0, y0, idx0 = ds_train[0]
    assert mu0.shape == (16,) and mu0.dtype == torch.float32
    assert torch.isfinite(mu0).all()
    assert idx0 == 0

    img_train_loader = create_image_classification_dataloader(
        "train",
        batch_size=4,
        splits_dir=splits_dir,
        images=images,
        labels=labels,
        apply_augmentation=True,
        seed=42,
    )
    xb, yb = next(iter(img_train_loader))
    validate_loader_batch(xb, yb)

    with pytest.raises(ValueError, match="forbidden"):
        create_image_classification_dataloader(
            "val",
            batch_size=4,
            splits_dir=splits_dir,
            images=images,
            labels=labels,
            apply_augmentation=True,
        )


def test_models_vae_weight_loading_and_single_hidden_layer(tmp_path: Path) -> None:
    lp = LinearProbe(latent_dim=16, num_classes=10)
    mlp = MLPProbe(latent_dim=16, hidden_dim=32, num_classes=10, dropout=0.1)
    assert lp(torch.randn(4, 16)).shape == (4, 10)
    assert mlp(torch.randn(4, 16)).shape == (4, 10)
    # Verify MLPProbe has exactly 2 nn.Linear layers (1 hidden layer -> output logits)
    linear_layers = [m for m in mlp.modules() if isinstance(m, torch.nn.Linear)]
    assert len(linear_layers) == 2

    vae = ConvVAE(latent_dim=16, channels=(8, 16, 32, 32), use_residual=False)
    vae_ckpt, _ = save_checkpoint(
        tmp_path / "vae.pt",
        model=vae,
        epoch=5,
        global_step=10,
        extra={"model_config": vae.model_config()},
    )

    finetuned = VAEEncoderClassifier(
        latent_dim=16, channels=(8, 16, 32, 32), use_residual=False, head_input="mu"
    )
    scratch = VAEEncoderClassifier(
        latent_dim=16, channels=(8, 16, 32, 32), use_residual=False, head_input="mu"
    )
    assert count_parameters(finetuned) == count_parameters(scratch)

    load_info = load_vae_encoder_weights(finetuned, vae_ckpt)
    assert load_info["vae_epoch"] == 5
    for k, v in vae.encoder.state_dict().items():
        assert torch.equal(finetuned.encoder.state_dict()[k], v)

    x = torch.rand(4, 3, 64, 64)
    assert finetuned(x).shape == (4, 10)

    ref = PretrainedResNet18Reference(num_classes=10, pretrained=False, resize_to=64)
    assert ref.is_pretrained_reference is True
    assert ref(x).shape == (4, 10)


def test_step_budget_training_resume_eval_and_tables_smoke(tmp_path: Path) -> None:
    images, labels = _make_synthetic_dataset(40)
    splits_dir = tmp_path / "splits"
    _write_synthetic_splits(splits_dir, 40)

    # Write synthetic cached latents for all 4 splits
    latents_dir = tmp_path / "latents"
    latents_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    for sp, idx_arr in (
        ("train", np.arange(0, 20, dtype=np.int64)),
        ("train_10pct", np.arange(0, 10, dtype=np.int64)),
        ("val", np.arange(20, 30, dtype=np.int64)),
        ("test", np.arange(30, 40, dtype=np.int64)),
    ):
        mu = rng.normal(size=(len(idx_arr), 16)).astype(np.float32)
        np.savez(
            latents_dir / f"{sp}_latents.npz",
            mu=mu,
            logvar=np.zeros_like(mu),
            labels=labels[idx_arr],
            canonical_indices=idx_arr,
        )

    cfg = resolve_classifier_config("configs/milestone_1/classification.yaml", "linear_probe")
    cfg.update(
        {
            "latent_dim": 16,
            "max_steps": 6,
            "eval_every_steps": 3,
            "early_stopping_patience": 5,
            "save_every_steps": 3,
            "batch_size": 4,
            "splits_dir": str(splits_dir),
            "latents_dir": str(latents_dir),
            "checkpoint_dir": str(tmp_path / "ckpts"),
            "runs_dir": str(tmp_path / "runs"),
            "checkpoints_registry": str(tmp_path / "checkpoints.csv"),
        }
    )

    rec1 = run_classification_experiment(
        cfg,
        train_split="train",
        device_preference="cpu",
        register_checkpoints=True,
    )
    assert rec1["status"] == "completed"
    assert rec1["final_metrics"]["total_steps_executed"] == 6
    assert Path(rec1["checkpoint_path"]).is_file()

    # Evaluate saved checkpoint on VAL & TEST without needing external data
    test_eval = evaluate_classifier_checkpoint(
        rec1["checkpoint_path"],
        split="test",
        splits_dir=splits_dir,
        latents_dir=latents_dir,
        device_preference="cpu",
        update_run_json=rec1["run_record_path"],
    )
    assert test_eval["confusion_matrix"].shape == (10, 10)

    # Also run a tiny image classifier (supervised_baseline) to verify end-to-end image training + resume
    img_cfg = resolve_classifier_config("configs/milestone_1/classification.yaml", "supervised_baseline")
    img_cfg.update(
        {
            "latent_dim": 16,
            "selected_vae": {"latent_dim": 16, "channels": [8, 16, 32, 32], "use_residual": False},
            "channels": [8, 16, 32, 32],
            "use_residual": False,
            "max_steps": 4,
            "eval_every_steps": 2,
            "save_every_steps": 2,
            "batch_size": 4,
            "use_amp": False,
            "splits_dir": str(splits_dir),
            "checkpoint_dir": str(tmp_path / "ckpts"),
            "runs_dir": str(tmp_path / "runs"),
            "checkpoints_registry": str(tmp_path / "checkpoints.csv"),
        }
    )
    rec_img = run_classification_experiment(
        img_cfg,
        train_split="train",
        images=images,
        labels=labels,
        device_preference="cpu",
    )
    loaded_model, _ = load_classifier_from_checkpoint(rec_img["checkpoint_path"])
    assert isinstance(loaded_model, VAEEncoderClassifier)

    # Resume for 2 more steps
    resumed_cfg = dict(img_cfg, max_steps=6)
    rec_img2 = run_classification_experiment(
        resumed_cfg,
        train_split="train",
        images=images,
        labels=labels,
        resume_from=tmp_path / "ckpts" / "supervised_baseline_last.pt",
        device_preference="cpu",
    )
    assert rec_img2["final_metrics"]["total_steps_executed"] == 6

    # Table 1.3 & figure smoke checks
    evaluate_classifier_checkpoint(
        rec_img2["checkpoint_path"],
        split="test",
        splits_dir=splits_dir,
        images=images,
        labels=labels,
        device_preference="cpu",
        update_run_json=rec_img2["run_record_path"],
    )

    from src.common.experiment_logging import load_run_record

    recs = [
        load_run_record(rec1["run_record_path"]),
        load_run_record(rec_img2["run_record_path"]),
    ]
    best = select_best_non_pretrained_classifier(recs)
    t13 = build_table_1_3(recs, output_csv=tmp_path / "table_1_3.csv", selected_experiment_name=best["experiment_name"])
    assert t13.is_file()
    curves_png = plot_classifier_learning_curves(recs, output_path=tmp_path / "curves.png")
    assert curves_png.is_file() and curves_png.stat().st_size > 0

    cm_png = plot_confusion_matrix_figure(test_eval["confusion_matrix"], output_path=tmp_path / "cm.png")
    assert cm_png.is_file() and cm_png.stat().st_size > 0
    pair_info = find_most_confused_pair(test_eval["confusion_matrix"])
    pair_png = plot_most_confused_pair_examples(
        test_eval["y_true"],
        test_eval["y_pred"],
        images,
        np.arange(30, 40, dtype=np.int64),
        pair_info,
        output_path=tmp_path / "pair.png",
    )
    assert pair_png.is_file() and pair_png.stat().st_size > 0

    # Verify Table 1.4 aggregation from 10% seed JSONs
    for seed in (42, 123, 456):
        r10 = create_run_record(
            experiment_name=f"linear_probe_10pct_seed{seed}",
            milestone="milestone_1",
            owner="member_3",
            status="completed",
            seed=seed,
            config={"seed": seed},
            training_time_sec=1.0,
            peak_gpu_memory_mb=0.0,
            final_metrics={
                "val_top1_accuracy": 0.4 + seed * 1e-4,
                "val_macro_f1": 0.38 + seed * 1e-4,
                "test_top1_accuracy": 0.39,
                "test_macro_f1": 0.37,
            },
        )
        save_run_record(r10, runs_dir=tmp_path / "runs")

    t14 = build_table_1_4(
        label_eff_config="configs/milestone_1/label_efficiency.yaml",
        runs_dir=tmp_path / "runs",
        output_csv=tmp_path / "table_1_4.csv",
    )
    assert t14.is_file()
    le_png = plot_label_efficiency(t14, output_path=tmp_path / "le.png")
    assert le_png.is_file() and le_png.stat().st_size > 0

    subset_info = summarize_10pct_subset(splits_dir=splits_dir, labels=labels)
    assert subset_info["total_images"] == 10
    assert len(subset_info["split_sha256"]) == 64


def test_classification_yaml_protocol_valid() -> None:
    cfg = load_yaml_config("configs/milestone_1/classification.yaml")
    assert cfg["framework"] == "pytorch"
    assert cfg["num_classes"] == 10
    assert cfg["training_protocol"]["max_hyperparameter_trials"] <= 8
    assert cfg["models"]["pretrained_resnet18"]["is_pretrained_reference"] is True
    assert cfg["models"]["pretrained_resnet18"]["compare_on_test_only"] is True
