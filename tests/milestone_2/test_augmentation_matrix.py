"""Unit tests for Section 5 synthetic dataset manifests and the complete 16-config augmentation study."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.common.checkpointing import save_checkpoint
from src.milestone_1.vae.model import ConvVAE
from src.milestone_2.synthetic_augmentation import (
    SECTION5_REQUIRED_MANIFEST_FIELDS,
    can_reuse_ratio_zero_record,
    construct_synthetic_datasets_for_matrix,
    run_complete_augmentation_study,
    validate_section5_manifest,
)
from src.milestone_2.vae_gan import ConvDiscriminator, VAEGAN
from tests.milestone_2.test_generation import _create_mini_dataset_and_splits


def test_ratio_zero_reuse_guard_strictly_checks_protocol_identity() -> None:
    base_cfg = {
        "model_type": "residual_cnn",
        "model_config": {"model_type": "residual_cnn"},
        "split": "train_10pct",
        "seed": 42,
        "optimizer": "adamw",
        "learning_rate": 3e-4,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "max_steps": 3000,
        "batch_size": 128,
        "synthetic_ratio": 0.0,
        "augmentation": {"random_horizontal_flip": True},
    }
    rec = {"status": "completed", "config": dict(base_cfg)}
    assert can_reuse_ratio_zero_record(rec, base_cfg) is True

    diff_lr = {**base_cfg, "learning_rate": 1e-3}
    assert can_reuse_ratio_zero_record(rec, diff_lr) is False

    diff_opt = {**base_cfg, "optimizer": "sgd"}
    assert can_reuse_ratio_zero_record(rec, diff_opt) is False

    diff_aug = {**base_cfg, "augmentation": {"random_horizontal_flip": False}}
    assert can_reuse_ratio_zero_record(rec, diff_aug) is False


def test_section5_dataset_builder_and_full_16_configuration_matrix(tmp_path: Path) -> None:
    proc, splits = _create_mini_dataset_and_splits(tmp_path)

    vae = ConvVAE(latent_dim=8, channels=(8, 16, 16, 32))
    vae_ckpt = tmp_path / "m1_vae_best.pt"
    save_checkpoint(
        vae_ckpt,
        model=vae,
        epoch=1,
        global_step=10,
        config={"experiment_name": "m1_vae"},
        extra={"model_config": vae.model_config()},
    )

    vaegan = VAEGAN(
        vae=ConvVAE(latent_dim=8, channels=(8, 16, 16, 32)),
        discriminator=ConvDiscriminator(channels=(8, 16, 16, 32)),
    )
    vg_ckpt = tmp_path / "m2_vaegan_best.pt"
    save_checkpoint(
        vg_ckpt,
        model=vaegan,
        epoch=1,
        global_step=10,
        config={"experiment_name": "m2_vaegan"},
        extra={"model_config": vaegan.model_config()},
    )

    # 1. Construct synthetic datasets across all 4 ratios for both 10% and 100% regimes
    ds_res = construct_synthetic_datasets_for_matrix(
        generator_checkpoint=vg_ckpt,
        generator_kind="vaegan",
        ratios=(0.0, 0.25, 0.5, 1.0),
        regimes=("train_10pct", "train_100pct"),
        processed_dir=proc,
        splits_dir=splits,
        output_root=tmp_path / "aug_sets",
        tables_dir=tmp_path / "tables",
        finetuned_vae_checkpoint_path=str(vae_ckpt),
        batch_size=16,
        device_preference="cpu",
    )
    assert len(ds_res["manifests"]) == 8  # 4 ratios x 2 label regimes
    for mf in ds_res["manifests"]:
        validate_section5_manifest(mf)
        for field in SECTION5_REQUIRED_MANIFEST_FIELDS:
            assert field in mf
    assert Path(ds_res["manifest_csv"]).is_file()
    assert Path(ds_res["manifest_md"]).is_file()

    # 2. Run ALL 16 configurations (2 models x 2 label regimes x 4 ratios; 2 seeds for 10%, 1 seed for 100% speed)
    aug_cfg = {
        "owner": "member_4",
        "processed_dir": str(proc),
        "splits_dir": str(splits),
        "tables_dir": str(tmp_path / "tables"),
        "figures_dir": str(tmp_path / "figures"),
        "checkpoint_dir": str(tmp_path / "aug_ckpts"),
        "runs_dir": str(tmp_path / "runs"),
        "ratios": [0.0, 0.25, 0.5, 1.0],
        "seeds_10pct": [42, 123],
        "seeds_100pct": [42],
        "finetuned_vae_checkpoint": str(vae_ckpt),
        "training_protocol": {
            "batch_size": 16,
            "max_steps": 4,
            "eval_every_steps": 2,
            "early_stopping_patience": 4,
            "optimizer": "adamw",
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "scheduler": "cosine",
            "use_amp": False,
        },
        "augmentation": {
            "random_horizontal_flip": True,
            "random_crop_padding": 0,
            "color_jitter": 0.0,
        },
        "winning_classifier": {
            "model_config": {
                "model_type": "fallback_residual_cnn64",
                "channels": [8, 16, 16, 32],
                "dropout": 0.1,
            }
        },
        "finetuned_vae_encoder": {
            "model_config": {
                "model_type": "vae_encoder_classifier",
                "latent_dim": 8,
                "channels": [8, 16, 16, 32],
                "head_input": "mu",
                "dropout": 0.1,
                "load_vae_encoder_weights": True,
            }
        },
    }

    res = run_complete_augmentation_study(
        aug_cfg,
        synthetic_bundles_map=ds_res["bundle_paths"],
        evaluate_test=True,
        register_checkpoints=False,
        device_preference="cpu",
    )
    assert res["num_configurations"] == 16
    # 8 configs at 10% x 2 seeds (16) + 8 configs at 100% x 1 seed (8) = 24 executed runs
    assert res["num_executed_runs"] == 24
    assert Path(res["table_csv"]).is_file()
    assert Path(res["table_md"]).is_file()
    assert Path(res["accuracy_figure"]).is_file()
    assert Path(res["macro_f1_figure"]).is_file()

    with Path(res["table_csv"]).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 16
    assert {r["Model"] for r in rows} == {"Winning classifier", "Fine-tuned VAE encoder"}
    assert {r["Labels"] for r in rows} == {"10%", "100%"}

    # Re-running with reuse_identical_ratio0=True should reuse all 6 ratio-0 runs!
    res_reuse = run_complete_augmentation_study(
        aug_cfg,
        synthetic_bundles_map=ds_res["bundle_paths"],
        reuse_identical_ratio0=True,
        evaluate_test=True,
        register_checkpoints=False,
        device_preference="cpu",
    )
    assert res_reuse["num_executed_runs"] == 18  # 24 - 6 ratio-0 runs reused!

    # Verify dataset manifest.json received downstream run-record provenance links
    mf_10_r1 = json.loads(
        (tmp_path / "aug_sets" / "m2_synth_vaegan_train_10pct_r1p0" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(mf_10_r1["metrics_and_output_paths"]["augmentation_run_records"]) >= 2
