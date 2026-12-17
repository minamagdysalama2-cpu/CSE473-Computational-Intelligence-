"""CLI pipeline for Milestone 2 Step 3: M1 VAE Decoder generation, FID, agreement, and copy check."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from src.common.checkpointing import load_checkpoint
from src.common.experiment_logging import create_run_record, save_run_record
from src.common.utilities import ensure_dir, get_device, get_hardware_info, load_yaml_config, resolve_path, set_global_seed
from src.milestone_1.data import load_canonical_arrays, load_split_indices
from src.milestone_1.evaluation.image_grids import save_class_conditional_grid, save_image_grid, save_prior_sample_grid
from src.milestone_2.advanced_classifiers.models import build_advanced_classifier
from src.milestone_2.generation.metrics import (
    InceptionFeatureExtractor,
    compute_fid_kid_from_images,
    evaluate_classifier_agreement,
    run_copy_check,
    save_copy_check_grid,
)
from src.milestone_2.generation.sampler import (
    ClassConditionalLatentGaussian,
    DecoderGenerator,
    FittedLatentGaussian,
    encode_split_latent_means,
)
from src.milestone_2.synthetic_augmentation.dataset import save_synthetic_bundle


def run_vae_generation_pipeline(
    config: Mapping[str, Any],
    *,
    checkpoint_override: Optional[str | Path] = None,
    classifier_checkpoint: Optional[str | Path] = None,
    skip_fid_kid: bool = False,
    device_preference: Optional[str] = None,
    feature_extractor: Optional[InceptionFeatureExtractor] = None,
) -> dict[str, Any]:
    """Run Step 3 decoder generation without retraining the Milestone 1 VAE."""
    t0 = time.perf_counter()
    dev = get_device(device_preference)

    data_cfg = config.get("data", {})
    processed_dir = data_cfg.get("processed_dir", "data/processed")
    splits_dir = data_cfg.get("splits_dir", "data/splits")

    vae_cfg = config.get("selected_vae", {})
    ckpt_path = checkpoint_override or vae_cfg["checkpoint_path"]
    sampling_cfg = config.get("sampling", {})
    seed = int(sampling_cfg.get("seed", 42))
    prior_grid_count = int(sampling_cfg.get("prior_grid_count", 64))
    class_grid_per_class = int(sampling_cfg.get("class_grid_per_class", 8))
    fid_num_samples = int(sampling_cfg.get("fid_num_samples", 5000))
    batch_size = int(sampling_cfg.get("batch_size", 128))
    output_root = resolve_path(sampling_cfg.get("output_root", "data/processed/generated"))
    cov_mode = str(sampling_cfg.get("cov_mode", "full"))
    shrinkage = float(sampling_cfg.get("shrinkage", 0.05))
    cov_reg_eps = float(sampling_cfg.get("cov_reg_eps", 1e-4))

    eval_cfg = config.get("evaluation", {})
    figures_dir = resolve_path(eval_cfg.get("figures_dir", "results/milestone_2/figures"))
    runs_dir = resolve_path(eval_cfg.get("runs_dir", "results/runs"))
    copy_check_subset = int(eval_cfg.get("copy_check_samples", 256))

    set_global_seed(seed)
    images, labels = load_canonical_arrays(processed_dir)
    train_idx = load_split_indices(splits_dir, "train")
    val_idx = load_split_indices(splits_dir, "val")
    real_train = images[train_idx]
    real_val = images[val_idx]

    wrapper, _ = DecoderGenerator.from_vae_checkpoint(ckpt_path, device=dev)

    # 1. Encode unaugmented TRAIN once and fit unconditional + class-conditional Gaussians.
    mu_train_100, y_train_100 = encode_split_latent_means(
        wrapper.model,
        "train",
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        images=images,
        labels=labels,
        batch_size=batch_size,
        device=dev,
    )
    uncond_gaussian = FittedLatentGaussian.fit(
        mu_train_100, cov_mode=cov_mode, shrinkage=shrinkage, cov_reg_eps=cov_reg_eps
    )
    uncond_gaussian.save(output_root / "m1_vae_uncond_gaussian.npz")

    cond_100 = ClassConditionalLatentGaussian.fit(
        mu_train_100,
        y_train_100,
        cov_mode="shrinkage",
        shrinkage=shrinkage,
        cov_reg_eps=cov_reg_eps,
        source_label_regime="train_100pct",
    )
    cond_100.save(output_root / "m1_vae_cond_100pct_gaussian.npz")

    # 2. Strictly separate 10%-label Gaussian (never reads the other 90% of TRAIN labels).
    mu_train_10, y_train_10 = encode_split_latent_means(
        wrapper.model,
        "train_10pct",
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        images=images,
        labels=labels,
        batch_size=batch_size,
        device=dev,
    )
    cond_10 = ClassConditionalLatentGaussian.fit(
        mu_train_10,
        y_train_10,
        cov_mode="shrinkage",
        shrinkage=max(shrinkage, 0.1),
        cov_reg_eps=cov_reg_eps,
        source_label_regime="train_10pct",
    )
    cond_10.save(output_root / "m1_vae_cond_10pct_gaussian.npz")

    # 3. Visual comparison grids: 64 N(0, I) vs 64 fitted N(mu, Sigma) + 80 conditional.
    prior_64, _ = wrapper.sample_prior(prior_grid_count, seed=seed, batch_size=batch_size, device=dev)
    save_prior_sample_grid(
        prior_64,
        figures_dir / "m2_vae_prior_64.png",
        nrow=8,
        title="M1 VAE Decoder — 64 Samples from N(0, I)",
        layout="nhwc",
    )

    fitted_64, _ = uncond_gaussian.sample_images(
        wrapper, prior_grid_count, seed=seed + 1, batch_size=batch_size, device=dev
    )
    save_image_grid(
        fitted_64,
        figures_dir / "m2_vae_fitted_gaussian_64.png",
        nrow=8,
        title="M1 VAE Decoder — 64 Samples from Fitted Latent N(mu, Sigma)",
        layout="nhwc",
    )

    cond_80, cond_80_y = cond_100.sample_balanced(
        wrapper, samples_per_class=class_grid_per_class, seed=seed + 2, batch_size=batch_size, device=dev
    )
    save_class_conditional_grid(
        cond_80,
        cond_80_y,
        figures_dir / "m2_vae_conditional_grid.png",
        samples_per_class=class_grid_per_class,
        title="M1 VAE Decoder — Class-Conditional Gaussian Samples",
        layout="nhwc",
    )

    # 4. Generate 5,000 samples (or configured count) for FID/KID + synthetic bundle export.
    per_class_n = max(1, fid_num_samples // 10)
    cond_bulk, cond_bulk_y = cond_100.sample_balanced(
        wrapper, samples_per_class=per_class_n, seed=seed + 10, batch_size=batch_size, device=dev
    )
    prior_bulk, _ = wrapper.sample_prior(fid_num_samples, seed=seed + 11, batch_size=batch_size, device=dev)
    fitted_bulk, _ = uncond_gaussian.sample_images(
        wrapper, fid_num_samples, seed=seed + 12, batch_size=batch_size, device=dev
    )

    class_counts_100 = {str(c): int((cond_bulk_y == c).sum()) for c in range(10)}
    save_synthetic_bundle(
        output_root / "m1_vae_conditional_100pct",
        cond_bulk,
        cond_bulk_y,
        {
            "generator_name": "m1_vae_cond_gaussian",
            "checkpoint_id": vae_cfg.get("experiment_name", "vae_latent_128"),
            "checkpoint_sha256": wrapper.checkpoint_sha256,
            "conditional_method": "per_class_regularized_gaussian",
            "random_seed": seed + 10,
            "num_samples": int(len(cond_bulk)),
            "class_counts": class_counts_100,
            "source_label_regime": "train_100pct",
            "generation_config": {"cov_mode": "shrinkage", "shrinkage": shrinkage},
        },
    )

    cond_10_bulk, cond_10_y = cond_10.sample_balanced(
        wrapper, samples_per_class=max(120, per_class_n // 4), seed=seed + 20, batch_size=batch_size, device=dev
    )
    save_synthetic_bundle(
        output_root / "m1_vae_conditional_10pct",
        cond_10_bulk,
        cond_10_y,
        {
            "generator_name": "m1_vae_cond_gaussian_10pct",
            "checkpoint_id": vae_cfg.get("experiment_name", "vae_latent_128"),
            "checkpoint_sha256": wrapper.checkpoint_sha256,
            "conditional_method": "per_class_regularized_gaussian",
            "random_seed": seed + 20,
            "num_samples": int(len(cond_10_bulk)),
            "class_counts": {str(c): int((cond_10_y == c).sum()) for c in range(10)},
            "source_label_regime": "train_10pct",
            "generation_config": {"cov_mode": "shrinkage", "shrinkage": max(shrinkage, 0.1)},
        },
    )

    # 5. Copy check vs TRAIN (+ VAL reference baseline).
    cc_samples = cond_bulk[: min(copy_check_subset, len(cond_bulk))]
    copy_res = run_copy_check(
        cc_samples,
        real_train,
        val_images_uint8_nhwc=real_val[: min(copy_check_subset, len(real_val))],
    )
    save_copy_check_grid(
        cc_samples,
        real_train,
        copy_res,
        figures_dir / "m2_vae_copy_check.png",
        num_pairs=8,
    )
    copy_summary = {
        k: v
        for k, v in copy_res.items()
        if k not in ("nearest_train_indices", "nearest_train_rmse")
    }

    metrics_out: dict[str, Any] = {
        "copy_check": copy_summary,
        "prior_num_samples": int(len(prior_bulk)),
        "cond_num_samples": int(len(cond_bulk)),
    }

    if not skip_fid_kid:
        extractor = feature_extractor or InceptionFeatureExtractor(device=dev)
        metrics_out["prior"] = compute_fid_kid_from_images(
            real_train, prior_bulk, feature_extractor=extractor, device=dev
        )
        metrics_out["fitted_gaussian"] = compute_fid_kid_from_images(
            real_train, fitted_bulk, feature_extractor=extractor, device=dev
        )
        metrics_out["class_conditional"] = compute_fid_kid_from_images(
            real_train, cond_bulk, feature_extractor=extractor, device=dev
        )

    if classifier_checkpoint is not None:
        clf_payload = load_checkpoint(classifier_checkpoint, map_location=dev)
        clf_cfg = clf_payload.get("config", {}).get("model_config") or clf_payload.get("extra", {}).get("model_config")
        clf = build_advanced_classifier(clf_cfg).to(dev)
        clf.load_state_dict(clf_payload["model_state_dict"])
        metrics_out["classifier_agreement"] = evaluate_classifier_agreement(
            clf, cond_bulk, cond_bulk_y, batch_size=batch_size, device=dev
        )

    elapsed = time.perf_counter() - t0
    rec = create_run_record(
        experiment_name="m2_step3_vae_generation",
        milestone="milestone_2",
        owner=str(config.get("owner", "member_2")),
        status="completed",
        seed=seed,
        config=dict(config),
        training_time_sec=elapsed,
        peak_gpu_memory_mb=0.0,
        final_metrics=metrics_out,
        checkpoint_path=str(ckpt_path),
        checkpoint_sha256=wrapper.checkpoint_sha256,
        hardware=get_hardware_info(dev),
    )
    save_run_record(rec, runs_dir=runs_dir)
    return metrics_out


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 2 Step 3 VAE decoder generation.")
    parser.add_argument("--config", type=str, default="configs/milestone_2/generation.yaml")
    parser.add_argument("--vae-checkpoint", type=str, default=None)
    parser.add_argument("--classifier-checkpoint", type=str, default=None)
    parser.add_argument("--skip-fid-kid", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    cfg = load_yaml_config(args.config)
    res = run_vae_generation_pipeline(
        cfg,
        checkpoint_override=args.vae_checkpoint,
        classifier_checkpoint=args.classifier_checkpoint,
        skip_fid_kid=bool(args.skip_fid_kid),
        device_preference=args.device,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
