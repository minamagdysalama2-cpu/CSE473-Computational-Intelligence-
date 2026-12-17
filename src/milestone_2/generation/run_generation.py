"""CLI and programmatic pipeline for Milestone 2 Unconditional & Class-Conditional VAE Generation."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from src.common.experiment_logging import create_run_record, save_run_record
from src.common.utilities import (
    ensure_dir,
    get_device,
    get_hardware_info,
    load_yaml_config,
    resolve_path,
    set_global_seed,
)
from src.milestone_1.data import load_canonical_arrays, load_split_indices
from src.milestone_1.evaluation.image_grids import (
    save_class_conditional_grid,
    save_prior_sample_grid,
)
from src.milestone_2.generation.classifier_handoff import (
    get_current_git_commit,
    load_trained_handoff_classifier,
)
from src.milestone_2.generation.latent_distributions import (
    ClassConditionalLatentDistribution,
    FittedLatentGaussian,
    LatentDecoderGenerator,
    encode_train_latent_codes,
)
from src.milestone_2.generation.metrics import (
    InceptionPool3Extractor,
    compute_fid_and_kid,
    evaluate_classifier_agreement,
    run_copy_check,
    save_copy_check_figure,
    save_prior_vs_fitted_grid,
    save_representative_failures_grid,
)
from src.milestone_2.synthetic_augmentation.dataset import save_synthetic_bundle


def run_vae_generation_study(
    config: Mapping[str, Any],
    *,
    vae_checkpoint_override: Optional[str | Path] = None,
    classifier_checkpoint: Optional[str | Path] = None,
    classifier_config_path: Optional[str | Path] = None,
    num_fid_samples_override: Optional[int] = None,
    skip_fid_kid: bool = False,
    feature_extractor: Optional[Callable[..., np.ndarray] | InceptionPool3Extractor] = None,
    device_preference: Optional[str] = None,
) -> dict[str, Any]:
    """Run unconditional (`N(0,I)` & fitted `N(mu,Sigma)`) and class-conditional VAE generation."""
    t0 = time.perf_counter()
    cfg = dict(config)
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)
    dev = get_device(device_preference or cfg.get("device"))

    processed_dir = resolve_path(cfg.get("processed_dir", "data/processed"))
    splits_dir = resolve_path(cfg.get("splits_dir", "data/splits"))
    figures_dir = resolve_path(cfg.get("figures_dir", "results/milestone_2/figures"))
    tables_dir = resolve_path(cfg.get("tables_dir", "results/milestone_2/tables"))
    output_root = resolve_path(cfg.get("generated_dir", "data/processed/generated"))
    runs_dir = resolve_path(cfg.get("runs_dir", "results/runs"))

    ckpt_path = resolve_path(
        vae_checkpoint_override
        or cfg.get("vae_checkpoint", "checkpoints/milestone_1/vae/vae_latent_128_best.pt")
    )
    batch_size = int(cfg.get("batch_size", 128))
    num_grid_uncond = max(64, int(cfg.get("num_unconditional_grid_samples", 64)))
    samples_per_class_grid = int(cfg.get("samples_per_class_grid", 8))
    num_eval_samples = int(
        num_fid_samples_override
        if num_fid_samples_override is not None
        else cfg.get("num_eval_samples", 5000)
    )
    cov_mode_100 = str(cfg.get("cov_mode_100pct", "ledoit_wolf"))
    cov_mode_10 = str(cfg.get("cov_mode_10pct", "ledoit_wolf"))
    cond_method = str(cfg.get("conditional_method", "gaussian"))
    gmm_components = int(cfg.get("gmm_components", 2))
    shrinkage = float(cfg.get("shrinkage", 0.05))

    generator, vae_payload = LatentDecoderGenerator.from_vae_checkpoint(ckpt_path, device=dev)
    images, labels = load_canonical_arrays(processed_dir)
    train_idx = load_split_indices(splits_dir, "train")
    val_idx = load_split_indices(splits_dir, "val")
    real_train = images[train_idx]
    real_val = images[val_idx]

    # 1. Encode TRAIN (100%) and TRAIN_10PCT (10%) strictly without touching VAL or TEST.
    mu_train_100, _, y_train_100 = encode_train_latent_codes(
        generator.model,
        "train",
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        images=images,
        labels=labels,
        batch_size=batch_size,
        device=dev,
    )
    mu_train_10, _, y_train_10 = encode_train_latent_codes(
        generator.model,
        "train_10pct",
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        images=images,
        labels=labels,
        batch_size=batch_size,
        device=dev,
    )

    global_gaussian = FittedLatentGaussian.fit(
        mu_train_100,
        cov_mode=cov_mode_100,  # type: ignore[arg-type]
        shrinkage=shrinkage,
    )
    cond_100 = ClassConditionalLatentDistribution.fit(
        mu_train_100,
        y_train_100,
        source_label_regime="train_100pct",
        method=cond_method,  # type: ignore[arg-type]
        cov_mode=cov_mode_100,  # type: ignore[arg-type]
        shrinkage=shrinkage,
        n_components=gmm_components,
        seed=seed,
    )
    cond_10 = ClassConditionalLatentDistribution.fit(
        mu_train_10,
        y_train_10,
        source_label_regime="train_10pct",
        method="gaussian",
        cov_mode=cov_mode_10,  # type: ignore[arg-type]
        shrinkage=max(shrinkage, 0.10),
        seed=seed,
    )

    # 2. Unconditional grids: >= 64 from N(0, I) AND >= 64 from fitted N(mu, Sigma).
    prior_grid, _ = generator.sample_prior_n01(
        num_grid_uncond, seed=seed, batch_size=batch_size, device=dev
    )
    fitted_grid, _ = global_gaussian.sample_images(
        generator, num_grid_uncond, seed=seed + 1, batch_size=batch_size, device=dev
    )
    save_prior_sample_grid(
        prior_grid,
        figures_dir / "m2_vae_prior_n01_64.png",
        nrow=8,
        title="M1 ConvVAE (D=128) — 64 Unconditional Prior Samples z ~ N(0, I)",
        layout="nhwc",
    )
    save_prior_sample_grid(
        fitted_grid,
        figures_dir / "m2_vae_fitted_gaussian_64.png",
        nrow=8,
        title="M1 ConvVAE (D=128) — 64 Unconditional Fitted TRAIN Gaussian Samples N(μ, Σ)",
        layout="nhwc",
    )
    prior_vs_fitted_fig = save_prior_vs_fitted_grid(
        prior_grid[:64],
        fitted_grid[:64],
        figures_dir / "m2_vae_prior_vs_fitted_64.png",
    )

    # 3. Class-conditional grid across all 10 classes.
    cond_grid_imgs, cond_grid_y, _ = cond_100.sample_balanced(
        generator,
        samples_per_class=samples_per_class_grid,
        seed=seed + 2,
        batch_size=batch_size,
        device=dev,
    )
    cond_grid_fig = save_class_conditional_grid(
        cond_grid_imgs,
        cond_grid_y,
        figures_dir / "m2_vae_class_conditional_grid.png",
        samples_per_class=samples_per_class_grid,
        title=f"M1 ConvVAE — Class-Conditional Samples ({cond_method}, {cov_mode_100})",
        layout="nhwc",
    )

    # 4. Bulk evaluation pools + synthetic bundle exports (100% and strict 10% regimes).
    per_cls_eval = max(1, num_eval_samples // 10)
    per_cls_bundle_100 = max(per_cls_eval, int(np.ceil(len(real_train) / 10.0)))
    per_cls_bundle_10 = max(1, int(np.ceil(len(mu_train_10) / 10.0)))

    prior_eval, _ = generator.sample_prior_n01(
        num_eval_samples, seed=seed + 10, batch_size=batch_size, device=dev
    )
    fitted_eval, _ = global_gaussian.sample_images(
        generator, num_eval_samples, seed=seed + 11, batch_size=batch_size, device=dev
    )
    cond_bundle_100_imgs, cond_bundle_100_y, cond_bundle_100_z = cond_100.sample_balanced(
        generator,
        samples_per_class=per_cls_bundle_100,
        seed=seed + 12,
        batch_size=batch_size,
        device=dev,
    )
    # Balanced slice of exact `per_cls_eval` per class for fair FID/KID & Classifier Agreement
    eval_mask_idx = np.concatenate(
        [np.flatnonzero(cond_bundle_100_y == c)[:per_cls_eval] for c in range(10)]
    )
    cond_eval_imgs = cond_bundle_100_imgs[eval_mask_idx]
    cond_eval_y = cond_bundle_100_y[eval_mask_idx]
    cond_eval_z = cond_bundle_100_z[eval_mask_idx]

    cond_10_imgs, cond_10_y, _ = cond_10.sample_balanced(
        generator,
        samples_per_class=per_cls_bundle_10,
        seed=seed + 13,
        batch_size=batch_size,
        device=dev,
    )

    git_commit = get_current_git_commit()
    save_synthetic_bundle(
        output_root / "m1_vae_conditional_100pct",
        cond_bundle_100_imgs,
        cond_bundle_100_y,
        {
            "dataset_id": "m1_vae_conditional_100pct",
            "generator_name": "m1_conv_vae_class_conditional",
            "checkpoint_id": str(ckpt_path),
            "checkpoint_sha256": generator.checkpoint_sha256,
            "git_commit": git_commit,
            "conditional_method": f"{cond_method}_{cov_mode_100}",
            "random_seed": seed + 12,
            "num_samples": int(len(cond_bundle_100_imgs)),
            "class_counts": {str(c): int((cond_bundle_100_y == c).sum()) for c in range(10)},
            "source_label_regime": "train_100pct",
            "generation_config": cond_100.metadata(),
        },
    )
    save_synthetic_bundle(
        output_root / "m1_vae_conditional_10pct",
        cond_10_imgs,
        cond_10_y,
        {
            "dataset_id": "m1_vae_conditional_10pct",
            "generator_name": "m1_conv_vae_class_conditional_10pct",
            "checkpoint_id": str(ckpt_path),
            "checkpoint_sha256": generator.checkpoint_sha256,
            "git_commit": git_commit,
            "conditional_method": f"gaussian_{cov_mode_10}",
            "random_seed": seed + 13,
            "num_samples": int(len(cond_10_imgs)),
            "class_counts": {str(c): int((cond_10_y == c).sum()) for c in range(10)},
            "source_label_regime": "train_10pct",
            "generation_config": cond_10.metadata(),
        },
    )

    # 5. Copy check against TRAIN.
    copy_res = run_copy_check(
        cond_eval_imgs,
        real_train,
        val_images=real_val,
        max_queries=int(cfg.get("copy_check_queries", 256)),
    )
    copy_fig = save_copy_check_figure(
        cond_eval_imgs[: copy_res["num_checked"]],
        real_train,
        copy_res,
        figures_dir / "m2_vae_copy_check.png",
        num_pairs=8,
        title="M1 ConvVAE Copy Check: Generated Samples vs. Nearest TRAIN Neighbours",
    )

    # 6. Optional Classifier Agreement + Representative Failures grid.
    agreement_res: Optional[dict[str, Any]] = None
    clf_ckpt = classifier_checkpoint or cfg.get("classifier_checkpoint")
    if clf_ckpt and resolve_path(clf_ckpt).is_file():
        clf_model, clf_prov = load_trained_handoff_classifier(
            clf_ckpt,
            config_path=classifier_config_path or cfg.get("selected_classifier_config"),
            device=dev,
        )
        agreement_res = evaluate_classifier_agreement(
            clf_model,
            cond_eval_imgs,
            cond_eval_y,
            batch_size=batch_size,
            device=dev,
        )
        agreement_res["classifier_provenance"] = clf_prov

    failures_fig = save_representative_failures_grid(
        cond_eval_imgs,
        cond_eval_y,
        figures_dir / "m2_vae_representative_failures.png",
        agreement_result=agreement_res,
        latents=cond_eval_z,
        num_examples=8,
        title="M1 ConvVAE — Representative Failure & Off-Class Samples",
    )

    # 7. FID and KID against unaugmented TRAIN.
    fid_kid_summary: dict[str, Any] = {}
    if not skip_fid_kid:
        extractor = feature_extractor or InceptionPool3Extractor(device=dev)
        if hasattr(extractor, "extract_images"):
            real_feats = extractor.extract_images(real_train, batch_size=64, device=dev)
        else:
            real_feats = extractor(real_train)

        fid_kid_summary["unconditional_prior_n01"] = compute_fid_and_kid(
            real_train,
            prior_eval,
            feature_extractor=extractor,
            cached_real_features=real_feats,
            seed=seed,
            device=dev,
        )
        fid_kid_summary["unconditional_fitted_gaussian"] = compute_fid_and_kid(
            real_train,
            fitted_eval,
            feature_extractor=extractor,
            cached_real_features=real_feats,
            seed=seed + 1,
            device=dev,
        )
        fid_kid_summary["class_conditional"] = compute_fid_and_kid(
            real_train,
            cond_eval_imgs,
            feature_extractor=extractor,
            cached_real_features=real_feats,
            seed=seed + 2,
            device=dev,
        )

    # Export VAE Generation summary CSV
    ensure_dir(tables_dir)
    vae_table_path = tables_dir / "table_2_3a_vae_generation.csv"
    uncond_m = fid_kid_summary.get("unconditional_fitted_gaussian", {})
    prior_m = fid_kid_summary.get("unconditional_prior_n01", {})
    cond_m = fid_kid_summary.get("class_conditional", {})
    table_rows = [
        {
            "Experiment": "Unconditional VAE (Prior N(0, I))",
            "FID": prior_m.get("fid", ""),
            "KID": (
                f"{prior_m['kid_mean']:.5f} +/- {prior_m['kid_std']:.5f}"
                if "kid_mean" in prior_m
                else ""
            ),
            "Class agreement": "N/A",
            "Checkpoint / notes": f"{ckpt_path.name} (D=128, prior N(0,I))",
        },
        {
            "Experiment": "Unconditional VAE (Fitted N(mu, Sigma))",
            "FID": uncond_m.get("fid", ""),
            "KID": (
                f"{uncond_m['kid_mean']:.5f} +/- {uncond_m['kid_std']:.5f}"
                if "kid_mean" in uncond_m
                else ""
            ),
            "Class agreement": "N/A",
            "Checkpoint / notes": f"{ckpt_path.name} (TRAIN {cov_mode_100}, Cholesky)",
        },
        {
            "Experiment": "Class-conditional VAE",
            "FID": cond_m.get("fid", ""),
            "KID": (
                f"{cond_m['kid_mean']:.5f} +/- {cond_m['kid_std']:.5f}"
                if "kid_mean" in cond_m
                else ""
            ),
            "Class agreement": (
                f"{agreement_res['overall_agreement'] * 100.0:.2f}%"
                if agreement_res is not None
                else "Pending winning classifier"
            ),
            "Checkpoint / notes": f"{ckpt_path.name} (per-class {cond_method}, TRAIN only)",
        },
    ]
    with vae_table_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Experiment", "FID", "KID", "Class agreement", "Checkpoint / notes"]
        )
        writer.writeheader()
        writer.writerows(table_rows)

    copy_compact = {
        k: v
        for k, v in copy_res.items()
        if k not in ("nearest_train_indices", "nearest_train_rmse")
    }
    final_metrics: dict[str, Any] = {
        "fid_kid": fid_kid_summary,
        "copy_check": copy_compact,
        "classifier_agreement": (
            {
                "overall_agreement": agreement_res["overall_agreement"],
                "mean_target_confidence": agreement_res["mean_target_confidence"],
                "per_class_agreement": agreement_res["per_class_agreement"],
            }
            if agreement_res is not None
            else None
        ),
        "global_gaussian": global_gaussian.metadata(),
        "class_conditional_100pct": cond_100.metadata(),
        "class_conditional_10pct": cond_10.metadata(),
        "figures": {
            "prior_vs_fitted": str(prior_vs_fitted_fig),
            "class_conditional_grid": str(cond_grid_fig),
            "copy_check": str(copy_fig),
            "representative_failures": str(failures_fig),
        },
        "table_path": str(vae_table_path),
    }

    elapsed = time.perf_counter() - t0
    run_rec = create_run_record(
        experiment_name=str(cfg.get("experiment_name", "m2_vae_generation")),
        milestone="milestone_2",
        owner=str(cfg.get("owner", "member_4")),
        status="completed",
        seed=seed,
        config=cfg,
        training_time_sec=elapsed,
        peak_gpu_memory_mb=0.0,
        final_metrics=final_metrics,
        checkpoint_path=str(ckpt_path),
        checkpoint_sha256=generator.checkpoint_sha256,
        hardware=get_hardware_info(dev),
        notes=f"Evaluated M1 ConvVAE generation (N_eval={num_eval_samples}); git={git_commit}",
    )
    save_run_record(run_rec, runs_dir=runs_dir)
    return final_metrics


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Milestone 2 Unconditional & Class-Conditional VAE Generation (Member 4)."
    )
    parser.add_argument("--config", type=str, default="configs/milestone_2/generation.yaml")
    parser.add_argument("--vae-checkpoint", type=str, default=None)
    parser.add_argument("--classifier-checkpoint", type=str, default=None)
    parser.add_argument("--classifier-config", type=str, default=None)
    parser.add_argument("--num-fid-samples", type=int, default=None)
    parser.add_argument("--skip-fid-kid", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    cfg = load_yaml_config(args.config)
    out = run_vae_generation_study(
        cfg,
        vae_checkpoint_override=args.vae_checkpoint,
        classifier_checkpoint=args.classifier_checkpoint,
        classifier_config_path=args.classifier_config,
        num_fid_samples_override=args.num_fid_samples,
        skip_fid_kid=bool(args.skip_fid_kid),
        device_preference=args.device,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
