"""Milestone 2 VAE generation, archival export, and FID/KID evaluation CLI."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch

from src.common.experiment_logging import create_run_record, save_run_record
from src.common.metrics import evaluate_vae_on_loader
from src.common.utilities.config import load_yaml_config
from src.common.utilities.device import get_device
from src.common.utilities.paths import PathLike, resolve_path
from src.common.utilities.seed import set_global_seed
from src.milestone_1.data import create_dataloader, load_canonical_arrays, load_split_indices
from src.milestone_2.data.synthetic_dataset import save_synthetic_dataset
from src.milestone_2.generation.image_grids import (
    save_class_conditional_grid,
    save_image_grid,
)
from src.milestone_2.generation.metrics import (
    InceptionFeatureExtractor,
    compute_fid_kid_from_images,
)
from src.milestone_2.generation.model import (
    ClassConditionalLatentGaussian,
    VAEGeneratorWrapper,
)
from src.milestone_2.generation.train import fit_class_conditional_samplers_from_config


def run_vae_generation_pipeline(
    config: Mapping[str, Any],
    *,
    checkpoint_override: Optional[PathLike] = None,
    skip_fid_kid: bool = False,
    device_preference: Optional[str] = None,
    feature_extractor: Optional[InceptionFeatureExtractor] = None,
) -> dict[str, Any]:
    """Execute Milestone 2 VAE prior + class-conditional generation, exports, and FID/KID."""
    start_time = time.perf_counter()
    dev = get_device(device_preference)

    data_cfg = config.get("data", {})
    processed_dir = data_cfg.get("processed_dir", "data/processed")
    splits_dir = data_cfg.get("splits_dir", "data/splits")

    vae_cfg = config.get("selected_vae", {})
    exp_name = str(vae_cfg.get("experiment_name", "vae_latent_128"))
    ckpt_path = checkpoint_override or vae_cfg["checkpoint_path"]

    sampling_cfg = config.get("sampling", {})
    seed = int(sampling_cfg.get("seed", 42))
    prior_grid_count = int(sampling_cfg.get("prior_grid_count", 64))
    class_grid_per_class = int(sampling_cfg.get("class_grid_per_class", 8))
    fid_kid_num_samples = int(sampling_cfg.get("fid_kid_num_samples", 10000))
    batch_size = int(sampling_cfg.get("batch_size", 128))
    output_root = resolve_path(sampling_cfg.get("output_root", "data/processed/generated"))

    eval_cfg = config.get("evaluation", {})
    figures_dir = resolve_path(eval_cfg.get("figures_dir", "results/milestone_2/figures"))
    runs_dir = resolve_path(eval_cfg.get("runs_dir", "results/runs"))
    kid_num_subsets = int(eval_cfg.get("kid_num_subsets", 100))
    kid_subset_size = int(eval_cfg.get("kid_subset_size", 1000))

    set_global_seed(seed)
    images, labels = load_canonical_arrays(processed_dir)
    train_indices = load_split_indices(splits_dir, "train")
    real_train_images = images[train_indices]

    wrapper, payload = VAEGeneratorWrapper.from_vae_checkpoint(ckpt_path, device=dev)

    # 1. Fit / load class-conditional latent Gaussians (strictly TRAIN 100% and TRAIN 10%)
    fit_summaries = fit_class_conditional_samplers_from_config(
        config,
        checkpoint_override=ckpt_path,
        regimes=("train_100pct", "train_10pct"),
        device_preference=device_preference,
        images=images,
        labels=labels,
    )
    sampler_100 = ClassConditionalLatentGaussian.load(
        fit_summaries["train_100pct"]["saved_path"]
    )
    sampler_10 = ClassConditionalLatentGaussian.load(
        fit_summaries["train_10pct"]["saved_path"]
    )

    # 2. Save visual sample grids
    prior_grid_imgs, _ = wrapper.sample_prior(
        prior_grid_count, seed=seed, batch_size=batch_size, device=dev
    )
    prior_grid_path = save_image_grid(
        prior_grid_imgs,
        figures_dir / "m2_vae_prior_samples.png",
        nrow=8,
        title=f"M2 VAE Prior Samples ({exp_name}, D={wrapper.latent_dim}, N={prior_grid_count})",
    )

    cond_grid_imgs, cond_grid_labels = sampler_100.sample_images(
        wrapper,
        samples_per_class=class_grid_per_class,
        seed=seed,
        batch_size=batch_size,
        device=dev,
    )
    cond_grid_path = save_class_conditional_grid(
        cond_grid_imgs,
        cond_grid_labels,
        figures_dir / "m2_vae_conditional_samples.png",
        samples_per_class=class_grid_per_class,
        title=f"M2 VAE Class-Conditional Samples ({exp_name}, Regularized Latent Gaussian)",
    )

    # 3. Generate & export full synthetic archives (unconditional, 100%, and 10%-label safe)
    prior_eval_imgs, prior_eval_labels = wrapper.sample_prior(
        fid_kid_num_samples, seed=seed + 100, batch_size=batch_size, device=dev
    )
    prior_meta_path = save_synthetic_dataset(
        output_root / "vae_unconditional",
        prior_eval_imgs,
        prior_eval_labels,
        generator_name=f"{exp_name}_prior",
        checkpoint_id=Path(wrapper.checkpoint_path).name,
        checkpoint_sha256=wrapper.checkpoint_sha256,
        random_seed=seed + 100,
        conditional_method="standard_normal_prior",
        generation_config={"latent_dim": wrapper.latent_dim, "num_samples": fid_kid_num_samples},
        source_label_regime="unconditional",
    )

    cond_100_per_class = max(1200, int(fid_kid_num_samples // 10))
    cond_100_imgs, cond_100_labels = sampler_100.sample_images(
        wrapper,
        samples_per_class=cond_100_per_class,
        seed=seed + 200,
        batch_size=batch_size,
        device=dev,
    )
    cond_100_meta_path = save_synthetic_dataset(
        output_root / "vae_conditional_100pct",
        cond_100_imgs,
        cond_100_labels,
        generator_name=f"{exp_name}_class_gaussian",
        checkpoint_id=Path(wrapper.checkpoint_path).name,
        checkpoint_sha256=wrapper.checkpoint_sha256,
        random_seed=seed + 200,
        conditional_method="class_conditional_gaussian",
        generation_config={
            "latent_dim": wrapper.latent_dim,
            "samples_per_class": cond_100_per_class,
            "cov_reg_eps": sampler_100.cov_reg_eps,
        },
        source_label_regime="train_100pct",
    )

    cond_10_per_class = 120
    cond_10_imgs, cond_10_labels = sampler_10.sample_images(
        wrapper,
        samples_per_class=cond_10_per_class,
        seed=seed + 300,
        batch_size=batch_size,
        device=dev,
    )
    cond_10_meta_path = save_synthetic_dataset(
        output_root / "vae_conditional_10pct",
        cond_10_imgs,
        cond_10_labels,
        generator_name=f"{exp_name}_class_gaussian_10pct",
        checkpoint_id=Path(wrapper.checkpoint_path).name,
        checkpoint_sha256=wrapper.checkpoint_sha256,
        random_seed=seed + 300,
        conditional_method="class_conditional_gaussian",
        generation_config={
            "latent_dim": wrapper.latent_dim,
            "samples_per_class": cond_10_per_class,
            "cov_reg_eps": sampler_10.cov_reg_eps,
        },
        source_label_regime="train_10pct",
    )

    # 4. Compute VAL reconstruction MSE/pixel on [0, 1]
    val_loader = create_dataloader(
        split="val",
        batch_size=batch_size,
        images=images,
        labels=labels,
        splits_dir=splits_dir,
        shuffle=False,
    )
    val_metrics = evaluate_vae_on_loader(wrapper.model, val_loader, device=dev)  # type: ignore[arg-type]

    # 5. Compute FID & KID against TRAIN (11,226 images) using 10,000 generated samples each
    prior_fid_kid: dict[str, Any] = {}
    cond_fid_kid: dict[str, Any] = {}
    if not skip_fid_kid:
        extractor = feature_extractor or InceptionFeatureExtractor(device=dev)
        prior_fid_kid, real_feats = compute_fid_kid_from_images(
            real_train_images,
            prior_eval_imgs[:fid_kid_num_samples],
            batch_size=64,
            device=dev,
            feature_extractor=extractor,
            kid_num_subsets=kid_num_subsets,
            kid_subset_size=kid_subset_size,
            seed=seed,
        )
        # Take exactly fid_kid_num_samples balanced across classes for fair 10k FID/KID
        eval_per_class = fid_kid_num_samples // 10
        balanced_idx = np.concatenate(
            [np.where(cond_100_labels == c)[0][:eval_per_class] for c in range(10)]
        )
        cond_fid_kid, _ = compute_fid_kid_from_images(
            real_train_images,
            cond_100_imgs[balanced_idx],
            batch_size=64,
            device=dev,
            feature_extractor=extractor,
            real_features_cache=real_feats,
            kid_num_subsets=kid_num_subsets,
            kid_subset_size=kid_subset_size,
            seed=seed,
        )

    elapsed = time.perf_counter() - start_time
    final_metrics: dict[str, Any] = {
        "val_recon_mse_per_pixel": float(val_metrics["recon_mse_per_pixel"]),
        "val_neg_elbo_beta1": float(val_metrics["neg_elbo_beta1"]),
        "prior": prior_fid_kid,
        "class_conditional_100pct": cond_fid_kid,
        "classifier_agreement": None,
        "artifacts": {
            "prior_grid": str(prior_grid_path),
            "conditional_grid": str(cond_grid_path),
            "prior_archive_meta": str(prior_meta_path),
            "conditional_100pct_archive_meta": str(cond_100_meta_path),
            "conditional_10pct_archive_meta": str(cond_10_meta_path),
        },
        "latent_samplers": fit_summaries,
    }

    record = create_run_record(
        experiment_name="m2_vae_generation",
        milestone="milestone_2",
        owner="member_5",
        status="completed",
        seed=seed,
        config=dict(config),
        training_time_sec=elapsed,
        peak_gpu_memory_mb=(
            float(torch.cuda.max_memory_allocated(dev) / (1024**2)) if dev.type == "cuda" else 0.0
        ),
        final_metrics=final_metrics,
        checkpoint_path=wrapper.checkpoint_path,
        checkpoint_sha256=wrapper.checkpoint_sha256,
        notes=(
            "VAE prior and regularized class-conditional latent Gaussian generation evaluated "
            "against TRAIN split (11,226 images) using 10,000 samples."
        ),
    )
    record_path = save_run_record(record, runs_dir=runs_dir, filename="m2_vae_generation.json")
    final_metrics["run_record_path"] = str(record_path)
    return final_metrics


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate Milestone 2 VAE prior & class-conditional images and evaluate FID/KID."
    )
    parser.add_argument("--config", type=str, default="configs/milestone_2/generation.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--skip-fid-kid", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    cfg = load_yaml_config(args.config)
    result = run_vae_generation_pipeline(
        cfg,
        checkpoint_override=args.checkpoint,
        skip_fid_kid=args.skip_fid_kid,
        device_preference=args.device,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
