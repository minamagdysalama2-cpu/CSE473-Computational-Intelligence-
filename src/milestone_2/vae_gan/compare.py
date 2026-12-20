"""Milestone 2 Step 4 comparison: discard discriminator, compare AE vs AE+Disc (VAE-GAN)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch

from src.common.checkpointing import load_checkpoint
from src.common.utilities import ensure_dir, get_device, load_yaml_config, resolve_path, set_global_seed
from src.milestone_1.data import load_canonical_arrays, load_split_indices
from src.milestone_1.evaluation.image_grids import (
    save_class_conditional_grid,
    save_image_grid,
    save_prior_sample_grid,
    save_reconstruction_grid,
)
from src.milestone_1.vae.evaluate import load_vae_from_checkpoint
from src.milestone_2.advanced_classifiers.models import build_advanced_classifier
from src.milestone_2.generation.metrics import (
    InceptionFeatureExtractor,
    compute_fid_kid_from_images,
    evaluate_classifier_agreement,
    run_copy_check,
)
from src.milestone_2.generation.sampler import (
    ClassConditionalLatentGaussian,
    DecoderGenerator,
    FittedLatentGaussian,
    encode_split_latent_means,
)
from src.milestone_2.synthetic_augmentation.dataset import save_synthetic_bundle
from src.milestone_2.vae_gan.model import load_vaegan_from_checkpoint


@torch.no_grad()
def compare_vae_and_vaegan(
    *,
    vae_checkpoint: str | Path,
    vaegan_checkpoint: str | Path,
    manifest_path: str | Path = "results/milestone_1/val_comparison_manifest.json",
    classifier_checkpoint: Optional[str | Path] = None,
    processed_dir: str | Path = "data/processed",
    splits_dir: str | Path = "data/splits",
    figures_dir: str | Path = "results/milestone_2/figures",
    tables_dir: str | Path = "results/milestone_2/tables",
    output_root: str | Path = "data/processed/generated",
    num_fid_samples: int = 5000,
    seed: int = 42,
    skip_fid_kid: bool = False,
    device_preference: Optional[str] = None,
    feature_extractor: Optional[InceptionFeatureExtractor] = None,
) -> dict[str, Any]:
    """Compare M1 VAE and M2 VAE-GAN (with discriminator discarded) on identical VAL inputs."""
    set_global_seed(seed)
    dev = get_device(device_preference)
    images, labels = load_canonical_arrays(processed_dir)
    train_idx = load_split_indices(splits_dir, "train")
    real_train = images[train_idx]

    m1_vae, _ = load_vae_from_checkpoint(vae_checkpoint, device=dev)
    vaegan_vae, _ = load_vaegan_from_checkpoint(
        vaegan_checkpoint, device=dev, discard_discriminator=True
    )

    m1_gen = DecoderGenerator(m1_vae, latent_dim=m1_vae.latent_dim, checkpoint_path=str(vae_checkpoint))
    vg_gen = DecoderGenerator(
        vaegan_vae, latent_dim=vaegan_vae.latent_dim, checkpoint_path=str(vaegan_checkpoint)
    )

    # 1. Identical VAL reconstructions from val_comparison_manifest.json.
    manifest = json.loads(resolve_path(manifest_path).read_text(encoding="utf-8"))
    val_examples = manifest["val_reconstruction_examples"]
    val_indices = np.asarray([int(item["canonical_index"]) for item in val_examples], dtype=np.int64)
    val_titles = [str(item["class_name"]) for item in val_examples]
    orig_nchw = (
        torch.from_numpy(np.ascontiguousarray(images[val_indices]))
        .permute(0, 3, 1, 2)
        .float()
        .to(dev)
        / 255.0
    )
    m1_recon, _, _ = m1_vae(orig_nchw)
    vg_recon, _, _ = vaegan_vae(orig_nchw)

    fig_dir = resolve_path(figures_dir)
    recon_grid_path = save_reconstruction_grid(
        orig_nchw,
        m1_recon,
        fig_dir / "m2_vae_vs_vaegan_reconstructions.png",
        extra_reconstructions=vg_recon,
        row_labels=("Original (VAL)", "M1 VAE Recon", "M2 VAE-GAN Recon"),
        column_labels=val_titles,
        title="Identical VAL Reconstructions: M1 VAE vs. M2 VAE-GAN",
        layout="nchw",
    )

    # 2. VAE-GAN prior (64), fitted Gaussian, and class-conditional generation + bundles.
    mu_train_100, y_train_100 = encode_split_latent_means(
        vaegan_vae, "train", processed_dir=processed_dir, splits_dir=splits_dir, images=images, labels=labels, device=dev
    )
    vg_uncond = FittedLatentGaussian.fit(mu_train_100, cov_mode="full", shrinkage=0.05)
    vg_cond_100 = ClassConditionalLatentGaussian.fit(
        mu_train_100, y_train_100, cov_mode="shrinkage", shrinkage=0.05, source_label_regime="train_100pct"
    )
    mu_train_10, y_train_10 = encode_split_latent_means(
        vaegan_vae, "train_10pct", processed_dir=processed_dir, splits_dir=splits_dir, images=images, labels=labels, device=dev
    )
    vg_cond_10 = ClassConditionalLatentGaussian.fit(
        mu_train_10, y_train_10, cov_mode="shrinkage", shrinkage=0.1, source_label_regime="train_10pct"
    )

    vg_prior_64, _ = vg_gen.sample_prior(64, seed=seed, device=dev)
    save_prior_sample_grid(
        vg_prior_64,
        fig_dir / "m2_vaegan_prior_64.png",
        nrow=8,
        title="M2 VAE-GAN (D Discarded) — 64 Prior N(0, I) Samples",
        layout="nhwc",
    )
    vg_cond_80, vg_cond_80_y = vg_cond_100.sample_balanced(vg_gen, samples_per_class=8, seed=seed + 1, device=dev)
    save_class_conditional_grid(
        vg_cond_80,
        vg_cond_80_y,
        fig_dir / "m2_vaegan_conditional_grid.png",
        samples_per_class=8,
        title="M2 VAE-GAN — Class-Conditional Gaussian Samples",
        layout="nhwc",
    )

    per_cls = max(1, int(num_fid_samples) // 10)
    m1_cond_bulk, m1_cond_y = ClassConditionalLatentGaussian.fit(
        *encode_split_latent_means(
            m1_vae, "train", processed_dir=processed_dir, splits_dir=splits_dir, images=images, labels=labels, device=dev
        ),
        cov_mode="shrinkage",
        shrinkage=0.05,
        source_label_regime="train_100pct",
    ).sample_balanced(m1_gen, samples_per_class=per_cls, seed=seed + 10, device=dev)

    vg_cond_bulk, vg_cond_y = vg_cond_100.sample_balanced(vg_gen, samples_per_class=per_cls, seed=seed + 10, device=dev)
    vg_prior_bulk, _ = vg_gen.sample_prior(int(num_fid_samples), seed=seed + 11, device=dev)

    out_dir = resolve_path(output_root)
    save_synthetic_bundle(
        out_dir / "m2_vaegan_conditional_100pct",
        vg_cond_bulk,
        vg_cond_y,
        {
            "generator_name": "m2_vaegan_cond_gaussian",
            "checkpoint_id": "m2_vae_gan_best",
            "checkpoint_sha256": vg_gen.checkpoint_sha256,
            "conditional_method": "per_class_regularized_gaussian",
            "random_seed": seed + 10,
            "num_samples": int(len(vg_cond_bulk)),
            "class_counts": {str(c): int((vg_cond_y == c).sum()) for c in range(10)},
            "source_label_regime": "train_100pct",
            "generation_config": {"cov_mode": "shrinkage"},
        },
    )

    vg_10_bulk, vg_10_y = vg_cond_10.sample_balanced(
        vg_gen, samples_per_class=max(120, per_cls // 4), seed=seed + 20, device=dev
    )
    save_synthetic_bundle(
        out_dir / "m2_vaegan_conditional_10pct",
        vg_10_bulk,
        vg_10_y,
        {
            "generator_name": "m2_vaegan_cond_gaussian_10pct",
            "checkpoint_id": "m2_vae_gan_best",
            "checkpoint_sha256": vg_gen.checkpoint_sha256,
            "conditional_method": "per_class_regularized_gaussian",
            "random_seed": seed + 20,
            "num_samples": int(len(vg_10_bulk)),
            "class_counts": {str(c): int((vg_10_y == c).sum()) for c in range(10)},
            "source_label_regime": "train_10pct",
            "generation_config": {"cov_mode": "shrinkage"},
        },
    )

    # 3. Quantitative metrics (MSE on manifest VAL + Copy Check + optional FID/KID + Classifier Agreement).
    m1_val_mse = float(torch.mean((m1_recon - orig_nchw) ** 2).item())
    vg_val_mse = float(torch.mean((vg_recon - orig_nchw) ** 2).item())
    vg_copy = run_copy_check(vg_cond_bulk[:256], real_train)

    summary_rows: list[dict[str, Any]] = [
        {"model": "m1_vae_cond", "val_manifest_mse": round(m1_val_mse, 6)},
        {
            "model": "m2_vaegan_cond",
            "val_manifest_mse": round(vg_val_mse, 6),
            "copy_mean_nn_rmse": vg_copy["mean_nn_rmse"],
            "copy_min_nn_rmse": vg_copy["min_nn_rmse"],
        },
    ]

    if not skip_fid_kid:
        extractor = feature_extractor or InceptionFeatureExtractor(device=dev)
        m1_fid = compute_fid_kid_from_images(real_train, m1_cond_bulk, feature_extractor=extractor, device=dev)
        vg_fid = compute_fid_kid_from_images(real_train, vg_cond_bulk, feature_extractor=extractor, device=dev)
        vg_prior_fid = compute_fid_kid_from_images(real_train, vg_prior_bulk, feature_extractor=extractor, device=dev)
        summary_rows[0].update({"fid": m1_fid["fid"], "kid_mean": m1_fid["kid_mean"]})
        summary_rows[1].update(
            {
                "fid": vg_fid["fid"],
                "kid_mean": vg_fid["kid_mean"],
                "prior_fid": vg_prior_fid["fid"],
            }
        )

    if classifier_checkpoint is not None:
        clf_payload = load_checkpoint(classifier_checkpoint, map_location=dev)
        clf_cfg = clf_payload.get("config", {}).get("model_config") or clf_payload.get("extra", {}).get("model_config")
        clf = build_advanced_classifier(clf_cfg).to(dev)
        clf.load_state_dict(clf_payload["model_state_dict"])
        summary_rows[0]["classifier_agreement"] = evaluate_classifier_agreement(
            clf, m1_cond_bulk, m1_cond_y, device=dev
        )["overall_agreement"]
        summary_rows[1]["classifier_agreement"] = evaluate_classifier_agreement(
            clf, vg_cond_bulk, vg_cond_y, device=dev
        )["overall_agreement"]

    tbl_path = resolve_path(tables_dir) / "table_2_3_generation_comparison.csv"
    ensure_dir(tbl_path.parent)
    keys = list(dict.fromkeys(k for r in summary_rows for k in r.keys()))
    with tbl_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(summary_rows)

    return {
        "reconstructions_figure": str(recon_grid_path),
        "table_path": str(tbl_path),
        "rows": summary_rows,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Compare M1 VAE vs M2 VAE-GAN (Step 4).")
    parser.add_argument("--vae-checkpoint", type=str, required=True)
    parser.add_argument("--vaegan-checkpoint", type=str, required=True)
    parser.add_argument("--classifier-checkpoint", type=str, default=None)
    parser.add_argument("--num-fid-samples", type=int, default=5000)
    parser.add_argument("--skip-fid-kid", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    res = compare_vae_and_vaegan(
        vae_checkpoint=args.vae_checkpoint,
        vaegan_checkpoint=args.vaegan_checkpoint,
        classifier_checkpoint=args.classifier_checkpoint,
        num_fid_samples=args.num_fid_samples,
        skip_fid_kid=bool(args.skip_fid_kid),
        device_preference=args.device,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
