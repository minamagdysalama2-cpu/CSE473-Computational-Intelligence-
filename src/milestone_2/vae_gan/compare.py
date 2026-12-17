"""Direct Milestone 1 VAE vs. Milestone 2 VAE-GAN comparison & linear-probe evaluation.

Covers every requirement of Member 4 Guide Sections 1, 4, 6 and Slides 34, 39, 40:
1. Discard discriminator at evaluation time (`discard_discriminator=True`).
2. Reconstruct identical fixed `VAL` images from `results/milestone_1/val_comparison_manifest.json`
   and compute full-`VAL` per-pixel MSE in `[0, 1]`, summed MSE, KL, and active units.
3. Decode identical cross-class `VAL` interpolation pairs from `val_comparison_manifest.json`.
4. Perform the required frozen-encoder **linear-probe comparison** (`ConvVAE` vs `VAE-GAN`).
5. Refit unconditional & class-conditional Gaussians (`100%` and strict `10%` regimes) on `VAE-GAN`
   encoder codes, run Copy Check, Representative Failures, FID, KID, and Classifier Agreement.
6. Export the exact Section 4 **Generation and VAE-GAN results table** (`.csv` and `.md`).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.common.checkpointing import load_checkpoint
from src.common.metrics import evaluate_classifier_on_loader, evaluate_vae_on_loader
from src.common.utilities import (
    compute_sha256,
    ensure_dir,
    get_device,
    load_yaml_config,
    resolve_path,
    set_global_seed,
)
from src.milestone_1.classification.models import LinearProbe
from src.milestone_1.classification.train import (
    build_classifier_optimizer,
    build_classifier_scheduler,
    train_classifier,
)
from src.milestone_1.data import create_dataloader, load_canonical_arrays, load_split_indices
from src.milestone_1.evaluation.image_grids import (
    save_class_conditional_grid,
    save_prior_sample_grid,
    save_reconstruction_grid,
    to_display_uint8_nhwc,
)
from src.milestone_1.vae.evaluate import load_vae_from_checkpoint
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
from src.milestone_2.vae_gan.model import load_vaegan_from_checkpoint


@torch.no_grad()
def _encode_any_split_means(
    encoder_model: nn.Module,
    split: str,
    *,
    images: np.ndarray,
    labels: np.ndarray,
    splits_dir: Path,
    batch_size: int = 128,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode deterministic posterior means `mu` on `train`, `val`, or `test` strictly for linear-probe evaluation."""
    encoder_model.eval()
    loader = create_dataloader(
        split=split,
        batch_size=batch_size,
        images=images,
        labels=labels,
        splits_dir=splits_dir,
        shuffle=False,
    )
    mus: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for bx, by in loader:
        mu, _ = encoder_model.encode(bx.to(device, non_blocking=True))
        mus.append(mu.detach().float().cpu().numpy())
        ys.append(by.detach().cpu().numpy().astype(np.int64, copy=False))
    return np.concatenate(mus, axis=0), np.concatenate(ys, axis=0)


def run_linear_probe_comparison(
    m1_vae: nn.Module,
    m2_vaegan_vae: nn.Module,
    *,
    processed_dir: str | Path = "data/processed",
    splits_dir: str | Path = "data/splits",
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    checkpoint_dir: str | Path = "checkpoints/milestone_2/linear_probes",
    runs_dir: str | Path = "results/runs",
    tables_dir: str | Path = "results/milestone_2/tables",
    max_steps: int = 2000,
    eval_every_steps: int = 100,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    evaluate_test: bool = True,
    register_checkpoints: bool = True,
    device: Optional[torch.device] = None,
) -> dict[str, Any]:
    """Compare frozen `ConvVAE` vs frozen `VAE-GAN` encoder representations via identical Linear Probes."""
    dev = device or get_device()
    proc_path = resolve_path(processed_dir)
    spl_path = resolve_path(splits_dir)
    if images is None or labels is None:
        images, labels = load_canonical_arrays(proc_path)

    rows: list[dict[str, Any]] = []
    for tag, enc_model, exp_name in (
        ("M1 ConvVAE (Frozen Encoder)", m1_vae, "m2_linear_probe_m1_vae"),
        ("M2 VAE-GAN (Frozen Encoder)", m2_vaegan_vae, "m2_linear_probe_m2_vaegan"),
    ):
        set_global_seed(seed)
        mu_tr, y_tr = _encode_any_split_means(
            enc_model, "train", images=images, labels=labels, splits_dir=spl_path, batch_size=batch_size, device=dev
        )
        mu_val, y_val = _encode_any_split_means(
            enc_model, "val", images=images, labels=labels, splits_dir=spl_path, batch_size=batch_size, device=dev
        )

        gen = torch.Generator().manual_seed(seed)
        tr_ds = TensorDataset(torch.from_numpy(mu_tr), torch.from_numpy(y_tr))
        val_ds = TensorDataset(torch.from_numpy(mu_val), torch.from_numpy(y_val))
        tr_loader = DataLoader(tr_ds, batch_size=min(batch_size, len(tr_ds)), shuffle=True, generator=gen)
        val_loader = DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False)

        latent_dim = int(mu_tr.shape[1])
        probe = LinearProbe(latent_dim=latent_dim).to(dev)
        cfg = {
            "experiment_name": exp_name,
            "milestone": "milestone_2",
            "owner": "member_4",
            "seed": seed,
            "optimizer": "adamw",
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "scheduler": "cosine",
            "min_lr": 1e-5,
            "checkpoint_dir": str(resolve_path(checkpoint_dir)),
            "runs_dir": str(resolve_path(runs_dir)),
        }
        opt = build_classifier_optimizer(probe, cfg)
        sched = build_classifier_scheduler(opt, cfg, max_steps=max_steps)

        rec = train_classifier(
            model=probe,
            train_loader=tr_loader,
            val_loader=val_loader,
            optimizer=opt,
            max_steps=max_steps,
            config=cfg,
            scheduler=sched,
            eval_every_steps=min(eval_every_steps, max_steps),
            early_stopping_patience=8,
            use_amp=False,
            device=dev,
            register_checkpoints=register_checkpoints,
        )

        row: dict[str, Any] = {
            "encoder": tag,
            "latent_dim": latent_dim,
            "val_top1_accuracy": rec["final_metrics"]["val_top1_accuracy"],
            "val_macro_f1": rec["final_metrics"]["val_macro_f1"],
        }

        if evaluate_test and rec.get("checkpoint_path"):
            mu_te, y_te = _encode_any_split_means(
                enc_model, "test", images=images, labels=labels, splits_dir=spl_path, batch_size=batch_size, device=dev
            )
            te_ds = TensorDataset(torch.from_numpy(mu_te), torch.from_numpy(y_te))
            te_loader = DataLoader(te_ds, batch_size=min(batch_size, len(te_ds)), shuffle=False)
            best_payload = load_checkpoint(rec["checkpoint_path"], map_location=dev)
            best_probe = LinearProbe(latent_dim=latent_dim).to(dev)
            best_probe.load_state_dict(best_payload["model_state_dict"])
            te_metrics = evaluate_classifier_on_loader(best_probe, te_loader, device=dev)
            row["test_top1_accuracy"] = te_metrics["top1_accuracy"]
            row["test_macro_f1"] = te_metrics["macro_f1"]

        rows.append(row)

    tbl_dir = resolve_path(tables_dir)
    ensure_dir(tbl_dir)
    csv_path = tbl_dir / "table_2_4_linear_probe_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return {"rows": rows, "table_path": str(csv_path)}


@torch.no_grad()
def save_manifest_interpolation_comparison(
    m1_vae: nn.Module,
    m2_vaegan_vae: nn.Module,
    *,
    images: np.ndarray,
    manifest: Mapping[str, Any],
    output_path: str | Path,
    num_steps: int = 8,
    device: torch.device,
) -> Path:
    """Plot identical cross-class VAL latent interpolations for M1 ConvVAE vs M2 VAE-GAN."""
    pairs = list(manifest.get("cross_class_interpolation_pairs", []))
    if not pairs:
        raise ValueError("Manifest contains no 'cross_class_interpolation_pairs'.")

    alphas = torch.linspace(0.0, 1.0, steps=int(num_steps), device=device)
    n_pairs = len(pairs)
    n_cols = int(num_steps) + 2  # Start real image | num_steps decoded | End real image

    fig, axes = plt.subplots(
        2 * n_pairs,
        n_cols,
        figsize=(1.45 * n_cols + 2.2, 1.42 * (2 * n_pairs) + 0.7),
        squeeze=False,
    )

    for p_idx, pair in enumerate(pairs):
        idx_a = int(pair["index_a"])
        idx_b = int(pair["index_b"])
        cls_a = str(pair.get("class_a", pair.get("label_a", "A")))
        cls_b = str(pair.get("class_b", pair.get("label_b", "B")))

        xa = torch.from_numpy(np.ascontiguousarray(images[idx_a])).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
        xb = torch.from_numpy(np.ascontiguousarray(images[idx_b])).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0

        for m_offset, (m_label, model) in enumerate((("M1 VAE", m1_vae), ("M2 VAE-GAN", m2_vaegan_vae))):
            row = 2 * p_idx + m_offset
            mu_a, _ = model.encode(xa)
            mu_b, _ = model.encode(xb)
            z_interp = torch.stack([(1.0 - a) * mu_a[0] + a * mu_b[0] for a in alphas], dim=0)
            decoded = to_display_uint8_nhwc(model.decode(z_interp).clamp(0.0, 1.0), layout="nchw", value_range="unit")

            axes[row, 0].imshow(images[idx_a])
            if row == 0:
                axes[row, 0].set_title("VAL Start", fontsize=8, fontweight="bold")
            for s_idx in range(int(num_steps)):
                axes[row, s_idx + 1].imshow(decoded[s_idx])
                if row == 0:
                    axes[row, s_idx + 1].set_title(f"α={float(alphas[s_idx]):.2f}", fontsize=7.5)
            axes[row, -1].imshow(images[idx_b])
            if row == 0:
                axes[row, -1].set_title("VAL End", fontsize=8, fontweight="bold")

            axes[row, 0].set_ylabel(
                f"{m_label}\n{cls_a[:11]}→{cls_b[:11]}",
                rotation=0,
                ha="right",
                va="center",
                fontsize=8,
                fontweight="bold",
                labelpad=10,
            )
            for col in range(n_cols):
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])
                for sp in axes[row, col].spines.values():
                    sp.set_visible(False)

    fig.suptitle(
        "Same Fixed VAL Cross-Class Latent Interpolations: M1 ConvVAE vs. M2 VAE-GAN",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0.13, 0.0, 1.0, 0.975))
    out = resolve_path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def compare_vae_and_vaegan(
    *,
    vae_checkpoint: str | Path,
    vaegan_checkpoint: str | Path,
    manifest_path: str | Path = "results/milestone_1/val_comparison_manifest.json",
    classifier_checkpoint: Optional[str | Path] = None,
    classifier_config_path: Optional[str | Path] = None,
    processed_dir: str | Path = "data/processed",
    splits_dir: str | Path = "data/splits",
    figures_dir: str | Path = "results/milestone_2/figures",
    tables_dir: str | Path = "results/milestone_2/tables",
    generated_dir: str | Path = "data/processed/generated",
    runs_dir: str | Path = "results/runs",
    num_eval_samples: int = 5000,
    cov_mode_100pct: str = "ledoit_wolf",
    cov_mode_10pct: str = "ledoit_wolf",
    linear_probe_steps: int = 2000,
    evaluate_linear_probe_test: bool = True,
    skip_fid_kid: bool = False,
    register_checkpoints: bool = True,
    seed: int = 42,
    device_preference: Optional[str] = None,
    feature_extractor: Optional[Callable[..., np.ndarray] | InceptionPool3Extractor] = None,
) -> dict[str, Any]:
    """Execute full side-by-side M1 VAE vs M2 VAE-GAN evaluation & export Section 4 results table."""
    set_global_seed(seed)
    dev = get_device(device_preference)
    proc_path = resolve_path(processed_dir)
    spl_path = resolve_path(splits_dir)
    fig_dir = resolve_path(figures_dir)
    tbl_dir = resolve_path(tables_dir)
    gen_root = resolve_path(generated_dir)
    vae_ckpt_path = resolve_path(vae_checkpoint)
    vg_ckpt_path = resolve_path(vaegan_checkpoint)

    images, labels = load_canonical_arrays(proc_path)
    train_idx = load_split_indices(spl_path, "train")
    val_idx = load_split_indices(spl_path, "val")
    real_train = images[train_idx]
    real_val = images[val_idx]

    m1_vae, _ = load_vae_from_checkpoint(vae_ckpt_path, device=dev)
    vg_vae, _ = load_vaegan_from_checkpoint(vg_ckpt_path, device=dev, discard_discriminator=True)

    m1_gen = LatentDecoderGenerator(
        m1_vae,
        latent_dim=m1_vae.latent_dim,
        checkpoint_path=str(vae_ckpt_path),
        checkpoint_sha256=compute_sha256(vae_ckpt_path),
    )
    vg_gen = LatentDecoderGenerator(
        vg_vae,
        latent_dim=vg_vae.latent_dim,
        checkpoint_path=str(vg_ckpt_path),
        checkpoint_sha256=compute_sha256(vg_ckpt_path),
    )

    # 1. Full VAL reconstruction metrics (per-pixel MSE in [0, 1], summed MSE, KL, AU).
    val_loader = create_dataloader(
        "val", batch_size=128, images=images, labels=labels, splits_dir=spl_path, shuffle=False
    )
    m1_val_metrics = evaluate_vae_on_loader(m1_vae, val_loader, device=dev)
    vg_val_metrics = evaluate_vae_on_loader(vg_vae, val_loader, device=dev)

    # 2. Fixed VAL reconstructions & cross-class interpolations from val_comparison_manifest.json.
    manifest = json.loads(resolve_path(manifest_path).read_text(encoding="utf-8"))
    val_examples = manifest["val_reconstruction_examples"]
    ex_indices = np.asarray([int(item["canonical_index"]) for item in val_examples], dtype=np.int64)
    ex_titles = [str(item["class_name"]) for item in val_examples]
    with torch.no_grad():
        orig_nchw = (
            torch.from_numpy(np.ascontiguousarray(images[ex_indices]))
            .permute(0, 3, 1, 2)
            .float()
            .to(dev)
            / 255.0
        )
        m1_rec_ex = m1_vae.decode(m1_vae.encode(orig_nchw)[0]).clamp(0.0, 1.0)
        vg_rec_ex = vg_vae.decode(vg_vae.encode(orig_nchw)[0]).clamp(0.0, 1.0)

    recon_fig = save_reconstruction_grid(
        orig_nchw,
        m1_rec_ex,
        fig_dir / "m2_vae_vs_vaegan_reconstructions.png",
        extra_reconstructions=vg_rec_ex,
        row_labels=("Original (VAL)", "M1 ConvVAE", "M2 VAE-GAN"),
        column_labels=ex_titles,
        title="Same Fixed VAL Reconstructions: M1 ConvVAE vs. M2 VAE-GAN (Discriminator Discarded)",
        layout="nchw",
    )
    interp_fig = save_manifest_interpolation_comparison(
        m1_vae,
        vg_vae,
        images=images,
        manifest=manifest,
        output_path=fig_dir / "m2_vae_vs_vaegan_interpolations.png",
        device=dev,
    )

    # 3. Required Linear-Probe Comparison (Frozen M1 VAE vs Frozen M2 VAE-GAN).
    probe_comp = run_linear_probe_comparison(
        m1_vae,
        vg_vae,
        processed_dir=proc_path,
        splits_dir=spl_path,
        images=images,
        labels=labels,
        runs_dir=runs_dir,
        tables_dir=tbl_dir,
        max_steps=linear_probe_steps,
        seed=seed,
        evaluate_test=evaluate_linear_probe_test,
        register_checkpoints=register_checkpoints,
        device=dev,
    )
    m1_probe_row, vg_probe_row = probe_comp["rows"][0], probe_comp["rows"][1]

    # 4. Fit Gaussians strictly on TRAIN (100%) and TRAIN_10PCT (10%) for both encoders.
    m1_mu_100, _, m1_y_100 = encode_train_latent_codes(
        m1_vae, "train", processed_dir=proc_path, splits_dir=spl_path, images=images, labels=labels, device=dev
    )
    vg_mu_100, _, vg_y_100 = encode_train_latent_codes(
        vg_vae, "train", processed_dir=proc_path, splits_dir=spl_path, images=images, labels=labels, device=dev
    )
    vg_mu_10, _, vg_y_10 = encode_train_latent_codes(
        vg_vae, "train_10pct", processed_dir=proc_path, splits_dir=spl_path, images=images, labels=labels, device=dev
    )

    m1_global = FittedLatentGaussian.fit(m1_mu_100, cov_mode=cov_mode_100pct)  # type: ignore[arg-type]
    m1_cond = ClassConditionalLatentDistribution.fit(
        m1_mu_100, m1_y_100, source_label_regime="train_100pct", cov_mode=cov_mode_100pct  # type: ignore[arg-type]
    )

    vg_global = FittedLatentGaussian.fit(vg_mu_100, cov_mode=cov_mode_100pct)  # type: ignore[arg-type]
    vg_cond_100 = ClassConditionalLatentDistribution.fit(
        vg_mu_100, vg_y_100, source_label_regime="train_100pct", cov_mode=cov_mode_100pct  # type: ignore[arg-type]
    )
    vg_cond_10 = ClassConditionalLatentDistribution.fit(
        vg_mu_10, vg_y_10, source_label_regime="train_10pct", cov_mode=cov_mode_10pct, shrinkage=0.10  # type: ignore[arg-type]
    )

    # Save VAE-GAN visual grids
    vg_prior_64, _ = vg_gen.sample_prior_n01(64, seed=seed, device=dev)
    vg_fitted_64, _ = vg_global.sample_images(vg_gen, 64, seed=seed + 1, device=dev)
    save_prior_sample_grid(
        vg_prior_64,
        fig_dir / "m2_vaegan_prior_n01_64.png",
        nrow=8,
        title="M2 VAE-GAN (D Discarded) — 64 Prior Samples z ~ N(0, I)",
        layout="nhwc",
    )
    vg_uncond_fig = save_prior_vs_fitted_grid(
        vg_prior_64,
        vg_fitted_64,
        fig_dir / "m2_vaegan_prior_vs_fitted_64.png",
        suptitle="M2 VAE-GAN Unconditional Generation: Prior N(0, I) vs. Refitted TRAIN Gaussian N(μ, Σ)",
    )
    vg_grid_80, vg_grid_80_y, _ = vg_cond_100.sample_balanced(
        vg_gen, samples_per_class=8, seed=seed + 2, device=dev
    )
    vg_cond_fig = save_class_conditional_grid(
        vg_grid_80,
        vg_grid_80_y,
        fig_dir / "m2_vaegan_class_conditional_grid.png",
        samples_per_class=8,
        title="M2 VAE-GAN — Class-Conditional Samples (Refitted TRAIN Gaussians)",
        layout="nhwc",
    )

    # 5. Bulk evaluation sets for all 4 Section 4 table rows + VAE-GAN synthetic pools.
    per_cls = max(1, int(num_eval_samples) // 10)
    per_cls_bundle_100 = max(per_cls, int(np.ceil(len(real_train) / 10.0)))
    per_cls_bundle_10 = max(1, int(np.ceil(len(vg_mu_10) / 10.0)))
    n_total = per_cls * 10
    m1_uncond_imgs, _ = m1_global.sample_images(m1_gen, n_total, seed=seed + 10, device=dev)
    m1_cond_imgs, m1_cond_y, _ = m1_cond.sample_balanced(m1_gen, samples_per_class=per_cls, seed=seed + 11, device=dev)
    vg_uncond_imgs, _ = vg_global.sample_images(vg_gen, n_total, seed=seed + 12, device=dev)
    vg_bundle_100_imgs, vg_bundle_100_y, vg_bundle_100_z = vg_cond_100.sample_balanced(
        vg_gen, samples_per_class=per_cls_bundle_100, seed=seed + 13, device=dev
    )
    eval_idx = np.concatenate([np.flatnonzero(vg_bundle_100_y == c)[:per_cls] for c in range(10)])
    vg_cond_imgs = vg_bundle_100_imgs[eval_idx]
    vg_cond_y = vg_bundle_100_y[eval_idx]
    vg_cond_z = vg_bundle_100_z[eval_idx]

    vg_cond_10_imgs, vg_cond_10_y, _ = vg_cond_10.sample_balanced(
        vg_gen, samples_per_class=per_cls_bundle_10, seed=seed + 14, device=dev
    )

    git_commit = get_current_git_commit()
    save_synthetic_bundle(
        gen_root / "m2_vaegan_conditional_100pct",
        vg_bundle_100_imgs,
        vg_bundle_100_y,
        {
            "dataset_id": "m2_vaegan_conditional_100pct",
            "generator_name": "m2_vae_gan_class_conditional",
            "checkpoint_id": str(vg_ckpt_path),
            "checkpoint_sha256": vg_gen.checkpoint_sha256,
            "git_commit": git_commit,
            "conditional_method": f"gaussian_{cov_mode_100pct}",
            "random_seed": seed + 13,
            "num_samples": int(len(vg_bundle_100_imgs)),
            "class_counts": {str(c): int((vg_bundle_100_y == c).sum()) for c in range(10)},
            "source_label_regime": "train_100pct",
            "generation_config": vg_cond_100.metadata(),
        },
    )
    save_synthetic_bundle(
        gen_root / "m2_vaegan_conditional_10pct",
        vg_cond_10_imgs,
        vg_cond_10_y,
        {
            "dataset_id": "m2_vaegan_conditional_10pct",
            "generator_name": "m2_vae_gan_class_conditional_10pct",
            "checkpoint_id": str(vg_ckpt_path),
            "checkpoint_sha256": vg_gen.checkpoint_sha256,
            "git_commit": git_commit,
            "conditional_method": f"gaussian_{cov_mode_10pct}",
            "random_seed": seed + 14,
            "num_samples": int(len(vg_cond_10_imgs)),
            "class_counts": {str(c): int((vg_cond_10_y == c).sum()) for c in range(10)},
            "source_label_regime": "train_10pct",
            "generation_config": vg_cond_10.metadata(),
        },
    )

    # Copy check & representative failures for VAE-GAN
    vg_copy = run_copy_check(vg_cond_imgs, real_train, val_images=real_val, max_queries=256)
    vg_copy_fig = save_copy_check_figure(
        vg_cond_imgs[: vg_copy["num_checked"]],
        real_train,
        vg_copy,
        fig_dir / "m2_vaegan_copy_check.png",
        num_pairs=8,
        title="M2 VAE-GAN Copy Check: Generated Samples vs. Nearest TRAIN Neighbours",
    )

    m1_agree: Optional[Dict[str, Any]] = None
    vg_agree: Optional[Dict[str, Any]] = None
    if classifier_checkpoint and resolve_path(classifier_checkpoint).is_file():
        clf_model, _ = load_trained_handoff_classifier(
            classifier_checkpoint, config_path=classifier_config_path, device=dev
        )
        m1_agree = evaluate_classifier_agreement(clf_model, m1_cond_imgs, m1_cond_y, device=dev)
        vg_agree = evaluate_classifier_agreement(clf_model, vg_cond_imgs, vg_cond_y, device=dev)

    vg_fail_fig = save_representative_failures_grid(
        vg_cond_imgs,
        vg_cond_y,
        fig_dir / "m2_vaegan_representative_failures.png",
        agreement_result=vg_agree,
        latents=vg_cond_z,
        num_examples=8,
        title="M2 VAE-GAN — Representative Failure & Off-Class Samples",
    )

    # 6. FID and KID across all 4 required experiments in Section 4 Table.
    fid_kid_map: Dict[str, Dict[str, Any]] = {}
    if not skip_fid_kid:
        extractor = feature_extractor or InceptionPool3Extractor(device=dev)
        if hasattr(extractor, "extract_images"):
            real_feats = extractor.extract_images(real_train, batch_size=64, device=dev)
        else:
            real_feats = extractor(real_train)

        for key, arr, s_off in (
            ("uncond_vae", m1_uncond_imgs, 0),
            ("cond_vae", m1_cond_imgs, 1),
            ("uncond_vaegan", vg_uncond_imgs, 2),
            ("cond_vaegan", vg_cond_imgs, 3),
        ):
            fid_kid_map[key] = compute_fid_and_kid(
                real_train,
                arr,
                feature_extractor=extractor,
                cached_real_features=real_feats,
                seed=seed + 20 + s_off,
                device=dev,
            )

    def _fmt_fid(key: str) -> str:
        return f"{fid_kid_map[key]['fid']:.3f}" if key in fid_kid_map else ""

    def _fmt_kid(key: str) -> str:
        if key not in fid_kid_map:
            return ""
        m = fid_kid_map[key]
        return f"{m['kid_mean']:.5f} +/- {m['kid_std']:.5f}"

    section4_rows = [
        {
            "Experiment": "Unconditional VAE",
            "FID": _fmt_fid("uncond_vae"),
            "KID": _fmt_kid("uncond_vae"),
            "Class agreement": "N/A",
            "VAL recon MSE/pixel": f"{m1_val_metrics['recon_mse_per_pixel']:.6f}",
            "Linear-probe VAL acc": f"{m1_probe_row['val_top1_accuracy'] * 100.0:.2f}%",
            "Linear-probe TEST acc": (
                f"{m1_probe_row['test_top1_accuracy'] * 100.0:.2f}%"
                if "test_top1_accuracy" in m1_probe_row
                else ""
            ),
            "Checkpoint / notes": f"{vae_ckpt_path.name} (fitted TRAIN {cov_mode_100pct})",
        },
        {
            "Experiment": "Class-conditional VAE",
            "FID": _fmt_fid("cond_vae"),
            "KID": _fmt_kid("cond_vae"),
            "Class agreement": (
                f"{m1_agree['overall_agreement'] * 100.0:.2f}%" if m1_agree is not None else "Pending"
            ),
            "VAL recon MSE/pixel": f"{m1_val_metrics['recon_mse_per_pixel']:.6f}",
            "Linear-probe VAL acc": f"{m1_probe_row['val_top1_accuracy'] * 100.0:.2f}%",
            "Linear-probe TEST acc": (
                f"{m1_probe_row['test_top1_accuracy'] * 100.0:.2f}%"
                if "test_top1_accuracy" in m1_probe_row
                else ""
            ),
            "Checkpoint / notes": f"{vae_ckpt_path.name} (per-class TRAIN Gaussian)",
        },
        {
            "Experiment": "VAE-GAN unconditional",
            "FID": _fmt_fid("uncond_vaegan"),
            "KID": _fmt_kid("uncond_vaegan"),
            "Class agreement": "N/A",
            "VAL recon MSE/pixel": f"{vg_val_metrics['recon_mse_per_pixel']:.6f}",
            "Linear-probe VAL acc": f"{vg_probe_row['val_top1_accuracy'] * 100.0:.2f}%",
            "Linear-probe TEST acc": (
                f"{vg_probe_row['test_top1_accuracy'] * 100.0:.2f}%"
                if "test_top1_accuracy" in vg_probe_row
                else ""
            ),
            "Checkpoint / notes": f"{vg_ckpt_path.name} (D discarded; refitted TRAIN {cov_mode_100pct})",
        },
        {
            "Experiment": "VAE-GAN class-conditional",
            "FID": _fmt_fid("cond_vaegan"),
            "KID": _fmt_kid("cond_vaegan"),
            "Class agreement": (
                f"{vg_agree['overall_agreement'] * 100.0:.2f}%" if vg_agree is not None else "Pending"
            ),
            "VAL recon MSE/pixel": f"{vg_val_metrics['recon_mse_per_pixel']:.6f}",
            "Linear-probe VAL acc": f"{vg_probe_row['val_top1_accuracy'] * 100.0:.2f}%",
            "Linear-probe TEST acc": (
                f"{vg_probe_row['test_top1_accuracy'] * 100.0:.2f}%"
                if "test_top1_accuracy" in vg_probe_row
                else ""
            ),
            "Checkpoint / notes": f"{vg_ckpt_path.name} (D discarded; refitted per-class Gaussian)",
        },
    ]

    ensure_dir(tbl_dir)
    table_csv = tbl_dir / "table_2_3_generation_vaegan_results.csv"
    fieldnames = list(section4_rows[0].keys())
    with table_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(section4_rows)

    table_md = tbl_dir / "table_2_3_generation_vaegan_results.md"
    md_lines = [
        "# Table 2.3 — Generation and VAE-GAN Results (Member 4 Guide Section 4)",
        "",
        "| " + " | ".join(fieldnames) + " |",
        "| " + " | ".join(["---"] * len(fieldnames)) + " |",
    ]
    for r in section4_rows:
        md_lines.append("| " + " | ".join(str(r[k]) for k in fieldnames) + " |")
    table_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "section4_rows": section4_rows,
        "table_csv": str(table_csv),
        "table_md": str(table_md),
        "linear_probe_comparison": probe_comp,
        "m1_val_metrics": {k: v for k, v in m1_val_metrics.items() if k != "latent_variances"},
        "vaegan_val_metrics": {k: v for k, v in vg_val_metrics.items() if k != "latent_variances"},
        "vaegan_copy_check": {
            k: v for k, v in vg_copy.items() if k not in ("nearest_train_indices", "nearest_train_rmse")
        },
        "figures": {
            "reconstructions": str(recon_fig),
            "interpolations": str(interp_fig),
            "vaegan_prior_vs_fitted": str(vg_uncond_fig),
            "vaegan_class_conditional": str(vg_cond_fig),
            "vaegan_copy_check": str(vg_copy_fig),
            "vaegan_representative_failures": str(vg_fail_fig),
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare M1 ConvVAE vs M2 VAE-GAN & run linear-probe comparison (Member 4)."
    )
    parser.add_argument(
        "--vae-checkpoint",
        type=str,
        default="checkpoints/milestone_1/vae/vae_latent_128_best.pt",
    )
    parser.add_argument(
        "--vaegan-checkpoint",
        type=str,
        default="checkpoints/milestone_2/vae_gan/m2_vae_gan_best.pt",
    )
    parser.add_argument("--classifier-checkpoint", type=str, default=None)
    parser.add_argument("--classifier-config", type=str, default=None)
    parser.add_argument("--num-fid-samples", type=int, default=5000)
    parser.add_argument("--linear-probe-steps", type=int, default=2000)
    parser.add_argument("--no-test-probe", action="store_true")
    parser.add_argument("--skip-fid-kid", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    res = compare_vae_and_vaegan(
        vae_checkpoint=args.vae_checkpoint,
        vaegan_checkpoint=args.vaegan_checkpoint,
        classifier_checkpoint=args.classifier_checkpoint,
        classifier_config_path=args.classifier_config,
        num_eval_samples=args.num_fid_samples,
        linear_probe_steps=args.linear_probe_steps,
        evaluate_linear_probe_test=not bool(args.no_test_probe),
        skip_fid_kid=bool(args.skip_fid_kid),
        device_preference=args.device,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
