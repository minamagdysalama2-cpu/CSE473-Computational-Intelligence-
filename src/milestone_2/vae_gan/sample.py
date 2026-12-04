"""Milestone 2 VAE-GAN sampling, comparison plots, Table 2.3 & Table 2.4 generation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from src.common.experiment_logging import load_run_record
from src.common.metrics import evaluate_vae_on_loader
from src.common.utilities.config import load_yaml_config
from src.common.utilities.device import get_device
from src.common.utilities.hashing import compute_sha256
from src.common.utilities.paths import PathLike, ensure_dir, resolve_path
from src.common.utilities.seed import set_global_seed
from src.milestone_1.data import (
    create_dataloader,
    load_all_splits,
    load_canonical_arrays,
    load_class_mapping,
    load_split_indices,
)
from src.milestone_1.vae.encode import extract_split_latents
from src.milestone_1.vae.evaluate import load_vae_from_checkpoint
from src.milestone_2.data.synthetic_dataset import (
    build_ratio_train_dataset,
    load_synthetic_dataset,
    save_synthetic_dataset,
)
from src.milestone_2.generation.image_grids import (
    save_class_conditional_grid,
    save_image_grid,
    save_reconstruction_comparison_grid,
    to_display_uint8_nhwc,
)
from src.milestone_2.generation.metrics import (
    InceptionFeatureExtractor,
    compute_fid_kid_from_images,
)
from src.milestone_2.generation.model import (
    ClassConditionalLatentGaussian,
    VAEGeneratorWrapper,
)
from src.milestone_2.vae_gan.train import load_vae_gan_from_checkpoint


def run_linear_probe_comparison(
    encoder_model: torch.nn.Module,
    *,
    encoder_name: str,
    images: np.ndarray,
    labels: np.ndarray,
    splits_dir: PathLike = "data/splits",
    batch_size: int = 128,
    device: Optional[torch.device] = None,
    c_grid: Sequence[float] = (0.01, 0.1, 1.0, 10.0),
    seed: int = 42,
) -> dict[str, Any]:
    """Run an identical frozen-encoder linear probe (Table 2.4): train on TRAIN, select C on VAL, test on TEST."""
    dev = device or get_device()
    train_lat = extract_split_latents(
        encoder_model, "train", images=images, labels=labels, splits_dir=splits_dir, batch_size=batch_size, device=dev  # type: ignore[arg-type]
    )
    val_lat = extract_split_latents(
        encoder_model, "val", images=images, labels=labels, splits_dir=splits_dir, batch_size=batch_size, device=dev  # type: ignore[arg-type]
    )
    test_lat = extract_split_latents(
        encoder_model, "test", images=images, labels=labels, splits_dir=splits_dir, batch_size=batch_size, device=dev  # type: ignore[arg-type]
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(train_lat["mu"])
    y_train = train_lat["labels"]
    x_val = scaler.transform(val_lat["mu"])
    y_val = val_lat["labels"]
    x_test = scaler.transform(test_lat["mu"])
    y_test = test_lat["labels"]

    best_clf = None
    best_c = float(c_grid[0])
    best_val_acc = -1.0
    best_val_f1 = -1.0

    for c_val in c_grid:
        clf = LogisticRegression(
            C=float(c_val),
            max_iter=1000,
            random_state=int(seed),
        )
        clf.fit(x_train, y_train)
        val_pred = clf.predict(x_val)
        val_acc = float(accuracy_score(y_val, val_pred))
        val_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
        if (val_acc, val_f1) > (best_val_acc, best_val_f1):
            best_val_acc = val_acc
            best_val_f1 = val_f1
            best_c = float(c_val)
            best_clf = clf

    assert best_clf is not None
    test_pred = best_clf.predict(x_test)
    test_acc = float(accuracy_score(y_test, test_pred))
    test_f1 = float(f1_score(y_test, test_pred, average="macro", zero_division=0))

    return {
        "encoder_model": encoder_name,
        "latent_dim": int(train_lat["mu"].shape[1]),
        "best_C": best_c,
        "val_accuracy": round(best_val_acc, 4),
        "val_macro_f1": round(best_val_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "probe_protocol": "StandardScaler(TRAIN mu) + LogisticRegression (C selected on VAL, evaluated once on TEST)",
    }


def save_vae_gan_training_curves(
    history: Sequence[Mapping[str, Any]],
    output_path: PathLike,
) -> Path:
    """Plot VAE-GAN G/D/Recon/KL losses and periodic FID during training."""
    epochs = [int(r["epoch"]) for r in history]
    d_loss = [float(r.get("d_loss", 0.0)) for r in history]
    g_adv = [float(r.get("g_adv_loss", 0.0)) for r in history]
    recon = [float(r.get("recon_loss", 0.0)) for r in history]
    kl = [float(r.get("kl_divergence", 0.0)) for r in history]
    val_mse = [float(r.get("val_recon_mse_per_pixel", 0.0)) for r in history]

    fid_epochs = [int(r["epoch"]) for r in history if r.get("periodic_fid_train") is not None]
    fid_vals = [float(r["periodic_fid_train"]) for r in history if r.get("periodic_fid_train") is not None]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    axes[0].plot(epochs, d_loss, label="D loss", linewidth=2.0)
    axes[0].plot(epochs, g_adv, label="G adversarial loss", linewidth=2.0)
    axes[0].set_title("Adversarial Losses (G vs. D)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, recon, label="TRAIN Recon Loss", linewidth=2.0)
    axes[1].plot(epochs, kl, label="TRAIN KL Divergence", linewidth=2.0)
    axes[1].set_title("VAE Reconstruction & KL Terms")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss (summed / sample)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    if fid_epochs:
        axes[2].plot(fid_epochs, fid_vals, marker="o", linewidth=2.0, color="tab:green", label="FID vs TRAIN")
        axes[2].set_ylabel("FID (lower is better)")
        axes[2].set_title("Periodic FID During Training (>=2,048 samples)")
    else:
        axes[2].plot(epochs, val_mse, marker="o", linewidth=2.0, color="tab:purple", label="VAL Recon MSE/pixel")
        axes[2].set_ylabel("VAL Recon MSE / pixel")
        axes[2].set_title("VAL Reconstruction MSE / Pixel")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.suptitle("Milestone 2 VAE-GAN Training Dynamics", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = resolve_path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


@torch.no_grad()
def save_side_by_side_interpolations(
    vae_model: torch.nn.Module,
    vae_gan_model: torch.nn.Module,
    images: np.ndarray,
    labels: np.ndarray,
    canonical_pairs: Sequence[Sequence[int]],
    output_path: PathLike,
    *,
    num_steps: int = 8,
    device: Optional[torch.device] = None,
) -> Path:
    """Compare VAE vs. VAE-GAN linear latent interpolations on the exact canonical VAL pairs."""
    dev = device or get_device()
    vae_model.eval()
    vae_gan_model.eval()
    mapping = load_class_mapping()

    n_pairs = len(canonical_pairs)
    alphas = np.linspace(0.0, 1.0, int(num_steps), dtype=np.float32)

    fig, axes = plt.subplots(
        n_pairs * 2,
        int(num_steps),
        figsize=(1.45 * int(num_steps) + 2.2, 1.35 * (n_pairs * 2) + 0.6),
        squeeze=False,
    )

    for p_idx, (idx_a, idx_b) in enumerate(canonical_pairs):
        pair_np = np.stack([images[int(idx_a)], images[int(idx_b)]], axis=0)
        pair_t = torch.from_numpy(pair_np.copy()).permute(0, 3, 1, 2).to(dev, dtype=torch.float32) / 255.0

        name_a = mapping.label_to_name[int(labels[int(idx_a)])]
        name_b = mapping.label_to_name[int(labels[int(idx_b)])]

        for m_offset, (m_label, model) in enumerate((("M1 VAE", vae_model), ("M2 VAE-GAN", vae_gan_model))):
            mu, _ = model.encode(pair_t)
            z_interp = torch.stack([(1.0 - a) * mu[0] + a * mu[1] for a in alphas], dim=0)
            decoded = to_display_uint8_nhwc(model.decode(z_interp), layout="nchw")
            row_i = p_idx * 2 + m_offset
            for col_i in range(int(num_steps)):
                ax = axes[row_i, col_i]
                ax.imshow(decoded[col_i])
                ax.set_xticks([])
                ax.set_yticks([])
                if row_i == 0:
                    ax.set_title(f"α={alphas[col_i]:.2f}", fontsize=8)
                if col_i == 0:
                    lbl = f"{m_label}\n{name_a}→{name_b}" if m_offset == 0 else m_label
                    ax.set_ylabel(lbl, rotation=0, ha="right", va="center", fontsize=8, labelpad=8)

    fig.suptitle("Canonical VAL Latent Interpolations: M1 VAE vs. M2 VAE-GAN", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.14, 0.0, 1.0, 0.97))
    out = resolve_path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


@torch.no_grad()
def save_failure_cases_montage(
    vae_gan_model: torch.nn.Module,
    images: np.ndarray,
    labels: np.ndarray,
    val_indices: np.ndarray,
    output_path: PathLike,
    *,
    num_cases: int = 8,
    device: Optional[torch.device] = None,
) -> Path:
    """Visualize the highest-reconstruction-error VAL failure cases alongside prior failure candidates."""
    dev = device or get_device()
    vae_gan_model.eval()
    mapping = load_class_mapping()

    val_imgs = images[val_indices]
    val_lbls = labels[val_indices]
    errs: list[float] = []
    recons_all: list[np.ndarray] = []

    for start in range(0, len(val_imgs), 128):
        chunk = val_imgs[start : start + 128]
        t = torch.from_numpy(chunk.copy()).permute(0, 3, 1, 2).to(dev, dtype=torch.float32) / 255.0
        rec, _, _ = vae_gan_model(t, deterministic=True)
        mse = ((rec.float() - t.float()) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()
        errs.extend(mse.tolist())
        recons_all.append(to_display_uint8_nhwc(rec, layout="nchw"))

    recons_uint8 = np.concatenate(recons_all, axis=0)
    worst_pos = np.argsort(np.asarray(errs))[::-1][: int(num_cases)]

    n = len(worst_pos)
    fig, axes = plt.subplots(2, n, figsize=(1.7 * n, 3.8), squeeze=False)
    for col_i, pos in enumerate(worst_pos):
        cls_name = mapping.label_to_name[int(val_lbls[pos])]
        axes[0, col_i].imshow(val_imgs[pos])
        axes[0, col_i].set_title(f"{cls_name}\nMSE={errs[pos]:.4f}", fontsize=7.5)
        axes[0, col_i].set_xticks([])
        axes[0, col_i].set_yticks([])

        axes[1, col_i].imshow(recons_uint8[pos])
        axes[1, col_i].set_xticks([])
        axes[1, col_i].set_yticks([])

    axes[0, 0].set_ylabel("VAL Original", fontsize=9, fontweight="bold")
    axes[1, 0].set_ylabel("VAE-GAN Recon", fontsize=9, fontweight="bold")
    fig.suptitle("VAE-GAN Highest-Error VAL Failure Cases", fontsize=12.5, fontweight="bold")
    fig.tight_layout()

    out = resolve_path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def write_table_2_3_generation(
    rows: Sequence[Mapping[str, Any]],
    output_path: PathLike,
) -> Path:
    """Write Table 2.3 (Generation Quality & Efficiency) CSV."""
    fields = (
        "model",
        "sampling_mode",
        "fid_vs_train",
        "kid_mean",
        "kid_std",
        "classifier_agreement",
        "val_recon_mse_per_pixel",
        "training_time_sec",
        "num_eval_samples",
        "notes",
    )
    out = resolve_path(output_path)
    ensure_dir(out.parent)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
    return out


def write_table_2_4_representation(
    rows: Sequence[Mapping[str, Any]],
    output_path: PathLike,
) -> Path:
    """Write Table 2.4 (VAE vs. VAE-GAN Linear Probe Representation Quality) CSV."""
    fields = (
        "encoder_model",
        "latent_dim",
        "best_C",
        "val_accuracy",
        "val_macro_f1",
        "test_accuracy",
        "test_macro_f1",
        "probe_protocol",
    )
    out = resolve_path(output_path)
    ensure_dir(out.parent)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
    return out


def run_vae_gan_evaluation_and_export(
    config: Mapping[str, Any],
    *,
    vae_checkpoint: PathLike,
    vae_gan_checkpoint: PathLike,
    vae_generation_run_json: Optional[PathLike] = "results/runs/m2_vae_generation.json",
    vae_gan_run_json: Optional[PathLike] = "results/runs/m2_vae_gan.json",
    vae_train_run_json: Optional[PathLike] = "results/runs/vae_latent_128.json",
    skip_fid_kid: bool = False,
    device_preference: Optional[str] = None,
    feature_extractor: Optional[InceptionFeatureExtractor] = None,
) -> dict[str, Any]:
    """Generate VAE-GAN samples, exports, comparison figures, Table 2.3, and Table 2.4."""
    dev = get_device(device_preference)
    data_cfg = config.get("data", {})
    processed_dir = data_cfg.get("processed_dir", "data/processed")
    splits_dir = data_cfg.get("splits_dir", "data/splits")
    metadata_path = resolve_path(
        data_cfg.get("analysis_metadata", "results/milestone_1/vae_analysis_metadata.json")
    )

    gen_cfg = config.get("generation", {})
    seed = int(gen_cfg.get("seed", 42))
    fid_kid_num_samples = int(gen_cfg.get("fid_kid_num_samples", 10000))
    export_100_per_class = int(gen_cfg.get("synthetic_export_100pct_per_class", 1200))
    export_10_per_class = int(gen_cfg.get("synthetic_export_10pct_per_class", 120))
    output_root = resolve_path(gen_cfg.get("output_root", "data/processed/generated"))
    figures_dir = resolve_path(gen_cfg.get("figures_dir", "results/milestone_2/figures"))
    tables_dir = resolve_path(gen_cfg.get("tables_dir", "results/milestone_2/tables"))
    ckpt_dir = resolve_path(
        config.get("training", {}).get("checkpoint_dir", "checkpoints/milestone_2/vae_gan")
    )
    batch_size = int(config.get("training", {}).get("batch_size", 128))

    set_global_seed(seed)
    images, labels = load_canonical_arrays(processed_dir)
    splits = load_all_splits(splits_dir)
    real_train_images = images[splits["train"]]
    mapping = load_class_mapping()

    vae_model, _ = load_vae_from_checkpoint(vae_checkpoint, device=dev)
    vae_gan_model, vae_gan_payload = load_vae_gan_from_checkpoint(vae_gan_checkpoint, device=dev)
    vae_gan_sha = compute_sha256(resolve_path(vae_gan_checkpoint))
    vae_gan_wrapper = VAEGeneratorWrapper(
        vae_gan_model,
        latent_dim=vae_gan_model.latent_dim,
        checkpoint_path=str(resolve_path(vae_gan_checkpoint)),
        checkpoint_sha256=vae_gan_sha,
    )

    # 1. Fit VAE-GAN class-conditional latent Gaussians strictly on TRAIN and TRAIN_10%
    lat_100 = extract_split_latents(
        vae_gan_model.vae, "train", images=images, labels=labels, splits_dir=splits_dir, batch_size=batch_size, device=dev
    )
    lat_10 = extract_split_latents(
        vae_gan_model.vae, "train_10pct", images=images, labels=labels, splits_dir=splits_dir, batch_size=batch_size, device=dev
    )
    sampler_100 = ClassConditionalLatentGaussian.fit(
        lat_100["mu"], lat_100["labels"], source_label_regime="train_100pct", cov_reg_eps=1e-3
    )
    sampler_10 = ClassConditionalLatentGaussian.fit(
        lat_10["mu"], lat_10["labels"], source_label_regime="train_10pct", cov_reg_eps=1e-3
    )
    sampler_100.save(ckpt_dir / "vae_gan_class_gaussians_100pct.npz")
    sampler_10.save(ckpt_dir / "vae_gan_class_gaussians_10pct.npz")

    # 2. Save VAE-GAN prior + class-conditional visual grids
    prior_grid, _ = vae_gan_wrapper.sample_prior(64, seed=seed, batch_size=batch_size, device=dev)
    prior_grid_path = save_image_grid(
        prior_grid,
        figures_dir / "m2_vae_gan_prior_samples.png",
        nrow=8,
        title=f"M2 VAE-GAN Prior Samples (D={vae_gan_model.latent_dim}, N=64)",
    )
    cond_grid, cond_grid_lbls = sampler_100.sample_images(
        vae_gan_wrapper, samples_per_class=8, seed=seed, batch_size=batch_size, device=dev
    )
    cond_grid_path = save_class_conditional_grid(
        cond_grid,
        cond_grid_lbls,
        figures_dir / "m2_vae_gan_conditional_samples.png",
        samples_per_class=8,
        title="M2 VAE-GAN Class-Conditional Samples (Regularized Latent Gaussian)",
    )

    # 3. Canonical VAL side-by-side reconstructions & interpolations (exact M1 indices!)
    if metadata_path.is_file():
        with metadata_path.open("r", encoding="utf-8") as fh:
            m1_meta = json.load(fh)
        recon_indices = [int(i) for i in m1_meta["val_reconstruction_canonical_indices"]]
        interp_pairs = m1_meta["interpolation_canonical_pairs"]
    else:
        recon_indices = [int(i) for i in splits["val"][:10]]
        interp_pairs = [[int(splits["val"][0]), int(splits["val"][1])]]

    orig_np = images[recon_indices]
    orig_t = torch.from_numpy(orig_np.copy()).permute(0, 3, 1, 2).to(dev, dtype=torch.float32) / 255.0
    with torch.no_grad():
        vae_rec, _, _ = vae_model(orig_t, deterministic=True)
        gan_rec, _, _ = vae_gan_model(orig_t, deterministic=True)
    col_labels = [mapping.label_to_name[int(labels[i])] for i in recon_indices]

    recon_cmp_path = save_reconstruction_comparison_grid(
        orig_np,
        vae_rec,
        gan_rec,
        figures_dir / "m2_vae_vs_vaegan_reconstructions.png",
        column_labels=col_labels,
        title="Canonical VAL Reconstructions: Original vs. M1 VAE vs. M2 VAE-GAN",
    )
    interp_cmp_path = save_side_by_side_interpolations(
        vae_model,
        vae_gan_model,
        images,
        labels,
        interp_pairs,
        figures_dir / "m2_vae_vs_vaegan_interpolations.png",
        device=dev,
    )
    failure_path = save_failure_cases_montage(
        vae_gan_model,
        images,
        labels,
        splits["val"],
        figures_dir / "m2_generation_failure_cases.png",
        device=dev,
    )

    curves_path = None
    history = vae_gan_payload.get("history") or []
    if not history and vae_gan_run_json is not None and resolve_path(vae_gan_run_json).is_file():
        history = load_run_record(vae_gan_run_json).get("history", [])
    if history:
        curves_path = save_vae_gan_training_curves(
            history, figures_dir / "m2_vae_gan_training_curves.png"
        )

    # 4. Export synthetic archives for Member 3 + verify via Member 1 ratio builder
    prior_eval_imgs, prior_eval_lbls = vae_gan_wrapper.sample_prior(
        fid_kid_num_samples, seed=seed + 100, batch_size=batch_size, device=dev
    )
    save_synthetic_dataset(
        output_root / "vae_gan_unconditional",
        prior_eval_imgs,
        prior_eval_lbls,
        generator_name="vae_gan_prior",
        checkpoint_id=Path(vae_gan_checkpoint).name,
        checkpoint_sha256=vae_gan_sha,
        random_seed=seed + 100,
        conditional_method="standard_normal_prior",
        generation_config={"latent_dim": vae_gan_model.latent_dim, "num_samples": fid_kid_num_samples},
        source_label_regime="unconditional",
    )

    cond_100_imgs, cond_100_lbls = sampler_100.sample_images(
        vae_gan_wrapper, samples_per_class=export_100_per_class, seed=seed + 200, batch_size=batch_size, device=dev
    )
    cond_100_dir = output_root / "vae_gan_conditional_100pct"
    save_synthetic_dataset(
        cond_100_dir,
        cond_100_imgs,
        cond_100_lbls,
        generator_name="vae_gan_class_gaussian",
        checkpoint_id=Path(vae_gan_checkpoint).name,
        checkpoint_sha256=vae_gan_sha,
        random_seed=seed + 200,
        conditional_method="class_conditional_gaussian",
        generation_config={"samples_per_class": export_100_per_class, "cov_reg_eps": 1e-3},
        source_label_regime="train_100pct",
    )

    cond_10_imgs, cond_10_lbls = sampler_10.sample_images(
        vae_gan_wrapper, samples_per_class=export_10_per_class, seed=seed + 300, batch_size=batch_size, device=dev
    )
    cond_10_dir = output_root / "vae_gan_conditional_10pct"
    save_synthetic_dataset(
        cond_10_dir,
        cond_10_imgs,
        cond_10_lbls,
        generator_name="vae_gan_class_gaussian_10pct",
        checkpoint_id=Path(vae_gan_checkpoint).name,
        checkpoint_sha256=vae_gan_sha,
        random_seed=seed + 300,
        conditional_method="class_conditional_gaussian",
        generation_config={"samples_per_class": export_10_per_class, "cov_reg_eps": 1e-3},
        source_label_regime="train_10pct",
    )

    # Validate Member 3 handoff through Member 1's M2 ratio dataset interface
    s100_imgs, s100_lbls, s100_meta = load_synthetic_dataset(cond_100_dir)
    _, summary_100 = build_ratio_train_dataset(
        real_images=images,
        real_labels=labels,
        real_train_indices=splits["train"],
        val_indices=splits["val"],
        test_indices=splits["test"],
        ratio=1.0,
        synthetic_images=s100_imgs,
        synthetic_labels=s100_lbls,
        synthetic_metadata=s100_meta,
        label_regime="train_100pct",
    )
    s10_imgs, s10_lbls, s10_meta = load_synthetic_dataset(cond_10_dir)
    _, summary_10 = build_ratio_train_dataset(
        real_images=images,
        real_labels=labels,
        real_train_indices=splits["train_10pct"],
        val_indices=splits["val"],
        test_indices=splits["test"],
        ratio=1.0,
        synthetic_images=s10_imgs,
        synthetic_labels=s10_lbls,
        synthetic_metadata=s10_meta,
        label_regime="train_10pct",
        train_10pct_indices=splits["train_10pct"],
    )

    # 5. Compute VAL recon MSE/pixel and FID/KID vs TRAIN for Table 2.3
    val_loader = create_dataloader(
        split="val", batch_size=batch_size, images=images, labels=labels, splits_dir=splits_dir, shuffle=False
    )
    vae_val = evaluate_vae_on_loader(vae_model, val_loader, device=dev)
    gan_val = evaluate_vae_on_loader(vae_gan_model.vae, val_loader, device=dev)

    vae_prior_fk: dict[str, Any] = {}
    vae_cond_fk: dict[str, Any] = {}
    if vae_generation_run_json is not None and resolve_path(vae_generation_run_json).is_file():
        vae_gen_rec = load_run_record(vae_generation_run_json)
        vae_prior_fk = vae_gen_rec.get("final_metrics", {}).get("prior", {}) or {}
        vae_cond_fk = vae_gen_rec.get("final_metrics", {}).get("class_conditional_100pct", {}) or {}

    gan_prior_fk: dict[str, Any] = {}
    gan_cond_fk: dict[str, Any] = {}
    if not skip_fid_kid:
        extractor = feature_extractor or InceptionFeatureExtractor(device=dev)
        gan_prior_fk, real_feats = compute_fid_kid_from_images(
            real_train_images,
            prior_eval_imgs[:fid_kid_num_samples],
            batch_size=64,
            device=dev,
            feature_extractor=extractor,
            seed=seed,
        )
        eval_per_class = fid_kid_num_samples // 10
        bal_idx = np.concatenate([np.where(cond_100_lbls == c)[0][:eval_per_class] for c in range(10)])
        gan_cond_fk, _ = compute_fid_kid_from_images(
            real_train_images,
            cond_100_imgs[bal_idx],
            batch_size=64,
            device=dev,
            feature_extractor=extractor,
            real_features_cache=real_feats,
            seed=seed,
        )

    vae_train_sec = ""
    if vae_train_run_json is not None and resolve_path(vae_train_run_json).is_file():
        vae_train_sec = load_run_record(vae_train_run_json).get("training_time_sec", "")
    gan_train_sec = vae_gan_payload.get("cumulative_time_sec", "")
    if gan_train_sec == "" and vae_gan_run_json is not None and resolve_path(vae_gan_run_json).is_file():
        gan_train_sec = load_run_record(vae_gan_run_json).get("training_time_sec", "")

    table_2_3_rows = [
        {
            "model": "vae_latent_128",
            "sampling_mode": "prior_N(0,I)",
            "fid_vs_train": vae_prior_fk.get("fid", ""),
            "kid_mean": vae_prior_fk.get("kid_mean", ""),
            "kid_std": vae_prior_fk.get("kid_std", ""),
            "classifier_agreement": "N/A_unconditional",
            "val_recon_mse_per_pixel": round(float(vae_val["recon_mse_per_pixel"]), 6),
            "training_time_sec": vae_train_sec,
            "num_eval_samples": vae_prior_fk.get("num_fake_samples", fid_kid_num_samples),
            "notes": "M1 selected ConvVAE (D=128, beta=1.0, warmup=10)",
        },
        {
            "model": "vae_latent_128",
            "sampling_mode": "class_conditional_gaussian",
            "fid_vs_train": vae_cond_fk.get("fid", ""),
            "kid_mean": vae_cond_fk.get("kid_mean", ""),
            "kid_std": vae_cond_fk.get("kid_std", ""),
            "classifier_agreement": "TBD_awaiting_member4",
            "val_recon_mse_per_pixel": round(float(vae_val["recon_mse_per_pixel"]), 6),
            "training_time_sec": vae_train_sec,
            "num_eval_samples": vae_cond_fk.get("num_fake_samples", fid_kid_num_samples),
            "notes": "Regularized per-class Gaussian on TRAIN latent means mu",
        },
        {
            "model": "vae_gan",
            "sampling_mode": "prior_N(0,I)",
            "fid_vs_train": gan_prior_fk.get("fid", ""),
            "kid_mean": gan_prior_fk.get("kid_mean", ""),
            "kid_std": gan_prior_fk.get("kid_std", ""),
            "classifier_agreement": "N/A_unconditional",
            "val_recon_mse_per_pixel": round(float(gan_val["recon_mse_per_pixel"]), 6),
            "training_time_sec": gan_train_sec,
            "num_eval_samples": gan_prior_fk.get("num_fake_samples", fid_kid_num_samples),
            "notes": "M2 VAE-GAN with from-scratch SpectralNorm ConvDiscriminator",
        },
        {
            "model": "vae_gan",
            "sampling_mode": "class_conditional_gaussian",
            "fid_vs_train": gan_cond_fk.get("fid", ""),
            "kid_mean": gan_cond_fk.get("kid_mean", ""),
            "kid_std": gan_cond_fk.get("kid_std", ""),
            "classifier_agreement": "TBD_awaiting_member4",
            "val_recon_mse_per_pixel": round(float(gan_val["recon_mse_per_pixel"]), 6),
            "training_time_sec": gan_train_sec,
            "num_eval_samples": gan_cond_fk.get("num_fake_samples", fid_kid_num_samples),
            "notes": "Regularized per-class Gaussian on VAE-GAN TRAIN latent means mu",
        },
    ]
    table_2_3_path = write_table_2_3_generation(
        table_2_3_rows, tables_dir / "table_2_3_generation.csv"
    )

    # 6. Linear probe comparison on VAE vs. VAE-GAN encoders (Table 2.4)
    probe_vae = run_linear_probe_comparison(
        vae_model, encoder_name="m1_vae_latent_128", images=images, labels=labels, splits_dir=splits_dir, batch_size=batch_size, device=dev, seed=seed
    )
    probe_gan = run_linear_probe_comparison(
        vae_gan_model.vae, encoder_name="m2_vae_gan", images=images, labels=labels, splits_dir=splits_dir, batch_size=batch_size, device=dev, seed=seed
    )
    table_2_4_path = write_table_2_4_representation(
        [probe_vae, probe_gan], tables_dir / "table_2_4_representation.csv"
    )

    return {
        "table_2_3_path": str(table_2_3_path),
        "table_2_4_path": str(table_2_4_path),
        "table_2_3_rows": table_2_3_rows,
        "table_2_4_rows": [probe_vae, probe_gan],
        "figures": {
            "vae_gan_prior": str(prior_grid_path),
            "vae_gan_conditional": str(cond_grid_path),
            "reconstructions_comparison": str(recon_cmp_path),
            "interpolations_comparison": str(interp_cmp_path),
            "failure_cases": str(failure_path),
            "training_curves": str(curves_path) if curves_path else None,
        },
        "handoff_validation": {
            "train_100pct_ratio_1_total_samples": summary_100.total_samples,
            "train_10pct_ratio_1_total_samples": summary_10.total_samples,
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Milestone 2 VAE-GAN, export synthetic datasets, and build Tables 2.3 & 2.4."
    )
    parser.add_argument("--config", type=str, default="configs/milestone_2/vae_gan.yaml")
    parser.add_argument(
        "--vae-checkpoint",
        type=str,
        default="checkpoints/milestone_1/vae/vae_latent_128_best.pt",
    )
    parser.add_argument(
        "--vae-gan-checkpoint",
        type=str,
        default="checkpoints/milestone_2/vae_gan/m2_vae_gan_best.pt",
    )
    parser.add_argument("--skip-fid-kid", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    cfg = load_yaml_config(args.config)
    result = run_vae_gan_evaluation_and_export(
        cfg,
        vae_checkpoint=args.vae_checkpoint,
        vae_gan_checkpoint=args.vae_gan_checkpoint,
        skip_fid_kid=args.skip_fid_kid,
        device_preference=args.device,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
