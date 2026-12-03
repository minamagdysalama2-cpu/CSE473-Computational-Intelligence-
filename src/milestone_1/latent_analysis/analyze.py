"""Latent space extraction, projection, traversals, interpolations, and overlap analysis on VAL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE

from src.common.metrics import compute_active_units
from src.common.utilities import ensure_dir, get_device, resolve_path, set_global_seed
from src.milestone_1.data import create_dataloader, load_canonical_arrays, load_class_mapping
from src.milestone_1.data.class_mapping import ClassMapping
from src.milestone_1.vae.evaluate import load_vae_from_checkpoint
from src.milestone_1.vae.model import ConvVAE


@torch.no_grad()
def extract_val_latents(
    model: ConvVAE,
    *,
    images: np.ndarray,
    labels: np.ndarray,
    splits_dir: str | Path = "data/splits",
    batch_size: int = 128,
    device: Optional[torch.device] = None,
) -> dict[str, Any]:
    """Encode the entire VAL split deterministically and return latents + canonical indices."""
    dev = device or get_device()
    model.eval()
    loader = create_dataloader(
        split="val",
        batch_size=batch_size,
        images=images,
        labels=labels,
        splits_dir=splits_dir,
        shuffle=False,
        return_index=True,
    )

    mus: list[np.ndarray] = []
    logvars: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    canon_indices: list[np.ndarray] = []

    for batch_imgs, batch_y, batch_idx in loader:
        mu, logvar = model.encode(batch_imgs.to(dev))
        mus.append(mu.cpu().numpy())
        logvars.append(logvar.cpu().numpy())
        ys.append(batch_y.numpy())
        canon_indices.append(batch_idx.numpy())

    return {
        "mu": np.concatenate(mus, axis=0),
        "logvar": np.concatenate(logvars, axis=0),
        "labels": np.concatenate(ys, axis=0),
        "canonical_indices": np.concatenate(canon_indices, axis=0),
    }


def select_representative_val_indices(
    val_labels: np.ndarray,
    val_canonical_indices: np.ndarray,
    *,
    num_classes: int = 10,
) -> list[int]:
    """Pick one deterministic VAL canonical index per class (0..num_classes-1)."""
    chosen: list[int] = []
    for cls_id in range(num_classes):
        positions = np.where(val_labels == cls_id)[0]
        if len(positions) > 0:
            chosen.append(int(val_canonical_indices[int(positions[0])]))
    return chosen


def select_cross_class_pairs(
    val_labels: np.ndarray,
    val_canonical_indices: np.ndarray,
    *,
    num_pairs: int = 5,
    num_classes: int = 10,
) -> list[Tuple[int, int]]:
    """Select deterministic cross-class VAL canonical index pairs for interpolation."""
    by_class: dict[int, list[int]] = {}
    for pos, cls_id in enumerate(val_labels.tolist()):
        by_class.setdefault(int(cls_id), []).append(int(val_canonical_indices[pos]))

    present_classes = sorted(by_class.keys())
    if len(present_classes) < 2:
        raise ValueError("Need at least 2 classes in VAL to form cross-class interpolation pairs.")

    pairs: list[Tuple[int, int]] = []
    for i in range(num_pairs):
        c1 = present_classes[(2 * i) % len(present_classes)]
        c2 = present_classes[(2 * i + 1) % len(present_classes)]
        if c1 == c2:
            c2 = present_classes[(2 * i + 2) % len(present_classes)]
        idx_a = by_class[c1][i % len(by_class[c1])]
        idx_b = by_class[c2][i % len(by_class[c2])]
        pairs.append((idx_a, idx_b))
    return pairs


@torch.no_grad()
def plot_val_reconstructions(
    model: ConvVAE,
    *,
    images: np.ndarray,
    labels: np.ndarray,
    canonical_indices: Sequence[int],
    class_mapping: ClassMapping,
    output_path: str | Path = "results/figures/m1_vae_reconstructions.png",
    device: Optional[torch.device] = None,
) -> Path:
    """Plot original VAL images (top) vs deterministic VAE reconstructions (bottom)."""
    dev = device or get_device()
    model.eval()
    out_path = resolve_path(output_path)
    ensure_dir(out_path.parent)

    batch_np = images[list(canonical_indices)]
    x = torch.from_numpy(batch_np.copy()).permute(0, 3, 1, 2).to(torch.float32) / 255.0
    mu, _ = model.encode(x.to(dev))
    recon = model.decode(mu).cpu().permute(0, 2, 3, 1).numpy().clip(0.0, 1.0)

    n = len(canonical_indices)
    fig, axes = plt.subplots(2, n, figsize=(1.65 * n, 3.8), squeeze=False)
    for col, cidx in enumerate(canonical_indices):
        cls_name = class_mapping.get_name(int(labels[cidx]))
        axes[0, col].imshow(batch_np[col])
        axes[0, col].set_title(cls_name, fontsize=8.5)
        axes[1, col].imshow(recon[col])
        for row in (0, 1):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

    axes[0, 0].set_ylabel("Original", fontsize=10, fontweight="bold")
    axes[1, 0].set_ylabel("Recon", fontsize=10, fontweight="bold")
    fig.suptitle("Milestone 1 — VAE Reconstructions on VAL Images", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_latent_projection(
    mu: np.ndarray,
    val_labels: np.ndarray,
    *,
    class_mapping: ClassMapping,
    output_path: str | Path = "results/figures/m1_vae_latent_projection.png",
    method: str = "tsne",
    seed: int = 42,
) -> Tuple[Path, str]:
    """Project VAL latent means `mu` to 2D via t-SNE (or UMAP) and plot colored by class."""
    out_path = resolve_path(output_path)
    ensure_dir(out_path.parent)

    used_method = method.lower()
    if used_method == "umap":
        try:
            import umap  # type: ignore

            reducer = umap.UMAP(n_components=2, random_state=seed)
            coords = reducer.fit_transform(mu)
        except ImportError:
            used_method = "tsne"

    if used_method == "tsne":
        perplexity = min(30.0, max(2.0, (len(mu) - 1) / 3.0))
        reducer = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            random_state=seed,
        )
        coords = reducer.fit_transform(mu)
    elif used_method != "umap":
        raise ValueError(f"Unsupported projection method {method!r}; use 'tsne' or 'umap'.")

    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    cmap = plt.get_cmap("tab10")
    for spec in class_mapping.classes:
        mask = val_labels == spec.label
        if not np.any(mask):
            continue
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=18,
            alpha=0.72,
            color=cmap(spec.label % 10),
            label=f"{spec.label}: {spec.name}",
            edgecolors="none",
        )

    ax.set_title(
        f"Milestone 1 — VAL Latent Means 2D Projection ({used_method.upper()})",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8.5, markerscale=1.4, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path, used_method


@torch.no_grad()
def plot_latent_traversals(
    model: ConvVAE,
    *,
    mu_val: np.ndarray,
    anchor_image: np.ndarray,
    output_path: str | Path = "results/figures/m1_vae_latent_traversals.png",
    num_dims: int = 6,
    num_steps: int = 7,
    max_std: float = 3.0,
    device: Optional[torch.device] = None,
) -> Tuple[Path, list[int]]:
    """Sweep the top active latent dimensions across [-max_std, +max_std] * std."""
    dev = device or get_device()
    model.eval()
    out_path = resolve_path(output_path)
    ensure_dir(out_path.parent)

    mu_tensor = torch.from_numpy(mu_val)
    _, variances = compute_active_units(mu_tensor, threshold=0.01)
    sorted_dims = torch.argsort(variances, descending=True).tolist()
    chosen_dims = [int(d) for d in sorted_dims[: min(num_dims, len(sorted_dims))]]

    x_anchor = (
        torch.from_numpy(anchor_image.copy())
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(torch.float32)
        / 255.0
    ).to(dev)
    mu_anchor, _ = model.encode(x_anchor)
    mu_anchor = mu_anchor.squeeze(0)

    stds = np.sqrt(np.maximum(variances.numpy(), 1e-6))
    alphas = np.linspace(-max_std, max_std, num_steps)

    fig, axes = plt.subplots(
        len(chosen_dims),
        num_steps,
        figsize=(1.45 * num_steps + 1.2, 1.55 * len(chosen_dims)),
        squeeze=False,
    )

    for row, dim_idx in enumerate(chosen_dims):
        z_batch = mu_anchor.unsqueeze(0).repeat(num_steps, 1)
        offsets = torch.tensor(alphas * float(stds[dim_idx]), dtype=z_batch.dtype, device=dev)
        z_batch[:, dim_idx] = mu_anchor[dim_idx] + offsets
        decoded = model.decode(z_batch).cpu().permute(0, 2, 3, 1).numpy().clip(0.0, 1.0)

        for col in range(num_steps):
            ax = axes[row, col]
            ax.imshow(decoded[col])
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"{alphas[col]:+.1f} std", fontsize=8.5)
        axes[row, 0].set_ylabel(
            f"z[{dim_idx}]\n(var={float(variances[dim_idx]):.2f})",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle("Milestone 1 — Active Latent Dimension Traversals (VAL)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path, chosen_dims


@torch.no_grad()
def plot_latent_interpolations(
    model: ConvVAE,
    *,
    images: np.ndarray,
    labels: np.ndarray,
    pairs: Sequence[Tuple[int, int]],
    class_mapping: ClassMapping,
    output_path: str | Path = "results/figures/m1_vae_latent_interpolations.png",
    num_steps: int = 9,
    device: Optional[torch.device] = None,
) -> Path:
    """Linearly interpolate in latent `mu` space between cross-class VAL image pairs."""
    dev = device or get_device()
    model.eval()
    out_path = resolve_path(output_path)
    ensure_dir(out_path.parent)

    ts = torch.linspace(0.0, 1.0, num_steps, device=dev).unsqueeze(1)
    n_rows = len(pairs)
    n_cols = num_steps + 2  # Real A | decoded interpolations | Real B

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(1.35 * n_cols, 1.55 * n_rows),
        squeeze=False,
    )

    for row, (idx_a, idx_b) in enumerate(pairs):
        pair_np = np.stack([images[idx_a], images[idx_b]], axis=0)
        pair_t = (
            torch.from_numpy(pair_np.copy()).permute(0, 3, 1, 2).to(torch.float32) / 255.0
        ).to(dev)
        mu_pair, _ = model.encode(pair_t)
        z_interp = (1.0 - ts) * mu_pair[0:1] + ts * mu_pair[1:2]
        decoded = model.decode(z_interp).cpu().permute(0, 2, 3, 1).numpy().clip(0.0, 1.0)

        name_a = class_mapping.get_name(int(labels[idx_a]))
        name_b = class_mapping.get_name(int(labels[idx_b]))

        axes[row, 0].imshow(images[idx_a])
        axes[row, 0].set_ylabel(f"{name_a}\n-> {name_b}", fontsize=8, fontweight="bold")
        for col in range(num_steps):
            axes[row, col + 1].imshow(decoded[col])
        axes[row, -1].imshow(images[idx_b])

        for col in range(n_cols):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                if col == 0:
                    axes[row, col].set_title("Real A", fontsize=8.5)
                elif col == n_cols - 1:
                    axes[row, col].set_title("Real B", fontsize=8.5)
                else:
                    t_val = float(ts[col - 1].item())
                    axes[row, col].set_title(f"t={t_val:.2f}", fontsize=8)

    fig.suptitle("Milestone 1 — Cross-Class Latent Interpolations (VAL)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def analyze_latent_class_overlap(
    mu: np.ndarray,
    val_labels: np.ndarray,
    *,
    class_mapping: ClassMapping,
    k: int = 5,
    top_k_pairs: int = 5,
) -> dict[str, Any]:
    """Identify overlapping classes in latent `mu` space via centroid distances and LOO k-NN."""
    present_labels = sorted(set(int(y) for y in val_labels.tolist()))
    centroids: dict[int, np.ndarray] = {}
    for cls_id in present_labels:
        centroids[cls_id] = mu[val_labels == cls_id].mean(axis=0)

    centroid_pairs: list[dict[str, Any]] = []
    for i, c1 in enumerate(present_labels):
        for c2 in present_labels[i + 1 :]:
            dist = float(np.linalg.norm(centroids[c1] - centroids[c2]))
            centroid_pairs.append(
                {
                    "class_a": c1,
                    "name_a": class_mapping.get_name(c1),
                    "class_b": c2,
                    "name_b": class_mapping.get_name(c2),
                    "centroid_l2_distance": round(dist, 4),
                }
            )
    centroid_pairs.sort(key=lambda item: item["centroid_l2_distance"])

    # Leave-one-out k-NN in latent space to measure pairwise confusion.
    n = len(mu)
    eff_k = min(k, max(1, n - 1))
    sq_norms = np.sum(mu ** 2, axis=1, keepdims=True)
    dists = np.maximum(sq_norms + sq_norms.T - 2.0 * (mu @ mu.T), 0.0)
    np.fill_diagonal(dists, np.inf)
    nn_idx = np.argpartition(dists, kth=eff_k - 1, axis=1)[:, :eff_k]
    nn_labels = val_labels[nn_idx]

    confusion_pairs: dict[Tuple[int, int], int] = {}
    correct = 0
    for i in range(n):
        true_c = int(val_labels[i])
        preds = [int(x) for x in nn_labels[i].tolist()]
        counts = np.bincount(preds, minlength=class_mapping.num_classes)
        pred_c = int(np.argmax(counts))
        if pred_c == true_c:
            correct += 1
        for neighbor_c in preds:
            if neighbor_c != true_c:
                pair = (min(true_c, neighbor_c), max(true_c, neighbor_c))
                confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1

    top_neighbor_overlaps = sorted(
        (
            {
                "class_a": p[0],
                "name_a": class_mapping.get_name(p[0]),
                "class_b": p[1],
                "name_b": class_mapping.get_name(p[1]),
                "cross_class_knn_hits": cnt,
            }
            for p, cnt in confusion_pairs.items()
        ),
        key=lambda item: item["cross_class_knn_hits"],
        reverse=True,
    )

    return {
        "knn_k": eff_k,
        "latent_knn_val_accuracy": round(correct / max(n, 1), 4),
        "closest_centroid_pairs": centroid_pairs[:top_k_pairs],
        "most_confused_neighbor_pairs": top_neighbor_overlaps[:top_k_pairs],
    }


def run_latent_analysis(
    checkpoint_path: str | Path,
    *,
    processed_dir: str | Path = "data/processed",
    splits_dir: str | Path = "data/splits",
    figures_dir: str | Path = "results/figures",
    metadata_out: str | Path = "results/milestone_1/vae_analysis_metadata.json",
    projection_method: str = "tsne",
    num_traversal_dims: int = 6,
    num_interpolation_pairs: int = 5,
    seed: int = 42,
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    device_preference: Optional[str] = None,
) -> dict[str, Any]:
    """Run all Milestone 1 Section 3.3 latent analyses on VAL and save figures + metadata."""
    set_global_seed(seed)
    device = get_device(device_preference)
    model, payload = load_vae_from_checkpoint(checkpoint_path, device=device)
    class_mapping = load_class_mapping()

    if images is None or labels is None:
        images, labels = load_canonical_arrays(processed_dir)

    latents = extract_val_latents(
        model,
        images=images,
        labels=labels,
        splits_dir=splits_dir,
        device=device,
    )
    mu = latents["mu"]
    val_labels = latents["labels"]
    val_canon = latents["canonical_indices"]

    fig_dir = ensure_dir(resolve_path(figures_dir))
    recon_indices = select_representative_val_indices(
        val_labels, val_canon, num_classes=class_mapping.num_classes
    )
    interp_pairs = select_cross_class_pairs(
        val_labels,
        val_canon,
        num_pairs=num_interpolation_pairs,
        num_classes=class_mapping.num_classes,
    )

    recon_fig = plot_val_reconstructions(
        model,
        images=images,
        labels=labels,
        canonical_indices=recon_indices,
        class_mapping=class_mapping,
        output_path=fig_dir / "m1_vae_reconstructions.png",
        device=device,
    )
    proj_fig, used_proj = plot_latent_projection(
        mu,
        val_labels,
        class_mapping=class_mapping,
        output_path=fig_dir / "m1_vae_latent_projection.png",
        method=projection_method,
        seed=seed,
    )
    trav_fig, traversed_dims = plot_latent_traversals(
        model,
        mu_val=mu,
        anchor_image=images[recon_indices[0]],
        output_path=fig_dir / "m1_vae_latent_traversals.png",
        num_dims=num_traversal_dims,
        device=device,
    )
    interp_fig = plot_latent_interpolations(
        model,
        images=images,
        labels=labels,
        pairs=interp_pairs,
        class_mapping=class_mapping,
        output_path=fig_dir / "m1_vae_latent_interpolations.png",
        device=device,
    )
    overlap_summary = analyze_latent_class_overlap(
        mu, val_labels, class_mapping=class_mapping
    )

    metadata = {
        "checkpoint_path": str(resolve_path(checkpoint_path)),
        "checkpoint_epoch": int(payload.get("epoch", 0)),
        "latent_dim": model.latent_dim,
        "projection_method": used_proj,
        "val_reconstruction_canonical_indices": recon_indices,
        "traversal_anchor_canonical_index": recon_indices[0],
        "traversed_active_dims": traversed_dims,
        "interpolation_canonical_pairs": [list(p) for p in interp_pairs],
        "overlap_analysis": overlap_summary,
        "figures": {
            "reconstructions": str(recon_fig),
            "latent_projection": str(proj_fig),
            "latent_traversals": str(trav_fig),
            "latent_interpolations": str(interp_fig),
        },
    }
    meta_path = resolve_path(metadata_out)
    ensure_dir(meta_path.parent)
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return metadata


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 1 VAE latent space analysis on VAL.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Selected VAE .pt checkpoint.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--splits-dir", type=str, default="data/splits")
    parser.add_argument("--figures-dir", type=str, default="results/figures")
    parser.add_argument(
        "--metadata-out",
        type=str,
        default="results/milestone_1/vae_analysis_metadata.json",
    )
    parser.add_argument("--method", type=str, default="tsne", choices=["tsne", "umap"])
    parser.add_argument("--num-traversal-dims", type=int, default=6)
    parser.add_argument("--num-interp-pairs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    meta = run_latent_analysis(
        args.checkpoint,
        processed_dir=args.processed_dir,
        splits_dir=args.splits_dir,
        figures_dir=args.figures_dir,
        metadata_out=args.metadata_out,
        projection_method=args.method,
        num_traversal_dims=args.num_traversal_dims,
        num_interpolation_pairs=args.num_interp_pairs,
        seed=args.seed,
        device_preference=args.device,
    )
    print(json.dumps(meta["overlap_analysis"], indent=2))
    print(f"Metadata saved to: {args.metadata_out}")


if __name__ == "__main__":
    main()
