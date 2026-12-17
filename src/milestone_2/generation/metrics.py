"""Quantitative and visual evaluation metrics for Milestone 2 image generation.

Implements:
- Evaluation-only TorchVision Inception-V3 `pool3` (2048-D) feature extraction with
  identical deterministic preprocessing for real `TRAIN` and generated images.
  (Never used inside any training objective.)
- Fréchet Inception Distance (FID) via `scipy.linalg.sqrtm` in `float64`.
- Unbiased polynomial-kernel Kernel Inception Distance (KID, degree 3, mean ± SD over subsets)
  to mitigate small-sample FID bias (`README.md` Section 5.3).
- Classifier Agreement using the winning advanced classifier (overall & per-class %, target confidence,
  and automated selection of representative failure / off-class examples).
- Nearest-`TRAIN` Copy Check (`run_copy_check`, `save_copy_check_figure`) verifying synthesis vs memorization.
- Side-by-side `64 N(0, I)` vs `64 Fitted N(mu, Sigma)` comparison grid and Representative Failures grid.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg as sp_linalg
import torch
from torch import nn
import torch.nn.functional as F

from src.common.data_contracts.contracts import NUM_CLASSES
from src.common.utilities.device import get_device
from src.common.utilities.paths import PathLike, ensure_dir, resolve_path
from src.milestone_1.data.class_mapping import ClassMapping, load_class_mapping
from src.milestone_1.evaluation.image_grids import to_display_uint8_nhwc

INCEPTION_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
INCEPTION_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


class InceptionPool3Extractor(nn.Module):
    """Evaluation-only TorchVision Inception-V3 `pool3` (2048-D) feature extractor.

    Named implementation: `torchvision.models.inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)`.
    Strictly frozen (`requires_grad=False`, `eval()`). Never imported or invoked during training.
    """

    implementation_name: str = "torchvision.models.inception_v3(IMAGENET1K_V1)_pool3_2048d"

    def __init__(self, *, device: Optional[torch.device] = None) -> None:
        super().__init__()
        from torchvision.models import Inception_V3_Weights, inception_v3

        net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
        net.aux_logits = False
        net.AuxLogits = None
        net.fc = nn.Identity()
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        self.net = net

        mean_t = torch.tensor(INCEPTION_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(INCEPTION_STD, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("img_mean", mean_t)
        self.register_buffer("img_std", std_t)

        if device is not None:
            self.to(device)

    @torch.no_grad()
    def forward(self, x_unit_nchw: torch.Tensor) -> torch.Tensor:
        """Extract `[B, 2048]` pool3 features from `[B, 3, H, W]` float32 images in `[0, 1]`."""
        self.net.eval()
        x = x_unit_nchw.clamp(0.0, 1.0)
        if x.shape[-2] != 299 or x.shape[-1] != 299:
            x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False, antialias=True)
        x = (x - self.img_mean) / self.img_std
        return self.net(x)

    @torch.no_grad()
    def extract_images(
        self,
        images: np.ndarray | torch.Tensor,
        *,
        batch_size: int = 64,
        device: Optional[torch.device] = None,
    ) -> np.ndarray:
        """Extract `[N, 2048]` float64 features using identical uint8->[0,1]->299x299 preprocessing."""
        imgs_u8 = to_display_uint8_nhwc(images)
        dev = device or next(self.parameters()).device
        self.to(dev)
        self.eval()

        feats: list[np.ndarray] = []
        step = max(1, int(batch_size))
        for start in range(0, len(imgs_u8), step):
            batch_np = np.ascontiguousarray(imgs_u8[start : start + step])
            batch_t = torch.from_numpy(batch_np).permute(0, 3, 1, 2).to(dev, dtype=torch.float32) / 255.0
            out = self.forward(batch_t)
            feats.append(out.detach().cpu().numpy().astype(np.float64, copy=False))
        return np.concatenate(feats, axis=0)


def compute_fid_from_features(
    real_features: np.ndarray,
    gen_features: np.ndarray,
    *,
    eps: float = 1e-6,
) -> float:
    """Compute Fréchet Inception Distance between `[N_r, D]` and `[N_g, D]` feature arrays."""
    f_r = np.asarray(real_features, dtype=np.float64)
    f_g = np.asarray(gen_features, dtype=np.float64)
    if f_r.ndim != 2 or f_g.ndim != 2 or f_r.shape[1] != f_g.shape[1]:
        raise ValueError(f"Feature arrays must be 2D with matching dim; got {f_r.shape} and {f_g.shape}.")
    if f_r.shape[0] < 2 or f_g.shape[0] < 2:
        raise ValueError("FID requires at least 2 samples per set.")

    mu_r = np.mean(f_r, axis=0)
    mu_g = np.mean(f_g, axis=0)
    sigma_r = np.atleast_2d(np.cov(f_r, rowvar=False))
    sigma_g = np.atleast_2d(np.cov(f_g, rowvar=False))
    if min(f_r.shape[0], f_g.shape[0]) <= f_r.shape[1]:
        reg = np.eye(sigma_r.shape[0], dtype=np.float64) * float(eps)
        sigma_r = sigma_r + reg
        sigma_g = sigma_g + reg

    diff = mu_r - mu_g
    covmean_out = sp_linalg.sqrtm(sigma_r @ sigma_g)
    covmean = covmean_out[0] if isinstance(covmean_out, tuple) else covmean_out
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma_r.shape[0], dtype=np.float64) * float(eps)
        covmean_out = sp_linalg.sqrtm((sigma_r + offset) @ (sigma_g + offset))
        covmean = covmean_out[0] if isinstance(covmean_out, tuple) else covmean_out
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = float(diff.dot(diff) + np.trace(sigma_r) + np.trace(sigma_g) - 2.0 * np.trace(covmean))
    return max(0.0, fid)


def compute_kid_from_features(
    real_features: np.ndarray,
    gen_features: np.ndarray,
    *,
    num_subsets: int = 100,
    max_subset_size: int = 1000,
    degree: int = 3,
    gamma: Optional[float] = None,
    coef0: float = 1.0,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute unbiased polynomial-kernel KID (`mean` and `std` across subsets).

    Unlike FID, the U-statistic polynomial MMD^2 estimator is unbiased even at moderate sample counts.
    """
    f_r = np.asarray(real_features, dtype=np.float64)
    f_g = np.asarray(gen_features, dtype=np.float64)
    if f_r.ndim != 2 or f_g.ndim != 2 or f_r.shape[1] != f_g.shape[1]:
        raise ValueError(f"Feature arrays must be 2D with matching dim; got {f_r.shape} and {f_g.shape}.")
    n_min = min(f_r.shape[0], f_g.shape[0])
    if n_min < 2:
        raise ValueError("KID requires at least 2 samples per set.")

    subset_size = min(int(max_subset_size), n_min)
    eff_subsets = 1 if subset_size == n_min and n_min <= 64 else max(1, int(num_subsets))
    g_scale = float(gamma) if gamma is not None else 1.0 / float(f_r.shape[1])
    rng = np.random.default_rng(int(seed))

    mmds: list[float] = []
    for _ in range(eff_subsets):
        r_sub = f_r[rng.choice(f_r.shape[0], size=subset_size, replace=False)]
        g_sub = f_g[rng.choice(f_g.shape[0], size=subset_size, replace=False)]

        k_rr = (g_scale * (r_sub @ r_sub.T) + coef0) ** degree
        k_gg = (g_scale * (g_sub @ g_sub.T) + coef0) ** degree
        k_rg = (g_scale * (r_sub @ g_sub.T) + coef0) ** degree

        m = float(subset_size)
        sum_rr = (np.sum(k_rr) - np.trace(k_rr)) / (m * (m - 1.0))
        sum_gg = (np.sum(k_gg) - np.trace(k_gg)) / (m * (m - 1.0))
        sum_rg = np.mean(k_rg)
        mmds.append(float(sum_rr + sum_gg - 2.0 * sum_rg))

    arr = np.asarray(mmds, dtype=np.float64)
    return {
        "kid_mean": round(float(np.mean(arr)), 6),
        "kid_std": round(float(np.std(arr, ddof=0)), 6),
        "subset_size": int(subset_size),
        "num_subsets": int(eff_subsets),
    }


def compute_fid_and_kid(
    real_images: np.ndarray | torch.Tensor,
    gen_images: np.ndarray | torch.Tensor,
    *,
    feature_extractor: Optional[Callable[..., np.ndarray] | InceptionPool3Extractor] = None,
    cached_real_features: Optional[np.ndarray] = None,
    batch_size: int = 64,
    num_subsets: int = 100,
    max_subset_size: int = 1000,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Compute both FID and KID with identical preprocessing against real `TRAIN` images."""
    dev = device or get_device()
    extractor_obj = feature_extractor
    if extractor_obj is None:
        extractor_obj = InceptionPool3Extractor(device=dev)

    def _extract(imgs: np.ndarray | torch.Tensor) -> np.ndarray:
        if hasattr(extractor_obj, "extract_images"):
            return extractor_obj.extract_images(imgs, batch_size=batch_size, device=dev)
        return extractor_obj(imgs)

    f_real = (
        np.asarray(cached_real_features, dtype=np.float64)
        if cached_real_features is not None
        else _extract(real_images)
    )
    f_gen = _extract(gen_images)

    fid_val = compute_fid_from_features(f_real, f_gen)
    kid_res = compute_kid_from_features(
        f_real,
        f_gen,
        num_subsets=num_subsets,
        max_subset_size=max_subset_size,
        seed=seed,
    )
    impl_name = getattr(
        extractor_obj,
        "implementation_name",
        type(extractor_obj).__name__,
    )
    return {
        "fid": round(float(fid_val), 4),
        "kid_mean": kid_res["kid_mean"],
        "kid_std": kid_res["kid_std"],
        "num_real": int(len(f_real)),
        "num_generated": int(len(f_gen)),
        "kid_subset_size": kid_res["subset_size"],
        "kid_num_subsets": kid_res["num_subsets"],
        "implementation": impl_name,
        "small_sample_note": (
            "FID has O(1/N) positive sample-covariance bias below ~5k-10k samples; "
            "unbiased polynomial-kernel KID U-statistic is reported alongside FID."
        ),
    }


@torch.no_grad()
def evaluate_classifier_agreement(
    classifier: nn.Module,
    generated_images: np.ndarray | torch.Tensor,
    requested_labels: np.ndarray | torch.Tensor,
    *,
    num_classes: int = NUM_CLASSES,
    batch_size: int = 128,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Measure % of class-conditional generated samples classified as their requested class."""
    imgs_u8 = to_display_uint8_nhwc(generated_images)
    targets = (
        requested_labels.detach().cpu().numpy().astype(np.int64)
        if isinstance(requested_labels, torch.Tensor)
        else np.asarray(requested_labels, dtype=np.int64)
    )
    if len(imgs_u8) != len(targets):
        raise ValueError(f"Mismatched image/label counts: {len(imgs_u8)} vs {len(targets)}.")
    if len(imgs_u8) == 0:
        raise ValueError("Cannot evaluate classifier agreement on empty generated array.")

    dev = device or next(classifier.parameters()).device
    classifier = classifier.to(dev)
    classifier.eval()

    preds_list: list[np.ndarray] = []
    target_probs_list: list[np.ndarray] = []
    max_probs_list: list[np.ndarray] = []

    step = max(1, int(batch_size))
    for start in range(0, len(imgs_u8), step):
        batch_u8 = np.ascontiguousarray(imgs_u8[start : start + step])
        batch_y = targets[start : start + step]
        batch_t = torch.from_numpy(batch_u8).permute(0, 3, 1, 2).to(dev, dtype=torch.float32) / 255.0
        logits = classifier(batch_t).float()
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
        preds = np.argmax(probs, axis=1).astype(np.int64)
        target_p = probs[np.arange(len(batch_y)), batch_y]
        max_p = np.max(probs, axis=1)

        preds_list.append(preds)
        target_probs_list.append(target_p)
        max_probs_list.append(max_p)

    all_preds = np.concatenate(preds_list, axis=0)
    all_target_probs = np.concatenate(target_probs_list, axis=0)
    all_max_probs = np.concatenate(max_probs_list, axis=0)

    matches = all_preds == targets
    overall = float(np.mean(matches))
    per_class: Dict[str, float] = {}
    for c in range(int(num_classes)):
        mask = targets == c
        if np.any(mask):
            per_class[str(c)] = round(float(np.mean(matches[mask])), 6)

    # Identify representative failure indices: lowest target-class probability / off-class predictions.
    disagree_idx = np.where(~matches)[0]
    if len(disagree_idx) > 0:
        order = disagree_idx[np.argsort(all_target_probs[disagree_idx])]
    else:
        order = np.argsort(all_target_probs)
    failure_indices = [int(i) for i in order[:16]]

    return {
        "overall_agreement": round(overall, 6),
        "mean_target_confidence": round(float(np.mean(all_target_probs)), 6),
        "mean_predicted_confidence": round(float(np.mean(all_max_probs)), 6),
        "per_class_agreement": per_class,
        "num_samples": int(len(targets)),
        "failure_indices": failure_indices,
        "predicted_labels": all_preds.tolist(),
        "target_confidences": [round(float(v), 5) for v in all_target_probs.tolist()],
    }


def _nearest_neighbour_rmse(
    queries_u8: np.ndarray,
    reference_u8: np.ndarray,
    *,
    ref_chunk_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact per-pixel RMSE in `[0, 1]` from each query image to its nearest reference image."""
    q = queries_u8.reshape(len(queries_u8), -1).astype(np.float32) / 255.0
    n_dim = float(q.shape[1])
    q_norm2 = np.sum(q * q, axis=1, keepdims=True)

    best_sq = np.full((len(q),), np.inf, dtype=np.float64)
    best_idx = np.zeros((len(q),), dtype=np.int64)

    step = max(1, int(ref_chunk_size))
    for start in range(0, len(reference_u8), step):
        r = reference_u8[start : start + step].reshape(-1, q.shape[1]).astype(np.float32) / 255.0
        r_norm2 = np.sum(r * r, axis=1, keepdims=True).T
        sq_dist = np.maximum(q_norm2 + r_norm2 - 2.0 * (q @ r.T), 0.0)
        local_min_pos = np.argmin(sq_dist, axis=1)
        local_min_val = sq_dist[np.arange(len(q)), local_min_pos]
        improved = local_min_val < best_sq
        best_sq[improved] = local_min_val[improved]
        best_idx[improved] = start + local_min_pos[improved]

    rmse = np.sqrt(best_sq / n_dim).astype(np.float64)
    return best_idx, rmse


def run_copy_check(
    generated_images: np.ndarray | torch.Tensor,
    train_images: np.ndarray | torch.Tensor,
    *,
    val_images: Optional[np.ndarray | torch.Tensor] = None,
    max_queries: int = 256,
) -> Dict[str, Any]:
    """Find each generated image's nearest `TRAIN` neighbour to verify no memorization (Slides 27 & 40)."""
    gen_u8 = to_display_uint8_nhwc(generated_images)[: max(1, int(max_queries))]
    train_u8 = to_display_uint8_nhwc(train_images)

    nn_idx, nn_rmse = _nearest_neighbour_rmse(gen_u8, train_u8)
    result: Dict[str, Any] = {
        "num_checked": int(len(gen_u8)),
        "mean_nn_rmse": round(float(np.mean(nn_rmse)), 6),
        "median_nn_rmse": round(float(np.median(nn_rmse)), 6),
        "min_nn_rmse": round(float(np.min(nn_rmse)), 6),
        "p05_nn_rmse": round(float(np.percentile(nn_rmse, 5)), 6),
        "exact_copy_count": int(np.sum(nn_rmse < 1e-3)),
        "nearest_train_indices": nn_idx.tolist(),
        "nearest_train_rmse": [round(float(v), 6) for v in nn_rmse.tolist()],
    }

    if val_images is not None and len(val_images) > 0:
        val_u8 = to_display_uint8_nhwc(val_images)[: max(1, int(max_queries))]
        _, val_rmse = _nearest_neighbour_rmse(val_u8, train_u8)
        val_mean = float(np.mean(val_rmse))
        result["val_reference_mean_nn_rmse"] = round(val_mean, 6)
        result["val_reference_min_nn_rmse"] = round(float(np.min(val_rmse)), 6)
        result["gen_to_val_mean_rmse_ratio"] = round(float(np.mean(nn_rmse)) / max(val_mean, 1e-8), 4)

    return result


def save_copy_check_figure(
    generated_images: np.ndarray | torch.Tensor,
    train_images: np.ndarray | torch.Tensor,
    copy_check_result: Dict[str, Any],
    output_path: PathLike,
    *,
    num_pairs: int = 8,
    title: str = "Copy Check: Generated Samples vs. Nearest TRAIN Neighbours",
) -> Path:
    """Plot closest generated samples (top row) above their nearest `TRAIN` neighbour (bottom row)."""
    gen_u8 = to_display_uint8_nhwc(generated_images)
    train_u8 = to_display_uint8_nhwc(train_images)
    nn_indices = np.asarray(copy_check_result["nearest_train_indices"], dtype=np.int64)
    nn_rmse = np.asarray(copy_check_result["nearest_train_rmse"], dtype=np.float64)

    # Show the closest pairs first (strongest memorization test!)
    order = np.argsort(nn_rmse)[: min(int(num_pairs), len(nn_rmse))]
    cols = len(order)
    fig, axes = plt.subplots(2, cols, figsize=(1.75 * cols, 3.9), squeeze=False)

    for col, q_idx in enumerate(order):
        t_idx = int(nn_indices[q_idx])
        dist = float(nn_rmse[q_idx])

        axes[0, col].imshow(gen_u8[int(q_idx)])
        axes[0, col].set_title(f"Gen #{int(q_idx)}\nRMSE={dist:.3f}", fontsize=8)
        axes[1, col].imshow(train_u8[t_idx])
        axes[1, col].set_title(f"TRAIN #{t_idx}", fontsize=8)

        for r in (0, 1):
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])
            for sp in axes[r, col].spines.values():
                sp.set_visible(False)

    axes[0, 0].set_ylabel("Generated", fontsize=9.5, fontweight="bold")
    axes[1, 0].set_ylabel("Nearest TRAIN", fontsize=9.5, fontweight="bold")
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))

    out = resolve_path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def save_prior_vs_fitted_grid(
    prior_images: np.ndarray | torch.Tensor,
    fitted_images: np.ndarray | torch.Tensor,
    output_path: PathLike,
    *,
    grid_side: int = 8,
    left_title: str = "64 Samples from Standard Normal N(0, I)",
    right_title: str = "64 Samples from Fitted TRAIN Gaussian N(μ, Σ)",
    suptitle: str = "Unconditional Generation Comparison: Prior N(0, I) vs. Fitted Latent Gaussian",
) -> Path:
    """Render side-by-side 8x8 panels comparing 64 `N(0, I)` vs 64 `N(mu, Sigma)` samples (Slide 22)."""
    p_u8 = to_display_uint8_nhwc(prior_images)
    f_u8 = to_display_uint8_nhwc(fitted_images)
    side = int(grid_side)
    need = side * side
    if len(p_u8) < need or len(f_u8) < need:
        side = max(1, int(math.isqrt(min(len(p_u8), len(f_u8)))))
        need = side * side

    def _tile(batch: np.ndarray) -> np.ndarray:
        h, w, c = batch.shape[1], batch.shape[2], batch.shape[3]
        pad = 2
        canvas = np.full(
            (side * h + (side - 1) * pad, side * w + (side - 1) * pad, c),
            255,
            dtype=np.uint8,
        )
        for idx in range(need):
            r, col = divmod(idx, side)
            y0 = r * (h + pad)
            x0 = col * (w + pad)
            canvas[y0 : y0 + h, x0 : x0 + w] = batch[idx]
        return canvas

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.8))
    for ax, tiled, panel_title in (
        (axes[0], _tile(p_u8), left_title),
        (axes[1], _tile(f_u8), right_title),
    ):
        ax.imshow(tiled)
        ax.set_title(panel_title, fontsize=10.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out = resolve_path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def save_representative_failures_grid(
    generated_images: np.ndarray | torch.Tensor,
    requested_labels: np.ndarray | torch.Tensor,
    output_path: PathLike,
    *,
    agreement_result: Optional[Dict[str, Any]] = None,
    latents: Optional[np.ndarray] = None,
    num_examples: int = 8,
    class_mapping: Optional[ClassMapping] = None,
    title: str = "Representative Generation Failures (Off-Class / Ambiguous / Tail Samples)",
) -> Path:
    """Save annotated grid of representative failure samples (off-class or high-norm tail latents)."""
    imgs_u8 = to_display_uint8_nhwc(generated_images)
    req = (
        requested_labels.detach().cpu().numpy().astype(np.int64)
        if isinstance(requested_labels, torch.Tensor)
        else np.asarray(requested_labels, dtype=np.int64)
    )
    mapping = class_mapping or load_class_mapping()
    k = min(int(num_examples), len(imgs_u8))

    captions: list[str] = []
    if agreement_result is not None and agreement_result.get("failure_indices"):
        chosen = [int(i) for i in agreement_result["failure_indices"][:k]]
        preds = agreement_result["predicted_labels"]
        confs = agreement_result["target_confidences"]
        for i in chosen:
            req_name = mapping.label_to_name[int(req[i])][:12]
            pred_name = mapping.label_to_name[int(preds[i])][:12]
            captions.append(f"Req: {req_name}\nPred: {pred_name} (p={confs[i]:.2f})")
    elif latents is not None and len(latents) == len(imgs_u8):
        norms = np.linalg.norm(np.asarray(latents, dtype=np.float64), axis=1)
        chosen = [int(i) for i in np.argsort(-norms)[:k]]
        for i in chosen:
            req_name = mapping.label_to_name[int(req[i])][:14]
            captions.append(f"Req: {req_name}\n||z||={norms[i]:.1f} (tail)")
    else:
        # Lowest spatial contrast / blurriest samples fallback
        gray_std = imgs_u8.astype(np.float32).std(axis=(1, 2, 3))
        chosen = [int(i) for i in np.argsort(gray_std)[:k]]
        for i in chosen:
            req_name = mapping.label_to_name[int(req[i])][:14]
            captions.append(f"Req: {req_name}\nlow-contrast σ={gray_std[i]:.1f}")

    cols = min(4, max(1, len(chosen)))
    rows = int(math.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.5 * rows + 0.6), squeeze=False)

    for pos in range(rows * cols):
        ax = axes[pos // cols, pos % cols]
        if pos < len(chosen):
            ax.imshow(imgs_u8[chosen[pos]])
            ax.set_title(captions[pos], fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out = resolve_path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out
