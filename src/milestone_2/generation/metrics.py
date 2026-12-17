"""Evaluation-only generation metrics: Inception FID/KID, Classifier Agreement, and Copy Check."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.common.data_contracts.contracts import NUM_CLASSES
from src.common.metrics.classification_metrics import compute_classification_metrics
from src.common.utilities.device import get_device
from src.common.utilities.paths import PathLike, ensure_dir, resolve_path
from src.milestone_1.evaluation.image_grids import to_display_uint8_nhwc

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class InceptionFeatureExtractor(nn.Module):
    """Evaluation-only pretrained Inception-v3 (2048-d pool3) extractor for FID and KID."""

    def __init__(self, device: Optional[torch.device] = None) -> None:
        super().__init__()
        from torchvision.models import Inception_V3_Weights, inception_v3

        self.device = device or get_device()
        model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
        model.fc = nn.Identity()
        model.aux_logits = False
        model.AuxLogits = None
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self.model = model.to(self.device)
        self.register_buffer(
            "mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1),
        )

    @torch.no_grad()
    def extract_batch(self, images_nchw_01: torch.Tensor) -> np.ndarray:
        x = images_nchw_01.to(self.device, dtype=torch.float32)
        if x.shape[-2:] != (299, 299):
            x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        feats = self.model(x)
        if not isinstance(feats, torch.Tensor):
            feats = feats.logits
        return feats.detach().cpu().numpy().astype(np.float64, copy=False)

    @torch.no_grad()
    def extract_images(
        self,
        images: Union[np.ndarray, torch.Tensor],
        *,
        batch_size: int = 64,
        layout: Optional[str] = None,
    ) -> np.ndarray:
        imgs_uint8 = to_display_uint8_nhwc(images, layout=layout)
        if len(imgs_uint8) == 0:
            raise ValueError("Cannot extract Inception features from an empty image batch.")
        chunks: list[np.ndarray] = []
        for start in range(0, len(imgs_uint8), int(batch_size)):
            b = imgs_uint8[start : start + int(batch_size)]
            t = torch.from_numpy(b.copy()).permute(0, 3, 1, 2).float() / 255.0
            chunks.append(self.extract_batch(t))
        return np.concatenate(chunks, axis=0)


def _symmetric_matrix_sqrt(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.where(eigvals < eps, 0.0, np.maximum(eigvals, 0.0))
    return (eigvecs * np.sqrt(eigvals)) @ eigvecs.T


def compute_fid_from_features(real_features: np.ndarray, fake_features: np.ndarray) -> float:
    """Compute float64 Fréchet Inception Distance (FID)."""
    real = np.asarray(real_features, dtype=np.float64)
    fake = np.asarray(fake_features, dtype=np.float64)
    if real.ndim != 2 or fake.ndim != 2 or real.shape[1] != fake.shape[1]:
        raise ValueError(f"Mismatched feature shapes real={real.shape}, fake={fake.shape}.")
    if len(real) < 2 or len(fake) < 2:
        raise ValueError("FID requires at least 2 real and 2 fake feature vectors.")

    mu_r = real.mean(axis=0)
    mu_f = fake.mean(axis=0)
    sigma_r = np.cov(real, rowvar=False)
    sigma_f = np.cov(fake, rowvar=False)

    diff = mu_r - mu_f
    sqrt_r = _symmetric_matrix_sqrt(sigma_r)
    middle = 0.5 * (sqrt_r @ sigma_f @ sqrt_r + (sqrt_r @ sigma_f @ sqrt_r).T)
    eigvals = np.linalg.eigvalsh(middle)
    cov_cross_trace = float(np.sum(np.sqrt(np.maximum(eigvals, 0.0))))
    fid = float(diff @ diff + np.trace(sigma_r) + np.trace(sigma_f) - 2.0 * cov_cross_trace)
    return float(max(0.0, fid))


def compute_kid_from_features(
    real_features: np.ndarray,
    fake_features: np.ndarray,
    *,
    num_subsets: int = 100,
    subset_size: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute unbiased polynomial-kernel KID (mean, std across subsets)."""
    real = np.asarray(real_features, dtype=np.float64)
    fake = np.asarray(fake_features, dtype=np.float64)
    if real.ndim != 2 or fake.ndim != 2 or real.shape[1] != fake.shape[1]:
        raise ValueError(f"Mismatched feature shapes real={real.shape}, fake={fake.shape}.")
    m = min(int(subset_size), len(real), len(fake))
    if m < 2:
        raise ValueError("KID requires subset size >= 2.")

    d = float(real.shape[1])
    rng = np.random.default_rng(int(seed))
    vals: list[float] = []
    for _ in range(int(num_subsets)):
        r_sub = real[rng.choice(len(real), size=m, replace=False)]
        f_sub = fake[rng.choice(len(fake), size=m, replace=False)]
        k_rr = ((r_sub @ r_sub.T) / d + 1.0) ** 3
        k_ff = ((f_sub @ f_sub.T) / d + 1.0) ** 3
        k_rf = ((r_sub @ f_sub.T) / d + 1.0) ** 3
        sum_rr = (np.sum(k_rr) - np.trace(k_rr)) / (m * (m - 1))
        sum_ff = (np.sum(k_ff) - np.trace(k_ff)) / (m * (m - 1))
        sum_rf = np.mean(k_rf)
        vals.append(float(sum_rr + sum_ff - 2.0 * sum_rf))
    return float(np.mean(vals)), float(np.std(vals, ddof=0))


def compute_fid_kid_from_images(
    real_images: Union[np.ndarray, torch.Tensor],
    fake_images: Union[np.ndarray, torch.Tensor],
    *,
    feature_extractor: Optional[InceptionFeatureExtractor] = None,
    batch_size: int = 64,
    kid_num_subsets: int = 100,
    kid_subset_size: int = 1000,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> dict[str, Any]:
    """Extract Inception pool3 features once and compute both FID and KID."""
    extractor = feature_extractor or InceptionFeatureExtractor(device=device)
    real_feats = extractor.extract_images(real_images, batch_size=batch_size)
    fake_feats = extractor.extract_images(fake_images, batch_size=batch_size)
    fid = compute_fid_from_features(real_feats, fake_feats)
    kid_mean, kid_std = compute_kid_from_features(
        real_feats, fake_feats, num_subsets=kid_num_subsets, subset_size=kid_subset_size, seed=seed
    )
    return {
        "fid": round(fid, 4),
        "kid_mean": round(kid_mean, 6),
        "kid_std": round(kid_std, 6),
        "num_real": int(real_feats.shape[0]),
        "num_fake": int(fake_feats.shape[0]),
    }


@torch.no_grad()
def evaluate_classifier_agreement(
    classifier: nn.Module,
    images_uint8_nhwc: np.ndarray,
    intended_labels: np.ndarray,
    *,
    batch_size: int = 128,
    device: Optional[torch.device] = None,
    num_classes: int = NUM_CLASSES,
) -> dict[str, Any]:
    """Measure how closely a trained classifier's predictions agree with intended generation labels."""
    dev = device or next(classifier.parameters()).device
    classifier.eval()
    imgs = to_display_uint8_nhwc(images_uint8_nhwc, layout="nhwc")
    y_true = np.asarray(intended_labels, dtype=np.int64)
    if len(imgs) != len(y_true):
        raise ValueError("images and intended_labels length mismatch.")

    preds: list[np.ndarray] = []
    for start in range(0, len(imgs), int(batch_size)):
        b = imgs[start : start + int(batch_size)]
        t = torch.from_numpy(b.copy()).permute(0, 3, 1, 2).float().to(dev) / 255.0
        logits = classifier(t)
        preds.append(logits.argmax(dim=1).detach().cpu().numpy())

    y_pred = np.concatenate(preds, axis=0)
    summary = compute_classification_metrics(y_true, y_pred, num_classes=num_classes)
    per_class = {
        str(k): round(
            float(v["correct_count"]) / max(int(v["true_count"]), 1),
            4,
        )
        for k, v in summary["per_class_counts"].items()
    }
    return {
        "overall_agreement": summary["top1_accuracy"],
        "macro_f1": summary["macro_f1"],
        "num_samples": summary["num_samples"],
        "per_class_agreement": per_class,
        "confusion_matrix": summary["confusion_matrix"].tolist(),
    }


def run_copy_check(
    generated_images_uint8_nhwc: np.ndarray,
    train_images_uint8_nhwc: np.ndarray,
    *,
    val_images_uint8_nhwc: Optional[np.ndarray] = None,
    chunk_size: int = 256,
    copy_distance_threshold: float = 0.08,
) -> dict[str, Any]:
    """Compute exact nearest-TRAIN normalized L2 distance for generated images (memorization check).

    Uses unit-range `[0, 1]` RMS pixel distance (`sqrt(mean((x - y)^2))`) in float32.
    """
    gen = to_display_uint8_nhwc(generated_images_uint8_nhwc, layout="nhwc")
    trn = to_display_uint8_nhwc(train_images_uint8_nhwc, layout="nhwc")
    if len(gen) == 0 or len(trn) == 0:
        raise ValueError("Copy check requires non-empty generated and TRAIN arrays.")

    gen_f = gen.reshape(len(gen), -1).astype(np.float64) / 255.0
    trn_f = trn.reshape(len(trn), -1).astype(np.float64) / 255.0
    dim = float(gen_f.shape[1])

    trn_sq = np.sum(trn_f * trn_f, axis=1)  # [N_train]
    min_dists = np.empty((len(gen_f),), dtype=np.float64)
    nn_indices = np.empty((len(gen_f),), dtype=np.int64)

    for start in range(0, len(gen_f), int(chunk_size)):
        q = gen_f[start : start + int(chunk_size)]
        q_sq = np.sum(q * q, axis=1, keepdims=True)
        sq_dists = np.maximum(q_sq + trn_sq[None, :] - 2.0 * (q @ trn_f.T), 0.0)
        best_idx = np.argmin(sq_dists, axis=1)
        best_rmse = np.sqrt(sq_dists[np.arange(len(q)), best_idx] / dim)
        min_dists[start : start + int(chunk_size)] = best_rmse
        nn_indices[start : start + int(chunk_size)] = best_idx

    result: dict[str, Any] = {
        "num_checked": int(len(gen_f)),
        "train_pool_size": int(len(trn_f)),
        "mean_nn_rmse": round(float(np.mean(min_dists)), 6),
        "median_nn_rmse": round(float(np.median(min_dists)), 6),
        "min_nn_rmse": round(float(np.min(min_dists)), 6),
        "p05_nn_rmse": round(float(np.percentile(min_dists, 5)), 6),
        "fraction_below_threshold": round(float(np.mean(min_dists < float(copy_distance_threshold))), 6),
        "threshold": float(copy_distance_threshold),
        "nearest_train_indices": nn_indices,
        "nearest_train_rmse": min_dists,
    }

    if val_images_uint8_nhwc is not None and len(val_images_uint8_nhwc) > 0:
        val_ref = run_copy_check(
            val_images_uint8_nhwc,
            train_images_uint8_nhwc,
            val_images_uint8_nhwc=None,
            chunk_size=chunk_size,
            copy_distance_threshold=copy_distance_threshold,
        )
        result["val_to_train_mean_nn_rmse"] = val_ref["mean_nn_rmse"]
        result["val_to_train_min_nn_rmse"] = val_ref["min_nn_rmse"]
    return result


def save_copy_check_grid(
    generated_images: np.ndarray,
    train_images: np.ndarray,
    copy_check_summary: dict[str, Any],
    output_path: PathLike,
    *,
    num_pairs: int = 8,
    title: str = "Copy Check: Generated Sample (Top) vs. Nearest TRAIN Image (Bottom)",
) -> Path:
    """Plot the closest generated samples paired with their exact nearest TRAIN neighbor."""
    dists = np.asarray(copy_check_summary["nearest_train_rmse"], dtype=np.float32)
    nn_idx = np.asarray(copy_check_summary["nearest_train_indices"], dtype=np.int64)
    order = np.argsort(dists)[: min(int(num_pairs), len(dists))]

    cols = len(order)
    fig, axes = plt.subplots(2, cols, figsize=(1.75 * cols, 3.8), squeeze=False)
    for col, g_idx in enumerate(order):
        t_idx = int(nn_idx[g_idx])
        axes[0, col].imshow(generated_images[g_idx])
        axes[0, col].set_title(f"RMSE={dists[g_idx]:.3f}", fontsize=8)
        axes[1, col].imshow(train_images[t_idx])
        axes[1, col].set_title(f"TRAIN #{t_idx}", fontsize=8)
        for r in range(2):
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])

    axes[0, 0].set_ylabel("Generated", fontweight="bold")
    axes[1, 0].set_ylabel("Nearest Real", fontweight="bold")
    fig.suptitle(title, fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    out = resolve_path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out
