"""Generation evaluation metrics: Inception-v3 FID, KID, and Classifier Agreement.

Course integrity policy:
- Pretrained ImageNet Inception-v3 (`torchvision.models.inception_v3`, pool3 2048-d)
  is used **strictly for FID and KID evaluation**, NEVER inside any model training loss.
- FID and KID must always be computed against the `TRAIN` split (11,226 images),
  NEVER against `VAL` (< 2,048 images).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.common.data_contracts.contracts import NUM_CLASSES
from src.common.utilities.device import get_device
from src.milestone_2.generation.image_grids import to_display_uint8_nhwc

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class InceptionFeatureExtractor(nn.Module):
    """Evaluation-only pretrained Inception-v3 pool3 (2048-d) feature extractor for FID/KID."""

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
        """Extract `[B, 2048]` float64 features from `[B, 3, H, W]` tensor in `[0, 1]`."""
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
        """Extract `[N, 2048]` float64 Inception features from an entire image array/tensor."""
        imgs_uint8 = to_display_uint8_nhwc(images, layout=layout)
        n = len(imgs_uint8)
        if n == 0:
            raise ValueError("Cannot extract Inception features from an empty image batch.")

        chunks: list[np.ndarray] = []
        for start in range(0, n, int(batch_size)):
            batch_np = imgs_uint8[start : start + int(batch_size)]
            batch_t = (
                torch.from_numpy(batch_np.copy()).permute(0, 3, 1, 2).to(torch.float32) / 255.0
            )
            chunks.append(self.extract_batch(batch_t))
        return np.concatenate(chunks, axis=0)


def _symmetric_matrix_sqrt(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute PSD symmetric matrix square root `A^{1/2}` via eigendecomposition in float64."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 0.0)
    if eps > 0.0:
        eigvals = np.where(eigvals < eps, 0.0, eigvals)
    return (eigvecs * np.sqrt(eigvals)) @ eigvecs.T


def compute_fid_from_features(
    real_features: np.ndarray,
    fake_features: np.ndarray,
) -> float:
    """Compute Fréchet Inception Distance (FID) between two `[N, D]` feature matrices.

    Uses the exact identity `tr((Sigma_r Sigma_f)^{1/2}) = tr((Sigma_r^{1/2} Sigma_f Sigma_r^{1/2})^{1/2})`
    in `float64`, guaranteeing real, numerically stable values without complex drift.
    """
    real = np.asarray(real_features, dtype=np.float64)
    fake = np.asarray(fake_features, dtype=np.float64)
    if real.ndim != 2 or fake.ndim != 2 or real.shape[1] != fake.shape[1]:
        raise ValueError(
            f"Feature shapes must be 2D with matching dim, got real={real.shape}, fake={fake.shape}."
        )
    if len(real) < 2 or len(fake) < 2:
        raise ValueError(
            f"FID requires at least 2 real and 2 fake feature vectors, got {len(real)} and {len(fake)}."
        )

    mu_r = np.mean(real, axis=0)
    mu_f = np.mean(fake, axis=0)
    sigma_r = np.cov(real, rowvar=False)
    sigma_f = np.cov(fake, rowvar=False)

    diff = mu_r - mu_f
    mean_term = float(diff @ diff)

    sqrt_r = _symmetric_matrix_sqrt(sigma_r)
    middle = sqrt_r @ sigma_f @ sqrt_r
    middle_sym = 0.5 * (middle + middle.T)
    eigvals = np.linalg.eigvalsh(middle_sym)
    cov_cross_trace = float(np.sum(np.sqrt(np.maximum(eigvals, 0.0))))

    fid = mean_term + float(np.trace(sigma_r) + np.trace(sigma_f) - 2.0 * cov_cross_trace)
    return float(max(0.0, fid))


def compute_kid_from_features(
    real_features: np.ndarray,
    fake_features: np.ndarray,
    *,
    num_subsets: int = 100,
    subset_size: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute unbiased Kernel Inception Distance (KID) with degree-3 polynomial kernel.

    `k(x, y) = ((x^T y) / d + 1)^3`, averaged over `num_subsets` random subsets.
    """
    real = np.asarray(real_features, dtype=np.float64)
    fake = np.asarray(fake_features, dtype=np.float64)
    if real.ndim != 2 or fake.ndim != 2 or real.shape[1] != fake.shape[1]:
        raise ValueError(
            f"Feature shapes must be 2D with matching dim, got real={real.shape}, fake={fake.shape}."
        )
    if len(real) < 2 or len(fake) < 2:
        raise ValueError(
            f"KID requires at least 2 real and 2 fake feature vectors, got {len(real)} and {len(fake)}."
        )

    m = min(int(subset_size), int(len(real)), int(len(fake)))
    if m < 2:
        raise ValueError(f"Effective KID subset_size must be >= 2, got {m}.")

    dim = float(real.shape[1])
    rng = np.random.default_rng(int(seed))
    scores = np.empty((int(num_subsets),), dtype=np.float64)

    for i in range(int(num_subsets)):
        r_idx = rng.choice(len(real), size=m, replace=False)
        f_idx = rng.choice(len(fake), size=m, replace=False)
        x = real[r_idx]
        y = fake[f_idx]

        k_xx = ((x @ x.T) / dim + 1.0) ** 3
        k_yy = ((y @ y.T) / dim + 1.0) ** 3
        k_xy = ((x @ y.T) / dim + 1.0) ** 3

        sum_xx = (np.sum(k_xx) - np.trace(k_xx)) / float(m * (m - 1))
        sum_yy = (np.sum(k_yy) - np.trace(k_yy)) / float(m * (m - 1))
        sum_xy = float(np.mean(k_xy))
        scores[i] = sum_xx + sum_yy - 2.0 * sum_xy

    return {
        "kid_mean": float(np.mean(scores)),
        "kid_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        "kid_num_subsets": int(num_subsets),
        "kid_subset_size": int(m),
    }


def compute_fid_kid_from_images(
    real_images: Union[np.ndarray, torch.Tensor],
    fake_images: Union[np.ndarray, torch.Tensor],
    *,
    batch_size: int = 64,
    device: Optional[torch.device] = None,
    feature_extractor: Optional[InceptionFeatureExtractor] = None,
    real_features_cache: Optional[np.ndarray] = None,
    kid_num_subsets: int = 100,
    kid_subset_size: int = 1000,
    seed: int = 42,
) -> Tuple[dict[str, Any], np.ndarray]:
    """Compute FID and KID between real TRAIN images and generated images.

    Returns `(metrics_dict, real_features)` so callers can reuse `real_features` across models.
    """
    extractor = feature_extractor or InceptionFeatureExtractor(device=device)
    real_feats = (
        real_features_cache
        if real_features_cache is not None
        else extractor.extract_images(real_images, batch_size=batch_size)
    )
    fake_feats = extractor.extract_images(fake_images, batch_size=batch_size)

    fid = compute_fid_from_features(real_feats, fake_feats)
    kid = compute_kid_from_features(
        real_feats,
        fake_feats,
        num_subsets=kid_num_subsets,
        subset_size=kid_subset_size,
        seed=seed,
    )
    metrics: dict[str, Any] = {
        "fid": float(fid),
        "kid_mean": float(kid["kid_mean"]),
        "kid_std": float(kid["kid_std"]),
        "kid_num_subsets": int(kid["kid_num_subsets"]),
        "kid_subset_size": int(kid["kid_subset_size"]),
        "num_real_samples": int(len(real_feats)),
        "num_fake_samples": int(len(fake_feats)),
    }
    return metrics, real_feats


@torch.no_grad()
def evaluate_classifier_agreement(
    classifier: nn.Module,
    images: Union[np.ndarray, torch.Tensor],
    intended_labels: Union[np.ndarray, torch.Tensor],
    *,
    batch_size: int = 128,
    device: Optional[torch.device] = None,
    transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    num_classes: int = NUM_CLASSES,
) -> dict[str, Any]:
    """Evaluate class-conditional sample agreement using Member 4's trained classifier.

    Returns overall agreement rate, per-class agreement rates, predicted labels,
    confidences, and off-class sample indices (for failure-case visualization).
    """
    dev = device or next(classifier.parameters()).device
    classifier.eval()

    imgs_uint8 = to_display_uint8_nhwc(images)
    targets = (
        intended_labels.detach().cpu().numpy().astype(np.int64)
        if isinstance(intended_labels, torch.Tensor)
        else np.asarray(intended_labels, dtype=np.int64)
    )
    if len(imgs_uint8) != len(targets):
        raise ValueError(
            f"images count ({len(imgs_uint8)}) != intended_labels count ({len(targets)})."
        )

    preds_list: list[np.ndarray] = []
    confs_list: list[np.ndarray] = []
    target_probs_list: list[np.ndarray] = []

    for start in range(0, len(imgs_uint8), int(batch_size)):
        batch_np = imgs_uint8[start : start + int(batch_size)]
        batch_t = torch.from_numpy(batch_np.copy()).permute(0, 3, 1, 2).to(torch.float32) / 255.0
        if transform is not None:
            batch_t = torch.stack([transform(img) for img in batch_t], dim=0)
        logits = classifier(batch_t.to(dev))
        probs = torch.softmax(logits.float(), dim=1)
        conf, pred = torch.max(probs, dim=1)

        batch_targets = torch.from_numpy(targets[start : start + len(batch_np)]).to(dev)
        t_prob = probs.gather(1, batch_targets.unsqueeze(1)).squeeze(1)

        preds_list.append(pred.cpu().numpy().astype(np.int64))
        confs_list.append(conf.cpu().numpy().astype(np.float32))
        target_probs_list.append(t_prob.cpu().numpy().astype(np.float32))

    preds = np.concatenate(preds_list, axis=0)
    confs = np.concatenate(confs_list, axis=0)
    target_probs = np.concatenate(target_probs_list, axis=0)
    matches = preds == targets

    per_class: dict[str, float] = {}
    for c in range(num_classes):
        mask = targets == c
        per_class[str(c)] = float(np.mean(matches[mask])) if np.any(mask) else float("nan")

    off_class_indices = np.where(~matches)[0].astype(np.int64)
    lowest_target_prob_indices = np.argsort(target_probs).astype(np.int64)

    return {
        "overall_agreement": float(np.mean(matches)),
        "num_samples": int(len(targets)),
        "per_class_agreement": per_class,
        "predicted_labels": preds,
        "confidences": confs,
        "intended_class_probs": target_probs,
        "off_class_indices": off_class_indices,
        "lowest_target_prob_indices": lowest_target_prob_indices,
    }
