"""Shared classification metrics and DataLoader evaluation helpers for Team T01."""

from __future__ import annotations

import time
from typing import Any, Optional, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.common.data_contracts.contracts import NUM_CLASSES
from src.milestone_1.data.class_mapping import load_class_mapping


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts for a PyTorch module."""
    total = sum(int(p.numel()) for p in model.parameters())
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total,
        "trainable_params": trainable,
    }


def benchmark_classifier_inference(
    model: nn.Module,
    images: torch.Tensor,
    *,
    device: torch.device,
    warmup_steps: int = 3,
    measured_steps: int = 10,
    use_amp: bool = False,
    num_classes: int = NUM_CLASSES,
) -> dict[str, Any]:
    """Measure repeated inference after warm-up and reset CUDA memory accounting."""
    if warmup_steps < 1:
        raise ValueError(f"warmup_steps must be positive, got {warmup_steps}.")
    if measured_steps < 1:
        raise ValueError(f"measured_steps must be positive, got {measured_steps}.")
    if not isinstance(images, torch.Tensor):
        raise TypeError("images must be a torch.Tensor.")
    if images.ndim != 4 or tuple(images.shape[1:]) != (3, 64, 64):
        raise ValueError(
            f"Expected image tensor [B, 3, 64, 64], got shape {tuple(images.shape)}."
        )
    if images.dtype != torch.float32:
        raise ValueError(f"Expected float32 benchmark images, got {images.dtype}.")
    if images.shape[0] == 0:
        raise ValueError("Benchmark images must contain at least one sample.")

    was_training = model.training
    model = model.to(device)
    model.eval()
    batch = images.to(device, non_blocking=True)
    amp_enabled = bool(use_amp and device.type == "cuda")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    @torch.no_grad()
    def run_once() -> torch.Tensor:
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
            logits = model(batch)
        logits_fp32 = logits.float()
        if logits_fp32.ndim != 2 or tuple(logits_fp32.shape) != (
            int(images.shape[0]),
            num_classes,
        ):
            raise ValueError(
                f"Expected logits shape ({images.shape[0]}, {num_classes}), "
                f"got {tuple(logits_fp32.shape)}."
            )
        if not bool(torch.isfinite(logits_fp32).all().item()):
            raise ValueError("Benchmark logits must contain only finite values.")
        return logits_fp32

    for _ in range(warmup_steps):
        run_once()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    elapsed_seconds: list[float] = []
    for _ in range(measured_steps):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        run_once()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_seconds.append(time.perf_counter() - start)

    peak_gpu_memory_mb = 0.0
    if device.type == "cuda":
        peak_gpu_memory_mb = float(
            torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        )

    mean_batch_seconds = float(np.mean(elapsed_seconds))
    batch_samples = int(images.shape[0])
    mean_ms_per_image = mean_batch_seconds * 1000.0 / float(batch_samples)
    std_batch_seconds = float(np.std(np.asarray(elapsed_seconds), dtype=np.float64))
    std_ms_per_image = std_batch_seconds * 1000.0 / float(batch_samples)

    if was_training:
        model.train()

    return {
        "batch_size": batch_samples,
        "warmup_steps": int(warmup_steps),
        "measured_steps": int(measured_steps),
        "device": str(device),
        "use_amp": amp_enabled,
        "mean_batch_seconds": round(mean_batch_seconds, 6),
        "mean_ms_per_image": round(mean_ms_per_image, 6),
        "std_ms_per_image": round(std_ms_per_image, 6),
        "measured_batch_seconds": [round(value, 6) for value in elapsed_seconds],
        "peak_gpu_memory_mb": round(peak_gpu_memory_mb, 4),
        "parameter_counts": count_parameters(model),
    }


def _to_1d_int_array(values: Sequence[int] | np.ndarray | torch.Tensor, name: str) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        arr = values.detach().cpu().numpy()
    else:
        arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}.")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must have integer dtype, got {arr.dtype}.")
    return arr.astype(np.int64, copy=False)


def compute_confusion_matrix(
    y_true: Sequence[int] | np.ndarray | torch.Tensor,
    y_pred: Sequence[int] | np.ndarray | torch.Tensor,
    *,
    num_classes: int = NUM_CLASSES,
) -> np.ndarray:
    """Compute a `[num_classes, num_classes]` confusion matrix with fixed label order `0..C-1`.

    Rows correspond to true labels and columns correspond to predicted labels.
    """
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}.")
    yt = _to_1d_int_array(y_true, "y_true")
    yp = _to_1d_int_array(y_pred, "y_pred")
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(f"y_true length ({yt.shape[0]}) != y_pred length ({yp.shape[0]}).")
    if yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty.")

    for name, arr in (("y_true", yt), ("y_pred", yp)):
        min_v = int(arr.min())
        max_v = int(arr.max())
        if min_v < 0 or max_v >= num_classes:
            raise ValueError(
                f"{name} values must be in [0, {num_classes - 1}], got [{min_v}, {max_v}]."
            )

    flat_idx = yt * num_classes + yp
    counts = np.bincount(flat_idx, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes).astype(np.int64, copy=False)


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray | torch.Tensor,
    y_pred: Sequence[int] | np.ndarray | torch.Tensor,
    *,
    num_classes: int = NUM_CLASSES,
    class_names: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Compute top-1 accuracy, macro-F1, per-class counts, and fixed-order confusion matrix.

    Macro-F1 averages per-class F1 across all `num_classes` fixed classes (absent classes
    or zero-division cases receive per-class F1 = 0.0).
    """
    yt = _to_1d_int_array(y_true, "y_true")
    yp = _to_1d_int_array(y_pred, "y_pred")
    cm = compute_confusion_matrix(yt, yp, num_classes=num_classes)

    if class_names is None and num_classes == NUM_CLASSES:
        try:
            class_names = load_class_mapping().class_names
        except Exception:
            class_names = tuple(str(i) for i in range(num_classes))
    elif class_names is None:
        class_names = tuple(str(i) for i in range(num_classes))
    elif len(class_names) != num_classes:
        raise ValueError(
            f"class_names length ({len(class_names)}) != num_classes ({num_classes})."
        )

    tp = np.diag(cm).astype(np.float64)
    true_counts = cm.sum(axis=1).astype(np.int64)
    pred_counts = cm.sum(axis=0).astype(np.int64)
    fp = pred_counts.astype(np.float64) - tp
    fn = true_counts.astype(np.float64) - tp

    precision = np.divide(tp, tp + fp, out=np.zeros(num_classes, dtype=np.float64), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros(num_classes, dtype=np.float64), where=(tp + fn) > 0)
    denom = precision + recall
    f1 = np.divide(
        2.0 * precision * recall,
        denom,
        out=np.zeros(num_classes, dtype=np.float64),
        where=denom > 0,
    )

    top1_accuracy = float(tp.sum() / float(yt.shape[0]))
    macro_f1 = float(f1.mean())

    per_class_counts = {
        int(i): {
            "name": str(class_names[i]),
            "true_count": int(true_counts[i]),
            "pred_count": int(pred_counts[i]),
            "correct_count": int(tp[i]),
            "precision": round(float(precision[i]), 6),
            "recall": round(float(recall[i]), 6),
            "f1": round(float(f1[i]), 6),
        }
        for i in range(num_classes)
    }

    return {
        "num_samples": int(yt.shape[0]),
        "num_classes": int(num_classes),
        "top1_accuracy": round(top1_accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "per_class_counts": per_class_counts,
        "y_true": yt,
        "y_pred": yp,
        "confusion_matrix": cm,
    }


@torch.no_grad()
def evaluate_classifier_on_loader(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    num_classes: int = NUM_CLASSES,
    use_amp: bool = False,
    return_logits: bool = False,
) -> dict[str, Any]:
    """Evaluate a classification model on a PyTorch DataLoader without gradient tracking.

    Works uniformly for image batches `[B, 3, 64, 64]` and cached latent batches `[B, D]`.
    """
    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_samples = 0
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    all_logits: list[np.ndarray] = []

    amp_enabled = bool(use_amp and device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for batch in loader:
        inputs = batch[0].to(device, non_blocking=True)
        targets = batch[1].to(device, non_blocking=True, dtype=torch.int64)

        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
            logits = model(inputs)

        logits_fp32 = logits.float()
        if logits_fp32.ndim != 2 or logits_fp32.shape[1] != num_classes:
            raise ValueError(
                f"Model must output logits of shape [B, {num_classes}], got {tuple(logits_fp32.shape)}."
            )
        loss = F.cross_entropy(logits_fp32, targets, reduction="sum")
        preds = logits_fp32.argmax(dim=1)

        total_loss += float(loss.item())
        total_samples += int(targets.shape[0])
        all_true.append(targets.detach().cpu().numpy())
        all_pred.append(preds.detach().cpu().numpy())
        if return_logits:
            all_logits.append(logits_fp32.detach().cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_sec = max(time.perf_counter() - t0, 1e-9)

    if was_training:
        model.train()

    if total_samples == 0:
        raise ValueError("Cannot evaluate classifier on an empty DataLoader.")

    y_true = np.concatenate(all_true, axis=0)
    y_pred = np.concatenate(all_pred, axis=0)
    metrics = compute_classification_metrics(y_true, y_pred, num_classes=num_classes)
    metrics["loss"] = round(total_loss / float(total_samples), 6)
    metrics["inference_time_sec"] = round(elapsed_sec, 6)
    metrics["inference_ms_per_image"] = round((elapsed_sec * 1000.0) / float(total_samples), 6)
    if return_logits:
        metrics["logits"] = np.concatenate(all_logits, axis=0)
    return metrics
