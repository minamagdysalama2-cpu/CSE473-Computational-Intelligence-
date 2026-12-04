"""Reusable Milestone 1 image-grid visualization utilities (Member 5).

Explicitly handles `[B, 3, H, W]` (NCHW) and `[B, H, W, 3]` (NHWC) tensors/arrays
without silently swapping channels, clamps to display range, and converts cleanly
to `uint8` RGB for saved PNGs while keeping training tensors untouched.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.common.utilities.paths import PathLike, ensure_dir, resolve_path
from src.milestone_1.data.class_mapping import ClassMapping, load_class_mapping

ImageBatch = Union[np.ndarray, torch.Tensor]


def to_display_uint8_nhwc(
    images: ImageBatch,
    *,
    layout: Optional[str] = None,
    value_range: str = "auto",
) -> np.ndarray:
    """Convert `[B, 3, H, W]` or `[B, H, W, 3]` float/uint8 batch to RGB `uint8` `[B, H, W, 3]`.

    Raises ValueError on ambiguous shapes rather than silently swapping channels.
    """
    arr = images.detach().cpu().numpy() if isinstance(images, torch.Tensor) else np.asarray(images)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D image batch, got shape {arr.shape}.")

    resolved_layout = layout.lower() if layout is not None else None
    if resolved_layout is None:
        is_nchw = arr.shape[1] == 3 and arr.shape[3] != 3
        is_nhwc = arr.shape[3] == 3 and arr.shape[1] != 3
        if is_nchw:
            resolved_layout = "nchw"
        elif is_nhwc:
            resolved_layout = "nhwc"
        else:
            raise ValueError(
                f"Ambiguous image batch shape {arr.shape}; pass layout='nchw' or layout='nhwc' explicitly."
            )

    if resolved_layout == "nchw":
        if arr.shape[1] != 3:
            raise ValueError(f"Expected 3 channels at dim=1 for NCHW, got shape {arr.shape}.")
        arr = np.transpose(arr, (0, 2, 3, 1))
    elif resolved_layout == "nhwc":
        if arr.shape[3] != 3:
            raise ValueError(f"Expected 3 channels at dim=3 for NHWC, got shape {arr.shape}.")
    else:
        raise ValueError(f"Unsupported layout {layout!r}; use 'nchw' or 'nhwc'.")

    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)

    arr_f = arr.astype(np.float32, copy=False)
    mode = value_range.lower()
    if mode == "unit" or (mode == "auto" and (arr_f.size == 0 or float(arr_f.max()) <= 2.0)):
        arr_f = np.clip(arr_f, 0.0, 1.0) * 255.0
    elif mode in ("uint8", "255", "auto"):
        arr_f = np.clip(arr_f, 0.0, 255.0)
    else:
        raise ValueError(f"Unsupported value_range {value_range!r}; use 'auto', 'unit', or '255'.")
    return np.ascontiguousarray(np.round(arr_f).astype(np.uint8))


def save_image_grid(
    images: ImageBatch,
    output_path: PathLike,
    *,
    nrow: int = 8,
    title: str = "",
    captions: Optional[Sequence[str]] = None,
    layout: Optional[str] = None,
) -> Path:
    """Save a batch of images as a clean grid PNG."""
    imgs = to_display_uint8_nhwc(images, layout=layout)
    n = len(imgs)
    if n == 0:
        raise ValueError("Cannot plot an empty image batch.")

    cols = min(int(nrow), n)
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(1.45 * cols, 1.55 * rows + (0.6 if title else 0.0)),
        squeeze=False,
    )
    for idx in range(rows * cols):
        ax = axes[idx // cols, idx % cols]
        if idx < n:
            ax.imshow(imgs[idx])
            if captions is not None and idx < len(captions):
                ax.set_title(captions[idx], fontsize=7.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    if title:
        fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97 if title else 1.0))

    out = resolve_path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def save_real_image_grid(
    images: ImageBatch,
    labels: Union[np.ndarray, torch.Tensor],
    output_path: PathLike,
    *,
    nrow: int = 5,
    class_mapping: Optional[ClassMapping] = None,
    title: str = "Real Image Batch (Team T01)",
    layout: Optional[str] = None,
) -> Path:
    """Save a real-image grid with `<label>: <class_name>` captions."""
    lbls = labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
    mapping = class_mapping or load_class_mapping()
    captions = [f"{int(y)}: {mapping.label_to_name[int(y)]}" for y in lbls]
    return save_image_grid(
        images,
        output_path,
        nrow=nrow,
        title=title,
        captions=captions,
        layout=layout,
    )


def save_prior_sample_grid(
    images: ImageBatch,
    output_path: PathLike,
    *,
    nrow: int = 8,
    title: str = "Prior Samples (z ~ N(0, I))",
    layout: Optional[str] = None,
) -> Path:
    """Save an unconditional prior-sample grid PNG."""
    return save_image_grid(
        images,
        output_path,
        nrow=nrow,
        title=title,
        captions=None,
        layout=layout,
    )


def save_class_conditional_grid(
    images: ImageBatch,
    labels: Union[np.ndarray, torch.Tensor],
    output_path: PathLike,
    *,
    samples_per_class: int = 8,
    class_mapping: Optional[ClassMapping] = None,
    title: str = "Labelled Class Grid (Team T01)",
    layout: Optional[str] = None,
) -> Path:
    """Save a 10-row labelled class grid with each row annotated `<label>: <class_name>`."""
    imgs = to_display_uint8_nhwc(images, layout=layout)
    lbls = labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
    mapping = class_mapping or load_class_mapping()

    n_rows = mapping.num_classes
    n_cols = int(samples_per_class)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(1.55 * n_cols + 2.4, 1.5 * n_rows + 0.6),
        squeeze=False,
    )

    for row_idx, spec in enumerate(mapping.classes):
        cls_pos = np.where(lbls == spec.label)[0]
        for col_idx in range(n_cols):
            ax = axes[row_idx, col_idx]
            if col_idx < len(cls_pos):
                ax.imshow(imgs[int(cls_pos[col_idx])])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if col_idx == 0:
                ax.set_ylabel(
                    f"{spec.label}: {spec.name}",
                    rotation=0,
                    ha="right",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    labelpad=10,
                )

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0.14, 0.0, 1.0, 0.98))
    out = resolve_path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def save_reconstruction_grid(
    originals: ImageBatch,
    reconstructions: ImageBatch,
    output_path: PathLike,
    *,
    extra_reconstructions: Optional[ImageBatch] = None,
    row_labels: Optional[Sequence[str]] = None,
    column_labels: Optional[Sequence[str]] = None,
    title: str = "VAL Reconstructions: Original vs. Reconstruction",
    layout: Optional[str] = None,
) -> Path:
    """Save 2-row (Original vs. Recon) or 3-row (Original vs. Model A vs. Model B) comparison grid."""
    orig = to_display_uint8_nhwc(originals, layout=layout)
    rec_a = to_display_uint8_nhwc(reconstructions, layout=layout)
    rows_data = [orig, rec_a]
    default_names = ["Original", "VAE Recon"]

    if extra_reconstructions is not None:
        rec_b = to_display_uint8_nhwc(extra_reconstructions, layout=layout)
        rows_data.append(rec_b)
        default_names = ["Original", "M1 VAE", "M2 VAE-GAN"]

    n = len(orig)
    if any(len(r) != n for r in rows_data):
        raise ValueError("All reconstruction grid image rows must have equal batch size.")

    names = list(row_labels) if row_labels is not None else default_names
    n_rows = len(rows_data)
    fig, axes = plt.subplots(n_rows, n, figsize=(1.6 * n, 1.8 * n_rows), squeeze=False)

    for r_idx, (r_name, r_imgs) in enumerate(zip(names, rows_data)):
        for c_idx in range(n):
            ax = axes[r_idx, c_idx]
            ax.imshow(r_imgs[c_idx])
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0 and column_labels is not None and c_idx < len(column_labels):
                ax.set_title(column_labels[c_idx], fontsize=8.5)
        axes[r_idx, 0].set_ylabel(r_name, fontsize=10, fontweight="bold")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = resolve_path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out
