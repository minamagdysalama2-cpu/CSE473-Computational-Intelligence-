"""Load a trained ConvVAE checkpoint and deterministically export latent representations.

Provides the Member 2 -> Member 3 handoff interface:
- Encodes unaugmented images across requested splits ('train', 'train_10pct', 'val', 'test')
  using deterministic posterior means `mu` (never sampled `z`).
- Preserves exact split ordering and stores `canonical_indices` alongside `mu`, `logvar`,
  and `labels` in `.npz` archives plus a machine-readable `latents_manifest.json`.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch

from src.common.data_contracts.contracts import ALLOWED_SPLITS
from src.common.utilities import compute_sha256, ensure_dir, get_device, resolve_path
from src.milestone_1.data import create_dataloader, load_canonical_arrays, load_split_indices
from src.milestone_1.vae.evaluate import load_vae_from_checkpoint
from src.milestone_1.vae.model import ConvVAE


@torch.no_grad()
def extract_split_latents(
    model: ConvVAE,
    split: str,
    *,
    images: np.ndarray,
    labels: np.ndarray,
    splits_dir: str | Path = "data/splits",
    batch_size: int = 128,
    device: Optional[torch.device] = None,
) -> dict[str, Any]:
    """Deterministically encode all unaugmented images of `split` into posterior means `mu`."""
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"Invalid split {split!r}. Must be one of {ALLOWED_SPLITS}.")

    dev = device or get_device()
    model.eval()
    expected_indices = load_split_indices(splits_dir, split)

    loader = create_dataloader(
        split=split,
        batch_size=batch_size,
        images=images,
        labels=labels,
        splits_dir=splits_dir,
        shuffle=False,
        transform=None,
        return_index=True,
    )

    mus: list[np.ndarray] = []
    logvars: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    canon_indices: list[np.ndarray] = []

    for batch_imgs, batch_y, batch_idx in loader:
        mu, logvar = model.encode(batch_imgs.to(dev))
        mus.append(mu.detach().cpu().numpy().astype(np.float32, copy=False))
        logvars.append(logvar.detach().cpu().numpy().astype(np.float32, copy=False))
        ys.append(batch_y.detach().cpu().numpy().astype(np.int64, copy=False))
        canon_indices.append(batch_idx.detach().cpu().numpy().astype(np.int64, copy=False))

    mu_arr = np.concatenate(mus, axis=0)
    logvar_arr = np.concatenate(logvars, axis=0)
    labels_arr = np.concatenate(ys, axis=0)
    indices_arr = np.concatenate(canon_indices, axis=0)

    if not np.array_equal(indices_arr, expected_indices):
        raise RuntimeError(
            f"Exported canonical indices for split {split!r} do not match frozen split file."
        )

    return {
        "split": split,
        "mu": mu_arr,
        "logvar": logvar_arr,
        "labels": labels_arr,
        "canonical_indices": indices_arr,
    }


def export_latent_representations(
    checkpoint_path: str | Path,
    *,
    splits: Sequence[str] = ALLOWED_SPLITS,
    processed_dir: str | Path = "data/processed",
    splits_dir: str | Path = "data/splits",
    output_dir: str | Path = "data/processed/vae_latents",
    batch_size: int = 128,
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    device_preference: Optional[str] = None,
) -> dict[str, Any]:
    """Load a trained ConvVAE checkpoint and export `.npz` latent arrays + manifest per split."""
    dev = get_device(device_preference)
    ckpt_resolved = resolve_path(checkpoint_path)
    model, payload = load_vae_from_checkpoint(ckpt_resolved, device=dev)
    ckpt_sha = compute_sha256(ckpt_resolved)

    if images is None or labels is None:
        images, labels = load_canonical_arrays(processed_dir)

    out_dir = ensure_dir(resolve_path(output_dir))
    split_summaries: dict[str, Any] = {}

    for split_name in splits:
        data = extract_split_latents(
            model,
            split_name,
            images=images,
            labels=labels,
            splits_dir=splits_dir,
            batch_size=batch_size,
            device=dev,
        )
        npz_path = out_dir / f"{split_name}_latents.npz"
        np.savez(
            npz_path,
            mu=data["mu"],
            logvar=data["logvar"],
            labels=data["labels"],
            canonical_indices=data["canonical_indices"],
        )
        split_summaries[split_name] = {
            "file": npz_path.name,
            "num_samples": int(len(data["labels"])),
            "latent_dim": int(data["mu"].shape[1]),
            "mu_dtype": str(data["mu"].dtype),
            "sha256": compute_sha256(npz_path),
        }

    manifest: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_path": str(ckpt_resolved),
        "checkpoint_sha256": ckpt_sha,
        "checkpoint_epoch": int(payload.get("epoch", 0)),
        "latent_dim": int(model.latent_dim),
        "representation": "posterior_mean_mu_deterministic",
        "model_config": model.model_config(),
        "splits": split_summaries,
    }
    manifest_path = out_dir / "latents_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Export deterministic ConvVAE latent means (mu) for frozen Team T01 splits."
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Selected VAE .pt checkpoint.")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(ALLOWED_SPLITS),
        choices=list(ALLOWED_SPLITS),
        help="Splits to encode (default: all four frozen splits).",
    )
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--splits-dir", type=str, default="data/splits")
    parser.add_argument("--output-dir", type=str, default="data/processed/vae_latents")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    manifest = export_latent_representations(
        args.checkpoint,
        splits=args.splits,
        processed_dir=args.processed_dir,
        splits_dir=args.splits_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        device_preference=args.device,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
