"""Standalone checkpoint evaluation script for Milestone 1 ConvVAE models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import torch

from src.common.checkpointing import load_checkpoint
from src.common.data_contracts.contracts import ALLOWED_SPLITS
from src.common.metrics import ReconLossType, evaluate_vae_on_loader
from src.common.utilities import get_device, resolve_path
from src.milestone_1.data import create_dataloader, load_canonical_arrays
from src.milestone_1.vae.model import ConvVAE


def load_vae_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: Optional[torch.device] = None,
) -> Tuple[ConvVAE, dict[str, Any]]:
    """Reconstruct a `ConvVAE` from a saved checkpoint and load weights onto `device`."""
    target_device = device or get_device()
    payload = load_checkpoint(checkpoint_path, map_location=target_device)

    extra = payload.get("extra", {})
    model_cfg = extra.get("model_config") or payload.get("config") or {}
    model = ConvVAE.from_config(model_cfg).to(target_device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def evaluate_vae_checkpoint(
    checkpoint_path: str | Path,
    *,
    split: str = "val",
    processed_dir: str | Path = "data/processed",
    splits_dir: str | Path = "data/splits",
    batch_size: int = 128,
    device_preference: Optional[str] = None,
) -> dict[str, Any]:
    """Load a saved VAE checkpoint and evaluate it on the specified split (`val` or `test`)."""
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"Invalid split {split!r}. Must be one of {ALLOWED_SPLITS}.")

    device = get_device(device_preference)
    model, payload = load_vae_from_checkpoint(checkpoint_path, device=device)
    cfg = payload.get("config", {})
    recon_loss_type: ReconLossType = str(cfg.get("recon_loss_type", "mse")).lower()  # type: ignore[assignment]
    threshold = float(cfg.get("active_unit_threshold", 0.01))

    images, labels = load_canonical_arrays(processed_dir)
    loader = create_dataloader(
        split=split,
        batch_size=batch_size,
        images=images,
        labels=labels,
        splits_dir=splits_dir,
        shuffle=False,
    )
    metrics = evaluate_vae_on_loader(
        model,
        loader,
        device=device,
        recon_loss_type=recon_loss_type,
        active_unit_threshold=threshold,
    )
    metrics["checkpoint"] = str(resolve_path(checkpoint_path))
    metrics["split"] = split
    metrics["epoch"] = int(payload.get("epoch", 0))
    return metrics


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved ConvVAE checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint.")
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=list(ALLOWED_SPLITS),
        help="Dataset split to evaluate (default: val).",
    )
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--splits-dir", type=str, default="data/splits")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    metrics = evaluate_vae_checkpoint(
        args.checkpoint,
        split=args.split,
        processed_dir=args.processed_dir,
        splits_dir=args.splits_dir,
        batch_size=args.batch_size,
        device_preference=args.device,
    )
    summary = {k: v for k, v in metrics.items() if k != "latent_variances"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
