"""One-batch overfit sanity check for ConvVAE (Member 2 Guide, Step 6)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import optim

from src.common.utilities import ensure_dir, get_device, resolve_path, set_global_seed
from src.milestone_1.data import create_dataloader
from src.milestone_1.vae.losses import compute_vae_loss
from src.milestone_1.vae.model import ConvVAE


def run_one_batch_overfit_check(
    batch_images: torch.Tensor,
    *,
    model: Optional[ConvVAE] = None,
    steps: int = 120,
    lr: float = 1e-3,
    beta: float = 0.1,
    seed: int = 42,
    device_preference: Optional[str] = None,
    save_grid_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Overfit a ConvVAE on one tiny batch (8-16 images) to verify gradient flow and learning."""
    set_global_seed(seed)
    device = get_device(device_preference)
    vae = (model or ConvVAE(latent_dim=32)).to(device)
    x = batch_images.to(device)

    vae.eval()
    with torch.no_grad():
        recon_before = vae.decode(vae.encode(x)[0]).cpu()

    optimizer = optim.AdamW(vae.parameters(), lr=lr)
    vae.train()
    losses: list[float] = []

    for _ in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        recon, mu, logvar = vae(x)
        loss, _ = compute_vae_loss(recon, x, mu, logvar, beta=beta, recon_loss_type="mse")
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss during one-batch overfit check.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().item()))

    vae.eval()
    with torch.no_grad():
        recon_after = vae.decode(vae.encode(x)[0]).cpu()

    grid_saved: Optional[str] = None
    if save_grid_path is not None:
        out_path = resolve_path(save_grid_path)
        ensure_dir(out_path.parent)
        n_show = min(8, int(x.shape[0]))
        fig, axes = plt.subplots(3, n_show, figsize=(1.6 * n_show, 4.8), squeeze=False)
        orig_np = x[:n_show].detach().cpu().permute(0, 2, 3, 1).numpy().clip(0.0, 1.0)
        bef_np = recon_before[:n_show].permute(0, 2, 3, 1).numpy().clip(0.0, 1.0)
        aft_np = recon_after[:n_show].permute(0, 2, 3, 1).numpy().clip(0.0, 1.0)
        for col in range(n_show):
            axes[0, col].imshow(orig_np[col])
            axes[1, col].imshow(bef_np[col])
            axes[2, col].imshow(aft_np[col])
            for r in range(3):
                axes[r, col].set_xticks([])
                axes[r, col].set_yticks([])
        axes[0, 0].set_ylabel("Original", fontweight="bold")
        axes[1, 0].set_ylabel("Before", fontweight="bold")
        axes[2, 0].set_ylabel("After", fontweight="bold")
        fig.suptitle(
            f"One-Batch Overfit Check ({steps} steps): {losses[0]:.1f} -> {losses[-1]:.1f}",
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        grid_saved = str(out_path)

    return {
        "steps": int(steps),
        "initial_loss": round(losses[0], 4),
        "final_loss": round(losses[-1], 4),
        "loss_ratio": round(losses[-1] / max(losses[0], 1e-8), 4),
        "grid_path": grid_saved,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run ConvVAE one-batch overfit check.")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--grid-out", default="results/figures/m1_vae_overfit_check.png")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    loader = create_dataloader(
        "train",
        batch_size=args.batch_size,
        processed_dir=args.processed_dir,
        splits_dir=args.splits_dir,
        shuffle=False,
    )
    batch_imgs, _ = next(iter(loader))
    res = run_one_batch_overfit_check(
        batch_imgs,
        steps=args.steps,
        lr=args.lr,
        beta=args.beta,
        device_preference=args.device,
        save_grid_path=args.grid_out,
    )
    print(res)


if __name__ == "__main__":
    main()
