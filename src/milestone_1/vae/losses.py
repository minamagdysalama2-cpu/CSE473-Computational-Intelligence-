"""VAE loss functions, KL warm-up scheduling, and ELBO computation."""

from __future__ import annotations

from typing import Tuple

import torch

from src.common.metrics.vae_metrics import (
    ReconLossType,
    compute_kl_divergence_per_sample,
    compute_reconstruction_loss_per_sample,
)


def compute_kl_beta(
    epoch: int,
    *,
    target_beta: float,
    warmup_epochs: int = 0,
) -> float:
    """Compute effective KL weight for 1-based `epoch` using linear warm-up."""
    if epoch < 1:
        raise ValueError(f"epoch must be >= 1, got {epoch}")
    if warmup_epochs <= 0:
        return float(target_beta)
    ramp = min(1.0, float(epoch) / float(warmup_epochs))
    return float(target_beta) * ramp


def compute_vae_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    *,
    beta: float = 1.0,
    recon_loss_type: ReconLossType = "mse",
) -> Tuple[torch.Tensor, dict[str, float]]:
    """Compute scalar VAE training loss and detached diagnostic components.

    Returns `(total_loss, stats)` where:
    - `total_loss = mean_recon + beta * mean_kl`
    - `stats["neg_elbo_beta1"] = mean_recon + mean_kl` (always beta=1 for fair reporting)
    """
    recon_per_sample = compute_reconstruction_loss_per_sample(
        recon, target, loss_type=recon_loss_type
    )
    kl_per_sample = compute_kl_divergence_per_sample(mu, logvar)

    mean_recon = recon_per_sample.mean()
    mean_kl = kl_per_sample.mean()
    total_loss = mean_recon + float(beta) * mean_kl
    neg_elbo_beta1 = mean_recon + mean_kl

    stats = {
        "loss": float(total_loss.detach().item()),
        "recon_loss": float(mean_recon.detach().item()),
        "kl_divergence": float(mean_kl.detach().item()),
        "neg_elbo_beta1": float(neg_elbo_beta1.detach().item()),
        "effective_beta": float(beta),
    }
    return total_loss, stats
