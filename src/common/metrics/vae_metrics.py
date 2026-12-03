"""Shared VAE evaluation metrics (reconstruction, KL, ELBO, active units)."""

from __future__ import annotations

from typing import Any, Literal, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.common.data_contracts.contracts import VAEModelContract

ReconLossType = Literal["mse", "bce"]


def compute_reconstruction_loss_per_sample(
    recon: torch.Tensor,
    target: torch.Tensor,
    *,
    loss_type: ReconLossType = "mse",
) -> torch.Tensor:
    """Compute per-sample reconstruction loss summed over (C, H, W), shape `[B]`."""
    if loss_type == "mse":
        return F.mse_loss(recon, target, reduction="none").sum(dim=(1, 2, 3))
    if loss_type == "bce":
        recon_clamped = recon.clamp(1e-6, 1.0 - 1e-6)
        return F.binary_cross_entropy(recon_clamped, target, reduction="none").sum(
            dim=(1, 2, 3)
        )
    raise ValueError(f"Unsupported recon loss_type {loss_type!r}. Use 'mse' or 'bce'.")


def compute_kl_divergence_per_sample(
    mu: torch.Tensor,
    logvar: torch.Tensor,
) -> torch.Tensor:
    """Compute per-sample KL(q(z|x) || N(0, I)) summed over latent dims, shape `[B]`."""
    return -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)


def compute_active_units(
    mu: torch.Tensor,
    *,
    threshold: float = 0.01,
) -> Tuple[int, torch.Tensor]:
    """Count active latent units via Var_x(E_q[z_u]) > threshold (Burda et al., 2016)."""
    if mu.ndim != 2:
        raise ValueError(f"Expected 2D mu tensor [N, D], got shape {tuple(mu.shape)}")
    if mu.shape[0] < 2:
        variances = torch.zeros(mu.shape[1], dtype=mu.dtype, device=mu.device)
        return 0, variances
    variances = mu.var(dim=0, unbiased=True)
    num_active = int((variances > threshold).sum().item())
    return num_active, variances


@torch.no_grad()
def evaluate_vae_on_loader(
    model: VAEModelContract,
    loader: DataLoader,
    *,
    device: torch.device,
    recon_loss_type: ReconLossType = "mse",
    active_unit_threshold: float = 0.01,
    use_amp: bool = False,
) -> dict[str, Any]:
    """Evaluate a VAE on a DataLoader and report VAL/TEST metrics with beta=1 ELBO."""
    if hasattr(model, "eval"):
        model.eval()

    amp_enabled = bool(use_amp) and device.type == "cuda"
    total_samples = 0
    total_recon_selected = 0.0
    total_recon_mse = 0.0
    total_recon_mse_pixel = 0.0
    total_recon_bce = 0.0
    total_kl = 0.0
    all_mu: list[torch.Tensor] = []

    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        batch_size = int(images.shape[0])
        # Deterministic evaluation: encode -> decode(mu) for repeatable VAL/TEST metrics
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
            mu, logvar = model.encode(images)
            recon = model.decode(mu)

        # Always compute losses & KL in float32 to prevent FP16 exp(logvar)/sum overflow
        recon_f = recon.float()
        images_f = images.float()
        mu_f = mu.float()
        logvar_f = logvar.float()

        mse_per_sample = compute_reconstruction_loss_per_sample(
            recon_f, images_f, loss_type="mse"
        )
        bce_per_sample = compute_reconstruction_loss_per_sample(
            recon_f, images_f, loss_type="bce"
        )
        selected_per_sample = (
            mse_per_sample if recon_loss_type == "mse" else bce_per_sample
        )
        kl_per_sample = compute_kl_divergence_per_sample(mu_f, logvar_f)
        mse_pixel_mean = F.mse_loss(recon_f, images_f, reduction="mean")

        total_samples += batch_size
        total_recon_selected += float(selected_per_sample.sum().item())
        total_recon_mse += float(mse_per_sample.sum().item())
        total_recon_mse_pixel += float(mse_pixel_mean.item()) * batch_size
        total_recon_bce += float(bce_per_sample.sum().item())
        total_kl += float(kl_per_sample.sum().item())
        all_mu.append(mu_f.detach().cpu())

    if total_samples == 0:
        raise ValueError("Cannot evaluate VAE on an empty DataLoader.")

    mu_cat = torch.cat(all_mu, dim=0)
    active_units, latent_variances = compute_active_units(
        mu_cat, threshold=active_unit_threshold
    )
    latent_dim = int(mu_cat.shape[1])
    mean_recon = total_recon_selected / total_samples
    mean_kl = total_kl / total_samples

    return {
        "num_samples": total_samples,
        "recon_loss_type": recon_loss_type,
        "recon_loss": round(mean_recon, 6),
        "recon_mse": round(total_recon_mse / total_samples, 6),
        "recon_mse_per_pixel": round(total_recon_mse_pixel / total_samples, 8),
        "recon_bce": round(total_recon_bce / total_samples, 6),
        "kl_divergence": round(mean_kl, 6),
        "neg_elbo_beta1": round(mean_recon + mean_kl, 6),
        "active_units": active_units,
        "latent_dim": latent_dim,
        "active_units_ratio": round(active_units / max(latent_dim, 1), 6),
        "latent_variances": [round(float(v), 6) for v in latent_variances.tolist()],
    }
