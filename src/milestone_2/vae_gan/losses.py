"""From-scratch adversarial, feature-matching, and reconstruction losses for VAE-GAN."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from src.common.metrics.vae_metrics import (
    ReconLossType,
    compute_kl_divergence_per_sample,
    compute_reconstruction_loss_per_sample,
)


def compute_discriminator_loss(
    d_real_logits: torch.Tensor,
    d_fake_recon_logits: torch.Tensor,
    *,
    d_fake_prior_logits: Optional[torch.Tensor] = None,
    real_label_smoothing: float = 0.9,
) -> Tuple[torch.Tensor, dict[str, float]]:
    """Non-saturating logistic discriminator loss with one-sided label smoothing (no pretrained nets)."""
    real_logits = d_real_logits.float()
    fake_recon = d_fake_recon_logits.float()

    loss_real = F.binary_cross_entropy_with_logits(
        real_logits, torch.full_like(real_logits, float(real_label_smoothing))
    )
    loss_fake_recon = F.binary_cross_entropy_with_logits(fake_recon, torch.zeros_like(fake_recon))

    if d_fake_prior_logits is not None:
        fake_prior = d_fake_prior_logits.float()
        loss_fake_prior = F.binary_cross_entropy_with_logits(fake_prior, torch.zeros_like(fake_prior))
        loss_fake = 0.5 * (loss_fake_recon + loss_fake_prior)
        fake_all = torch.cat([fake_recon, fake_prior], dim=0)
    else:
        loss_fake = loss_fake_recon
        fake_all = fake_recon

    d_loss = loss_real + loss_fake
    with torch.no_grad():
        real_acc = float((real_logits > 0.0).float().mean().item())
        fake_acc = float((fake_all < 0.0).float().mean().item())

    return d_loss, {
        "d_loss": float(d_loss.detach().item()),
        "d_real_loss": float(loss_real.detach().item()),
        "d_fake_loss": float(loss_fake.detach().item()),
        "d_real_acc": real_acc,
        "d_fake_acc": fake_acc,
    }


def compute_feature_matching_loss(
    real_features: Sequence[torch.Tensor],
    fake_features: Sequence[torch.Tensor],
) -> torch.Tensor:
    """L1 distance across internal intermediate maps of our from-scratch Discriminator."""
    if len(real_features) == 0 or len(real_features) != len(fake_features):
        raise ValueError("Feature lists must be non-empty and match in length.")
    losses = [F.l1_loss(fk.float(), rl.detach().float()) for rl, fk in zip(real_features, fake_features)]
    return torch.stack(losses).mean()


def compute_generator_adversarial_loss(
    d_recon_logits: torch.Tensor,
    *,
    d_prior_logits: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Non-saturating generator BCE-with-logits loss toward target 1.0."""
    rec = d_recon_logits.float()
    l_rec = F.binary_cross_entropy_with_logits(rec, torch.ones_like(rec))
    if d_prior_logits is not None:
        pri = d_prior_logits.float()
        l_pri = F.binary_cross_entropy_with_logits(pri, torch.ones_like(pri))
        return 0.5 * (l_rec + l_pri)
    return l_rec


def compute_vae_gan_generator_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    d_recon_logits: torch.Tensor,
    *,
    d_prior_logits: Optional[torch.Tensor] = None,
    real_features: Optional[Sequence[torch.Tensor]] = None,
    recon_features: Optional[Sequence[torch.Tensor]] = None,
    lambda_recon: float = 1.0,
    beta_kl: float = 1.0,
    lambda_adv: float = 2.0,
    lambda_fm: float = 5.0,
    recon_loss_type: ReconLossType = "mse",
) -> Tuple[torch.Tensor, dict[str, float]]:
    """Weighted sum: `lambda_recon * recon + beta_kl * kl + lambda_adv * adv + lambda_fm * fm`."""
    recon_loss = compute_reconstruction_loss_per_sample(
        recon.float(), target.float(), loss_type=recon_loss_type
    ).mean()
    kl_loss = compute_kl_divergence_per_sample(mu.float(), logvar.float()).mean()
    adv_loss = compute_generator_adversarial_loss(d_recon_logits, d_prior_logits=d_prior_logits)

    if real_features is not None and recon_features is not None:
        fm_loss = compute_feature_matching_loss(real_features, recon_features)
    else:
        fm_loss = torch.zeros((), device=recon.device, dtype=torch.float32)

    total = (
        float(lambda_recon) * recon_loss
        + float(beta_kl) * kl_loss
        + float(lambda_adv) * adv_loss
        + float(lambda_fm) * fm_loss
    )
    stats = {
        "g_total_loss": float(total.detach().item()),
        "recon_loss": float(recon_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "g_adv_loss": float(adv_loss.detach().item()),
        "fm_loss": float(fm_loss.detach().item()),
    }
    return total, stats
