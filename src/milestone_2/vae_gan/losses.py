"""Adversarial, reconstruction, KL, and from-scratch feature-matching losses for VAE-GAN.

All loss computations force `float32` so FP16 AMP never overflows `exp(logvar)`,
summed reconstruction MSE, or BCE-with-logits.
Strictly NO pretrained networks (e.g., VGG/LPIPS) are used anywhere in training losses.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn.functional as F

from src.common.metrics.vae_metrics import ReconLossType
from src.milestone_1.vae.losses import compute_vae_loss


def compute_discriminator_loss(
    d_real_logits: torch.Tensor,
    d_fake_recon_logits: torch.Tensor,
    *,
    d_fake_prior_logits: torch.Tensor | None = None,
    real_label_smoothing: float = 0.9,
) -> Tuple[torch.Tensor, dict[str, float]]:
    """Compute non-saturating logistic discriminator loss with one-sided label smoothing.

    Real targets use `real_label_smoothing` (e.g., 0.9); fake targets use `0.0`.
    """
    real_logits = d_real_logits.float()
    fake_recon_logits = d_fake_recon_logits.float()

    real_targets = torch.full_like(real_logits, float(real_label_smoothing))
    fake_recon_targets = torch.zeros_like(fake_recon_logits)

    loss_real = F.binary_cross_entropy_with_logits(real_logits, real_targets)
    loss_fake_recon = F.binary_cross_entropy_with_logits(fake_recon_logits, fake_recon_targets)

    if d_fake_prior_logits is not None:
        fake_prior_logits = d_fake_prior_logits.float()
        fake_prior_targets = torch.zeros_like(fake_prior_logits)
        loss_fake_prior = F.binary_cross_entropy_with_logits(fake_prior_logits, fake_prior_targets)
        loss_fake = 0.5 * (loss_fake_recon + loss_fake_prior)
        fake_all_logits = torch.cat([fake_recon_logits, fake_prior_logits], dim=0)
    else:
        loss_fake = loss_fake_recon
        fake_all_logits = fake_recon_logits

    d_loss = loss_real + loss_fake

    with torch.no_grad():
        real_acc = float((real_logits > 0.0).float().mean().item())
        fake_acc = float((fake_all_logits < 0.0).float().mean().item())

    stats = {
        "d_loss": float(d_loss.detach().item()),
        "d_real_loss": float(loss_real.detach().item()),
        "d_fake_loss": float(loss_fake.detach().item()),
        "d_real_logit_mean": float(real_logits.detach().mean().item()),
        "d_fake_logit_mean": float(fake_all_logits.detach().mean().item()),
        "d_real_acc": real_acc,
        "d_fake_acc": fake_acc,
    }
    return d_loss, stats


def compute_feature_matching_loss(
    real_features: Sequence[torch.Tensor],
    fake_features: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Compute L1 feature-matching loss across our own from-scratch discriminator layers."""
    if len(real_features) != len(fake_features) or len(real_features) == 0:
        raise ValueError(
            f"Feature lists must be non-empty with equal length, got {len(real_features)} and {len(fake_features)}."
        )
    terms = [
        F.l1_loss(fake_f.float(), real_f.detach().float())
        for real_f, fake_f in zip(real_features, fake_features)
    ]
    return torch.stack(terms).mean()


def compute_generator_adversarial_loss(
    d_recon_logits: torch.Tensor,
    *,
    d_prior_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute non-saturating generator adversarial loss `-log(sigmoid(D(fake)))`."""
    recon_logits = d_recon_logits.float()
    loss_recon_adv = F.binary_cross_entropy_with_logits(
        recon_logits, torch.ones_like(recon_logits)
    )
    if d_prior_logits is not None:
        prior_logits = d_prior_logits.float()
        loss_prior_adv = F.binary_cross_entropy_with_logits(
            prior_logits, torch.ones_like(prior_logits)
        )
        return 0.5 * (loss_recon_adv + loss_prior_adv)
    return loss_recon_adv


def compute_vae_gan_generator_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    d_recon_logits: torch.Tensor,
    *,
    d_prior_logits: torch.Tensor | None = None,
    real_features: Sequence[torch.Tensor] | None = None,
    recon_features: Sequence[torch.Tensor] | None = None,
    lambda_recon: float = 1.0,
    beta_kl: float = 1.0,
    lambda_adv: float = 2.0,
    lambda_fm: float = 5.0,
    recon_loss_type: ReconLossType = "mse",
) -> Tuple[torch.Tensor, dict[str, float]]:
    """Compute combined VAE-GAN generator/encoder loss in float32.

    `total_g_loss = lambda_recon * recon_loss + beta_kl * kl_loss
                    + lambda_adv * g_adv_loss + lambda_fm * fm_loss`
    """
    recon_f = recon.float()
    target_f = target.float()
    mu_f = mu.float()
    logvar_f = logvar.float()

    # compute_vae_loss returns mean_recon + beta * mean_kl
    _, vae_stats = compute_vae_loss(
        recon_f,
        target_f,
        mu_f,
        logvar_f,
        beta=1.0,
        recon_loss_type=recon_loss_type,
    )
    # Recompute differentiable scalar recon and kl explicitly for clean weighting
    from src.common.metrics.vae_metrics import (
        compute_kl_divergence_per_sample,
        compute_reconstruction_loss_per_sample,
    )

    mean_recon = compute_reconstruction_loss_per_sample(
        recon_f, target_f, loss_type=recon_loss_type
    ).mean()
    mean_kl = compute_kl_divergence_per_sample(mu_f, logvar_f).mean()

    g_adv = compute_generator_adversarial_loss(
        d_recon_logits, d_prior_logits=d_prior_logits
    )

    if (
        float(lambda_fm) > 0.0
        and real_features is not None
        and recon_features is not None
    ):
        fm_loss = compute_feature_matching_loss(real_features, recon_features)
    else:
        fm_loss = torch.zeros((), dtype=torch.float32, device=recon_f.device)

    total_g_loss = (
        float(lambda_recon) * mean_recon
        + float(beta_kl) * mean_kl
        + float(lambda_adv) * g_adv
        + float(lambda_fm) * fm_loss
    )

    stats = {
        "total_g_loss": float(total_g_loss.detach().item()),
        "recon_loss": float(mean_recon.detach().item()),
        "kl_divergence": float(mean_kl.detach().item()),
        "neg_elbo_beta1": float(vae_stats["neg_elbo_beta1"]),
        "g_adv_loss": float(g_adv.detach().item()),
        "fm_loss": float(fm_loss.detach().item()),
    }
    return total_g_loss, stats
