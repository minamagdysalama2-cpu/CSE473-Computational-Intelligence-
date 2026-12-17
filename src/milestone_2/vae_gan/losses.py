"""Explicit objective terms and weights for Milestone 2 from-scratch VAE-GAN training.

No pretrained perceptual networks (e.g. VGG, LPIPS, Inception) are ever used here.

Objective summary:
1. Discriminator Loss (`L_D`):
   `L_D = 0.5 * [BCEWithLogits(D(x_real), y_real) + 0.5 * (BCEWithLogits(D(x_recon), y_fake) + BCEWithLogits(D(x_prior), y_fake))] + 0.5 * r1_gamma * ||grad_x D(x_real)||^2`
   (when `include_prior_fakes=False`, fake loss is `BCEWithLogits(D(x_recon), y_fake)`).
   One-sided label smoothing sets `y_real = real_label` (default `0.9`) and `y_fake = 0.0`.

2. Encoder + Decoder Loss (`L_{E,G}`):
   `L_{E,G} = lambda_recon * L_recon(x, x_recon) + beta(t) * KL(q(z|x) || N(0, I)) + lambda_fm * L_fm(D_feats(x), D_feats(x_recon)) + lambda_adv * L_adv(D(x_recon), D(x_prior))`
   where `L_fm` matches intermediate activations of our own from-scratch `ConvDiscriminator`
   and `L_adv` is non-saturating logistic GAN loss `BCEWithLogits(D(x_fake), 1.0)`.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from src.common.metrics.vae_metrics import (
    ReconLossType,
    compute_kl_divergence_per_sample,
    compute_reconstruction_loss_per_sample,
)


def compute_r1_gradient_penalty(
    real_logits: torch.Tensor,
    real_images: torch.Tensor,
) -> torch.Tensor:
    """Compute zero-centered R1 gradient penalty `||grad_x sum(D(x_real))||_2^2` per sample."""
    grads = torch.autograd.grad(
        outputs=real_logits.sum(),
        inputs=real_images,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    return grads.flatten(1).pow(2).sum(dim=1).mean()


def compute_discriminator_loss(
    real_logits: torch.Tensor,
    recon_fake_logits: torch.Tensor,
    *,
    prior_fake_logits: Optional[torch.Tensor] = None,
    real_label: float = 0.9,
    fake_label: float = 0.0,
    r1_penalty: Optional[torch.Tensor] = None,
    r1_gamma: float = 0.0,
) -> Tuple[torch.Tensor, dict[str, float]]:
    """Compute discriminator adversarial loss + diagnostics (`p_real`, `p_fake`, accuracies)."""
    r_logits = real_logits.float()
    f_rec_logits = recon_fake_logits.float()

    real_targets = torch.full_like(r_logits, float(real_label))
    fake_rec_targets = torch.full_like(f_rec_logits, float(fake_label))

    loss_real = F.binary_cross_entropy_with_logits(r_logits, real_targets)
    loss_fake_rec = F.binary_cross_entropy_with_logits(f_rec_logits, fake_rec_targets)

    if prior_fake_logits is not None:
        f_pri_logits = prior_fake_logits.float()
        fake_pri_targets = torch.full_like(f_pri_logits, float(fake_label))
        loss_fake_pri = F.binary_cross_entropy_with_logits(f_pri_logits, fake_pri_targets)
        loss_fake = 0.5 * (loss_fake_rec + loss_fake_pri)
        all_fake_logits = torch.cat([f_rec_logits.detach(), f_pri_logits.detach()], dim=0)
    else:
        loss_fake = loss_fake_rec
        all_fake_logits = f_rec_logits.detach()

    total_d = 0.5 * (loss_real + loss_fake)
    r1_val = 0.0
    if r1_penalty is not None and float(r1_gamma) > 0.0:
        r1_term = 0.5 * float(r1_gamma) * r1_penalty.float()
        total_d = total_d + r1_term
        r1_val = float(r1_penalty.detach().item())

    with torch.no_grad():
        p_real = torch.sigmoid(r_logits.detach())
        p_fake = torch.sigmoid(all_fake_logits)
        d_real_acc = float((p_real >= 0.5).float().mean().item())
        d_fake_acc = float((p_fake < 0.5).float().mean().item())

    stats = {
        "d_loss": float(total_d.detach().item()),
        "d_loss_real": float(loss_real.detach().item()),
        "d_loss_fake": float(loss_fake.detach().item()),
        "d_r1_penalty": r1_val,
        "p_real_mean": float(p_real.mean().item()),
        "p_fake_mean": float(p_fake.mean().item()),
        "d_real_acc": d_real_acc,
        "d_fake_acc": d_fake_acc,
    }
    return total_d, stats


def compute_discriminator_feature_matching_loss(
    real_features: Sequence[torch.Tensor],
    recon_features: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Mean L1 distance across intermediate layers of our from-scratch `ConvDiscriminator`."""
    if not real_features or len(real_features) != len(recon_features):
        raise ValueError("real_features and recon_features must be non-empty lists of equal length.")
    layer_losses = [
        F.l1_loss(f_rec.float(), f_real.detach().float())
        for f_real, f_rec in zip(real_features, recon_features)
    ]
    return torch.stack(layer_losses).mean()


def compute_vaegan_generator_losses(
    *,
    recon_images: torch.Tensor,
    target_images: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    recon_fake_logits: torch.Tensor,
    prior_fake_logits: Optional[torch.Tensor] = None,
    real_disc_features: Optional[Sequence[torch.Tensor]] = None,
    recon_disc_features: Optional[Sequence[torch.Tensor]] = None,
    recon_loss_type: ReconLossType = "mse",
    lambda_recon: float = 1.0,
    beta: float = 1.0,
    lambda_adv: float = 1.5,
    lambda_fm: float = 2.0,
) -> Tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute decomposed VAE+FM loss and adversarial loss for flexible encoder/decoder routing.

     Note on scaling: `compute_reconstruction_loss_per_sample` sums over `3*64*64 = 12,288` pixels
    (matching Milestone 1 ELBO conventions, ~150-250), whereas `L_adv` is `~0.7-2.0` and `L_fm`
    is `~0.05-0.3`, so `lambda_adv` / `lambda_fm` in `[0.5, 10.0]` provide balanced perceptual pull
    without destabilizing pixel fidelity.

    Returns `(vae_and_fm_loss, scaled_adv_loss, stats_dict)`.
    """
    recon_f = recon_images.float()
    target_f = target_images.float()
    mu_f = mu.float()
    logvar_f = logvar.float()

    recon_sum = compute_reconstruction_loss_per_sample(
        recon_f, target_f, loss_type=recon_loss_type
    ).mean()
    recon_mse_pixel = F.mse_loss(recon_f, target_f, reduction="mean")
    kl_mean = compute_kl_divergence_per_sample(mu_f, logvar_f).mean()

    fm_raw = torch.zeros((), dtype=torch.float32, device=recon_f.device)
    if (
        real_disc_features is not None
        and recon_disc_features is not None
        and float(lambda_fm) > 0.0
    ):
        fm_raw = compute_discriminator_feature_matching_loss(real_disc_features, recon_disc_features)

    rec_logits_f = recon_fake_logits.float()
    adv_recon = F.binary_cross_entropy_with_logits(rec_logits_f, torch.ones_like(rec_logits_f))
    if prior_fake_logits is not None:
        pri_logits_f = prior_fake_logits.float()
        adv_prior = F.binary_cross_entropy_with_logits(pri_logits_f, torch.ones_like(pri_logits_f))
        adv_raw = 0.5 * (adv_recon + adv_prior)
    else:
        adv_raw = adv_recon

    vae_fm_loss = (
        float(lambda_recon) * recon_sum
        + float(beta) * kl_mean
        + float(lambda_fm) * fm_raw
    )
    scaled_adv_loss = float(lambda_adv) * adv_raw
    total_eg = vae_fm_loss + scaled_adv_loss

    stats = {
        "eg_total_loss": float(total_eg.detach().item()),
        "recon_loss": float(recon_sum.detach().item()),
        "recon_mse_per_pixel": float(recon_mse_pixel.detach().item()),
        "kl_divergence": float(kl_mean.detach().item()),
        "neg_elbo_beta1": float((recon_sum + kl_mean).detach().item()),
        "g_adv_loss_raw": float(adv_raw.detach().item()),
        "g_adv_loss_weighted": float(scaled_adv_loss.detach().item()),
        "fm_loss_raw": float(fm_raw.detach().item()),
        "fm_loss_weighted": float((float(lambda_fm) * fm_raw).detach().item()),
        "lambda_recon": float(lambda_recon),
        "effective_beta": float(beta),
        "lambda_adv": float(lambda_adv),
        "lambda_fm": float(lambda_fm),
    }
    return vae_fm_loss, scaled_adv_loss, stats
