"""Milestone 2 from-scratch VAE-GAN discriminator, adversarial trainer, and representation comparisons."""

from src.milestone_2.vae_gan.compare import (
    compare_vae_and_vaegan,
    run_linear_probe_comparison,
    save_manifest_interpolation_comparison,
)
from src.milestone_2.vae_gan.losses import (
    compute_discriminator_feature_matching_loss,
    compute_discriminator_loss,
    compute_r1_gradient_penalty,
    compute_vaegan_generator_losses,
)
from src.milestone_2.vae_gan.model import (
    DEFAULT_DISC_CHANNELS,
    VAEGAN,
    ConvDiscriminator,
    build_vaegan_from_config,
    load_vaegan_from_checkpoint,
)
from src.milestone_2.vae_gan.train import (
    plot_vaegan_training_curves,
    resolve_vaegan_experiment_config,
    train_vae_gan,
)

__all__ = [
    "DEFAULT_DISC_CHANNELS",
    "ConvDiscriminator",
    "VAEGAN",
    "build_vaegan_from_config",
    "load_vaegan_from_checkpoint",
    "compute_r1_gradient_penalty",
    "compute_discriminator_loss",
    "compute_discriminator_feature_matching_loss",
    "compute_vaegan_generator_losses",
    "plot_vaegan_training_curves",
    "resolve_vaegan_experiment_config",
    "train_vae_gan",
    "run_linear_probe_comparison",
    "save_manifest_interpolation_comparison",
    "compare_vae_and_vaegan",
]
