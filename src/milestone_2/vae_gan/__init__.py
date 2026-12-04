"""Milestone 2 VAE-GAN model, losses, training loop, and comparison utilities."""

from src.milestone_2.vae_gan.losses import (
    compute_discriminator_loss,
    compute_feature_matching_loss,
    compute_generator_adversarial_loss,
    compute_vae_gan_generator_loss,
)
from src.milestone_2.vae_gan.model import ConvDiscriminator, VAEGAN
from src.milestone_2.vae_gan.sample import (
    run_linear_probe_comparison,
    run_vae_gan_evaluation_and_export,
    save_failure_cases_montage,
    save_side_by_side_interpolations,
    save_vae_gan_training_curves,
    write_table_2_3_generation,
    write_table_2_4_representation,
)
from src.milestone_2.vae_gan.train import (
    load_vae_gan_from_checkpoint,
    save_vae_gan_checkpoint,
    train_vae_gan,
    train_vae_gan_step,
)

__all__ = [
    "ConvDiscriminator",
    "VAEGAN",
    "compute_discriminator_loss",
    "compute_feature_matching_loss",
    "compute_generator_adversarial_loss",
    "compute_vae_gan_generator_loss",
    "load_vae_gan_from_checkpoint",
    "run_linear_probe_comparison",
    "run_vae_gan_evaluation_and_export",
    "save_failure_cases_montage",
    "save_side_by_side_interpolations",
    "save_vae_gan_checkpoint",
    "save_vae_gan_training_curves",
    "train_vae_gan",
    "train_vae_gan_step",
    "write_table_2_3_generation",
    "write_table_2_4_representation",
]
