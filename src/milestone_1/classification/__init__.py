"""Milestone 1 classification package (Member 3)."""

from src.milestone_1.classification.dataset import (
    CommonImageAugmentation,
    LatentFeatureDataset,
    build_common_image_augmentation,
    create_image_classification_dataloader,
    create_latent_dataloader,
    ensure_cached_latents,
    load_cached_latents,
)
from src.milestone_1.classification.models import (
    LinearProbe,
    MLPProbe,
    PretrainedResNet18Reference,
    VAEEncoderClassifier,
    build_classifier_from_config,
    load_classifier_from_checkpoint,
    load_vae_encoder_weights,
)
from src.milestone_1.classification.train import (
    build_classifier_optimizer,
    build_classifier_scheduler,
    resolve_classifier_config,
    run_classification_experiment,
    train_classifier,
)

__all__ = [
    "CommonImageAugmentation",
    "LatentFeatureDataset",
    "LinearProbe",
    "MLPProbe",
    "PretrainedResNet18Reference",
    "VAEEncoderClassifier",
    "build_classifier_from_config",
    "build_classifier_optimizer",
    "build_classifier_scheduler",
    "build_common_image_augmentation",
    "create_image_classification_dataloader",
    "create_latent_dataloader",
    "ensure_cached_latents",
    "load_cached_latents",
    "load_classifier_from_checkpoint",
    "load_vae_encoder_weights",
    "resolve_classifier_config",
    "run_classification_experiment",
    "train_classifier",
]
