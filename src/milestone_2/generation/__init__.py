"""Milestone 2 VAE generation, sampling, visualization, and FID/KID evaluation utilities."""

from src.milestone_2.generation.image_grids import (
    save_class_conditional_grid,
    save_image_grid,
    save_reconstruction_comparison_grid,
    to_display_uint8_nhwc,
)
from src.milestone_2.generation.metrics import (
    InceptionFeatureExtractor,
    compute_fid_from_features,
    compute_fid_kid_from_images,
    compute_kid_from_features,
    evaluate_classifier_agreement,
)
from src.milestone_2.generation.model import (
    ClassConditionalLatentGaussian,
    VAEGeneratorWrapper,
)
from src.milestone_2.generation.sample import run_vae_generation_pipeline
from src.milestone_2.generation.train import fit_class_conditional_samplers_from_config

__all__ = [
    "ClassConditionalLatentGaussian",
    "InceptionFeatureExtractor",
    "VAEGeneratorWrapper",
    "compute_fid_from_features",
    "compute_fid_kid_from_images",
    "compute_kid_from_features",
    "evaluate_classifier_agreement",
    "fit_class_conditional_samplers_from_config",
    "run_vae_generation_pipeline",
    "save_class_conditional_grid",
    "save_image_grid",
    "save_reconstruction_comparison_grid",
    "to_display_uint8_nhwc",
]
