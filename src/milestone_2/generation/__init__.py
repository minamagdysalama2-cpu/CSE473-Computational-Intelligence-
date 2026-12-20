"""Milestone 2 Step 3 latent Gaussian generation, FID/KID, agreement, and copy check."""

from src.milestone_2.generation.metrics import (
    InceptionFeatureExtractor,
    compute_fid_from_features,
    compute_fid_kid_from_images,
    compute_kid_from_features,
    evaluate_classifier_agreement,
    run_copy_check,
    save_copy_check_grid,
)
from src.milestone_2.generation.sampler import (
    ClassConditionalLatentGaussian,
    DecoderGenerator,
    FittedLatentGaussian,
    encode_split_latent_means,
)

__all__ = [
    "DecoderGenerator",
    "FittedLatentGaussian",
    "ClassConditionalLatentGaussian",
    "encode_split_latent_means",
    "InceptionFeatureExtractor",
    "compute_fid_from_features",
    "compute_kid_from_features",
    "compute_fid_kid_from_images",
    "evaluate_classifier_agreement",
    "run_copy_check",
    "save_copy_check_grid",
]
