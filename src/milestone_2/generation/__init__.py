"""Milestone 2 Step 3 latent Gaussian generation, FID/KID, agreement, handoff, and copy check."""

from src.milestone_2.generation.classifier_handoff import (
    FallbackResidualCNN64,
    build_handoff_classifier,
    get_current_git_commit,
    load_trained_handoff_classifier,
)
from src.milestone_2.generation.latent_distributions import (
    ClassConditionalLatentDistribution,
    LatentDecoderGenerator,
    encode_train_latent_codes,
    fit_regularized_gaussian,
)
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
    "FallbackResidualCNN64",
    "build_handoff_classifier",
    "get_current_git_commit",
    "load_trained_handoff_classifier",
    "ClassConditionalLatentDistribution",
    "LatentDecoderGenerator",
    "encode_train_latent_codes",
    "fit_regularized_gaussian",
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
