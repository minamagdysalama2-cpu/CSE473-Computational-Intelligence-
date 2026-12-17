"""Milestone 2 image generation, latent Gaussian modeling, and evaluation metrics."""

from src.milestone_2.generation.classifier_handoff import (
    FallbackResidualCNN64,
    build_handoff_classifier,
    get_current_git_commit,
    load_trained_handoff_classifier,
)
from src.milestone_2.generation.latent_distributions import (
    ClassConditionalLatentDistribution,
    FittedLatentGaussian,
    LatentDecoderGenerator,
    encode_train_latent_codes,
    fit_regularized_gaussian,
)
from src.milestone_2.generation.metrics import (
    InceptionPool3Extractor,
    compute_fid_and_kid,
    compute_fid_from_features,
    compute_kid_from_features,
    evaluate_classifier_agreement,
    run_copy_check,
    save_copy_check_figure,
    save_prior_vs_fitted_grid,
    save_representative_failures_grid,
)
from src.milestone_2.generation.run_generation import run_vae_generation_study

__all__ = [
    "FallbackResidualCNN64",
    "build_handoff_classifier",
    "get_current_git_commit",
    "load_trained_handoff_classifier",
    "ClassConditionalLatentDistribution",
    "FittedLatentGaussian",
    "LatentDecoderGenerator",
    "encode_train_latent_codes",
    "fit_regularized_gaussian",
    "InceptionPool3Extractor",
    "compute_fid_and_kid",
    "compute_fid_from_features",
    "compute_kid_from_features",
    "evaluate_classifier_agreement",
    "run_copy_check",
    "save_copy_check_figure",
    "save_prior_vs_fitted_grid",
    "save_representative_failures_grid",
    "run_vae_generation_study",
]
