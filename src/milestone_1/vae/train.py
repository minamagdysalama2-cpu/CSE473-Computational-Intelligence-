"""CLI and module entrypoint for Milestone 1 VAE training (delegates to vae_trainer.py)."""

from src.milestone_1.training.vae_trainer import (
    main,
    resolve_experiment_config,
    train_vae_experiment,
)

__all__ = [
    "main",
    "resolve_experiment_config",
    "train_vae_experiment",
]

if __name__ == "__main__":
    main()
