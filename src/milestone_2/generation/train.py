"""Fit and persist class-conditional latent Gaussian samplers for Milestone 2.

Fits strictly on `TRAIN` (`train_100pct`) and/or `TRAIN_10%` (`train_10pct`)
posterior means `mu`, verifying canonical split indices to guarantee zero VAL/TEST
or 10%-regime label leakage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch

from src.common.utilities.config import load_yaml_config
from src.common.utilities.device import get_device
from src.common.utilities.paths import PathLike, resolve_path
from src.milestone_1.data.dataset import load_canonical_arrays
from src.milestone_1.data.splits import load_all_splits
from src.milestone_1.vae.encode import extract_split_latents
from src.milestone_1.vae.evaluate import load_vae_from_checkpoint
from src.milestone_2.data.synthetic_dataset import assert_no_val_test_leakage
from src.milestone_2.generation.model import ClassConditionalLatentGaussian


def _load_or_extract_split_mu(
    *,
    split: str,
    latents_npz: Optional[PathLike],
    checkpoint_path: Optional[PathLike],
    model: Optional[torch.nn.Module],
    processed_dir: PathLike,
    splits_dir: PathLike,
    batch_size: int = 128,
    device: Optional[torch.device] = None,
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load verified split latent means `(mu, labels, canonical_indices)` or encode on the fly."""
    splits = load_all_splits(splits_dir)
    expected_indices = splits[split]

    if latents_npz is not None:
        npz_resolved = resolve_path(latents_npz)
        if npz_resolved.is_file():
            data = np.load(npz_resolved, allow_pickle=False)
            mu = np.asarray(data["mu"], dtype=np.float32)
            lbls = np.asarray(data["labels"], dtype=np.int64)
            canon_idx = np.asarray(data["canonical_indices"], dtype=np.int64)
            if not np.array_equal(canon_idx, expected_indices):
                raise ValueError(
                    f"Latents archive {npz_resolved} canonical_indices do not match frozen {split!r} split."
                )
            assert_no_val_test_leakage(
                canon_idx,
                val_indices=splits["val"],
                test_indices=splits["test"],
                allowed_train_indices=splits["train_10pct"] if split == "train_10pct" else splits["train"],
            )
            return mu, lbls, canon_idx

    if model is None:
        if checkpoint_path is None:
            raise FileNotFoundError(
                f"Neither latents archive ({latents_npz}) nor checkpoint_path was available for split {split!r}."
            )
        model, _ = load_vae_from_checkpoint(checkpoint_path, device=device or get_device())

    if images is None or labels is None:
        images, labels = load_canonical_arrays(processed_dir)

    extracted = extract_split_latents(
        model,  # type: ignore[arg-type]
        split,
        images=images,
        labels=labels,
        splits_dir=splits_dir,
        batch_size=batch_size,
        device=device,
    )
    assert_no_val_test_leakage(
        extracted["canonical_indices"],
        val_indices=splits["val"],
        test_indices=splits["test"],
        allowed_train_indices=splits["train_10pct"] if split == "train_10pct" else splits["train"],
    )
    return extracted["mu"], extracted["labels"], extracted["canonical_indices"]


def fit_class_conditional_samplers_from_config(
    config: Mapping[str, Any],
    *,
    checkpoint_override: Optional[PathLike] = None,
    regimes: Sequence[str] = ("train_100pct", "train_10pct"),
    device_preference: Optional[str] = None,
    images: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
) -> dict[str, dict[str, Any]]:
    """Fit and save class-conditional latent Gaussian samplers for requested regimes."""
    dev = get_device(device_preference)
    data_cfg = config.get("data", {})
    processed_dir = data_cfg.get("processed_dir", "data/processed")
    splits_dir = data_cfg.get("splits_dir", "data/splits")

    vae_cfg = config.get("selected_vae", {})
    ckpt_path = checkpoint_override or vae_cfg.get("checkpoint_path")

    cond_cfg = config.get("conditional_sampler", {})
    cov_reg_eps = float(cond_cfg.get("cov_reg_eps", 1e-3))
    regimes_cfg = cond_cfg.get("regimes", {})
    batch_size = int(config.get("sampling", {}).get("batch_size", 128))

    summaries: dict[str, dict[str, Any]] = {}
    loaded_model: Optional[torch.nn.Module] = None

    for regime_name in regimes:
        if regime_name not in regimes_cfg:
            raise KeyError(f"Regime {regime_name!r} missing from conditional_sampler.regimes.")
        r_cfg = regimes_cfg[regime_name]
        split = str(r_cfg["split"])
        latents_npz = r_cfg.get("latents_npz")
        output_stats_path = r_cfg["output_stats_path"]

        if (latents_npz is None or not resolve_path(latents_npz).is_file()) and loaded_model is None and ckpt_path is not None:
            loaded_model, _ = load_vae_from_checkpoint(ckpt_path, device=dev)

        mu, lbls, _ = _load_or_extract_split_mu(
            split=split,
            latents_npz=latents_npz,
            checkpoint_path=ckpt_path,
            model=loaded_model,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            batch_size=batch_size,
            device=dev,
            images=images,
            labels=labels,
        )
        sampler = ClassConditionalLatentGaussian.fit(
            mu,
            lbls,
            source_label_regime=regime_name,
            cov_reg_eps=cov_reg_eps,
        )
        saved_path = sampler.save(output_stats_path)
        info = sampler.summary_dict()
        info["saved_path"] = str(saved_path)
        summaries[regime_name] = info

    return summaries


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Fit class-conditional latent Gaussian samplers on TRAIN and TRAIN_10% splits."
    )
    parser.add_argument("--config", type=str, default="configs/milestone_2/generation.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional VAE checkpoint override.")
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=["train_100pct", "train_10pct"],
        choices=["train_100pct", "train_10pct"],
    )
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    cfg = load_yaml_config(args.config)
    summaries = fit_class_conditional_samplers_from_config(
        cfg,
        checkpoint_override=args.checkpoint,
        regimes=args.regimes,
        device_preference=args.device,
    )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
