"""Synthetic dataset construction and Section 5 provenance manifest logging for Milestone 2.

Constructs synthetic dataset bundles across ratios `{0.0, 0.25, 0.5, 1.0}` for both:
- `10%` label experiments (`train_10pct`, class Gaussians fitted strictly on `train_10pct_indices.npy`)
- `100%` label experiments (`train`, class Gaussians fitted strictly on `train_indices.npy`)

Writes every field required by Member 4 Guide Section 5 ("Dataset manifest and run log"):
- `dataset_id`
- `generator_checkpoint_and_git_commit`
- `class_counts` (per-class real and synthetic counts)
- `synthetic_ratio_definition` (formula and resulting counts)
- `label_fraction_split` (`10%` or `100%`; `TRAIN` only for training)
- `seed_and_generation_settings`
- `classifier_encoder_config`
- `metrics_and_output_paths`
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from src.common.data_contracts.contracts import NUM_CLASSES
from src.common.utilities import (
    compute_sha256,
    ensure_dir,
    get_device,
    load_yaml_config,
    resolve_path,
    set_global_seed,
)
from src.milestone_1.data import load_canonical_arrays, load_split_indices
from src.milestone_1.vae.evaluate import load_vae_from_checkpoint
from src.milestone_2.generation.classifier_handoff import get_current_git_commit
from src.milestone_2.generation.latent_distributions import (
    ClassConditionalLatentDistribution,
    LatentDecoderGenerator,
    encode_train_latent_codes,
)
from src.milestone_2.synthetic_augmentation.dataset import (
    ALLOWED_SYNTHETIC_RATIOS,
    compute_balanced_synthetic_counts,
    save_synthetic_bundle,
)
from src.milestone_2.vae_gan.model import load_vaegan_from_checkpoint

SECTION5_REQUIRED_MANIFEST_FIELDS: tuple[str, ...] = (
    "dataset_id",
    "generator_checkpoint_and_git_commit",
    "class_counts",
    "synthetic_ratio_definition",
    "label_fraction_split",
    "seed_and_generation_settings",
    "classifier_encoder_config",
    "metrics_and_output_paths",
)


def validate_section5_manifest(manifest: Mapping[str, Any]) -> None:
    """Verify that a synthetic dataset manifest contains all 8 Section 5 required fields."""
    missing = [k for k in SECTION5_REQUIRED_MANIFEST_FIELDS if k not in manifest]
    if missing:
        raise ValueError(f"Section 5 dataset manifest missing required fields: {missing}")


def _load_generator_from_checkpoint(
    checkpoint_path: Path,
    generator_kind: str,
    device: Any,
) -> LatentDecoderGenerator:
    sha = compute_sha256(checkpoint_path)
    kind = generator_kind.lower()
    if kind in ("vaegan", "vae_gan"):
        vae_only, _ = load_vaegan_from_checkpoint(
            checkpoint_path, device=device, discard_discriminator=True
        )
        return LatentDecoderGenerator(
            vae_only,
            latent_dim=vae_only.latent_dim,
            checkpoint_path=str(checkpoint_path),
            checkpoint_sha256=sha,
        )
    if kind in ("vae", "conv_vae"):
        vae, _ = load_vae_from_checkpoint(checkpoint_path, device=device)
        return LatentDecoderGenerator(
            vae,
            latent_dim=vae.latent_dim,
            checkpoint_path=str(checkpoint_path),
            checkpoint_sha256=sha,
        )
    raise ValueError(f"Unsupported generator_kind {generator_kind!r}; expected 'vaegan' or 'vae'.")


def construct_synthetic_datasets_for_matrix(
    *,
    generator_checkpoint: str | Path,
    generator_kind: str = "vaegan",
    ratios: Sequence[float] = ALLOWED_SYNTHETIC_RATIOS,
    regimes: Sequence[str] = ("train_10pct", "train_100pct"),
    cov_mode_100pct: str = "ledoit_wolf",
    cov_mode_10pct: str = "ledoit_wolf",
    conditional_method: str = "gaussian",
    shrinkage: float = 0.05,
    processed_dir: str | Path = "data/processed",
    splits_dir: str | Path = "data/splits",
    output_root: str | Path = "data/processed/generated/augmentation_sets",
    tables_dir: str | Path = "results/milestone_2/tables",
    winning_classifier_config_path: str = "configs/milestone_2/selected_classifier.yaml",
    finetuned_vae_checkpoint_path: str = "checkpoints/milestone_1/vae/vae_latent_128_best.pt",
    generator_metrics: Optional[Mapping[str, Any]] = None,
    seed: int = 42,
    batch_size: int = 128,
    device_preference: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct ratio `{0, 0.25, 0.5, 1.0}` synthetic datasets with full Section 5 provenance manifests.

    Enforces strict label isolation:
    - `train_10pct` synthetic sets fit class Gaussians exclusively on `train_10pct_indices.npy`.
    - `train_100pct` synthetic sets fit class Gaussians exclusively on `train_indices.npy`.
    """
    set_global_seed(seed)
    dev = get_device(device_preference)
    ckpt_resolved = resolve_path(generator_checkpoint)
    proc_path = resolve_path(processed_dir)
    spl_path = resolve_path(splits_dir)
    out_root = resolve_path(output_root)
    tbl_dir = resolve_path(tables_dir)
    ensure_dir(out_root)
    ensure_dir(tbl_dir)

    gen = _load_generator_from_checkpoint(ckpt_resolved, generator_kind, dev)
    images, labels = load_canonical_arrays(proc_path)
    git_commit = get_current_git_commit()

    manifests: list[dict[str, Any]] = []
    bundle_paths: Dict[str, Dict[str, str]] = {}

    for regime in regimes:
        if regime == "train_10pct":
            split_name = "train_10pct"
            label_fraction_desc = "10% (train_10pct; TRAIN labelled 10% subset only, zero VAL/TEST or 90% label usage)"
            cov_mode = cov_mode_10pct
            eff_shrink = max(float(shrinkage), 0.10)
            eff_method = "gaussian"
        elif regime == "train_100pct":
            split_name = "train"
            label_fraction_desc = "100% (train; full TRAIN split only, zero VAL/TEST usage)"
            cov_mode = cov_mode_100pct
            eff_shrink = float(shrinkage)
            eff_method = conditional_method
        else:
            raise ValueError(f"Unsupported regime {regime!r}; expected 'train_10pct' or 'train_100pct'.")

        split_indices = load_split_indices(spl_path, split_name)
        real_split_labels = labels[split_indices]
        real_cls_counts = np.bincount(real_split_labels, minlength=NUM_CLASSES)
        n_real = int(len(real_split_labels))

        mu_tr, _, y_tr = encode_train_latent_codes(
            gen.model,
            split_name,
            processed_dir=proc_path,
            splits_dir=spl_path,
            images=images,
            labels=labels,
            batch_size=batch_size,
            device=dev,
        )
        cond_dist = ClassConditionalLatentDistribution.fit(
            mu_tr,
            y_tr,
            source_label_regime=regime,
            method=eff_method,  # type: ignore[arg-type]
            cov_mode=cov_mode,  # type: ignore[arg-type]
            shrinkage=eff_shrink,
            seed=seed,
        )

        # Sample one master deterministic pool large enough for the maximum requested positive ratio,
        # then slice deterministically per ratio so nested ratios share clean provenance.
        max_ratio = max(float(r) for r in ratios)
        max_per_class = (
            int(math.ceil(int(round(n_real * max_ratio)) / float(NUM_CLASSES)))
            if max_ratio > 0.0
            else 0
        )
        regime_seed = seed + (100 if regime == "train_10pct" else 200)
        if max_per_class > 0:
            master_imgs, master_y, _ = cond_dist.sample_balanced(
                gen,
                samples_per_class=max_per_class,
                seed=regime_seed,
                batch_size=batch_size,
                device=dev,
            )
        else:
            master_imgs = np.empty((0, 64, 64, 3), dtype=np.uint8)
            master_y = np.empty((0,), dtype=np.int64)

        bundle_paths[regime] = {}
        for ratio in ratios:
            ratio_f = float(ratio)
            ratio_tag = f"r{str(ratio_f).replace('.', 'p')}"
            dataset_id = f"m2_synth_{generator_kind}_{regime}_{ratio_tag}"
            ds_dir = ensure_dir(out_root / dataset_id)

            active_synth_counts = compute_balanced_synthetic_counts(real_split_labels, ratio_f)
            total_synth_active = int(active_synth_counts.sum())
            per_cls_bundle = (
                int(math.ceil(total_synth_active / float(NUM_CLASSES))) if ratio_f > 0.0 else 0
            )

            img_sha = "none_ratio_0"
            lbl_sha = "none_ratio_0"
            if ratio_f > 0.0:
                sub_imgs_list: list[np.ndarray] = []
                sub_y_list: list[np.ndarray] = []
                for c in range(NUM_CLASSES):
                    cls_pos = np.flatnonzero(master_y == c)[:per_cls_bundle]
                    sub_imgs_list.append(master_imgs[cls_pos])
                    sub_y_list.append(master_y[cls_pos])
                sub_imgs = np.concatenate(sub_imgs_list, axis=0)
                sub_y = np.concatenate(sub_y_list, axis=0)

                bundle_meta = {
                    "dataset_id": dataset_id,
                    "generator_name": f"m2_{generator_kind}_{eff_method}",
                    "checkpoint_id": str(ckpt_resolved),
                    "checkpoint_sha256": gen.checkpoint_sha256,
                    "git_commit": git_commit,
                    "conditional_method": f"{eff_method}_{cov_mode}",
                    "random_seed": regime_seed,
                    "num_samples": int(len(sub_imgs)),
                    "class_counts": {str(c): int(per_cls_bundle) for c in range(NUM_CLASSES)},
                    "source_label_regime": regime,
                    "generation_config": cond_dist.metadata(),
                }
                img_p, lbl_p, _ = save_synthetic_bundle(ds_dir, sub_imgs, sub_y, bundle_meta)
                img_sha = compute_sha256(img_p)
                lbl_sha = compute_sha256(lbl_p)
                bundle_paths[regime][str(ratio_f)] = str(ds_dir)
            else:
                bundle_paths[regime][str(ratio_f)] = ""

            manifest_record: dict[str, Any] = {
                "dataset_id": dataset_id,
                "generator_checkpoint_and_git_commit": {
                    "generator_kind": generator_kind,
                    "checkpoint_path": str(ckpt_resolved),
                    "checkpoint_sha256": gen.checkpoint_sha256,
                    "git_commit": git_commit,
                },
                "class_counts": {
                    "real_per_class": {str(c): int(real_cls_counts[c]) for c in range(NUM_CLASSES)},
                    "synthetic_used_per_class": {
                        str(c): int(active_synth_counts[c]) for c in range(NUM_CLASSES)
                    },
                    "synthetic_stored_in_bundle_per_class": {
                        str(c): int(per_cls_bundle) for c in range(NUM_CLASSES)
                    },
                    "total_real": n_real,
                    "total_synthetic_used": total_synth_active,
                    "total_combined": n_real + total_synth_active,
                },
                "synthetic_ratio_definition": {
                    "target_ratio": ratio_f,
                    "formula": "N_syn = round(ratio * N_real), balanced across 10 classes via N_syn // 10 (+1 on first remainder classes)",
                    "realized_ratio": round(total_synth_active / max(float(n_real), 1.0), 6),
                    "resulting_counts": f"{n_real} real + {total_synth_active} synthetic = {n_real + total_synth_active} total",
                },
                "label_fraction_split": label_fraction_desc,
                "seed_and_generation_settings": {
                    "seed": regime_seed,
                    "conditional_method": eff_method,
                    "covariance_mode": cov_mode,
                    "shrinkage": eff_shrink,
                    "latent_dim": gen.latent_dim,
                    "fitted_on_split": split_name,
                },
                "classifier_encoder_config": {
                    "winning_classifier_config": winning_classifier_config_path,
                    "finetuned_vae_encoder_init_checkpoint": finetuned_vae_checkpoint_path,
                    "shared_protocol_config": "configs/milestone_2/synthetic_augmentation.yaml",
                },
                "metrics_and_output_paths": {
                    "bundle_dir": str(ds_dir) if ratio_f > 0.0 else "real_only_no_synthetic_bundle",
                    "manifest_path": str(ds_dir / "manifest.json"),
                    "images_sha256": img_sha,
                    "labels_sha256": lbl_sha,
                    "generator_metrics": dict(generator_metrics) if generator_metrics else {},
                    "augmentation_run_records": [],
                },
            }
            validate_section5_manifest(manifest_record)
            (ds_dir / "manifest.json").write_text(
                json.dumps(manifest_record, indent=2) + "\n", encoding="utf-8"
            )
            manifests.append(manifest_record)

    # Export consolidated Section 5 Manifest & Provenance CSV + Markdown table
    csv_path = tbl_dir / "table_2_5_dataset_manifests.csv"
    flat_rows = [
        {
            "Dataset ID": m["dataset_id"],
            "Generator checkpoint + Git commit": (
                f"{Path(m['generator_checkpoint_and_git_commit']['checkpoint_path']).name} "
                f"(sha256:{m['generator_checkpoint_and_git_commit']['checkpoint_sha256'][:10]}, "
                f"git:{m['generator_checkpoint_and_git_commit']['git_commit'][:8]})"
            ),
            "Class counts": (
                f"Real={m['class_counts']['total_real']} (~{m['class_counts']['total_real']//10}/cls); "
                f"Synth={m['class_counts']['total_synthetic_used']} "
                f"({m['class_counts']['synthetic_used_per_class']['0']}/cls)"
            ),
            "Synthetic ratio definition": (
                f"r={m['synthetic_ratio_definition']['target_ratio']} -> "
                f"{m['synthetic_ratio_definition']['resulting_counts']}"
            ),
            "Label fraction / split": m["label_fraction_split"],
            "Seed and generation settings": (
                f"seed={m['seed_and_generation_settings']['seed']}, "
                f"{m['seed_and_generation_settings']['conditional_method']}/"
                f"{m['seed_and_generation_settings']['covariance_mode']}, "
                f"D={m['seed_and_generation_settings']['latent_dim']}"
            ),
            "Classifier / encoder config": (
                f"{m['classifier_encoder_config']['winning_classifier_config']} & "
                f"{Path(m['classifier_encoder_config']['finetuned_vae_encoder_init_checkpoint']).name}"
            ),
            "Metrics and output paths": m["metrics_and_output_paths"]["bundle_dir"],
        }
        for m in manifests
    ]
    fields = list(flat_rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat_rows)

    md_path = tbl_dir / "table_2_5_dataset_manifests.md"
    md_lines = [
        "# Section 5 — Synthetic Dataset Manifest and Provenance Log",
        "",
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join(["---"] * len(fields)) + " |",
    ]
    for r in flat_rows:
        md_lines.append("| " + " | ".join(str(r[k]) for k in fields) + " |")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "manifests": manifests,
        "bundle_paths": bundle_paths,
        "manifest_csv": str(csv_path),
        "manifest_md": str(md_path),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Construct Milestone 2 synthetic datasets with Section 5 provenance manifests."
    )
    parser.add_argument(
        "--generator-checkpoint",
        type=str,
        default="checkpoints/milestone_2/vae_gan/m2_vae_gan_best.pt",
    )
    parser.add_argument("--generator-kind", type=str, default="vaegan", choices=["vaegan", "vae"])
    parser.add_argument("--config", type=str, default="configs/milestone_2/synthetic_augmentation.yaml")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    cfg = load_yaml_config(args.config)
    res = construct_synthetic_datasets_for_matrix(
        generator_checkpoint=args.generator_checkpoint,
        generator_kind=args.generator_kind,
        ratios=cfg.get("ratios", list(ALLOWED_SYNTHETIC_RATIOS)),
        cov_mode_100pct=str(cfg.get("cov_mode_100pct", "ledoit_wolf")),
        cov_mode_10pct=str(cfg.get("cov_mode_10pct", "ledoit_wolf")),
        seed=int(cfg.get("evaluation_rules", {}).get("seed", 42)),
        device_preference=args.device,
    )
    print(json.dumps({"num_manifests": len(res["manifests"]), "manifest_csv": res["manifest_csv"]}, indent=2))


if __name__ == "__main__":
    main()
