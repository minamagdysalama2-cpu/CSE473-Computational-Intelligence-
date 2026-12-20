"""Complete 16-Configuration Synthetic-Data Augmentation Study for Milestone 2 (Member 4).

Executes the exact 16-configuration matrix from `CSE480 · Milestone 2 · Member 4`:
- Models (2):
  1. `Winning advanced classifier` (from M2 classifier & optimizer study)
  2. `Fine-tuned VAE encoder` (`VAEEncoderClassifier` initialized from M1 `vae_latent_128_best.pt`)
- Label availability (2):
  1. `10%` (`train_10pct`, 3 seeds `[42, 123, 456]`, strictly paired with `train_10pct`-only synthetic sets)
  2. `100%` (`train`, 3 seeds `[42, 123, 456]` or configurable, compared against 3-seed mean of winning optimizer)
- Synthetic ratios (4):
  `0.0`, `0.25`, `0.5`, `1.0`

Total = 2 x 2 x 4 = 16 configurations.
Enforces strict ratio-0 reuse verification, VAL-only model selection, one-time isolated TEST evaluation,
Section 3 Table 2.5 CSV/Markdown generation, and multi-panel Accuracy & Macro-F1 vs. Ratio plots.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common.checkpointing import load_checkpoint
from src.common.experiment_logging import load_run_record, save_run_record
from src.common.metrics import evaluate_classifier_on_loader
from src.common.utilities import (
    ensure_dir,
    get_device,
    load_yaml_config,
    resolve_path,
    set_global_seed,
)
from src.milestone_1.classification.dataset import (
    build_common_image_augmentation,
    create_image_classification_dataloader,
)
from src.milestone_1.classification.train import (
    build_classifier_optimizer,
    build_classifier_scheduler,
    train_classifier,
)
from src.milestone_1.data import load_canonical_arrays
from src.milestone_2.generation.classifier_handoff import build_handoff_classifier
from src.milestone_2.synthetic_augmentation.dataset import (
    ALLOWED_SYNTHETIC_RATIOS,
    create_augmented_train_dataloader,
)

RATIO0_PROTOCOL_MATCH_KEYS: tuple[str, ...] = (
    "split",
    "seed",
    "optimizer",
    "learning_rate",
    "weight_decay",
    "scheduler",
    "max_steps",
    "batch_size",
)


def can_reuse_ratio_zero_record(
    existing_record: Mapping[str, Any],
    expected_config: Mapping[str, Any],
) -> bool:
    """Return True ONLY if model, data protocol, seed, and training configuration are identical."""
    if existing_record.get("status") != "completed":
        return False
    saved_cfg = existing_record.get("config")
    if not isinstance(saved_cfg, Mapping):
        return False
    if float(saved_cfg.get("synthetic_ratio", 0.0)) != 0.0:
        return False

    # Model identity check
    saved_model_cfg = saved_cfg.get("model_config", {})
    exp_model_cfg = expected_config.get("model_config", {})
    if str(saved_model_cfg.get("model_type", saved_cfg.get("model_type", ""))).lower() != str(
        exp_model_cfg.get("model_type", expected_config.get("model_type", ""))
    ).lower():
        return False

    for key in RATIO0_PROTOCOL_MATCH_KEYS:
        v_saved = saved_cfg.get(key)
        v_exp = expected_config.get(key)
        if isinstance(v_exp, float):
            if v_saved is None or abs(float(v_saved) - float(v_exp)) > 1e-10:
                return False
        elif str(v_saved) != str(v_exp):
            return False

    if dict(saved_cfg.get("augmentation", {})) != dict(expected_config.get("augmentation", {})):
        return False
    return True


def _resolve_synthetic_dir_for_run(
    *,
    regime: str,
    ratio: float,
    synthetic_bundles_map: Optional[Mapping[str, Any]],
    fallback_dir_10pct: Optional[str | Path],
    fallback_dir_100pct: Optional[str | Path],
) -> Optional[Path]:
    """Select the exact leak-free synthetic bundle directory for `(regime, ratio)`."""
    if float(ratio) == 0.0:
        return None

    if isinstance(synthetic_bundles_map, Mapping):
        reg_entry = synthetic_bundles_map.get(regime)
        if isinstance(reg_entry, Mapping):
            cand = reg_entry.get(str(float(ratio))) or reg_entry.get("master")
            if cand:
                return resolve_path(cand)
        elif isinstance(reg_entry, (str, Path)):
            return resolve_path(reg_entry)

    fallback = fallback_dir_10pct if regime == "train_10pct" else fallback_dir_100pct
    if fallback is None:
        raise ValueError(
            f"Missing synthetic bundle directory for regime={regime!r}, ratio={ratio}."
        )
    return resolve_path(fallback)


def _format_pct_cell(val: Optional[float]) -> str:
    return f"{val * 100.0:.2f}%" if val is not None else "—"


def _format_mean_sd_pct(vals: Sequence[float]) -> str:
    arr = np.asarray(vals, dtype=np.float64) * 100.0
    if len(arr) == 0:
        return "—"
    if len(arr) == 1:
        return f"{arr[0]:.2f}% +/- 0.00%"
    return f"{np.mean(arr):.2f}% +/- {np.std(arr, ddof=0):.2f}%"


def build_section3_augmentation_table(
    grouped_runs: Sequence[Mapping[str, Any]],
    *,
    winning_optimizer_100pct_mean_acc: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Format all 16 configurations into the exact Section 3 Required Augmentation Results Table."""
    rows: List[Dict[str, Any]] = []

    # Track ratio-0 means per (model_display, labels_display) to annotate improvement/delta clearly
    ratio0_means: Dict[tuple[str, str], float] = {}
    for g in grouped_runs:
        if float(g["ratio"]) == 0.0:
            accs = [float(r["final_metrics"]["val_top1_accuracy"]) for r in g["records"]]
            ratio0_means[(g["model_display"], g["labels_display"])] = float(np.mean(accs))

    for g in grouped_runs:
        recs = g["records"]
        model_disp = str(g["model_display"])
        labels_disp = str(g["labels_display"])
        ratio_f = float(g["ratio"])

        val_accs = [float(r["final_metrics"]["val_top1_accuracy"]) for r in recs]
        val_f1s = [float(r["final_metrics"]["val_macro_f1"]) for r in recs]
        test_accs = [
            float(r["final_metrics"]["test_top1_accuracy"])
            for r in recs
            if "test_top1_accuracy" in r["final_metrics"]
        ]
        test_f1s = [
            float(r["final_metrics"]["test_macro_f1"])
            for r in recs
            if "test_macro_f1" in r["final_metrics"]
        ]

        s1 = _format_pct_cell(val_accs[0] if len(val_accs) >= 1 else None)
        s2 = _format_pct_cell(val_accs[1] if len(val_accs) >= 2 else None)
        s3 = _format_pct_cell(val_accs[2] if len(val_accs) >= 3 else None)

        base_mean = ratio0_means.get((model_disp, labels_disp))
        cur_mean = float(np.mean(val_accs))
        notes_parts: list[str] = []
        if g.get("reused_count", 0) > 0:
            notes_parts.append(f"Reused {g['reused_count']} identical r=0 run(s)")
        if ratio_f > 0.0 and base_mean is not None:
            delta_pp = (cur_mean - base_mean) * 100.0
            notes_parts.append(f"ΔVAL acc vs r=0: {delta_pp:+.2f} pp")
        if (
            labels_disp == "100%"
            and "Winning" in model_disp
            and winning_optimizer_100pct_mean_acc is not None
        ):
            opt_delta = (cur_mean - float(winning_optimizer_100pct_mean_acc)) * 100.0
            notes_parts.append(f"vs opt-study 3-seed mean: {opt_delta:+.2f} pp")
        if labels_disp == "10%" and ratio_f > 0.0:
            notes_parts.append("10%-only Gaussians (zero leakage)")

        rows.append(
            {
                "Model": model_disp,
                "Labels": labels_disp,
                "Synthetic ratio": ratio_f,
                "Seed 1": s1,
                "Seed 2": s2,
                "Seed 3": s3,
                "Mean ± SD": _format_mean_sd_pct(val_accs),
                "VAL Macro-F1 (Mean ± SD)": _format_mean_sd_pct(val_f1s),
                "TEST Acc (Mean ± SD)": _format_mean_sd_pct(test_accs) if test_accs else "—",
                "TEST Macro-F1 (Mean ± SD)": _format_mean_sd_pct(test_f1s) if test_f1s else "—",
                "Notes": "; ".join(notes_parts) if notes_parts else "Real-only baseline",
                "_val_acc_mean": round(cur_mean, 6),
                "_val_acc_std": round(float(np.std(val_accs, ddof=0)), 6),
                "_val_f1_mean": round(float(np.mean(val_f1s)), 6),
                "_val_f1_std": round(float(np.std(val_f1s, ddof=0)), 6),
                "_seed_val_accs": [round(v, 6) for v in val_accs],
                "_seed_val_f1s": [round(v, 6) for v in val_f1s],
            }
        )
    return rows


def plot_augmentation_matrix_curves(
    table_rows: Sequence[Mapping[str, Any]],
    *,
    metric_key: str,
    std_key: str,
    seeds_key: str,
    ylabel: str,
    title: str,
    output_path: str | Path,
) -> Path:
    """Render 2-panel (`10% Labels` vs `100% Labels`) plot across ratios `{0, 0.25, 0.5, 1.0}`."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=False)
    style_map = {
        "Winning classifier": ("#1f77b4", "o"),
        "Fine-tuned VAE encoder": ("#d62728", "s"),
    }

    for ax, lbl_regime in zip(axes, ("10%", "100%")):
        sub_rows = [r for r in table_rows if r["Labels"] == lbl_regime]
        models_present = list(dict.fromkeys(str(r["Model"]) for r in sub_rows))
        for m_name in models_present:
            m_rows = sorted(
                [r for r in sub_rows if r["Model"] == m_name],
                key=lambda item: float(item["Synthetic ratio"]),
            )
            xs = [float(r["Synthetic ratio"]) for r in m_rows]
            ys = [float(r[metric_key]) * 100.0 for r in m_rows]
            stds = [float(r[std_key]) * 100.0 for r in m_rows]
            color, marker = style_map.get(m_name, ("#2ca02c", "^"))

            ax.errorbar(
                xs,
                ys,
                yerr=stds,
                color=color,
                marker=marker,
                linewidth=2.0,
                capsize=4,
                label=f"{m_name} (mean ± SD)",
            )
            for r in m_rows:
                r_x = float(r["Synthetic ratio"])
                for s_val in r.get(seeds_key, []):
                    ax.scatter([r_x], [float(s_val) * 100.0], color=color, alpha=0.32, s=22)

        ax.set_title(f"{lbl_regime} Label Availability", fontsize=11, fontweight="bold")
        ax.set_xlabel("Synthetic-to-Real Ratio")
        ax.set_ylabel(ylabel)
        ax.set_xticks([0.0, 0.25, 0.5, 1.0])
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5, loc="best")

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out = resolve_path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def run_complete_augmentation_study(
    config: Mapping[str, Any],
    *,
    selected_classifier_config_path: Optional[str | Path] = None,
    synthetic_bundles_map: Optional[Mapping[str, Any]] = None,
    synthetic_dir_10pct: Optional[str | Path] = None,
    synthetic_dir_100pct: Optional[str | Path] = None,
    vae_encoder_checkpoint: Optional[str | Path] = None,
    ratios_override: Optional[Sequence[float]] = None,
    seeds_10pct_override: Optional[Sequence[int]] = None,
    seeds_100pct_override: Optional[Sequence[int]] = None,
    max_steps_override: Optional[int] = None,
    eval_every_steps_override: Optional[int] = None,
    reuse_identical_ratio0: bool = True,
    evaluate_test: bool = True,
    register_checkpoints: bool = True,
    device_preference: Optional[str] = None,
) -> Dict[str, Any]:
    """Run all 16 configurations (`2 models x 2 label fractions x 4 synthetic ratios`)."""
    cfg = dict(config)
    dev = get_device(device_preference or cfg.get("device"))

    processed_dir = resolve_path(cfg.get("processed_dir", "data/processed"))
    splits_dir = resolve_path(cfg.get("splits_dir", "data/splits"))
    tables_dir = resolve_path(cfg.get("tables_dir", "results/milestone_2/tables"))
    figures_dir = resolve_path(cfg.get("figures_dir", "results/milestone_2/figures"))
    checkpoint_dir = resolve_path(
        cfg.get("checkpoint_dir", "checkpoints/milestone_2/synthetic_augmentation")
    )
    runs_dir = resolve_path(cfg.get("runs_dir", "results/runs"))

    ratios = [
        float(r)
        for r in (ratios_override if ratios_override is not None else cfg.get("ratios", ALLOWED_SYNTHETIC_RATIOS))
    ]
    seeds_10pct = [
        int(s)
        for s in (
            seeds_10pct_override
            if seeds_10pct_override is not None
            else cfg.get("seeds_10pct", [42, 123, 456])
        )
    ]
    seeds_100pct = [
        int(s)
        for s in (
            seeds_100pct_override
            if seeds_100pct_override is not None
            else cfg.get("seeds_100pct", [42, 123, 456])
        )
    ]

    # Resolve Winning Advanced Classifier config (from selected_classifier.yaml or config section)
    sel_path = selected_classifier_config_path or cfg.get(
        "selected_classifier_config", "configs/milestone_2/selected_classifier.yaml"
    )
    winning_spec: dict[str, Any] = dict(cfg.get("winning_classifier", {}))
    winning_opt_3seed_mean: Optional[float] = cfg.get("winning_optimizer_100pct_mean_val_acc")
    sel_proto_defaults: dict[str, Any] = {}
    sel_aug_defaults: Optional[dict[str, Any]] = None
    if sel_path and resolve_path(sel_path).is_file():
        loaded_sel = load_yaml_config(sel_path)
        if "model_config" not in winning_spec and isinstance(loaded_sel.get("model_config"), Mapping):
            winning_spec["model_config"] = dict(loaded_sel["model_config"])
        if isinstance(loaded_sel.get("training_protocol"), Mapping):
            sel_proto_defaults = dict(loaded_sel["training_protocol"])
        if isinstance(loaded_sel.get("augmentation"), Mapping):
            sel_aug_defaults = dict(loaded_sel["augmentation"])
        if winning_opt_3seed_mean is None and loaded_sel.get("winning_optimizer_3seed_val_acc_mean") is not None:
            winning_opt_3seed_mean = float(loaded_sel["winning_optimizer_3seed_val_acc_mean"])

    shared_proto = dict(cfg.get("training_protocol", {}))
    has_explicit_shared_aug = "augmentation" in cfg
    shared_aug = dict(
        cfg.get(
            "augmentation",
            sel_aug_defaults
            or {"random_horizontal_flip": True, "random_crop_padding": 4, "color_jitter": 0.1},
        )
    )
    vae_ckpt = str(
        vae_encoder_checkpoint
        or cfg.get("finetuned_vae_checkpoint", "checkpoints/milestone_1/vae/vae_latent_128_best.pt")
    )
    finetuned_spec: dict[str, Any] = dict(cfg.get("finetuned_vae_encoder", {}))
    ft_model_cfg = {
        "model_type": "vae_encoder_classifier",
        "latent_dim": 128,
        "channels": [32, 64, 128, 256],
        "head_input": "mu",
        "dropout": 0.2,
        "load_vae_encoder_weights": True,
        "pretrained_vae_checkpoint": vae_ckpt,
        "strict_vae_checkpoint": bool(cfg.get("strict_vae_checkpoint", False)),
        **dict(finetuned_spec.get("model_config", {})),
    }
    win_model_cfg = dict(
        winning_spec.get(
            "model_config",
            {"model_type": "residual_cnn", "channels": [32, 64, 128, 256], "dropout": 0.2},
        )
    )

    model_entries = [
        {
            "key": "winning_classifier",
            "display": "Winning classifier",
            "model_config": win_model_cfg,
            "protocol": {
                **sel_proto_defaults,
                **shared_proto,
                **dict(winning_spec.get("training_protocol", {})),
            },
            "augmentation": dict(
                winning_spec.get(
                    "augmentation",
                    shared_aug if has_explicit_shared_aug else (sel_aug_defaults or shared_aug),
                )
            ),
        },
        {
            "key": "finetuned_vae_encoder",
            "display": "Fine-tuned VAE encoder",
            "model_config": ft_model_cfg,
            "protocol": {**shared_proto, **dict(finetuned_spec.get("training_protocol", {}))},
            "augmentation": dict(finetuned_spec.get("augmentation", shared_aug)),
        },
    ]

    label_entries = [
        {"labels_display": "10%", "split": "train_10pct", "regime": "train_10pct", "seeds": seeds_10pct},
        {"labels_display": "100%", "split": "train", "regime": "train_100pct", "seeds": seeds_100pct},
    ]

    images, labels = load_canonical_arrays(processed_dir)
    default_bs = int(shared_proto.get("batch_size", 128))
    val_loader = create_image_classification_dataloader(
        "val",
        batch_size=default_bs,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        images=images,
        labels=labels,
        apply_augmentation=False,
        shuffle=False,
    )
    test_loader = (
        create_image_classification_dataloader(
            "test",
            batch_size=default_bs,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            images=images,
            labels=labels,
            apply_augmentation=False,
            shuffle=False,
        )
        if evaluate_test
        else None
    )

    dir_10 = synthetic_dir_10pct or cfg.get(
        "synthetic_dir_10pct", "data/processed/generated/m2_vaegan_conditional_10pct"
    )
    dir_100 = synthetic_dir_100pct or cfg.get(
        "synthetic_dir_100pct", "data/processed/generated/m2_vaegan_conditional_100pct"
    )

    grouped_runs: List[Dict[str, Any]] = []
    total_executed_runs = 0

    for m_entry in model_entries:
        proto = m_entry["protocol"]
        aug_cfg = m_entry["augmentation"]
        transform = build_common_image_augmentation(aug_cfg)
        batch_size = int(proto.get("batch_size", default_bs))
        step_budget = int(
            max_steps_override if max_steps_override is not None else proto.get("max_steps", 3000)
        )
        eval_every = int(
            eval_every_steps_override
            if eval_every_steps_override is not None
            else proto.get("eval_every_steps", 100)
        )

        for l_entry in label_entries:
            split_name = l_entry["split"]
            regime = l_entry["regime"]
            seeds = l_entry["seeds"]

            for ratio_f in ratios:
                ratio_tag = f"r{str(ratio_f).replace('.', 'p')}"
                synth_dir = _resolve_synthetic_dir_for_run(
                    regime=regime,
                    ratio=ratio_f,
                    synthetic_bundles_map=synthetic_bundles_map or cfg.get("synthetic_bundles"),
                    fallback_dir_10pct=dir_10,
                    fallback_dir_100pct=dir_100,
                )

                config_records: list[dict[str, Any]] = []
                reused_count = 0

                for seed_i in seeds:
                    exp_name = f"m2_aug_{m_entry['key']}_{regime}_{ratio_tag}_seed{seed_i}"
                    run_cfg: dict[str, Any] = {
                        **proto,
                        "experiment_name": exp_name,
                        "milestone": "milestone_2",
                        "owner": str(cfg.get("owner", "member_4")),
                        "model_name": m_entry["key"],
                        "model_type": str(m_entry["model_config"].get("model_type", m_entry["key"])),
                        "model_config": dict(m_entry["model_config"]),
                        "augmentation": aug_cfg,
                        "split": split_name,
                        "source_label_regime": regime,
                        "synthetic_ratio": ratio_f,
                        "synthetic_dir": str(synth_dir) if synth_dir is not None else "",
                        "seed": seed_i,
                        "batch_size": batch_size,
                        "max_steps": step_budget,
                        "optimizer": str(proto.get("optimizer", "adamw")),
                        "learning_rate": float(proto.get("learning_rate", 3e-4)),
                        "weight_decay": float(proto.get("weight_decay", 1e-4)),
                        "scheduler": str(proto.get("scheduler", "cosine")),
                        "checkpoint_dir": str(checkpoint_dir),
                        "runs_dir": str(runs_dir),
                    }

                    # Strict Section 2 Ratio-0 Reuse Check
                    reused_rec: Optional[dict[str, Any]] = None
                    if ratio_f == 0.0 and reuse_identical_ratio0:
                        candidate_paths = [runs_dir / f"{exp_name}.json"]
                        for cand_name in proto.get("ratio0_reuse_candidates", []):
                            candidate_paths.append(runs_dir / f"{cand_name}.json")
                        for cand_p in candidate_paths:
                            if cand_p.is_file():
                                loaded_r = load_run_record(cand_p)
                                if can_reuse_ratio_zero_record(loaded_r, run_cfg):
                                    reused_rec = loaded_r
                                    break

                    if reused_rec is not None:
                        rec = reused_rec
                        reused_count += 1
                    else:
                        set_global_seed(seed_i)
                        train_loader = create_augmented_train_dataloader(
                            split_name,
                            ratio=ratio_f,
                            synthetic_dir=synth_dir,
                            processed_dir=processed_dir,
                            splits_dir=splits_dir,
                            batch_size=batch_size,
                            num_workers=0,
                            seed=seed_i,
                            transform=transform,
                            pin_memory=dev.type == "cuda",
                        )
                        model, prov = build_handoff_classifier(
                            m_entry["model_config"],
                            vae_checkpoint_override=vae_ckpt,
                            device=dev,
                        )
                        run_cfg["handoff_provenance"] = prov
                        opt = build_classifier_optimizer(model, run_cfg)
                        sched = build_classifier_scheduler(opt, run_cfg, max_steps=step_budget)

                        rec = train_classifier(
                            model=model,
                            train_loader=train_loader,
                            val_loader=val_loader,
                            optimizer=opt,
                            max_steps=step_budget,
                            config=run_cfg,
                            scheduler=sched,
                            eval_every_steps=min(eval_every, step_budget),
                            early_stopping_patience=int(proto.get("early_stopping_patience", 8)),
                            early_stopping_min_delta=float(
                                proto.get("early_stopping_min_delta", 0.0005)
                            ),
                            grad_clip_norm=float(proto.get("grad_clip_norm", 1.0)),
                            use_amp=bool(proto.get("use_amp", True)),
                            save_every_steps=int(proto.get("save_every_steps", 500)),
                            device=dev,
                            register_checkpoints=register_checkpoints,
                        )
                        total_executed_runs += 1

                    # One-time isolated TEST evaluation on best VAL-selected checkpoint
                    if (
                        test_loader is not None
                        and "test_top1_accuracy" not in rec.get("final_metrics", {})
                        and rec.get("checkpoint_path")
                        and resolve_path(rec["checkpoint_path"]).is_file()
                    ):
                        best_payload = load_checkpoint(rec["checkpoint_path"], map_location=dev)
                        eval_cfg = dict(m_entry["model_config"])
                        eval_cfg["load_vae_encoder_weights"] = False
                        best_model, _ = build_handoff_classifier(eval_cfg, device=dev)
                        best_model.load_state_dict(best_payload["model_state_dict"], strict=True)
                        te_res = evaluate_classifier_on_loader(best_model, test_loader, device=dev)
                        rec["final_metrics"]["test_top1_accuracy"] = te_res["top1_accuracy"]
                        rec["final_metrics"]["test_macro_f1"] = te_res["macro_f1"]
                        rec["final_metrics"]["test_loss"] = te_res["loss"]
                        save_run_record(rec, runs_dir=runs_dir)

                    # Append run provenance to Section 5 dataset manifest if present
                    if synth_dir is not None and (synth_dir / "manifest.json").is_file():
                        mf_path = synth_dir / "manifest.json"
                        mf_data = json.loads(mf_path.read_text(encoding="utf-8"))
                        run_entries = mf_data.setdefault("metrics_and_output_paths", {}).setdefault(
                            "augmentation_run_records", []
                        )
                        entry_summary = {
                            "experiment_name": exp_name,
                            "run_record_path": str(runs_dir / f"{exp_name}.json"),
                            "val_top1_accuracy": rec["final_metrics"]["val_top1_accuracy"],
                            "val_macro_f1": rec["final_metrics"]["val_macro_f1"],
                        }
                        if not any(e.get("experiment_name") == exp_name for e in run_entries):
                            run_entries.append(entry_summary)
                            mf_path.write_text(json.dumps(mf_data, indent=2) + "\n", encoding="utf-8")

                    config_records.append(rec)

                grouped_runs.append(
                    {
                        "model_key": m_entry["key"],
                        "model_display": m_entry["display"],
                        "labels_display": l_entry["labels_display"],
                        "regime": regime,
                        "ratio": ratio_f,
                        "records": config_records,
                        "reused_count": reused_count,
                    }
                )

    full_rows = build_section3_augmentation_table(
        grouped_runs,
        winning_optimizer_100pct_mean_acc=winning_opt_3seed_mean,
    )

    ensure_dir(tables_dir)
    public_fields = [
        "Model",
        "Labels",
        "Synthetic ratio",
        "Seed 1",
        "Seed 2",
        "Seed 3",
        "Mean ± SD",
        "VAL Macro-F1 (Mean ± SD)",
        "TEST Acc (Mean ± SD)",
        "TEST Macro-F1 (Mean ± SD)",
        "Notes",
    ]
    public_rows = [{k: r[k] for k in public_fields} for r in full_rows]

    csv_path = tables_dir / "table_2_5_augmentation_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=public_fields)
        writer.writeheader()
        writer.writerows(public_rows)

    md_path = tables_dir / "table_2_5_augmentation_results.md"
    md_lines = [
        "# Table 2.5 — Complete 16-Configuration Synthetic Augmentation Results (Member 4 Guide Section 3)",
        "",
        "| " + " | ".join(public_fields) + " |",
        "| " + " | ".join(["---"] * len(public_fields)) + " |",
    ]
    for row in public_rows:
        md_lines.append("| " + " | ".join(str(row[k]) for k in public_fields) + " |")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Export Accuracy & Macro-F1 vs Ratio plots
    acc_fig = plot_augmentation_matrix_curves(
        full_rows,
        metric_key="_val_acc_mean",
        std_key="_val_acc_std",
        seeds_key="_seed_val_accs",
        ylabel="VAL Top-1 Accuracy (%)",
        title="Milestone 2 Synthetic Augmentation Study — VAL Top-1 Accuracy vs. Ratio (16 Configs)",
        output_path=figures_dir / "m2_augmentation_accuracy_vs_ratio.png",
    )
    f1_fig = plot_augmentation_matrix_curves(
        full_rows,
        metric_key="_val_f1_mean",
        std_key="_val_f1_std",
        seeds_key="_seed_val_f1s",
        ylabel="VAL Macro-F1 (%)",
        title="Milestone 2 Synthetic Augmentation Study — VAL Macro-F1 vs. Ratio (16 Configs)",
        output_path=figures_dir / "m2_augmentation_macro_f1_vs_ratio.png",
    )

    return {
        "num_configurations": len(grouped_runs),
        "num_executed_runs": total_executed_runs,
        "table_csv": str(csv_path),
        "table_md": str(md_path),
        "accuracy_figure": str(acc_fig),
        "macro_f1_figure": str(f1_fig),
        "rows": public_rows,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run complete 16-configuration Milestone 2 synthetic-data augmentation study (Member 4)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/milestone_2/synthetic_augmentation.yaml",
    )
    parser.add_argument("--selected-classifier", type=str, default=None)
    parser.add_argument("--synthetic-dir-10pct", type=str, default=None)
    parser.add_argument("--synthetic-dir-100pct", type=str, default=None)
    parser.add_argument("--vae-checkpoint", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--no-reuse-ratio0", action="store_true")
    parser.add_argument("--no-test", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    cfg = load_yaml_config(args.config)
    res = run_complete_augmentation_study(
        cfg,
        selected_classifier_config_path=args.selected_classifier,
        synthetic_dir_10pct=args.synthetic_dir_10pct,
        synthetic_dir_100pct=args.synthetic_dir_100pct,
        vae_encoder_checkpoint=args.vae_checkpoint,
        max_steps_override=args.max_steps,
        reuse_identical_ratio0=not bool(args.no_reuse_ratio0),
        evaluate_test=not bool(args.no_test),
        device_preference=args.device,
    )
    print(
        json.dumps(
            {
                "num_configurations": res["num_configurations"],
                "num_executed_runs": res["num_executed_runs"],
                "table_csv": res["table_csv"],
                "accuracy_figure": res["accuracy_figure"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
