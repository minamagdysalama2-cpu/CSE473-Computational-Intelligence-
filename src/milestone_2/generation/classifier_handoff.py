"""Handoff classifier resolver for Milestone 2 evaluation and synthetic-data augmentation.

Supports:
1. Winning advanced classifier handoff from the Milestone 2 classifier/optimizer study
   (`configs/milestone_2/selected_classifier.yaml`, checkpoint `.pt`, or dynamic
   `src.milestone_2.advanced_classifiers.models` / `module:ClassName` specs).
2. Fine-tuned Milestone 1 `ConvVAE` encoder classifier (`VAEEncoderClassifier`
   initialized from `checkpoints/milestone_1/vae/vae_latent_128_best.pt`).
3. Built-in compact 64x64 residual CNN (`FallbackResidualCNN64`) so standalone
   tests and dry-runs work even before upstream Step 1-2 branches are merged.
"""

from __future__ import annotations

import importlib
import subprocess
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch
from torch import nn

from src.common.checkpointing import load_checkpoint
from src.common.data_contracts.contracts import IMAGE_SIZE, NUM_CHANNELS, NUM_CLASSES
from src.common.utilities import compute_sha256, load_yaml_config, resolve_path
from src.milestone_1.classification.models import (
    VAEEncoderClassifier,
    build_classifier_from_config,
    load_vae_encoder_weights,
)


class _BasicResBlock(nn.Module):
    """Compact 3x3 residual block for 64x64 RGB images."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class FallbackResidualCNN64(nn.Module):
    """Compact from-scratch 64x64 Residual CNN used when upstream M2 models are not yet merged."""

    def __init__(
        self,
        *,
        in_channels: int = NUM_CHANNELS,
        num_classes: int = NUM_CLASSES,
        channels: Sequence[int] = (32, 64, 128, 256),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.channels = tuple(int(c) for c in channels)
        self.dropout_p = float(dropout)

        c0 = self.channels[0]
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, c0, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.ReLU(inplace=True),
        )
        stages: list[nn.Module] = []
        prev = c0
        for idx, out_ch in enumerate(self.channels):
            stride = 1 if idx == 0 else 2
            stages.append(_BasicResBlock(prev, out_ch, stride=stride))
            prev = out_ch
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Flatten(1),
            nn.Dropout(p=self.dropout_p),
            nn.Linear(prev, self.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stages(self.stem(x))
        return self.head(self.pool(h))

    def model_config(self) -> dict[str, Any]:
        return {
            "model_type": "fallback_residual_cnn64",
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "channels": list(self.channels),
            "dropout": self.dropout_p,
        }


def get_current_git_commit() -> str:
    """Return current Git commit hash (or 'unknown' outside a Git repository)."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(resolve_path(".")),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _try_build_upstream_advanced_classifier(model_cfg: Mapping[str, Any]) -> Optional[nn.Module]:
    """Attempt to instantiate from `src.milestone_2.advanced_classifiers.models` if present."""
    mtype = str(model_cfg.get("model_type", model_cfg.get("architecture", ""))).lower()
    supported = {
        "residual_cnn",
        "residualcnn",
        "efficient_cnn",
        "efficientcnn",
        "mobilenet",
        "small_vit",
        "smallvit",
        "vit",
    }
    if mtype not in supported:
        return None

    try:
        mod = importlib.import_module("src.milestone_2.advanced_classifiers.models")
    except ImportError:
        return None

    cleaned_cfg = {
        k: v
        for k, v in model_cfg.items()
        if k not in ("load_vae_encoder_weights", "pretrained_vae_checkpoint", "strict_vae_checkpoint")
    }
    if hasattr(mod, "build_advanced_classifier"):
        return mod.build_advanced_classifier(cleaned_cfg)

    mtype = str(model_cfg.get("model_type", model_cfg.get("architecture", ""))).lower()
    class_map = {
        "residual_cnn": "ResidualCNN",
        "residualcnn": "ResidualCNN",
        "efficient_cnn": "EfficientCNN",
        "efficientcnn": "EfficientCNN",
        "mobilenet": "EfficientCNN",
        "small_vit": "SmallViT",
        "smallvit": "SmallViT",
        "vit": "SmallViT",
    }
    cls_name = class_map.get(mtype)
    if cls_name and hasattr(mod, cls_name):
        cls_obj = getattr(mod, cls_name)
        kwargs = {
            k: v
            for k, v in model_cfg.items()
            if k not in ("model_type", "architecture", "class_path")
        }
        return cls_obj(**kwargs)
    return None


def build_handoff_classifier(
    model_cfg: Mapping[str, Any],
    *,
    vae_checkpoint_override: Optional[str | Path] = None,
    device: Optional[torch.device] = None,
) -> TupleModelWithMeta:
    """Build either the Winning Advanced Classifier or Fine-tuned VAE Encoder from config.

    Returns `(model, provenance_dict)` documenting architecture, init weights, and SHA-256.
    """
    cfg = dict(model_cfg)
    mtype = str(cfg.get("model_type", cfg.get("architecture", "fallback_residual_cnn64"))).lower()
    provenance: dict[str, Any] = {
        "requested_model_type": mtype,
        "git_commit": get_current_git_commit(),
        "pretrained_vae_checkpoint": "",
        "pretrained_vae_sha256": "",
    }

    # 1. Explicit dynamic class_path ("pkg.module:ClassName")
    class_path = cfg.get("class_path")
    if isinstance(class_path, str) and ":" in class_path:
        mod_name, cls_name = class_path.split(":", 1)
        mod = importlib.import_module(mod_name)
        cls_obj = getattr(mod, cls_name)
        kwargs = {k: v for k, v in cfg.items() if k not in ("model_type", "architecture", "class_path")}
        model = cls_obj(**kwargs)
        if device is not None:
            model = model.to(device)
        provenance["resolved_class"] = f"{mod_name}.{cls_name}"
        return model, provenance

    # 2. Fine-tuned (or scratch) Milestone 1 VAE encoder classifier
    if mtype in ("vae_encoder_classifier", "finetuned_vae_encoder"):
        vae_ckpt = vae_checkpoint_override or cfg.get("pretrained_vae_checkpoint")
        load_weights = bool(cfg.get("load_vae_encoder_weights", vae_ckpt is not None))
        model = VAEEncoderClassifier(
            latent_dim=int(cfg.get("latent_dim", 128)),
            channels=tuple(cfg.get("channels", (32, 64, 128, 256))),
            image_size=int(cfg.get("image_size", IMAGE_SIZE)),
            in_channels=int(cfg.get("in_channels", NUM_CHANNELS)),
            use_residual=bool(cfg.get("use_residual", True)),
            num_classes=int(cfg.get("num_classes", NUM_CLASSES)),
            head_input=str(cfg.get("head_input", "mu")),
            dropout=float(cfg.get("dropout", 0.2)),
        )
        if load_weights and vae_ckpt:
            resolved_ckpt = resolve_path(vae_ckpt)
            if resolved_ckpt.is_file():
                meta = load_vae_encoder_weights(
                    model, resolved_ckpt, map_location=device or "cpu"
                )
                provenance["pretrained_vae_checkpoint"] = meta["vae_checkpoint_path"]
                provenance["pretrained_vae_sha256"] = meta["vae_checkpoint_sha256"]
            elif bool(cfg.get("strict_vae_checkpoint", True)):
                raise FileNotFoundError(
                    f"Required Milestone 1 VAE checkpoint not found at {resolved_ckpt}."
                )
        if device is not None:
            model = model.to(device)
        provenance["resolved_class"] = "src.milestone_1.classification.models.VAEEncoderClassifier"
        return model, provenance

    # 3. Milestone 1 probe / reference fallback
    if mtype in ("linear_probe", "mlp_probe", "pretrained_resnet18"):
        model = build_classifier_from_config(cfg, device=device)
        provenance["resolved_class"] = type(model).__name__
        return model, provenance

    # 4. Upstream Milestone 2 advanced classifiers (ResidualCNN, EfficientCNN, SmallViT)
    upstream = _try_build_upstream_advanced_classifier(cfg)
    if upstream is not None:
        if device is not None:
            upstream = upstream.to(device)
        provenance["resolved_class"] = f"src.milestone_2.advanced_classifiers.models.{type(upstream).__name__}"
        return upstream, provenance

    # 5. Standalone FallbackResidualCNN64
    model = FallbackResidualCNN64(
        in_channels=int(cfg.get("in_channels", NUM_CHANNELS)),
        num_classes=int(cfg.get("num_classes", NUM_CLASSES)),
        channels=tuple(cfg.get("channels", (32, 64, 128, 256))),
        dropout=float(cfg.get("dropout", 0.2)),
    )
    if device is not None:
        model = model.to(device)
    provenance["resolved_class"] = "src.milestone_2.generation.classifier_handoff.FallbackResidualCNN64"
    return model, provenance


TupleModelWithMeta = tuple[nn.Module, dict[str, Any]]


def load_trained_handoff_classifier(
    checkpoint_path: str | Path,
    *,
    config_path: Optional[str | Path] = None,
    device: Optional[torch.device] = None,
) -> TupleModelWithMeta:
    """Load a trained classifier checkpoint (from M2 optimizer study or M1 baseline) for evaluation."""
    ckpt = resolve_path(checkpoint_path)
    loc = device if device is not None else "cpu"
    payload = load_checkpoint(ckpt, map_location=loc)

    model_cfg: dict[str, Any] = {}
    if config_path is not None and resolve_path(config_path).is_file():
        raw_yaml = load_yaml_config(config_path)
        if isinstance(raw_yaml.get("model_config"), Mapping):
            model_cfg.update(raw_yaml["model_config"])
        else:
            model_cfg.update(raw_yaml)

    extra = payload.get("extra", {})
    saved_cfg = payload.get("config", {})
    if isinstance(extra, Mapping) and isinstance(extra.get("model_config"), Mapping):
        model_cfg.update(extra["model_config"])
    elif isinstance(saved_cfg, Mapping) and isinstance(saved_cfg.get("model_config"), Mapping):
        model_cfg.update(saved_cfg["model_config"])
    elif isinstance(saved_cfg, Mapping) and "model_type" in saved_cfg:
        model_cfg.update(saved_cfg)

    # Do not reload initial VAE encoder weights when full trained state_dict is about to be loaded.
    build_cfg = dict(model_cfg)
    build_cfg["load_vae_encoder_weights"] = False
    model, prov = build_handoff_classifier(build_cfg, device=device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    prov.update(
        {
            "checkpoint_path": str(ckpt),
            "checkpoint_sha256": compute_sha256(ckpt),
            "checkpoint_global_step": int(payload.get("global_step", 0)),
        }
    )
    return model, prov
