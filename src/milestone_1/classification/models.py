"""Baseline classifier architectures for Milestone 1 (probes, encoder classifiers, ResNet-18 reference)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from src.common.checkpointing import load_checkpoint
from src.common.data_contracts.contracts import IMAGE_SIZE, NUM_CHANNELS, NUM_CLASSES
from src.common.utilities.hashing import compute_sha256
from src.common.utilities.paths import PathLike, resolve_path
from src.milestone_1.vae.model import ConvVAEEncoder, DEFAULT_ENCODER_CHANNELS

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


class LinearProbe(nn.Module):
    """Linear classification head `latent_dim -> num_classes` on frozen VAE posterior means."""

    def __init__(self, *, latent_dim: int = 128, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.num_classes = int(num_classes)
        self.classifier = nn.Linear(self.latent_dim, self.num_classes)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.classifier(z)

    def model_config(self) -> dict[str, Any]:
        return {
            "model_type": "linear_probe",
            "latent_dim": self.latent_dim,
            "num_classes": self.num_classes,
        }


class MLPProbe(nn.Module):
    """Single-hidden-layer MLP probe `latent_dim -> hidden_dim -> act -> dropout -> num_classes`."""

    def __init__(
        self,
        *,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.2,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.dropout_p = float(dropout)
        self.activation_name = str(activation).lower()

        act_layer: nn.Module
        if self.activation_name == "relu":
            act_layer = nn.ReLU(inplace=True)
        elif self.activation_name == "gelu":
            act_layer = nn.GELU()
        elif self.activation_name == "silu":
            act_layer = nn.SiLU(inplace=True)
        else:
            raise ValueError(
                f"Unsupported MLPProbe activation {activation!r}; expected 'relu', 'gelu', or 'silu'."
            )

        self.net = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            act_layer,
            nn.Dropout(p=self.dropout_p),
            nn.Linear(self.hidden_dim, self.num_classes),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)

    def model_config(self) -> dict[str, Any]:
        return {
            "model_type": "mlp_probe",
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
            "dropout": self.dropout_p,
            "activation": self.activation_name,
        }


class VAEEncoderClassifier(nn.Module):
    """Image classifier built on `ConvVAEEncoder` (used for both fine-tuning and scratch baseline).

    Keeps the decoder out of the classifier graph. Supports either:
    - `head_input="mu"`: uses `encoder.encode_features(x) -> encoder.fc_mu -> dropout -> head`
      (and freezes unused `fc_logvar` so optimizers do not update dead parameters).
    - `head_input="bottleneck"`: uses `encoder.encode_features(x) -> dropout -> head`.
    """

    def __init__(
        self,
        *,
        latent_dim: int = 128,
        channels: Sequence[int] = DEFAULT_ENCODER_CHANNELS,
        image_size: int = IMAGE_SIZE,
        in_channels: int = NUM_CHANNELS,
        use_residual: bool = True,
        num_classes: int = NUM_CLASSES,
        head_input: str = "mu",
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if head_input not in ("mu", "bottleneck"):
            raise ValueError(f"head_input must be 'mu' or 'bottleneck', got {head_input!r}.")

        self.latent_dim = int(latent_dim)
        self.channels = tuple(int(c) for c in channels)
        self.image_size = int(image_size)
        self.in_channels = int(in_channels)
        self.use_residual = bool(use_residual)
        self.num_classes = int(num_classes)
        self.head_input = str(head_input)
        self.dropout_p = float(dropout)

        self.encoder = ConvVAEEncoder(
            in_channels=self.in_channels,
            image_size=self.image_size,
            channels=self.channels,
            latent_dim=self.latent_dim,
            use_residual=self.use_residual,
        )

        # Freeze unused encoder heads so optimizer/param reporting stays clean and exact.
        self.encoder.fc_logvar.requires_grad_(False)
        if self.head_input == "bottleneck":
            self.encoder.fc_mu.requires_grad_(False)
            feat_dim = self.encoder.flat_dim
        else:
            feat_dim = self.latent_dim

        self.head = nn.Sequential(
            nn.Dropout(p=self.dropout_p),
            nn.Linear(feat_dim, self.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.head_input == "mu":
            mu, _ = self.encoder(x)
            return self.head(mu)
        features = self.encoder.encode_features(x)
        return self.head(features)

    def model_config(self) -> dict[str, Any]:
        return {
            "model_type": "vae_encoder_classifier",
            "latent_dim": self.latent_dim,
            "channels": list(self.channels),
            "image_size": self.image_size,
            "in_channels": self.in_channels,
            "use_residual": self.use_residual,
            "num_classes": self.num_classes,
            "head_input": self.head_input,
            "dropout": self.dropout_p,
        }


def load_vae_encoder_weights(
    classifier: VAEEncoderClassifier,
    vae_checkpoint_path: PathLike,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load only `encoder.*` weights from a saved `ConvVAE` checkpoint into `classifier.encoder`."""
    ckpt_path = resolve_path(vae_checkpoint_path)
    payload = load_checkpoint(ckpt_path, map_location=map_location)
    state_dict = payload.get("model_state_dict")
    if not isinstance(state_dict, Mapping):
        raise KeyError(f"Checkpoint {ckpt_path} does not contain 'model_state_dict'.")

    encoder_state = {
        k[len("encoder.") :]: v for k, v in state_dict.items() if k.startswith("encoder.")
    }
    if not encoder_state:
        raise KeyError(
            f"No 'encoder.*' parameters found in VAE checkpoint {ckpt_path}."
        )
    classifier.encoder.load_state_dict(encoder_state, strict=True)
    return {
        "vae_checkpoint_path": str(ckpt_path),
        "vae_checkpoint_sha256": compute_sha256(ckpt_path),
        "vae_epoch": int(payload.get("epoch", 0)),
        "loaded_tensor_count": len(encoder_state),
    }


class PretrainedResNet18Reference(nn.Module):
    """ImageNet-1k pretrained ResNet-18 reference model.

    Accepts canonical `[B, 3, 64, 64]` float32 tensors in `[0, 1]`, deterministically
    resizes to `resize_to x resize_to` (default 224x224 bicubic) and applies ImageNet-1k
    channel normalization internally so `val` and `test` DataLoaders remain transform-free.
    """

    is_pretrained_reference: bool = True
    compare_on_test_only: bool = True

    def __init__(
        self,
        *,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        resize_to: int = 224,
        interpolation: str = "bicubic",
        normalize_mean: Sequence[float] = IMAGENET_MEAN,
        normalize_std: Sequence[float] = IMAGENET_STD,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        self.num_classes = int(num_classes)
        self.pretrained = bool(pretrained)
        self.resize_to = int(resize_to)
        self.interpolation = str(interpolation)
        self.normalize_mean = tuple(float(v) for v in normalize_mean)
        self.normalize_std = tuple(float(v) for v in normalize_std)
        self.dropout_p = float(dropout)

        weights = ResNet18_Weights.IMAGENET1K_V1 if self.pretrained else None
        backbone = resnet18(weights=weights)
        in_features = int(backbone.fc.in_features)
        if self.dropout_p > 0.0:
            backbone.fc = nn.Sequential(
                nn.Dropout(p=self.dropout_p),
                nn.Linear(in_features, self.num_classes),
            )
        else:
            backbone.fc = nn.Linear(in_features, self.num_classes)
        self.backbone = backbone

        mean_t = torch.tensor(self.normalize_mean, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(self.normalize_std, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("img_mean", mean_t)
        self.register_buffer("img_std", std_t)

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        if out.shape[-2] != self.resize_to or out.shape[-1] != self.resize_to:
            align = False if self.interpolation in ("bilinear", "bicubic") else None
            out = F.interpolate(
                out,
                size=(self.resize_to, self.resize_to),
                mode=self.interpolation,
                align_corners=align,
            )
            out = out.clamp(0.0, 1.0)
        return (out - self.img_mean) / self.img_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.preprocess(x))

    def model_config(self) -> dict[str, Any]:
        return {
            "model_type": "pretrained_resnet18",
            "num_classes": self.num_classes,
            "pretrained": self.pretrained,
            "weights": "IMAGENET1K_V1" if self.pretrained else None,
            "resize_to": self.resize_to,
            "interpolation": self.interpolation,
            "normalize_mean": list(self.normalize_mean),
            "normalize_std": list(self.normalize_std),
            "dropout": self.dropout_p,
        }


def build_classifier_from_config(
    cfg: Mapping[str, Any],
    *,
    vae_cfg: Optional[Mapping[str, Any]] = None,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Instantiate a Milestone 1 classifier from config; optionally loads VAE encoder weights."""
    model_type = str(cfg["model_type"]).lower()
    num_classes = int(cfg.get("num_classes", NUM_CLASSES))
    vae_meta = dict(vae_cfg) if vae_cfg is not None else {}

    model: nn.Module
    if model_type == "linear_probe":
        model = LinearProbe(
            latent_dim=int(cfg.get("latent_dim", vae_meta.get("latent_dim", 128))),
            num_classes=num_classes,
        )
    elif model_type == "mlp_probe":
        model = MLPProbe(
            latent_dim=int(cfg.get("latent_dim", vae_meta.get("latent_dim", 128))),
            hidden_dim=int(cfg.get("hidden_dim", 256)),
            num_classes=num_classes,
            dropout=float(cfg.get("dropout", 0.2)),
            activation=str(cfg.get("activation", "relu")),
        )
    elif model_type == "vae_encoder_classifier":
        model = VAEEncoderClassifier(
            latent_dim=int(cfg.get("latent_dim", vae_meta.get("latent_dim", 128))),
            channels=tuple(cfg.get("channels", vae_meta.get("channels", DEFAULT_ENCODER_CHANNELS))),
            image_size=int(cfg.get("image_size", vae_meta.get("image_size", IMAGE_SIZE))),
            in_channels=int(cfg.get("in_channels", vae_meta.get("in_channels", NUM_CHANNELS))),
            use_residual=bool(cfg.get("use_residual", vae_meta.get("use_residual", True))),
            num_classes=num_classes,
            head_input=str(cfg.get("head_input", "mu")),
            dropout=float(cfg.get("dropout", 0.2)),
        )
        if bool(cfg.get("load_vae_encoder_weights", False)):
            ckpt_path = cfg.get("pretrained_vae_checkpoint") or vae_meta.get("checkpoint_path")
            if not ckpt_path:
                raise ValueError(
                    "load_vae_encoder_weights=True requires `pretrained_vae_checkpoint`."
                )
            load_vae_encoder_weights(model, ckpt_path)
    elif model_type == "pretrained_resnet18":
        model = PretrainedResNet18Reference(
            num_classes=num_classes,
            pretrained=bool(cfg.get("pretrained", True)),
            resize_to=int(cfg.get("resize_to", 224)),
            interpolation=str(cfg.get("interpolation", "bicubic")),
            normalize_mean=tuple(cfg.get("normalize_mean", IMAGENET_MEAN)),
            normalize_std=tuple(cfg.get("normalize_std", IMAGENET_STD)),
            dropout=float(cfg.get("dropout", 0.0)),
        )
    else:
        raise ValueError(f"Unknown Milestone 1 classifier model_type {model_type!r}.")

    return model.to(device) if device is not None else model


def load_classifier_from_checkpoint(
    checkpoint_path: PathLike,
    *,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, dict[str, Any]]:
    """Reconstruct any saved Milestone 1 classifier from its checkpoint metadata and state_dict."""
    target_device = device or torch.device("cpu")
    payload = load_checkpoint(checkpoint_path, map_location=target_device)

    extra = payload.get("extra", {})
    model_cfg = dict(extra.get("model_config") or payload.get("config") or {})
    if "model_type" not in model_cfg:
        raise KeyError(f"Checkpoint {checkpoint_path} is missing `model_type` in model_config.")

    # Avoid downloading external ImageNet weights when restoring a fine-tuned checkpoint.
    if model_cfg["model_type"] == "pretrained_resnet18":
        model_cfg["pretrained"] = False
    if model_cfg["model_type"] == "vae_encoder_classifier":
        model_cfg["load_vae_encoder_weights"] = False

    model = build_classifier_from_config(model_cfg, device=target_device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload
