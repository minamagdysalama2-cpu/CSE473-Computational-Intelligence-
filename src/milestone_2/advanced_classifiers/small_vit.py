"""Small Vision Transformer (Small ViT) implemented from scratch for 64x64 RGB images.

Member 3 — Milestone 2 (CSE473 / CSE480 Computational Intelligence).
Every building block (PatchEmbedding, MultiHeadSelfAttention, TransformerMLP,
PreLNTransformerBlock, SmallViT) is written explicitly without black-box wrappers
so every tensor shape and mathematical operation is clear and auditable.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import torch
from torch import nn

from src.common.utilities import ensure_dir, resolve_path


class PatchEmbedding(nn.Module):
    """Split an image (B, C, H, W) into non-overlapping P x P patches and project to D.

    Using a Conv2d with kernel_size=patch_size and stride=patch_size is mathematically
    identical to flattening each P x P x C patch and applying a shared Linear(C*P*P, D).
    """

    def __init__(
        self,
        image_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 192,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be divisible by patch_size ({patch_size})."
            )
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.grid_size = self.image_size // self.patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) -> (B, D, H/P, W/P) -> (B, num_patches, D)
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class MultiHeadSelfAttention(nn.Module):
    """Explicit Scaled Dot-Product Multi-Head Self-Attention.

    For each head h:
        Attention(Q_h, K_h, V_h) = softmax((Q_h @ K_h^T) / sqrt(d_k)) @ V_h
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.qkv = nn.Linear(self.embed_dim, 3 * self.embed_dim, bias=True)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.proj_drop = nn.Dropout(proj_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape

        # Compute Q, K, V in one linear projection and split into heads:
        # (B, N, 3*D) -> (B, N, 3, H, d_k) -> (3, B, H, N, d_k)
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product attention scores: (B, H, N, N)
        attn_scores = (q @ k.transpose(-2, -1)) * self.scale
        attn_weights = attn_scores.softmax(dim=-1)
        attn_weights = self.attn_drop(attn_weights)

        # Weighted sum of values: (B, H, N, d_k) -> (B, N, D)
        out = (attn_weights @ v).transpose(1, 2).reshape(bsz, seq_len, dim)
        out = self.proj_drop(self.out_proj(out))
        return out


class TransformerMLP(nn.Module):
    """Position-wise feed-forward network: Linear(D -> mlp_dim) -> GELU -> Linear(mlp_dim -> D)."""

    def __init__(self, embed_dim: int, mlp_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, mlp_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(mlp_dim, embed_dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.act(self.fc1(x)))
        x = self.drop2(self.fc2(x))
        return x


class PreLNTransformerBlock(nn.Module):
    """Pre-LayerNorm Transformer encoder block with residual connections.

    x = x + MHSA(LayerNorm(x))
    x = x + MLP(LayerNorm(x))
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_dim: int,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = TransformerMLP(embed_dim=embed_dim, mlp_dim=mlp_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class SmallViT(nn.Module):
    """Small Vision Transformer trained from random initialization on 64x64 RGB images."""

    def __init__(
        self,
        image_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.embed_dim = int(embed_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.mlp_dim = int(round(self.embed_dim * self.mlp_ratio))
        self.dropout = float(dropout)
        self.attn_dropout = float(attn_dropout)

        # 1. Patch embedding: (B, 3, 64, 64) -> (B, num_patches, embed_dim)
        self.patch_embed = PatchEmbedding(
            image_size=self.image_size,
            patch_size=self.patch_size,
            in_channels=self.in_channels,
            embed_dim=self.embed_dim,
        )
        num_patches = self.patch_embed.num_patches

        # 2. Learnable [CLS] token and learnable 1D positional embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, self.embed_dim))
        self.pos_drop = nn.Dropout(self.dropout)

        # 3. Stack of Pre-LN Transformer encoder blocks
        self.blocks = nn.ModuleList(
            [
                PreLNTransformerBlock(
                    embed_dim=self.embed_dim,
                    num_heads=self.num_heads,
                    mlp_dim=self.mlp_dim,
                    dropout=self.dropout,
                    attn_dropout=self.attn_dropout,
                )
                for _ in range(self.depth)
            ]
        )

        # 4. Final LayerNorm + linear classification head on [CLS] token
        self.norm = nn.LayerNorm(self.embed_dim)
        self.head = nn.Linear(self.embed_dim, self.num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="linear")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        tokens = self.patch_embed(x)  # (B, num_patches, D)
        cls_tokens = self.cls_token.expand(bsz, -1, -1)  # (B, 1, D)
        tokens = torch.cat([cls_tokens, tokens], dim=1)  # (B, num_patches + 1, D)
        tokens = self.pos_drop(tokens + self.pos_embed)

        for block in self.blocks:
            tokens = block(tokens)

        tokens = self.norm(tokens)
        cls_out = tokens[:, 0]  # (B, D)
        return self.head(cls_out)  # (B, num_classes)

    def model_config(self) -> dict[str, Any]:
        """Serialize model constructor parameters for checkpoint reproduction."""
        return {
            "model_type": "small_vit",
            "image_size": self.image_size,
            "patch_size": self.patch_size,
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "embed_dim": self.embed_dim,
            "depth": self.depth,
            "num_heads": self.num_heads,
            "mlp_ratio": self.mlp_ratio,
            "dropout": self.dropout,
            "attn_dropout": self.attn_dropout,
        }


def build_small_vit(model_config: Mapping[str, Any]) -> SmallViT:
    """Instantiate SmallViT from a config dict (ignoring extra 'model_type' key)."""
    kwargs = {k: v for k, v in model_config.items() if k != "model_type"}
    return SmallViT(**kwargs)


def load_small_vit_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[SmallViT, dict[str, Any]]:
    """Rebuild a SmallViT model and load its saved weights from a checkpoint."""
    ckpt_resolved = resolve_path(checkpoint_path)
    payload = torch.load(ckpt_resolved, map_location=device, weights_only=False)
    model_cfg = payload.get("model_config")
    if not isinstance(model_cfg, Mapping):
        model_cfg = payload.get("config", {}).get("model_config")
    if not isinstance(model_cfg, Mapping):
        raise ValueError(f"Checkpoint {ckpt_resolved} does not contain model_config.")
    model = build_small_vit(model_cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def draw_small_vit_architecture_diagram(
    model_config: Mapping[str, Any],
    *,
    output_path: str | Path = "results/figures/m2_small_vit_architecture.png",
    total_params: int | None = None,
) -> Path:
    """Render a clean block diagram of the Small ViT architecture for the report & oral."""
    img = int(model_config.get("image_size", 64))
    patch = int(model_config.get("patch_size", 8))
    n_patches = (img // patch) ** 2
    dim = int(model_config.get("embed_dim", 192))
    depth = int(model_config.get("depth", 6))
    heads = int(model_config.get("num_heads", 3))
    mlp_ratio = float(model_config.get("mlp_ratio", 4.0))
    mlp_dim = int(round(dim * mlp_ratio))
    n_cls = int(model_config.get("num_classes", 10))
    dropout = float(model_config.get("dropout", 0.1))

    out_path = resolve_path(output_path)
    ensure_dir(out_path.parent)

    fig, ax = plt.subplots(figsize=(13.5, 4.4))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    boxes = [
        (0.2, 1.5, 1.75, 1.5, "#E8F1FA", "#2B6CB0", f"Input Image\n{img}x{img}x3\n(RGB [0,1])"),
        (
            2.35,
            1.5,
            2.05,
            1.5,
            "#EDF2F7",
            "#4A5568",
            f"Patch Embedding\nConv2d {patch}x{patch}, s={patch}\n{n_patches} tokens x D={dim}",
        ),
        (
            4.8,
            1.5,
            2.15,
            1.5,
            "#FEFCBF",
            "#B7791F",
            f"Prepend [CLS] +\nPositional Embed\n({n_patches + 1}, {dim}) + Drop({dropout})",
        ),
        (
            7.35,
            0.95,
            3.35,
            2.6,
            "#E6FFFA",
            "#2C7A7B",
            f"Transformer Encoder x {depth}\n"
            f"------------------------\n"
            f"LN -> MHSA ({heads} heads, d_k={dim // heads})\n"
            f"+ Residual Skip\n"
            f"LN -> MLP ({dim} -> {mlp_dim} -> {dim}, GELU)\n"
            f"+ Residual Skip",
        ),
        (
            11.1,
            1.5,
            2.65,
            1.5,
            "#FED7D7",
            "#C53030",
            f"Classification Head\nLayerNorm -> [CLS] token\nLinear({dim} -> {n_cls})\n10 Class Logits",
        ),
    ]

    for x, y, w, h, fc, ec, text in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.8,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color="#1A202C",
        )

    arrow_xs = [(1.98, 2.32), (4.43, 4.77), (6.98, 7.32), (10.73, 11.07)]
    for x0, x1 in arrow_xs:
        ax.annotate(
            "",
            xy=(x1, 2.25),
            xytext=(x0, 2.25),
            arrowprops={"arrowstyle": "->", "lw": 2.0, "color": "#2D3748"},
        )

    param_note = f" | Total Params: {total_params:,}" if total_params is not None else ""
    ax.set_title(
        f"Small ViT Architecture (Random Init, 64x64 RGB, Patch {patch}x{patch}, "
        f"D={dim}, L={depth}, H={heads}){param_note}",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path
