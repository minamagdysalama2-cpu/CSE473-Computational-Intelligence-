"""From-scratch AdamW optimizer implementation and step-by-step verification against PyTorch.

Member 3 — Milestone 2 (CSE473 / CSE480 Computational Intelligence).
Implements decoupled weight decay AdamW (Loshchilov & Hutter, 2019) cleanly in ~25 lines
of update math so every single line can be walked through and verified in the oral defense.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.optim import Optimizer

from src.common.utilities import ensure_dir, resolve_path


class ManualAdamW(Optimizer):
    """From-scratch implementation of AdamW (Adam with decoupled weight decay).

    At step t >= 1, for each parameter tensor p with gradient g:
        1. Decoupled weight decay: p <- p * (1 - lr * weight_decay)
        2. First moment (mean):    m <- beta1 * m + (1 - beta1) * g
        3. Second moment (var):    v <- beta2 * v + (1 - beta2) * (g * g)
        4. Bias-corrected moments: m_hat = m / (1 - beta1^t)
                                   v_hat = v / (1 - beta2^t)
        5. Parameter update:       p <- p - lr * m_hat / (sqrt(v_hat) + eps)
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")
        if eps < 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")

        defaults = {
            "lr": float(lr),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Perform a single optimization step matching torch.optim.AdamW."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad

                # Initialize optimizer state on first step for this parameter
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)      # m_0 = 0
                    state["exp_avg_sq"] = torch.zeros_like(p)   # v_0 = 0

                state["step"] += 1
                t = state["step"]
                m = state["exp_avg"]
                v = state["exp_avg_sq"]

                # Step 1: Decoupled weight decay (applied directly to weights, NOT added to grad)
                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)

                # Step 2 & 3: Update biased first and second moment estimates
                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                # Step 4: Bias-correction factors
                bias_correction1 = 1.0 - (beta1 ** t)
                bias_correction2 = 1.0 - (beta2 ** t)

                # Step 5: Compute adaptive step and update parameter
                step_size = lr / bias_correction1
                denom = (v.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                p.addcdiv_(m, denom, value=-step_size)

        return loss


def verify_manual_adamw_vs_torch(
    *,
    num_steps: int = 50,
    lr: float = 1e-3,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 1e-2,
    seed: int = 42,
    output_csv: str | Path = "results/tables/table_2_3_manual_adamw_verification.csv",
    output_figure: str | Path = "results/figures/m2_manual_adamw_verification.png",
) -> dict[str, Any]:
    """Verify ManualAdamW produces identical weights to torch.optim.AdamW step-by-step."""
    torch.manual_seed(seed)

    def make_tiny_model() -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(16, 32),
            nn.GELU(),
            nn.Linear(32, 10),
        )

    model_manual = make_tiny_model()
    model_torch = make_tiny_model()
    model_torch.load_state_dict(model_manual.state_dict())

    opt_manual = ManualAdamW(
        model_manual.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
    )
    opt_torch = torch.optim.AdamW(
        model_torch.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
    )
    criterion = nn.CrossEntropyLoss()

    rows: list[dict[str, Any]] = []
    max_overall_weight_diff = 0.0
    max_overall_loss_diff = 0.0

    for step in range(1, num_steps + 1):
        x = torch.randn(32, 16)
        y = torch.randint(0, 10, (32,))

        opt_manual.zero_grad()
        loss_m = criterion(model_manual(x), y)
        loss_m.backward()
        opt_manual.step()

        opt_torch.zero_grad()
        loss_t = criterion(model_torch(x), y)
        loss_t.backward()
        opt_torch.step()

        weight_diff = max(
            (pm.detach() - pt.detach()).abs().max().item()
            for pm, pt in zip(model_manual.parameters(), model_torch.parameters())
        )
        loss_diff = abs(loss_m.item() - loss_t.item())
        max_overall_weight_diff = max(max_overall_weight_diff, weight_diff)
        max_overall_loss_diff = max(max_overall_loss_diff, loss_diff)

        rows.append(
            {
                "step": step,
                "manual_loss": f"{loss_m.item():.8f}",
                "torch_loss": f"{loss_t.item():.8f}",
                "abs_loss_diff": f"{loss_diff:.3e}",
                "max_abs_weight_diff": f"{weight_diff:.3e}",
            }
        )

    csv_path = resolve_path(output_csv)
    ensure_dir(csv_path.parent)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=("step", "manual_loss", "torch_loss", "abs_loss_diff", "max_abs_weight_diff"),
        )
        writer.writeheader()
        writer.writerows(rows)

    fig_path = resolve_path(output_figure)
    ensure_dir(fig_path.parent)
    steps = [int(r["step"]) for r in rows]
    m_losses = [float(r["manual_loss"]) for r in rows]
    t_losses = [float(r["torch_loss"]) for r in rows]
    w_diffs = [max(float(r["max_abs_weight_diff"]), 1e-12) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax1.plot(steps, m_losses, label="ManualAdamW", linewidth=2.2)
    ax1.plot(steps, t_losses, "--", label="torch.optim.AdamW", linewidth=1.8)
    ax1.set_title("Training Loss: ManualAdamW vs torch.optim.AdamW", fontweight="bold")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.semilogy(steps, w_diffs, color="#C53030", linewidth=2.0)
    ax2.set_title("Max Absolute Weight Difference (Log Scale)", fontweight="bold")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("max |W_manual - W_torch|")
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        f"ManualAdamW Verification (max weight diff = {max_overall_weight_diff:.2e})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    return {
        "num_steps": num_steps,
        "max_abs_weight_diff": max_overall_weight_diff,
        "max_abs_loss_diff": max_overall_loss_diff,
        "passed": max_overall_weight_diff < 1e-6,
        "csv_path": str(csv_path),
        "figure_path": str(fig_path),
    }


if __name__ == "__main__":
    result = verify_manual_adamw_vs_torch()
    print("ManualAdamW vs torch.optim.AdamW verification:")
    for k, v in result.items():
        print(f"  {k}: {v}")
