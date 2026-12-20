"""From-scratch manual AdamW optimizer and numerical verification against PyTorch."""

from __future__ import annotations

import copy
import csv
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn, optim

from src.common.utilities import ensure_dir, resolve_path


class ManualAdamW(optim.Optimizer):
    """Decoupled weight-decay AdamW implemented from scratch using elementary tensor ops."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid betas: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = {
            "lr": float(lr),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        """Perform one decoupled AdamW parameter update step."""
        loss: Optional[float] = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            weight_decay = float(group["weight_decay"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("ManualAdamW does not support sparse gradients.")

                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                exp_avg: torch.Tensor = state["exp_avg"]
                exp_avg_sq: torch.Tensor = state["exp_avg_sq"]
                state["step"] += 1
                step_num = int(state["step"])

                # Decoupled L2 weight decay applied directly to parameters (not accumulated in m_t).
                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)

                # Biased first and second raw moment estimates.
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bias_correction1 = 1.0 - (beta1 ** step_num)
                bias_correction2 = 1.0 - (beta2 ** step_num)

                step_size = lr / bias_correction1
                bias_correction2_sqrt = math.sqrt(bias_correction2)
                denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(eps)

                p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def verify_manual_adamw_against_torch(
    *,
    num_steps: int = 20,
    lr: float = 1e-3,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 1e-2,
    dtype: torch.dtype = torch.float64,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare ManualAdamW step-by-step against `torch.optim.AdamW` on a deterministic problem."""
    gen = torch.Generator().manual_seed(int(seed))
    model_manual = nn.Sequential(
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 10),
    ).to(dtype=dtype)
    model_torch = copy.deepcopy(model_manual)

    opt_manual = ManualAdamW(
        model_manual.parameters(),
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
    )
    opt_torch = optim.AdamW(
        model_torch.parameters(),
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
    )

    loss_fn = nn.CrossEntropyLoss()
    max_param_diff = 0.0
    max_loss_diff = 0.0
    manual_losses: list[float] = []
    torch_losses: list[float] = []

    x = torch.randn(16, 16, generator=gen, dtype=dtype)
    y = torch.randint(0, 10, (16,), generator=gen)

    for _ in range(int(num_steps)):
        opt_manual.zero_grad()
        loss_m = loss_fn(model_manual(x), y)
        loss_m.backward()
        opt_manual.step()

        opt_torch.zero_grad()
        loss_t = loss_fn(model_torch(x), y)
        loss_t.backward()
        opt_torch.step()

        manual_losses.append(float(loss_m.item()))
        torch_losses.append(float(loss_t.item()))
        max_loss_diff = max(max_loss_diff, abs(float(loss_m.item()) - float(loss_t.item())))

        for pm, pt in zip(model_manual.parameters(), model_torch.parameters()):
            diff = float((pm.detach() - pt.detach()).abs().max().item())
            if diff > max_param_diff:
                max_param_diff = diff

    return {
        "dtype": str(dtype),
        "num_steps": int(num_steps),
        "lr": float(lr),
        "betas": list(betas),
        "eps": float(eps),
        "weight_decay": float(weight_decay),
        "max_param_abs_diff": max_param_diff,
        "max_loss_abs_diff": max_loss_diff,
        "initial_loss_manual": manual_losses[0],
        "final_loss_manual": manual_losses[-1],
        "final_loss_torch": torch_losses[-1],
    }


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
