"""From-scratch manual AdamW optimizer and numerical verification against PyTorch."""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Iterable, Optional, Tuple

import torch
from torch import nn, optim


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
