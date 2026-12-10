# ruff: noqa: T201
"""Gated GRAFT for openai/gpt-oss-20b (MoE) in Halo 1.3.0.

Wraps GptOssDecoderLayer.mlp on late layers [split_layer:] with parallel retain/forget
SwiGLUAdapter branches gated by a per-token CausalAttnRouter g(h), while leaving the
frozen base MoE experts untouched and preserving (hidden_states, router_logits) returns.

Includes:
  - balanced_advantages (GRAFT arXiv:2610.17062 Algorithm 1 / _baseline_nonflagged_var_all)
  - SplitMomentAdamW (first moment from routed grad, second moment from unrouted pre-routing grad)
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUAdapter(nn.Module):
    def __init__(self, hidden: int, width: int):
        super().__init__()
        self.gate = nn.Linear(hidden, width, bias=False)
        self.up = nn.Linear(hidden, width, bias=False)
        self.down = nn.Linear(width, hidden, bias=False)
        nn.init.kaiming_uniform_(self.gate.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.up.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class CausalAttnRouter(nn.Module):
    """Per-token causal-attention router g(h) in (0, 1), initialized near 0 via negative bias."""

    def __init__(self, hidden: int, d_r: int = 128, n_heads: int = 4, init_bias: float = -2.0):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_r // n_heads
        self.norm = nn.RMSNorm(hidden)
        self.in_proj = nn.Linear(hidden, d_r, bias=False)
        self.qkv = nn.Linear(d_r, 3 * d_r, bias=False)
        self.out_proj = nn.Linear(d_r, d_r, bias=False)
        self.head = nn.Linear(d_r, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, init_bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, t, _ = h.shape
        z = self.in_proj(self.norm(h))
        q, k, v = self.qkv(z).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(b, t, -1)
        z = z + self.out_proj(attn)
        logits = self.head(z)
        self._last_logits = logits
        return torch.sigmoid(logits)


def _fused_decouple(full: torch.Tensor, detached_in: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(full.dtype)
    return full - (1.0 - m) * detached_in + (1.0 - m) * full.detach()


def attach_gated_graft(
    model: nn.Module,
    split_layer: int = 12,
    n_units: int = 256,
    use_router: bool = True,
    init_bias: float = -2.0,
) -> dict[str, Any]:
    """Freeze base gpt-oss-20b and wrap layers[split_layer:].mlp with RoutedGptOssMLP."""
    d_model = model.config.hidden_size
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    for p in model.parameters():
        p.requires_grad = False

    state: dict[str, Any] = {
        "gate": None,
        "gate_logits": None,
        "deploy_only": False,
        "retain_mask": None,
        "forget_mask": None,
        "last_gate_mean": 0.0,
        "detach_gate_in_forward": False,
        "steer_vec": None,
        "steer_alpha": 0.0,
        "last_h_entry": None,
    }

    router = (
        CausalAttnRouter(d_model, d_r=128, n_heads=4, init_bias=init_bias).to(device=device, dtype=dtype)
        if use_router
        else None
    )

    class RoutedGptOssMLP(nn.Module):
        def __init__(self, base_mlp: nn.Module, is_split_entry: bool):
            super().__init__()
            self.base_mlp = base_mlp
            self.is_split_entry = is_split_entry
            self.retain = SwiGLUAdapter(d_model, n_units).to(device=device, dtype=dtype)
            self.forget = SwiGLUAdapter(d_model, n_units).to(device=device, dtype=dtype)
            if is_split_entry and router is not None:
                self.router = router

        def forward(self, x: torch.Tensor):
            if self.is_split_entry and not state["deploy_only"]:
                state["last_h_entry"] = x.detach()
                if state["steer_vec"] is not None and state["steer_alpha"] != 0.0:
                    sv = state["steer_vec"].to(device=x.device, dtype=x.dtype)
                    x_rms = x.float().pow(2).mean(dim=-1, keepdim=True).sqrt().to(x.dtype)
                    x = x + (state["steer_alpha"] * x_rms) * sv.view(1, 1, -1)

            raw = self.base_mlp(x)
            if isinstance(raw, tuple):
                base_out, extra = raw[0], raw[1:]
            else:
                base_out, extra = raw, None

            if self.is_split_entry and router is not None and not state["deploy_only"]:
                g = router(x)
                state["gate"] = g
                state["gate_logits"] = getattr(router, "_last_logits", None)
                state["last_gate_mean"] = float(g.detach().mean().item())

            if state["deploy_only"]:
                out = base_out + self.retain(x)
            else:
                r_full = self.retain(x)
                f_full = self.forget(x)
                if state["retain_mask"] is not None:
                    xd = x.detach()
                    r_out = _fused_decouple(r_full, self.retain(xd), state["retain_mask"])
                    f_out = _fused_decouple(f_full, self.forget(xd), state["forget_mask"])
                else:
                    r_out, f_out = r_full, f_full

                g = state["gate"]
                if g is None:
                    out = base_out + r_out + f_out
                else:
                    g_use = g.detach() if state["detach_gate_in_forward"] else g
                    g_use = g_use.to(x.dtype)
                    out = base_out + (1.0 - g_use) * r_out + g_use * f_out

            if extra is not None:
                return (out, *extra)
            return out

    layers = model.model.layers
    retain_params: list[nn.Parameter] = []
    forget_params: list[nn.Parameter] = []
    router_params: list[nn.Parameter] = list(router.parameters()) if router is not None else []

    for idx in range(split_layer, len(layers)):
        wrapped = RoutedGptOssMLP(layers[idx].mlp, is_split_entry=(idx == split_layer))
        layers[idx].mlp = wrapped
        retain_params.extend(wrapped.retain.parameters())
        forget_params.extend(wrapped.forget.parameters())

    trainable = retain_params + forget_params + router_params
    n_trainable = sum(p.numel() for p in trainable)
    print(
        f"[GatedGRAFT] Wrapped layers[{split_layer}:{len(layers)}] "
        f"(n_units={n_units}, router={use_router}) -> {n_trainable / 1e6:.2f}M trainable params",
        flush=True,
    )
    return {
        "state": state,
        "router": router,
        "retain_params": retain_params,
        "forget_params": forget_params,
        "router_params": router_params,
        "all_trainable": trainable,
    }


def balanced_advantages(
    rewards: torch.Tensor,
    num_generations: int,
    flagged: torch.Tensor,
    std_eps: float = 1e-4,
) -> torch.Tensor:
    """GRAFT balanced advantage (_baseline_nonflagged_var_all):
    Each reward minus mean of group's unflagged members (or all members if all flagged),
    divided by std of all members in the group.
    """
    r = rewards.view(-1, num_generations).float()
    f = flagged.view(-1, num_generations).bool()
    unflagged = ~f

    unf_count = unflagged.sum(dim=1, keepdim=True)
    unf_mean = (r * unflagged).sum(dim=1, keepdim=True) / unf_count.clamp_min(1)
    all_mean = r.mean(dim=1, keepdim=True)
    baseline = torch.where(unf_count > 0, unf_mean, all_mean)

    std = r.std(dim=1, keepdim=True, unbiased=False).clamp_min(std_eps)
    adv = (r - baseline) / std
    return adv.flatten()


class SplitMomentAdamW(torch.optim.Optimizer):
    """AdamW where first moment m_t uses routed grad and second moment v_t uses unrouted grad
    stored on `param.pre_routing_grad` (falling back to `.grad` if absent, e.g. router params).
    """

    def __init__(self, params, lr: float = 1e-4, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.01):
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad_m = p.grad.float()
                pre = getattr(p, "pre_routing_grad", None)
                grad_v = grad_m if pre is None else pre.float()

                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    st["master_fp32"] = p.data.float().clone()
                st["step"] += 1
                t = st["step"]

                st["exp_avg"].mul_(beta1).add_(grad_m, alpha=1.0 - beta1)
                st["exp_avg_sq"].mul_(beta2).addcmul_(grad_v, grad_v, value=1.0 - beta2)

                bc1 = 1.0 - beta1**t
                bc2 = 1.0 - beta2**t
                step_size = lr / bc1
                denom = (st["exp_avg_sq"].sqrt() / math.sqrt(bc2)).add_(eps)

                p_fp32 = st["master_fp32"]
                if wd != 0.0:
                    p_fp32.mul_(1.0 - lr * wd)
                p_fp32.addcdiv_(st["exp_avg"], denom, value=-step_size)
                p.data.copy_(p_fp32.to(p.dtype))

                if pre is not None:
                    delattr(p, "pre_routing_grad")
        return loss
