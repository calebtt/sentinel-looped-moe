"""Single-GPU Muon (NS-5) + AdamW hybrid optimizer for SentinelLooped-MoE.

Applies 5-step Quintic Newton-Schulz orthogonalization to all internal 2D hidden matrices
and batched 3D MoE expert tensors `[E, m, n]` with Moonlight RMS scaling `0.2 * sqrt(max(m, n))`
and decoupled weight decay, while updating embeddings, lm_head, routers, norms, gates, and scalars
with AdamW. Automatically uses fp32 Newton-Schulz on pre-Ampere GPUs (e.g. V100) and CPU,
and bf16 on SM >= 80 GPUs.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import Optimizer


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, use_bf16: bool | None = None) -> torch.Tensor:
    """5-step Quintic Newton-Schulz orthogonalization supporting 2D `[m, n]` and 3D `[E, m, n]` tensors."""
    assert G.ndim in (2, 3), f"Expected 2D or 3D tensor, got {G.shape}"
    a, b, c = (3.4445, -4.7750, 2.0315)
    if use_bf16 is None:
        use_bf16 = G.is_cuda and torch.cuda.get_device_capability(G.device)[0] >= 8
    X = G.bfloat16() if use_bf16 else G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


class MuonNS5(Optimizer):
    """Muon (NS-5) for 2D hidden matrices and batched 3D MoE experts with decoupled weight decay."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 3e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.1,
        ns_steps: int = 5,
        use_bf16: bool | None = None,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            use_bf16=use_bf16,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            use_bf16 = group.get("use_bf16", None)
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                scale = 0.2 * math.sqrt(max(p.size(-2), p.size(-1)))

                if p.ndim == 3:
                    # Branchless, zero-host-sync mask: inactive experts (grad == 0) keep weights & momentum untouched.
                    # Uses (g != 0) rather than (g.abs() > 0) so NaN gradients remain active (NaN != 0 is True) and surface!
                    # Note: momentum of inactive experts is intentionally frozen until tokens route to them again.
                    active_mask = (g != 0).any(dim=(-2, -1), keepdim=True)
                    new_buf = buf.mul(beta).add_(g)
                    buf.copy_(torch.where(active_mask, new_buf, buf))
                    u = g.add(buf, alpha=beta) if nesterov else buf
                    orth = zeropower_via_newtonschulz5(u, steps=ns_steps, use_bf16=use_bf16)
                    p_updated = p.mul(1.0 - lr * wd) if wd > 0.0 else p.clone()
                    p_updated.add_(orth.to(p.dtype), alpha=-lr * scale)
                    p.copy_(torch.where(active_mask, p_updated, p))
                else:
                    buf.mul_(beta).add_(g)
                    u = g.add(buf, alpha=beta) if nesterov else buf
                    orth = zeropower_via_newtonschulz5(u, steps=ns_steps, use_bf16=use_bf16)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth.to(p.dtype), alpha=-lr * scale)
        return loss


def build_muon_adamw_optimizers(
    model: torch.nn.Module,
    lr_muon: float = 3e-3,
    lr_adam: float = 1.5e-3,
    weight_decay: float = 0.1,
    router_lr_scale: float | None = None,
    engram_lr_mult: float = 5.0,
    muon_use_bf16: bool | None = None,
) -> tuple[MuonNS5, torch.optim.AdamW]:
    """Partition model parameters into 2D/3D hidden matrices (Muon NS-5) vs rest (AdamW).

    Engram routing (DeepSeek arXiv:2601.07372):
      - `engram_table` (sparse N-gram embedding tables): dedicated AdamW group with `wd=0.0`
        and `lr = engram_lr_mult * lr_adam` (default `5.0x`, `lr_scale=engram_lr_mult`).
      - `engram_modules.*.w_k` / `w_v` (dense 2D projections): AdamW `decay` group (`wd=weight_decay`).
      - `engram_modules.*.conv` / `norm_*`: AdamW `nodecay` group (`wd=0.0`).
      - Backbone 2D/3D matrices stay in Muon NS-5 untouched.
    """
    muon_params = []
    adam_decay = []
    adam_router = []
    adam_nodecay = []
    adam_engram_table = []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen or "expert_bias" in name:
            continue
        seen.add(id(p))
        if "engram_modules" in name:
            if "engram_table" in name:
                adam_engram_table.append(p)
            elif name.endswith(".w_k.weight") or name.endswith(".w_v.weight"):
                adam_decay.append(p)
            else:
                adam_nodecay.append(p)
            continue

        is_emb_or_head = (
            ("embed" in name)
            or ("lm_head" in name)
            or ("loop_emb" in name)
            or ("inject_logits" in name)
            or ("inject_norm" in name)
            or ("v_res_logits" in name)
            or ("head_gate" in name)
            or ("router" in name)
        )
        if p.ndim in (2, 3) and not is_emb_or_head:
            muon_params.append(p)
        elif p.ndim >= 2 and not is_emb_or_head:
            adam_decay.append(p)
        elif "router" in name and router_lr_scale is not None:
            adam_router.append(p)
        elif ("embed" in name) or ("lm_head" in name) or ("router" in name):
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    opt_muon = MuonNS5(
        muon_params,
        lr=lr_muon,
        momentum=0.95,
        nesterov=True,
        weight_decay=weight_decay,
        ns_steps=5,
        use_bf16=muon_use_bf16,
    )
    use_fused = torch.cuda.is_available()
    adam_groups = [
        {"params": adam_decay, "weight_decay": weight_decay, "lr": lr_adam, "lr_scale": 1.0, "group_name": "decay"},
        {"params": adam_nodecay, "weight_decay": 0.0, "lr": lr_adam, "lr_scale": 1.0, "group_name": "nodecay"},
    ]
    if adam_router and router_lr_scale is not None:
        adam_groups.append(
            {
                "params": adam_router,
                "weight_decay": 0.0,
                "lr": lr_adam * float(router_lr_scale),
                "lr_scale": float(router_lr_scale),
                "group_name": "router",
            }
        )
    if adam_engram_table:
        adam_groups.append(
            {
                "params": adam_engram_table,
                "weight_decay": 0.0,
                "lr": lr_adam * float(engram_lr_mult),
                "lr_scale": float(engram_lr_mult),
                "group_name": "engram_table",
            }
        )
    opt_adam = torch.optim.AdamW(
        adam_groups,
        lr=lr_adam,
        betas=(0.9, 0.95),
        fused=use_fused,
    )
    return opt_muon, opt_adam
