"""HuggingFace PreTrainedModel implementations for SentinelLooped-MoE LMs and Data Curators.

Includes:
  - SentinelForCausalLM: Recurrent-depth Mixture-of-Experts causal language model
      (RMSNorm, QK-Norm, V-Res, Headwise Gated Attention, ReLU^2, Aux-Loss-Free MoE,
      Prelude -> Looped Core x K -> Coda with learned x0 input injection).
  - SentinelCuratorModel: Causal multi-axis document scorer built directly on a
      SentinelLooped-MoE backbone with dropped lm_head and concat[masked_mean, last_nonpad]
      regression head, supporting variable test-time depth (K=1 fast stage-1 filter, K=3 stage-2).
"""
from __future__ import annotations

import re
from typing import Any, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    from .configuration_sentinel import SentinelConfig, SentinelCuratorConfig
    from .engram import EngramLayer, build_identity_lut
except ImportError:
    from configuration_sentinel import SentinelConfig, SentinelCuratorConfig
    from engram import EngramLayer, build_identity_lut


_BEGIN_DOC_RE = re.compile(r"\\begin\{document\}", re.IGNORECASE)
_ABSTRACT_RE = re.compile(r"\\begin\{abstract\}", re.IGNORECASE)


def strip_latex_preamble(text: str) -> str:
    """Strip LaTeX preambles (\\documentclass ... \\begin{document}) before scoring.

    Prevents macro-heavy arXiv source preambles from consuming the curator's character budget.
    """
    if "\\documentclass" not in text[:1500] and "\\usepackage" not in text[:1500]:
        return text
    m = _ABSTRACT_RE.search(text)
    if m is not None and m.start() < 25000:
        return text[m.start():].lstrip()
    m = _BEGIN_DOC_RE.search(text)
    if m is not None and m.start() < 25000:
        return text[m.end():].lstrip()
    return text


def _relu2_safe(h: torch.Tensor) -> torch.Tensor:
    """Compute ReLU^2 safely in fp32 when running under fp16 (prevents Volta/Turing overflow)."""
    if h.dtype == torch.float16:
        return F.relu(h.float()).square().to(torch.float16)
    return F.relu(h).square()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(orig_dtype) * self.weight


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat([out1, out2], dim=-1)


class LazyRoPE(nn.Module):
    """Device- and dtype-safe RoPE cache (immune to meta-device load NaNs)."""

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        self._cache: dict[tuple[torch.device, torch.dtype, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def get(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        cap = max(128, ((seq_len + 127) // 128) * 128)
        key = (device, dtype, cap)
        if key not in self._cache:
            inv_freq = 1.0 / (
                self.theta ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim)
            )
            t = torch.arange(cap, device=device, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)
            cos = freqs.cos().to(dtype)[None, None, :, :]
            sin = freqs.sin().to(dtype)[None, None, :, :]
            self._cache[key] = (cos, sin)
        cos, sin = self._cache[key]
        return cos[:, :, :seq_len, :], sin[:, :, :seq_len, :]


class SentinelAttention(nn.Module):
    def __init__(self, config: SentinelConfig, is_first_layer: bool = False):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.kv_rep = self.num_heads // self.num_kv_heads
        self.is_first_layer = bool(is_first_layer)
        self.use_qk_norm = config.use_qk_norm
        self.use_v_res = config.use_v_res
        self.use_headwise_gate = config.use_headwise_gate

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        if self.use_headwise_gate:
            self.head_gate = nn.Linear(self.hidden_size, self.num_heads, bias=True)
        if self.use_v_res and not self.is_first_layer:
            self.v_res_logits = nn.Parameter(torch.zeros(config.max_loops))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: Optional[torch.Tensor],
        loop_idx: int = 0,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if self.is_first_layer:
            v0_out = v
        else:
            v0_out = v0
            if self.use_v_res and v0 is not None:
                lam = torch.sigmoid(self.v_res_logits[loop_idx]).to(v.dtype)
                v = (1.0 - lam) * v + lam * v0

        if self.kv_rep > 1:
            k_attn = k.repeat_interleave(self.kv_rep, dim=1)
            v_attn = v.repeat_interleave(self.kv_rep, dim=1)
        else:
            k_attn = k
            v_attn = v

        y = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=True)

        if self.use_headwise_gate:
            gate = torch.sigmoid(self.head_gate(x)).transpose(1, 2).unsqueeze(-1).to(y.dtype)
            y = y * gate

        y = y.transpose(1, 2).contiguous().view(B, T, self.hidden_size)
        return self.o_proj(y), v0_out


class SentinelMLP(nn.Module):
    """Iso-parameter ReLU^2 2-matrix MLP (pairs cleanly with Muon NS-5)."""

    def __init__(self, config: SentinelConfig):
        super().__init__()
        self.w_up = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.w_down = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_type = config.mlp_act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.w_up(x)
        h = _relu2_safe(h) if self.act_type == "relu2" else F.gelu(h)
        return self.w_down(h)


class SentinelMoE(nn.Module):
    """Fine-grained Aux-Loss-Free MoE FFN.

    Combines 1 always-active shared ReLU^2 expert with E fine-grained routed ReLU^2 experts
    selected via sigmoid scoring + non-gradient dynamic load-balancing bias `expert_bias`.
    Uses `torch._grouped_mm` in bf16 on SM >= 80 GPUs with an exact sorted-slice fallback
    for float32, fp16, older GPUs, and CPU.
    """

    def __init__(self, config: SentinelConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.moe_inter = config.moe_intermediate_size
        self.shared_inter = config.shared_intermediate_size
        self.bias_lr = config.moe_bias_lr
        self.act_type = config.mlp_act

        self.router = nn.Linear(self.hidden_size, self.num_experts, bias=False)
        self.experts_w_up = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, self.moe_inter))
        self.experts_w_down = nn.Parameter(torch.empty(self.num_experts, self.moe_inter, self.hidden_size))
        if self.shared_inter > 0:
            self.shared_w_up = nn.Linear(self.hidden_size, self.shared_inter, bias=False)
            self.shared_w_down = nn.Linear(self.shared_inter, self.hidden_size, bias=False)
        else:
            self.shared_w_up = None
            self.shared_w_down = None

        self.expert_bias = nn.Parameter(torch.zeros(self.num_experts, dtype=torch.float32), requires_grad=False)
        self.register_buffer("expert_load", torch.zeros(self.num_experts, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "per_loop_load",
            torch.zeros(config.max_loops, self.num_experts, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer("_bias_flip_num", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_bias_flip_den", torch.zeros((), dtype=torch.float32), persistent=False)

    def _act(self, h: torch.Tensor) -> torch.Tensor:
        if self.act_type == "relu2":
            return _relu2_safe(h)
        return F.gelu(h)

    def forward(
        self,
        x: torch.Tensor,
        loop_idx: int = 0,
        record_load: bool = True,
    ) -> torch.Tensor:
        B, T, D = x.shape
        N = B * T
        x_flat = x.reshape(N, D)

        if self.shared_w_up is not None and self.shared_w_down is not None:
            shared_out = self.shared_w_down(self._act(self.shared_w_up(x_flat)))
        else:
            shared_out = None

        router_logits = self.router(x_flat).float()
        scores = torch.sigmoid(router_logits)
        biased_scores = scores + self.expert_bias.detach().unsqueeze(0)
        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)
        topk_scores = scores.gather(-1, topk_idx)
        topk_weights = (topk_scores / (topk_scores.sum(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)

        flat_e = topk_idx.reshape(-1)
        order = torch.argsort(flat_e, stable=False)
        sorted_e = flat_e[order]
        tok_idx = order // self.top_k
        counts = torch.bincount(sorted_e, minlength=self.num_experts)

        if self.training and record_load:
            with torch.no_grad():
                c_f32 = counts.to(torch.float32)
                self.expert_load.add_(c_f32)
                if 0 <= loop_idx < self.per_loop_load.size(0):
                    self.per_loop_load[loop_idx].add_(c_f32)
                _, raw_topk = torch.topk(scores.detach(), k=self.top_k, dim=-1)
                matches = (topk_idx.unsqueeze(-1) == raw_topk.unsqueeze(-2)).any(dim=-1)
                self._bias_flip_num.add_((~matches).float().sum())
                self._bias_flip_den.add_(float(topk_idx.numel()))

        x_sorted = x_flat[tok_idx]
        w_sorted = topk_weights.reshape(-1)[order].unsqueeze(-1)

        autocast_bf16 = (
            torch.is_autocast_enabled("cuda")
            and hasattr(torch, "get_autocast_dtype")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
        in_bf16 = (x.dtype == torch.bfloat16) or autocast_bf16
        use_grouped = (
            hasattr(torch, "_grouped_mm")
            and x.is_cuda
            and in_bf16
            and torch.cuda.get_device_capability(x.device)[0] >= 8
        )

        if use_grouped:
            offs = counts.cumsum(0, dtype=torch.int32)
            # Cast per call so each loop pass reduces gradients into fp32 master weights in fp32 (not bf16)
            h = self._act(
                torch._grouped_mm(x_sorted.to(torch.bfloat16), self.experts_w_up.to(torch.bfloat16), offs=offs)
            ).to(torch.bfloat16)
            y_sorted = torch._grouped_mm(h, self.experts_w_down.to(torch.bfloat16), offs=offs)
        else:
            counts_list = counts.tolist()
            y_chunks = []
            pos = 0
            w_up = self.experts_w_up.to(x.dtype)
            w_dn = self.experts_w_down.to(x.dtype)
            for e, c in enumerate(counts_list):
                if c == 0:
                    continue
                xc = x_sorted[pos : pos + c]
                hc = self._act(xc @ w_up[e])
                y_chunks.append(hc @ w_dn[e])
                pos += c
            y_sorted = torch.cat(y_chunks, dim=0) if y_chunks else x_sorted.new_empty((0, D))

        routed_out = torch.zeros_like(x_flat)
        routed_out.index_add_(0, tok_idx, (y_sorted * w_sorted).to(routed_out.dtype))

        out = routed_out if shared_out is None else (shared_out + routed_out)
        return out.view(B, T, D)


class SentinelBlock(nn.Module):
    def __init__(self, config: SentinelConfig, is_first_layer: bool = False, use_moe: bool = False):
        super().__init__()
        self.norm1 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = SentinelAttention(config, is_first_layer=is_first_layer)
        self.norm2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp: nn.Module = SentinelMoE(config) if use_moe else SentinelMLP(config)
        self.use_moe = bool(use_moe)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: Optional[torch.Tensor],
        loop_idx: int = 0,
        record_load: bool = True,
        pass_idx: Optional[int] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, v0_out = self.attn(self.norm1(x), cos, sin, v0, loop_idx=loop_idx)
        x = x + attn_out
        if self.use_moe:
            stat_idx = loop_idx if pass_idx is None else pass_idx
            x = x + self.mlp(self.norm2(x), loop_idx=stat_idx, record_load=record_load)
        else:
            x = x + self.mlp(self.norm2(x))
        return x, v0_out


class SentinelForCausalLM(PreTrainedModel):
    """SentinelLooped-MoE Causal Language Model."""

    config_class = SentinelConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}

    def __init__(self, config: SentinelConfig):
        super().__init__(config)
        self.config = config
        self.gradient_checkpointing = False
        self._tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"} if config.tie_word_embeddings else {}
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rope = LazyRoPE(config.hidden_size // config.num_attention_heads, theta=config.rope_theta)

        has_moe = config.num_experts > 0
        self.is_looped = config.num_loops > 1
        if self.is_looped:
            n_pre = config.num_prelude_layers
            n_coda = config.num_coda_layers
            n_core = config.num_hidden_layers - n_pre - n_coda
            assert n_pre >= 1 and n_core >= 1 and n_coda >= 1, (
                f"Invalid looped partition: total={config.num_hidden_layers}, pre={n_pre}, core={n_core}, coda={n_coda}"
            )
            pre_moe = has_moe and config.moe_in_prelude_coda
            self.prelude = nn.ModuleList(
                [SentinelBlock(config, is_first_layer=(i == 0), use_moe=pre_moe) for i in range(n_pre)]
            )
            self.core = nn.ModuleList(
                [SentinelBlock(config, is_first_layer=False, use_moe=has_moe) for _ in range(n_core)]
            )
            self.coda = nn.ModuleList(
                [SentinelBlock(config, is_first_layer=False, use_moe=pre_moe) for _ in range(n_coda)]
            )
            self.loop_emb = nn.Embedding(config.max_loops, config.hidden_size)
            self.inject_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.inject_logits = nn.Parameter(torch.zeros(config.max_loops))
        else:
            n_pre = config.num_prelude_layers
            n_coda = config.num_coda_layers
            # Respect dense prelude/coda boundaries when configured for K=1 MoE controls
            use_boundaries = has_moe and (n_pre > 0 or n_coda > 0) and not config.moe_in_prelude_coda
            self.layers = nn.ModuleList(
                [
                    SentinelBlock(
                        config,
                        is_first_layer=(i == 0),
                        use_moe=(
                            (n_pre <= i < config.num_hidden_layers - n_coda)
                            if use_boundaries
                            else (has_moe and i > 0)
                        ),
                    )
                    for i in range(config.num_hidden_layers)
                ]
            )

        self.final_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.post_init()
        if config.tie_word_embeddings:
            self.tie_weights()

        # Construct Engram layers strictly AFTER post_init() so core backbone W_0(seed) is bit-identical
        # to the non-Engram baseline and Engram's zero-residual init (E=0, Conv1D=0, W_K/W_V~N(0,0.02))
        # is never overwritten by _init_weights().
        engram_layers = list(getattr(config, "engram_layers", None) or [])
        self.has_engram = len(engram_layers) > 0
        if self.has_engram:
            n_layers = int(config.num_hidden_layers)
            if len(set(engram_layers)) != len(engram_layers):
                raise ValueError(f"Duplicate entries in engram_layers={engram_layers}")
            if self.is_looped:
                coda_start = n_layers - int(config.num_coda_layers)
                for idx in engram_layers:
                    if not (0 <= idx <= int(config.num_prelude_layers) or coda_start <= idx < n_layers):
                        raise ValueError(
                            f"Looped Engram layer idx={idx} must be in prelude/prelude-out [0..{config.num_prelude_layers}] "
                            f"or coda [{coda_start}..{n_layers - 1}] so O(1) lookup runs ONCE per token (never inside core loop)."
                        )
            else:
                for idx in engram_layers:
                    if not (0 <= idx < n_layers):
                        raise ValueError(f"engram_layers idx={idx} out of range [0, {n_layers - 1}]")

            self.register_buffer("engram_canon_lut", build_identity_lut(config.vocab_size), persistent=True)
            per_layer_params = max(1, int(config.engram_table_params) // len(engram_layers))
            self.engram_modules = nn.ModuleDict(
                {
                    str(layer_idx): EngramLayer(
                        hidden_size=config.hidden_size,
                        layer_table_params=per_layer_params,
                        num_heads=config.engram_num_heads,
                        d_head=config.engram_d_head,
                        max_ngram=config.engram_max_ngram,
                        conv_kernel=config.engram_conv_kernel,
                        rms_norm_eps=config.rms_norm_eps,
                        layer_slot_idx=slot_i,
                        initializer_range=config.initializer_range,
                    )
                    for slot_i, layer_idx in enumerate(sorted(engram_layers))
                }
            )
        else:
            self.engram_modules = None
        self.last_forward_engram_fires: int = 0
        self.last_forward_engram_layer_fires: dict[str, int] = {}

    def _finalize_engram_fire_check(
        self,
        layer_fires: dict[str, int],
        extra_coda_pass: bool = False,
    ) -> None:
        """Runtime guard verifying every configured Engram module fires strictly outside the core loop."""
        total_fires = sum(layer_fires.values())
        if self.has_engram and self.engram_modules is not None:
            expected_fires = len(self.engram_modules)
            if extra_coda_pass and self.is_looped:
                coda_start = int(self.config.num_hidden_layers) - len(self.coda)
                expected_fires += sum(
                    1 for ci in range(len(self.coda)) if str(coda_start + ci) in self.engram_modules
                )
            if total_fires != expected_fires:
                raise RuntimeError(
                    f"Engram runtime fire-count violation: fired {total_fires}x, expected exactly "
                    f"{expected_fires}x (per_layer={layer_fires})."
                )
        else:
            if total_fires != 0:
                raise RuntimeError(f"Unexpected Engram fire(s) when has_engram=False: {layer_fires}")
        if not torch.compiler.is_compiling():
            self.last_forward_engram_fires = total_fires
            self.last_forward_engram_layer_fires = dict(layer_fires)

    @torch.no_grad()
    def set_engram_canonical_lut(self, lut: torch.Tensor) -> None:
        """Install a precomputed canonicalization LUT into the persistent `engram_canon_lut` buffer."""
        if not self.has_engram:
            return
        if lut.shape != (self.config.vocab_size,):
            raise ValueError(f"Expected LUT shape ({self.config.vocab_size},), got {tuple(lut.shape)}")
        self.engram_canon_lut.copy_(lut.to(device=self.engram_canon_lut.device, dtype=torch.int64))

    def _engram_canon_ids(self, input_ids: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.has_engram:
            return None
        return self.engram_canon_lut[input_ids]

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def tie_weights(self, missing_keys: Optional[set[str]] = None, **kwargs) -> None:
        if self.config.tie_word_embeddings and hasattr(self, "lm_head"):
            self.lm_head.weight = self.embed_tokens.weight
            if missing_keys is not None:
                missing_keys.discard("lm_head.weight")

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.constant_(module.bias, 1.0)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, SentinelMoE):
            nn.init.normal_(module.experts_w_up, mean=0.0, std=std)
            nn.init.normal_(module.experts_w_down, mean=0.0, std=std)

    @torch.no_grad()
    def reset_moe_loads(self) -> None:
        for m in self.modules():
            if isinstance(m, SentinelMoE):
                m.expert_load.zero_()
                m.per_loop_load.zero_()
                m._bias_flip_num.zero_()
                m._bias_flip_den.zero_()

    @torch.no_grad()
    def get_moe_diagnostics(self) -> dict[str, Any]:
        """Return per-loop-pass load ratios and bias-dominance flip fraction before resetting loads."""
        per_k_min: dict[int, list[float]] = {}
        per_k_max: dict[int, list[float]] = {}
        flip_num, flip_den = 0.0, 0.0
        for m in self.modules():
            if isinstance(m, SentinelMoE):
                flip_num += float(m._bias_flip_num.item())
                flip_den += float(m._bias_flip_den.item())
                for k in range(m.per_loop_load.size(0)):
                    row = m.per_loop_load[k]
                    tot = float(row.sum().item())
                    if tot > 0.0:
                        mean_l = row.mean()
                        per_k_min.setdefault(k, []).append(float((row.min() / (mean_l + 1e-6)).item()))
                        per_k_max.setdefault(k, []).append(float((row.max() / (mean_l + 1e-6)).item()))
        return {
            "per_loop_min_mean": {k: round(sum(v) / len(v), 4) for k, v in sorted(per_k_min.items())},
            "per_loop_max_mean": {k: round(sum(v) / len(v), 4) for k, v in sorted(per_k_max.items())},
            "bias_flip_frac": round(flip_num / max(flip_den, 1.0), 4),
        }

    @torch.no_grad()
    def update_moe_biases(
        self,
        bias_lr_override: Optional[float] = None,
        proportional: bool = False,
        bias_clamp: Optional[float] = None,
        zero_center: bool = False,
    ) -> tuple[float, float]:
        """Aux-loss-free expert load-balancing bias update; returns (max/mean, min/mean).

        Defaults preserve historical sign-update behavior (`proportional=False, zero_center=False, bias_clamp=None`).
        For long runs, opt in to `proportional=True, bias_clamp=1.0, zero_center=True` (clamps then re-centers
        so the clamped mean stays zero without exceeding `[-bias_clamp, bias_clamp]` spread).
        """
        max_ratios, min_ratios = [], []
        for m in self.modules():
            if isinstance(m, SentinelMoE):
                tot = float(m.expert_load.sum().item())
                if tot > 0.0:
                    mean_l = m.expert_load.mean()
                    blr = float(bias_lr_override) if bias_lr_override is not None else float(m.bias_lr)
                    if proportional:
                        delta = torch.clamp((mean_l - m.expert_load) / (mean_l + 1e-6), -1.0, 1.0)
                    else:
                        delta = torch.sign(mean_l - m.expert_load)
                    m.expert_bias.add_(blr * delta)
                    if zero_center and bias_clamp is not None:
                        lim = float(bias_clamp)
                        # Exact branchless Euclidean projection onto {mean(b)=0} ∩ [-lim, lim]^E (zero host syncs)
                        b = m.expert_bias.data
                        lo = -lim - b.max()
                        hi = lim - b.min()
                        for _ in range(28):
                            mid = 0.5 * (lo + hi)
                            cond = (b + mid).clamp(-lim, lim).mean() < 0.0
                            lo = torch.where(cond, mid, lo)
                            hi = torch.where(cond, hi, mid)
                        b.add_(0.5 * (lo + hi)).clamp_(-lim, lim)
                    elif zero_center:
                        m.expert_bias.sub_(m.expert_bias.mean())
                    elif bias_clamp is not None:
                        m.expert_bias.clamp_(-float(bias_clamp), float(bias_clamp))
                    max_ratios.append(float((m.expert_load.max() / (mean_l + 1e-6)).item()))
                    min_ratios.append(float((m.expert_load.min() / (mean_l + 1e-6)).item()))
                    m.expert_load.zero_()
                    m.per_loop_load.zero_()
                    m._bias_flip_num.zero_()
                    m._bias_flip_den.zero_()
        if not max_ratios:
            return 1.0, 1.0
        return float(sum(max_ratios) / len(max_ratios)), float(sum(min_ratios) / len(min_ratios))

    def encode_hidden(self, input_ids: torch.LongTensor, num_loops: Optional[int] = None) -> torch.Tensor:
        """Run backbone through final_norm without projecting through lm_head."""
        _, T = input_ids.shape
        x = self.embed_tokens(input_ids)
        canon_ids = self._engram_canon_ids(input_ids)
        cos, sin = self.rope.get(T, x.device, x.dtype)
        v0: Optional[torch.Tensor] = None
        engram_layer_fires: dict[str, int] = {}

        if not self.is_looped:
            for bi, blk in enumerate(self.layers):
                bkey = str(bi)
                if self.has_engram and bkey in self.engram_modules:
                    x = self.engram_modules[bkey](x, canon_ids)
                    engram_layer_fires[bkey] = engram_layer_fires.get(bkey, 0) + 1
                x, v0 = blk(x, cos, sin, v0, loop_idx=0)
            self._finalize_engram_fire_check(engram_layer_fires, extra_coda_pass=False)
            return self.final_norm(x)

        K = int(num_loops) if num_loops is not None else int(self.config.num_loops)
        K = max(1, min(K, self.config.max_loops))
        for pi, blk in enumerate(self.prelude):
            pkey = str(pi)
            if self.has_engram and pkey in self.engram_modules:
                x = self.engram_modules[pkey](x, canon_ids)
                engram_layer_fires[pkey] = engram_layer_fires.get(pkey, 0) + 1
            x, v0 = blk(x, cos, sin, v0, loop_idx=0)
        # Prelude-output Engram runs ONCE per token before core loops (Layer-2 equivalent)
        pre_out_key = str(len(self.prelude))
        if self.has_engram and pre_out_key in self.engram_modules:
            x = self.engram_modules[pre_out_key](x, canon_ids)
            engram_layer_fires[pre_out_key] = engram_layer_fires.get(pre_out_key, 0) + 1
        x0 = x
        clamp_idx = self.config.loop_clamp_idx
        h = x0
        for k in range(K):
            k_idx = min(k, clamp_idx) if clamp_idx is not None else k
            step_vec = self.loop_emb.weight[k_idx].to(h.dtype).view(1, 1, -1)
            if k == 0:
                h = h + step_vec
            else:
                alpha = torch.sigmoid(self.inject_logits[k_idx]).to(h.dtype)
                h = self.inject_norm(h + alpha * x0) + step_vec
            for blk in self.core:
                h, v0 = blk(h, cos, sin, v0, loop_idx=k_idx)
        coda_start = int(self.config.num_hidden_layers) - len(self.coda)
        for ci, blk in enumerate(self.coda):
            ckey = str(coda_start + ci)
            if self.has_engram and ckey in self.engram_modules:
                h = self.engram_modules[ckey](h, canon_ids)
                engram_layer_fires[ckey] = engram_layer_fires.get(ckey, 0) + 1
            h, v0 = blk(h, cos, sin, v0, loop_idx=0)
        self._finalize_engram_fire_check(engram_layer_fires, extra_coda_pass=False)
        return self.final_norm(h)

    def _chunked_ce_loss(
        self,
        hidden: torch.Tensor,
        labels: torch.LongTensor,
        chunk_tokens: int = 2048,
    ) -> torch.Tensor:
        """Exact memory-efficient cross-entropy without materializing full [B*T, V] fp32 logits."""
        if self.config.tie_word_embeddings and self.lm_head.weight.data_ptr() != self.embed_tokens.weight.data_ptr():
            self.lm_head.weight = self.embed_tokens.weight
        h_shift = hidden[:, :-1, :].contiguous().view(-1, hidden.size(-1))
        y_shift = labels[:, 1:].contiguous().view(-1)
        w = self.lm_head.weight
        n_tok = h_shift.size(0)
        valid_total = (y_shift != -100).sum().clamp(min=1)

        def _chunk_nll(h_c: torch.Tensor, y_c: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            logits_c = F.linear(h_c, weight)
            return F.cross_entropy(logits_c.float(), y_c, ignore_index=-100, reduction="sum")

        total_nll = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, n_tok, chunk_tokens):
            end = min(start + chunk_tokens, n_tok)
            h_c = h_shift[start:end]
            y_c = y_shift[start:end]
            if self.training and h_c.requires_grad:
                nll_c = torch.utils.checkpoint.checkpoint(_chunk_nll, h_c, y_c, w, use_reentrant=False)
            else:
                nll_c = _chunk_nll(h_c, y_c, w)
            total_nll = total_nll + nll_c
        return total_nll / valid_total.float()

    def _run_coda_hidden(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: Optional[torch.Tensor],
        canon_ids: Optional[torch.Tensor] = None,
        engram_fire_counts: Optional[dict[str, int]] = None,
    ) -> torch.Tensor:
        coda_start = int(self.config.num_hidden_layers) - len(self.coda)
        for ci, blk in enumerate(self.coda):
            ckey = str(coda_start + ci)
            if self.has_engram and canon_ids is not None and ckey in self.engram_modules:
                h = self.engram_modules[ckey](h, canon_ids)
                if engram_fire_counts is not None:
                    engram_fire_counts[ckey] = engram_fire_counts.get(ckey, 0) + 1
            h, v0 = blk(h, cos, sin, v0, loop_idx=0)
        return self.final_norm(h)

    def _run_coda_logits(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: Optional[torch.Tensor],
        canon_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden = self._run_coda_hidden(h, cos, sin, v0, canon_ids=canon_ids)
        if self.config.tie_word_embeddings and self.lm_head.weight.data_ptr() != self.embed_tokens.weight.data_ptr():
            self.lm_head.weight = self.embed_tokens.weight
        return self.lm_head(hidden)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        num_loops: Optional[int] = None,
        num_loops_override: Optional[int] = None,
        aux_loop_idx: int = -1,
        chunked_loss: bool = False,
        loss_chunk_tokens: int = 2048,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        """Forward pass. When `chunked_loss=True` and `labels` is provided, computes exact token-normalized
        cross-entropy in `loss_chunk_tokens`-sized chunks and returns `logits=None` to save VRAM.
        """
        _, T = input_ids.shape
        x = self.embed_tokens(input_ids)
        canon_ids = self._engram_canon_ids(input_ids)
        cos, sin = self.rope.get(T, x.device, x.dtype)

        aux_hidden: Optional[torch.Tensor] = None
        v0: Optional[torch.Tensor] = None
        req_loops = num_loops if num_loops is not None else num_loops_override
        use_ckpt = bool(self.gradient_checkpointing and self.training)
        seen_ckpt_passes: set[tuple[int, int]] = set()

        def _ckpt_block_call(
            blk: SentinelBlock,
            blk_id: int,
            raw_pass_idx: int,
            clamped_loop_idx: int,
            h_in: torch.Tensor,
            v0_in: Optional[torch.Tensor],
        ):
            def _fn(h_arg: torch.Tensor, v0_arg: Optional[torch.Tensor]):
                # Key on raw_pass_idx (NOT clamped_loop_idx) so K > loop_clamp_idx + 1 records every real pass once
                key = (blk_id, raw_pass_idx)
                first_call = key not in seen_ckpt_passes
                if first_call:
                    seen_ckpt_passes.add(key)
                return blk(
                    h_arg,
                    cos,
                    sin,
                    v0_arg,
                    loop_idx=clamped_loop_idx,
                    record_load=first_call,
                    pass_idx=raw_pass_idx,
                )

            return torch.utils.checkpoint.checkpoint(_fn, h_in, v0_in, use_reentrant=False)

        engram_layer_fires: dict[str, int] = {}
        if not self.is_looped:
            for bi, blk in enumerate(self.layers):
                bkey = str(bi)
                if self.has_engram and bkey in self.engram_modules:
                    x = self.engram_modules[bkey](x, canon_ids)
                    engram_layer_fires[bkey] = engram_layer_fires.get(bkey, 0) + 1
                if use_ckpt:
                    x, v0 = _ckpt_block_call(blk, bi, 0, 0, x, v0)
                else:
                    x, v0 = blk(x, cos, sin, v0, loop_idx=0, pass_idx=0)
            final_hidden = self.final_norm(x)
        else:
            K = int(req_loops) if req_loops is not None else int(self.config.num_loops)
            K = max(1, min(K, self.config.max_loops))
            for pi, blk in enumerate(self.prelude):
                pkey = str(pi)
                if self.has_engram and pkey in self.engram_modules:
                    x = self.engram_modules[pkey](x, canon_ids)
                    engram_layer_fires[pkey] = engram_layer_fires.get(pkey, 0) + 1
                x, v0 = blk(x, cos, sin, v0, loop_idx=0, pass_idx=0)
            # Prelude-output Engram runs ONCE per token before core loops (Layer-2 equivalent)
            pre_out_key = str(len(self.prelude))
            if self.has_engram and pre_out_key in self.engram_modules:
                x = self.engram_modules[pre_out_key](x, canon_ids)
                engram_layer_fires[pre_out_key] = engram_layer_fires.get(pre_out_key, 0) + 1
            x0 = x

            eff_aux = (
                aux_loop_idx
                if (self.training and labels is not None and K > 1 and self.config.aux_loop_weight > 0.0)
                else -1
            )

            clamp_idx = self.config.loop_clamp_idx
            h = x0
            for k in range(K):
                k_idx = min(k, clamp_idx) if clamp_idx is not None else k
                step_vec = self.loop_emb.weight[k_idx].to(h.dtype).view(1, 1, -1)
                if k == 0:
                    h = h + step_vec
                else:
                    alpha = torch.sigmoid(self.inject_logits[k_idx]).to(h.dtype)
                    h = self.inject_norm(h + alpha * x0) + step_vec
                for bi, blk in enumerate(self.core):
                    if use_ckpt:
                        h, v0 = _ckpt_block_call(blk, bi, k, k_idx, h, v0)
                    else:
                        h, v0 = blk(h, cos, sin, v0, loop_idx=k_idx, pass_idx=k)
                if k == eff_aux:
                    aux_hidden = self._run_coda_hidden(
                        h, cos, sin, v0, canon_ids=canon_ids, engram_fire_counts=engram_layer_fires
                    )

            final_hidden = self._run_coda_hidden(
                h, cos, sin, v0, canon_ids=canon_ids, engram_fire_counts=engram_layer_fires
            )

        self._finalize_engram_fire_check(engram_layer_fires, extra_coda_pass=(aux_hidden is not None))

        if chunked_loss and labels is not None:
            loss_main = self._chunked_ce_loss(final_hidden, labels, chunk_tokens=loss_chunk_tokens)
            if aux_hidden is not None:
                loss_aux = self._chunked_ce_loss(aux_hidden, labels, chunk_tokens=loss_chunk_tokens)
                w = float(self.config.aux_loop_weight)
                loss = (1.0 - w) * loss_main + w * loss_aux
            else:
                loss = loss_main
            return CausalLMOutputWithPast(loss=loss, logits=None)

        if self.config.tie_word_embeddings and self.lm_head.weight.data_ptr() != self.embed_tokens.weight.data_ptr():
            self.lm_head.weight = self.embed_tokens.weight
        logits = self.lm_head(final_hidden)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss_main = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            if aux_hidden is not None:
                aux_logits = self.lm_head(aux_hidden)
                shift_aux = aux_logits[:, :-1, :].contiguous()
                loss_aux = F.cross_entropy(
                    shift_aux.view(-1, self.config.vocab_size),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
                w = float(self.config.aux_loop_weight)
                loss = (1.0 - w) * loss_main + w * loss_aux
            else:
                loss = loss_main

        return CausalLMOutputWithPast(loss=loss, logits=logits)

    @torch.no_grad()
    def generate_text(
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        top_p: float = 0.9,
        eos_token_id: Optional[int] = None,
        num_loops: Optional[int] = None,
    ) -> torch.LongTensor:
        """Simple self-contained autoregressive sampler supporting variable test-time depth K."""
        ids = input_ids
        eos = self.config.eos_token_id if eos_token_id is None else eos_token_id
        max_ctx = self.config.max_position_embeddings
        for _ in range(max_new_tokens):
            ctx = ids[:, -max_ctx:]
            logits = self(input_ids=ctx, num_loops=num_loops).logits[:, -1, :]
            if temperature <= 0.0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits.float() / temperature, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                    cum = sorted_probs.cumsum(dim=-1)
                    mask = (cum - sorted_probs) > top_p
                    sorted_probs[mask] = 0.0
                    sorted_probs.div_(sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8))
                    nxt = sorted_idx.gather(-1, torch.multinomial(sorted_probs, 1))
                else:
                    nxt = torch.multinomial(probs, 1)
            ids = torch.cat([ids, nxt], dim=1)
            if eos is not None and ids.shape[0] == 1 and int(nxt.item()) == int(eos):
                break
        return ids


class SentinelCuratorModel(PreTrainedModel):
    """Multi-axis C1 document quality scorer built on a SentinelLooped-MoE backbone.

    Drops `lm_head` completely (zero 50K-vocab matmul), keeps causal attention (zero right-pad leakage),
    and pools `concat[masked_mean, last_nonpad]` through a lightweight 2-layer MLP regression head.
    Supports variable test-time depth `num_loops=1` (fast Stage-1 filter) or `num_loops=3` (full accuracy).
    """

    config_class = SentinelCuratorConfig
    base_model_prefix = "backbone"
    supports_gradient_checkpointing = False

    def __init__(self, config: SentinelCuratorConfig):
        super().__init__(config)
        self.config = config
        backbone_cfg = SentinelConfig(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            max_position_embeddings=config.max_position_embeddings,
            rope_theta=config.rope_theta,
            rms_norm_eps=config.rms_norm_eps,
            tie_word_embeddings=False,
            use_qk_norm=config.use_qk_norm,
            use_v_res=config.use_v_res,
            use_headwise_gate=config.use_headwise_gate,
            mlp_act=config.mlp_act,
            num_loops=config.num_loops,
            num_prelude_layers=config.num_prelude_layers,
            num_coda_layers=config.num_coda_layers,
            max_loops=config.max_loops,
            aux_loop_weight=0.0,
            loop_clamp_idx=config.loop_clamp_idx,
            num_experts=config.num_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            moe_intermediate_size=config.moe_intermediate_size,
            shared_intermediate_size=config.shared_intermediate_size,
            moe_bias_lr=config.moe_bias_lr,
            moe_in_prelude_coda=config.moe_in_prelude_coda,
            initializer_range=config.initializer_range,
            bos_token_id=config.bos_token_id,
            eos_token_id=config.eos_token_id,
            pad_token_id=config.pad_token_id,
        )
        self.backbone = SentinelForCausalLM(backbone_cfg)
        if hasattr(self.backbone, "lm_head"):
            del self.backbone.lm_head

        h = config.hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(2 * h),
            nn.Linear(2 * h, h),
            nn.GELU(),
            nn.Dropout(config.head_dropout),
            nn.Linear(h, config.num_axes),
        )
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.LongTensor,
        lengths: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        num_loops: Optional[int] = None,
        return_raw_scores: bool = False,
    ) -> torch.Tensor:
        """Return z-scored predictions `[B, num_axes]` (or `[0, 10]`-clamped scores if `return_raw_scores=True`)."""
        K = int(num_loops) if num_loops is not None else int(self.config.num_loops)
        h = self.backbone.encode_hidden(input_ids, num_loops=K)
        B, T, _ = h.shape
        if lengths is None:
            if attention_mask is not None:
                lengths = attention_mask.long().sum(dim=1).clamp(min=1, max=T)
            else:
                lengths = torch.full((B,), T, device=h.device, dtype=torch.long)

        pos = torch.arange(T, device=h.device).unsqueeze(0)
        mask = (pos < lengths.unsqueeze(1)).to(h.dtype).unsqueeze(-1)
        mean_pool = (h * mask).sum(dim=1) / lengths.clamp(min=1).to(h.dtype).unsqueeze(-1)
        last_idx = (lengths - 1).clamp(min=0, max=T - 1)
        last_pool = h[torch.arange(B, device=h.device), last_idx]
        feat = torch.cat([mean_pool, last_pool], dim=-1)
        z = self.head(feat)

        if not return_raw_scores:
            return z

        mu = torch.tensor(self.config.score_mean, device=z.device, dtype=torch.float32)
        sd = torch.tensor(self.config.score_std, device=z.device, dtype=torch.float32)
        return (z.float() * sd + mu).clamp(0.0, 10.0)

    @torch.no_grad()
    def score_texts(
        self,
        texts: Sequence[str],
        tokenizer: Any,
        tracks: Optional[Union[str, Sequence[str]]] = "GENERAL",
        num_loops: Optional[int] = None,
        batch_size: int = 32,
        strip_latex: bool = True,
    ) -> list[dict[str, float]]:
        """Score a list of documents on all 5 C1 axes (0–10 scale).

        Args:
            texts: Input document strings.
            tokenizer: HuggingFace tokenizer matching the model.
            tracks: Domain tag string (e.g., `"MATH"`, `"CODE"`, `"GENERAL"`) or per-doc list.
            num_loops: Test-time depth (`1` for fast Stage-1 triage, `3` for full Stage-2 accuracy).
            batch_size: Inference batch size.
            strip_latex: Strip LaTeX preambles up to `\\begin{abstract}` / `\\begin{document}`.
        """
        device = next(self.parameters()).device
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        max_chars = self.config.max_chars
        max_len = self.config.max_len
        axes = self.config.curator_axes

        if isinstance(tracks, str) or tracks is None:
            track_list = [str(tracks or "GENERAL").upper()] * len(texts)
        else:
            track_list = [str(t).upper() for t in tracks]

        formatted = []
        for tr, txt in zip(track_list, texts):
            cleaned = strip_latex_preamble(str(txt)) if strip_latex else str(txt)
            formatted.append(f"[{tr}]\n{cleaned[:max_chars]}")

        ids_list = [
            (tokenizer.encode(s, add_special_tokens=False)[:max_len] or [pad_id])
            for s in formatted
        ]

        results: list[dict[str, float]] = []
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        autocast_dtype = torch.bfloat16 if use_bf16 else torch.float16

        for i in range(0, len(ids_list), batch_size):
            chunk = ids_list[i : i + batch_size]
            lens = [len(s) for s in chunk]
            L = ((max(lens) + 7) // 8) * 8
            x = torch.full((len(chunk), L), pad_id, dtype=torch.long)
            for j, seq in enumerate(chunk):
                x[j, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            x = x.to(device, non_blocking=True)
            lt = torch.tensor(lens, dtype=torch.long, device=device)

            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=autocast_dtype):
                    raw = self(x, lengths=lt, num_loops=num_loops, return_raw_scores=True)
            else:
                raw = self(x, lengths=lt, num_loops=num_loops, return_raw_scores=True)

            for row in raw.cpu().tolist():
                results.append({ax: float(val) for ax, val in zip(axes, row)})

        return results
