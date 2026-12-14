"""DeepSeek Engram (arXiv:2601.07372) O(1) Conditional N-Gram Memory Module.

Implements the exact DeepSeek Engram mechanics scaled cleanly for single-GPU pretraining:
  1. Surjective tokenizer canonicalization LUT (NFKC -> NFD strip Mn -> lowercase -> collapse ws).
  2. Strictly causal suffix N-gram hashing (`n in {2, 3}`, left-padded with `pad_canon_id=0`,
     NEVER `torch.roll`) across `K = 8` multi-head prime-modulo tables packed into a single
     contiguous `nn.Embedding` per Engram layer for fused O(1) GPU lookup.
  3. Context-aware RMSNorm gating (`sigmoid(RMSNorm(h)^T RMSNorm(W_K e) / sqrt(d))` in fp32)
     + strictly causal depthwise Conv1D (`kernel_size=4`, `dilation=max_ngram=3`, left-pad `9`) + SiLU.
  4. Non-dead-gradient zero-residual initialization (`E = 0`, `Conv1D = 0`, `W_K/W_V ~ N(0, 0.02)`):
     step-0 output is an exact identity (`h_out == h`, bit-matching dense baselines) while step-1
     backward delivers strictly nonzero gradients `0.5 * W_V^T (dL/dh)` directly into `E`.
"""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

_WS_RE = re.compile(r"\s+")

# Distinct odd 31-bit mixing constants for deterministic multiplicative-XOR N-gram hashing
_HASH_PRIMES: tuple[int, ...] = (
    2654435761,
    2246822519,
    3266489917,
    668265263,
    374761393,
    1597334677,
    2082007225,
    1073741789,
    1610612741,
    805306457,
    402653189,
    201326611,
    100663319,
    50331653,
    25165843,
    12582917,
    6291469,
    3145739,
    1572869,
    786433,
    393241,
    196613,
    98317,
    49157,
    24593,
    12289,
    6151,
    3079,
    1543,
    769,
    389,
    193,
)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def _next_prime(n: int, used: set[int]) -> int:
    cand = max(3, int(n))
    if cand % 2 == 0:
        cand += 1
    while (cand in used) or (not _is_prime(cand)):
        cand += 2
    used.add(cand)
    return cand


def _canonicalize_token_str(s: str) -> str:
    """DeepSeek Engram §2.2 string canonicalization: NFKC -> NFD strip combining marks -> lower -> ws."""
    s = unicodedata.normalize("NFKC", s)
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = _WS_RE.sub(" ", s.lower()).strip()
    return s


def build_canonical_lut(tokenizer: Any, vocab_size: int) -> tuple[torch.Tensor, dict[str, int]]:
    """Build deterministic surjective canonicalization LUT `int64[vocab_size]` (0 reserved for pad).

    Returns `(lut, stats)` where `stats` records raw vs canonical vocab counts and compression ratio.
    """
    lut = torch.zeros(int(vocab_size), dtype=torch.int64)
    tok_len = min(int(vocab_size), int(len(tokenizer)))
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])

    str_to_cid: dict[str, int] = {}
    next_cid = 1  # 0 is strictly reserved for causal left-padding `pad_canon_id`

    for tid in range(tok_len):
        if tid in special_ids:
            lut[tid] = next_cid
            next_cid += 1
            continue
        raw = tokenizer.decode([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        canon = _canonicalize_token_str(raw)
        if not canon:
            # Preserve whitespace-only / punctuation-stripped tokens deterministically by exact raw repr
            key = f"\0RAW:{raw}"
        else:
            key = canon
        cid = str_to_cid.get(key)
        if cid is None:
            cid = next_cid
            str_to_cid[key] = cid
            next_cid += 1
        lut[tid] = cid

    # Give any padded vocab slots (>= len(tokenizer)) distinct reserved IDs
    for tid in range(tok_len, int(vocab_size)):
        lut[tid] = next_cid
        next_cid += 1

    unique_tok_cids = int(lut[:tok_len].unique().numel()) if tok_len > 0 else 0
    stats = {
        "vocab_size": int(vocab_size),
        "tokenizer_len": tok_len,
        "canonical_unique_ids": unique_tok_cids,
        "compression_pct": round(100.0 * (1.0 - unique_tok_cids / max(tok_len, 1)), 2),
    }
    return lut, stats


def build_identity_lut(vocab_size: int) -> torch.Tensor:
    """Fallback 1-to-1 LUT (`tid -> tid + 1`, keeping 0 reserved for pad) when no tokenizer is attached."""
    return torch.arange(1, int(vocab_size) + 1, dtype=torch.int64)


def compute_engram_head_primes(
    layer_table_params: int,
    d_head: int = 32,
    num_heads: int = 8,
    max_ngram: int = 3,
    layer_slot_idx: int = 0,
) -> list[tuple[int, int]]:
    """Compute distinct prime table sizes per `(ngram_order, head)` matching `layer_table_params`.

    Allocates slots across orders `n in 2..max_ngram` with 1:2 weighting (e.g., 2-grams get 1/3,
    3-grams get 2/3 of slots) and distinct primes per head & layer.
    """
    orders = list(range(2, int(max_ngram) + 1))
    if not orders:
        raise ValueError(f"max_ngram must be >= 2, got {max_ngram}")
    total_slots = max(len(orders) * int(num_heads) * 17, int(layer_table_params) // max(int(d_head), 1))
    # Weight higher-order n-grams more heavily (order 2 -> weight 1, order 3 -> weight 2, ...)
    weights = [o - 1 for o in orders]
    w_sum = sum(weights)

    used: set[int] = set()
    result: list[tuple[int, int]] = []
    # Offset prime search slightly by layer_slot_idx so different Engram layers use distinct primes
    layer_offset = int(layer_slot_idx) * 29
    for order, w in zip(orders, weights):
        order_slots = max(int(num_heads) * 11, int(round(total_slots * (w / w_sum))))
        base_per_head = max(11, order_slots // int(num_heads))
        for h in range(int(num_heads)):
            p = _next_prime(base_per_head + layer_offset + h * 4, used)
            result.append((order, p))
    return result


class _EngramRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(orig_dtype) * self.weight


class EngramLayer(nn.Module):
    """Single DeepSeek Engram O(1) conditional N-gram memory layer (arXiv:2601.07372)."""

    def __init__(
        self,
        hidden_size: int,
        layer_table_params: int = 50_000_000,
        num_heads: int = 8,
        d_head: int = 32,
        max_ngram: int = 3,
        conv_kernel: int = 4,
        rms_norm_eps: float = 1e-6,
        layer_slot_idx: int = 0,
        initializer_range: float = 0.02,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.d_head = int(d_head)
        self.max_ngram = int(max_ngram)
        self.conv_kernel = int(conv_kernel)
        self.conv_dilation = int(max_ngram)
        self.conv_pad = (self.conv_kernel - 1) * self.conv_dilation
        self.layer_slot_idx = int(layer_slot_idx)
        self.initializer_range = float(initializer_range)

        spec = compute_engram_head_primes(
            layer_table_params=layer_table_params,
            d_head=self.d_head,
            num_heads=self.num_heads,
            max_ngram=self.max_ngram,
            layer_slot_idx=self.layer_slot_idx,
        )
        self.total_heads = len(spec)
        self.d_mem = self.total_heads * self.d_head

        primes = [p for _, p in spec]
        offsets: list[int] = []
        running = 0
        for p in primes:
            offsets.append(running)
            running += p
        self.total_slots = running

        # Precompute deterministic per-head odd multipliers for each position i in [0, max_ngram)
        # Entry [head_idx, pos_i] is 0 when pos_i >= order(head_idx) so 2-grams only depend on (c_t, c_{t-1}).
        mults = torch.zeros((self.total_heads, self.max_ngram), dtype=torch.int64)
        seeds = torch.zeros((self.total_heads,), dtype=torch.int64)
        n_primes = len(_HASH_PRIMES)
        for h_idx, (order, _) in enumerate(spec):
            base = (self.layer_slot_idx * 17 + h_idx * 5) % n_primes
            seeds[h_idx] = _HASH_PRIMES[(base + 3) % n_primes]
            for pos_i in range(order):
                mults[h_idx, pos_i] = _HASH_PRIMES[(base + pos_i * 7 + order) % n_primes]

        self.register_buffer("head_primes", torch.tensor(primes, dtype=torch.int64))
        self.register_buffer("head_offsets", torch.tensor(offsets, dtype=torch.int64))
        self.register_buffer("hash_mults", mults)
        self.register_buffer("hash_seeds", seeds)

        # Single flat embedding table storing all K*orders prime-sized heads contiguously
        self.engram_table = nn.Embedding(self.total_slots, self.d_head)

        # Context-aware gating projections & norms
        self.w_k = nn.Linear(self.d_mem, self.hidden_size, bias=False)
        self.w_v = nn.Linear(self.d_mem, self.hidden_size, bias=False)
        self.norm_h = _EngramRMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.norm_k = _EngramRMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.norm_v = _EngramRMSNorm(self.hidden_size, eps=rms_norm_eps)

        # Strictly causal depthwise Conv1D (dilation = max_ngram = 3, left-pad = (W-1)*3 = 9)
        self.conv = nn.Conv1d(
            self.hidden_size,
            self.hidden_size,
            kernel_size=self.conv_kernel,
            dilation=self.conv_dilation,
            groups=self.hidden_size,
            bias=False,
        )

        self.reset_engram_parameters()

    def reset_engram_parameters(self, generator: torch.Generator | None = None) -> None:
        """Exact non-dead-gradient zero-residual init (2601.07372):

        - `engram_table = 0.0` & `conv = 0.0` -> exact step-0 identity (`h_out == h`).
        - `w_k, w_v ~ N(0, initializer_range)` (NONZERO!) -> step-1 backward flows `0.5 * W_V^T (dL/dh)`
          directly into `engram_table.weight` (strictly nonzero grad on step 1!).
        """
        nn.init.zeros_(self.engram_table.weight)
        nn.init.zeros_(self.conv.weight)
        nn.init.normal_(self.w_k.weight, mean=0.0, std=self.initializer_range, generator=generator)
        nn.init.normal_(self.w_v.weight, mean=0.0, std=self.initializer_range, generator=generator)
        nn.init.ones_(self.norm_h.weight)
        nn.init.ones_(self.norm_k.weight)
        nn.init.ones_(self.norm_v.weight)

    @property
    def sparse_param_count(self) -> int:
        return int(self.engram_table.weight.numel())

    @property
    def dense_param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()) - self.sparse_param_count)

    def active_matmul_params(self) -> int:
        """Active per-token multiply-add parameter count (W_K, W_V, depthwise Conv1D)."""
        return int(self.w_k.weight.numel() + self.w_v.weight.numel() + self.conv.weight.numel())

    def compute_hash_indices(self, canon_ids: torch.Tensor) -> torch.Tensor:
        """Compute strictly causal multi-head N-gram hash indices `[B, T, total_heads]` (int64).

        Uses left-padding with `0` (`pad_canon_id`) — NEVER `torch.roll` — so position `t`
        depends strictly on tokens `<= t`.
        """
        B, T = canon_ids.shape
        # Build strictly causal shifted views [B, T, max_ngram]
        shifted = [canon_ids]
        for i in range(1, self.max_ngram):
            shifted.append(F.pad(canon_ids, (i, 0), value=0)[:, :T])

        # Vectorized multiplicative-XOR hash across all heads: [B, T, total_heads]
        h = self.hash_seeds.view(1, 1, self.total_heads).expand(B, T, self.total_heads).clone()
        for i in range(self.max_ngram):
            m_i = self.hash_mults[:, i].view(1, 1, self.total_heads)  # 0 for unused positions in shorter n-grams
            term = (shifted[i].unsqueeze(-1) * m_i) & 0x7FFFFFFFFFFFFFFF
            h = (h ^ term) & 0x7FFFFFFFFFFFFFFF
        local_idx = torch.remainder(h, self.head_primes.view(1, 1, self.total_heads))
        return local_idx + self.head_offsets.view(1, 1, self.total_heads)

    def forward(self, h: torch.Tensor, canon_ids: torch.Tensor) -> torch.Tensor:
        """Apply conditional O(1) N-gram lookup, context-aware gating, and causal Conv1D residual."""
        B, T, D = h.shape
        indices = self.compute_hash_indices(canon_ids)  # [B, T, total_heads]
        # Fused single lookup -> [B, T, total_heads, d_head] -> [B, T, d_mem]
        e = F.embedding(indices, self.engram_table.weight).reshape(B, T, self.d_mem).to(h.dtype)

        k = self.w_k(e)
        v = self.w_v(e)

        # Context-aware gating dot product computed in exact fp32
        h_n = self.norm_h(h).float()
        k_n = self.norm_k(k).float()
        gate_logits = (h_n * k_n).sum(dim=-1, keepdim=True) / math.sqrt(float(D))
        alpha = torch.sigmoid(gate_logits).to(v.dtype)
        v_tilde = alpha * v  # [B, T, D]

        # Strictly causal depthwise Conv1D (left-pad only -> exact length T)
        v_norm = self.norm_v(v_tilde).transpose(1, 2)  # [B, D, T]
        v_padded = F.pad(v_norm, (self.conv_pad, 0))  # [B, D, T + conv_pad]
        conv_out = self.conv(v_padded).transpose(1, 2)  # [B, T, D]

        y = F.silu(conv_out) + v_tilde
        return h + y
