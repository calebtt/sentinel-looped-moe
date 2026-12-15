#!/usr/bin/env python3
"""Controlled M1/M2 pretraining screen for comparing data curation filters and recurrent-depth looping.

Trains a dense or looped SentinelForCausalLM (`num_loops>=1`, `num_experts=0`) from scratch on a packed
`uint16` token stream using Muon (NS-5, IEEE fp32 with TF32 disabled) + AdamW with a
Warmup-Stable-Decay (WSD) schedule, atomic dual-optimizer GradScaler overflow handling,
strict deterministic data-order kill-resume (bit-exact on CPU; standard Flash/MemEff SDPA
nondeterminism applies on CUDA), periodic IEEE fp32 holdout BPB evaluation, GPU thermal
guarding, and atomic standalone HuggingFace `save_pretrained` export for direct `lm-eval` evaluation.

Note on cross-GPU comparability:
  Use the SAME `--amp-dtype` (and ideally the SAME GPU model) for all arms being directly compared.
  `--amp-dtype` is intentionally explicit (no silent `auto` switching across GPU generations), and
  TF32 is explicitly disabled (`allow_tf32=False` and `NVIDIA_TF32_OVERRIDE=0`) so fp32
  Newton-Schulz and holdout BPB evaluations are genuine IEEE fp32. Any fp16 overflow-skipped
  steps are tracked in `skipped_steps` in both `metrics.jsonl` and `summary.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Force PCI_BUS_ID and disable TF32 at the cuBLAS env level before importing torch
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import numpy as np
import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_moe import (  # noqa: E402
    SentinelConfig,
    SentinelForCausalLM,
    SentinelMoE,
    build_canonical_lut,
    build_muon_adamw_optimizers,
)

PRESETS: dict[str, dict[str, int]] = {
    "tiny": {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
    },
    "64m": {
        "hidden_size": 512,
        "intermediate_size": 2048,
        "num_hidden_layers": 12,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
    },
    "91m": {
        "hidden_size": 640,
        "intermediate_size": 2560,
        "num_hidden_layers": 12,
        "num_attention_heads": 10,
        "num_key_value_heads": 10,
    },
}

LEGACY_RESUME_DEFAULTS: dict[str, Any] = {
    "num_loops": 1,
    "num_prelude_layers": 0,
    "num_coda_layers": 0,
    "max_loops": 8,
    "loop_clamp_idx": 3,
    "override_config_json": None,
    "engram_layers": [],
    "engram_table_params": 100_000_000,
    "engram_lr_mult": 5.0,
}

RESUME_STRICT_KEYS: tuple[str, ...] = (
    "arm",
    "preset",
    "tokenizer",
    "seq_len",
    "total_steps",
    "decay_start_step",
    "warmup_frac",
    "decay_frac",
    "global_batch_tokens",
    "grad_accum",
    "seed",
    "lr_muon",
    "lr_adam",
    "weight_decay",
    "grad_clip",
    "amp_dtype",
    "allow_tf32",
    "muon_ns_dtype",
    "compiled",
    "train_bin_size_bytes",
    "train_bin_n_seqs",
    "train_bin_sha256",
    "val_bin_sha256",
    "val_seqs",
    "num_loops",
    "num_prelude_layers",
    "num_coda_layers",
    "max_loops",
    "loop_clamp_idx",
    "override_config_json",
    "engram_layers",
    "engram_table_params",
    "engram_lr_mult",
)
RESUME_CONFIG_KEYS: tuple[str, ...] = RESUME_STRICT_KEYS


def parse_config_overrides(override_spec: str | None) -> tuple[dict[str, Any], str | None]:
    """Parse optional JSON dict (inline string or file path) for SentinelConfig overrides."""
    if override_spec is None or not override_spec.strip():
        return {}, None
    raw = override_spec.strip()
    if raw.startswith("{"):
        parsed = json.loads(raw)
    else:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"--override-config-json file not found: {p}")
        parsed = json.loads(p.read_text())
    if not isinstance(parsed, dict):
        raise ValueError(f"--override-config-json must decode to a JSON object, got {type(parsed).__name__}")
    valid_keys = set(inspect.signature(SentinelConfig.__init__).parameters.keys()) - {"self", "kwargs"}
    unknown = sorted(set(parsed.keys()) - valid_keys)
    if unknown:
        raise ValueError(f"Unknown SentinelConfig key(s) in --override-config-json: {unknown}")
    return parsed, json.dumps(parsed, sort_keys=True)


def parse_engram_layers(spec: str | list[int] | None) -> list[int]:
    """Parse comma-separated Engram layer indices (e.g. '2,6' -> [2, 6]; '' -> [])."""
    if spec is None:
        return []
    if isinstance(spec, list):
        return [int(x) for x in spec]
    raw = spec.strip()
    if not raw:
        return []
    return [int(tok.strip()) for tok in raw.split(",") if tok.strip()]


def build_sentinel_config(
    preset_name: str,
    seq_len: int,
    eos_token_id: int = 0,
    vocab_size: int = 50304,
    num_loops: int = 1,
    num_prelude: int | None = None,
    num_coda: int | None = None,
    max_loops: int = 8,
    loop_clamp_idx: int | None = None,
    engram_layers: str | list[int] | None = None,
    engram_table_params: int = 100_000_000,
    engram_num_heads: int = 8,
    engram_d_head: int = 32,
    engram_max_ngram: int = 3,
    engram_conv_kernel: int = 4,
    config_overrides: dict[str, Any] | None = None,
) -> SentinelConfig:
    """Build and validate a dense or looped SentinelConfig from a preset + CLI loop/Engram flags."""
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset {preset_name!r}; choose from {sorted(PRESETS.keys())}")
    preset = PRESETS[preset_name]
    overrides = dict(config_overrides) if config_overrides else {}
    eff_num_loops = int(overrides.get("num_loops", num_loops))
    eff_prelude = int(num_prelude) if num_prelude is not None else (2 if eff_num_loops > 1 else 0)
    eff_coda = int(num_coda) if num_coda is not None else (2 if eff_num_loops > 1 else 0)
    eff_max_loops = int(max_loops)
    # Default clamp to num_loops-1 for looped training so test-time K > trained K reuses the last trained slot
    # instead of reading untrained loop_emb/inject_logits/v_res_logits; keep 3 for K=1 M1 (6102a32) parity.
    if loop_clamp_idx is None:
        eff_clamp: int | None = (eff_num_loops - 1) if eff_num_loops > 1 else 3
    elif int(loop_clamp_idx) < 0:
        eff_clamp = None
    else:
        eff_clamp = int(loop_clamp_idx)

    eff_engram_layers = parse_engram_layers(engram_layers)

    cfg_kwargs: dict[str, Any] = dict(
        vocab_size=int(vocab_size),
        hidden_size=preset["hidden_size"],
        intermediate_size=preset["intermediate_size"],
        num_hidden_layers=preset["num_hidden_layers"],
        num_attention_heads=preset["num_attention_heads"],
        num_key_value_heads=preset["num_key_value_heads"],
        max_position_embeddings=int(seq_len),
        tie_word_embeddings=True,
        num_loops=eff_num_loops,
        num_prelude_layers=eff_prelude,
        num_coda_layers=eff_coda,
        max_loops=eff_max_loops,
        loop_clamp_idx=eff_clamp,
        num_experts=0,
        num_experts_per_tok=0,
        engram_layers=eff_engram_layers,
        engram_table_params=int(engram_table_params),
        engram_num_heads=int(engram_num_heads),
        engram_d_head=int(engram_d_head),
        engram_max_ngram=int(engram_max_ngram),
        engram_conv_kernel=int(engram_conv_kernel),
        bos_token_id=int(eos_token_id),
        eos_token_id=int(eos_token_id),
        pad_token_id=int(eos_token_id),
    )
    if overrides:
        cfg_kwargs.update(overrides)

    final_loops = int(cfg_kwargs["num_loops"])
    final_max_loops = int(cfg_kwargs["max_loops"])
    final_pre = int(cfg_kwargs["num_prelude_layers"])
    final_coda = int(cfg_kwargs["num_coda_layers"])
    final_layers = int(cfg_kwargs["num_hidden_layers"])
    final_experts = int(cfg_kwargs["num_experts"])
    final_topk = int(cfg_kwargs["num_experts_per_tok"])
    final_clamp = cfg_kwargs["loop_clamp_idx"]
    if final_clamp is not None and int(final_clamp) < 0:
        final_clamp = None
        cfg_kwargs["loop_clamp_idx"] = None
    if final_experts != 0 or final_topk != 0:
        raise ValueError(
            f"train_m1_screen.py supports dense/looped models only (num_experts=0, num_experts_per_tok=0); "
            f"got num_experts={final_experts}, num_experts_per_tok={final_topk}"
        )
    if final_loops < 1:
        raise ValueError(f"num_loops must be >= 1, got {final_loops}")
    if final_max_loops < 1:
        raise ValueError(f"max_loops must be >= 1, got {final_max_loops}")
    if final_loops > final_max_loops:
        raise ValueError(f"num_loops ({final_loops}) cannot exceed max_loops ({final_max_loops})")
    if final_clamp is not None and not (0 <= int(final_clamp) < final_max_loops):
        raise ValueError(f"loop_clamp_idx ({final_clamp}) must be in [0, {final_max_loops - 1}] or None")
    if final_loops > 1:
        n_core = final_layers - final_pre - final_coda
        if final_pre < 1 or n_core < 1 or final_coda < 1:
            raise ValueError(
                f"Looped model (num_loops={final_loops}) requires prelude>=1, core>=1, coda>=1; "
                f"got total={final_layers}, prelude={final_pre}, core={n_core}, coda={final_coda}"
            )
    else:
        if final_pre != 0 or final_coda != 0:
            raise ValueError(
                f"Dense num_loops=1 ignores prelude/coda boundaries; got num_prelude_layers={final_pre}, "
                f"num_coda_layers={final_coda} (must both be 0)"
            )
    return SentinelConfig(**cfg_kwargs)


def count_unique_params(model: torch.nn.Module) -> int:
    """Count unique parameters in `model` (deduplicating tied weights by object identity)."""
    seen: set[int] = set()
    total = 0
    for _, p in model.named_parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return int(total)


def compute_model_weights_sha256(model: torch.nn.Module) -> str:
    """Compute a deterministic, device-independent SHA-256 digest of all unique model parameters."""
    h = hashlib.sha256()
    seen: set[int] = set()
    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if id(param) in seen:
            continue
        seen.add(id(param))
        t = param.detach().to(device="cpu").contiguous()
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(str(tuple(t.shape)).encode("ascii"))
        h.update(b"\0")
        h.update(str(t.dtype).encode("ascii"))
        h.update(b"\0")
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        h.update(b"\n")
    return h.hexdigest()


def _block_active_matmul_params(blk: torch.nn.Module) -> int:
    """Count matrix-multiply weights executed per token in a single SentinelBlock."""
    attn = blk.attn
    n = (
        attn.q_proj.weight.numel()
        + attn.k_proj.weight.numel()
        + attn.v_proj.weight.numel()
        + attn.o_proj.weight.numel()
    )
    if getattr(attn, "use_headwise_gate", False) and hasattr(attn, "head_gate"):
        n += attn.head_gate.weight.numel()
    mlp = blk.mlp
    if isinstance(mlp, SentinelMoE):
        n += mlp.router.weight.numel()
        if mlp.shared_w_up is not None and mlp.shared_w_down is not None:
            n += mlp.shared_w_up.weight.numel() + mlp.shared_w_down.weight.numel()
        n += int(mlp.top_k) * (int(mlp.hidden_size) * int(mlp.moe_inter) * 2)
    else:
        n += mlp.w_up.weight.numel() + mlp.w_down.weight.numel()
    return int(n)


def compute_backbone_weights_sha256(model: torch.nn.Module) -> str:
    """Compute SHA-256 digest of all non-Engram backbone parameters (verifies W_0 parity with D-M)."""
    h = hashlib.sha256()
    seen: set[int] = set()
    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if "engram_modules" in name or id(param) in seen:
            continue
        seen.add(id(param))
        t = param.detach().to(device="cpu").contiguous()
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(str(tuple(t.shape)).encode("ascii"))
        h.update(b"\0")
        h.update(str(t.dtype).encode("ascii"))
        h.update(b"\0")
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        h.update(b"\n")
    return h.hexdigest()


def compute_model_flops_per_token(model: SentinelForCausalLM, seq_len: int) -> dict[str, int | float]:
    """Estimate training FLOPs/token (fwd+bwd) for trained K: matmul (prelude + K*core + coda + engram + lm_head) + causal SDPA.

    Follows the standard transformer approximation (`6 * N_eff + 6 * L_eff * D * seq_len`); omits
    elementwise ops (RMSNorm, RoPE, softmax, loop_emb additions) and reflects trained `config.num_loops` only.
    """
    if model.is_looped:
        k = int(model.config.num_loops)
        n_pre = sum(_block_active_matmul_params(b) for b in model.prelude)
        n_core = sum(_block_active_matmul_params(b) for b in model.core)
        n_coda = sum(_block_active_matmul_params(b) for b in model.coda)
        effective_layers = len(model.prelude) + k * len(model.core) + len(model.coda)
        effective_block_params = n_pre + k * n_core + n_coda
    else:
        effective_layers = len(model.layers)
        effective_block_params = sum(_block_active_matmul_params(b) for b in model.layers)

    engram_active_params = 0
    engram_sparse_params = 0
    engram_dense_params = 0
    if getattr(model, "has_engram", False) and model.engram_modules is not None:
        for em in model.engram_modules.values():
            engram_active_params += em.active_matmul_params()
            engram_sparse_params += em.sparse_param_count
            engram_dense_params += em.dense_param_count

    # lm_head executes a full [D, V] matmul per token even when tied to embed_tokens
    lm_head_params = int(model.lm_head.weight.numel())
    backbone_effective_params = int(effective_block_params + lm_head_params)
    effective_params = int(backbone_effective_params + engram_active_params)
    flops_matmul = 6 * effective_params
    flops_engram = 6 * engram_active_params
    # Causal SDPA (QK^T + AV over lower triangle): 2 * seq_len * D fwd FLOPs/tok -> 6 * seq_len * D fwd+bwd per layer
    flops_attn = 6 * int(effective_layers) * int(model.config.hidden_size) * int(seq_len)
    backbone_total_flops = 6 * backbone_effective_params + flops_attn
    total_flops = flops_matmul + flops_attn
    return {
        "effective_layers": int(effective_layers),
        "effective_params": effective_params,
        "engram_active_params": int(engram_active_params),
        "engram_sparse_params": int(engram_sparse_params),
        "engram_dense_params": int(engram_dense_params),
        "flops_per_token_matmul": int(flops_matmul),
        "flops_per_token_attn": int(flops_attn),
        "flops_per_token_engram": int(flops_engram),
        "flops_per_token": int(total_flops),
        "engram_flops_overhead_pct": round(100.0 * flops_engram / max(backbone_total_flops, 1), 3),
    }


def wsd_lr_scale(
    step: int,
    total_steps: int,
    warmup_frac: float = 0.03,
    decay_frac: float = 0.15,
    min_lr_ratio: float = 0.0,
) -> float:
    """Warmup-Stable-Decay multiplier in (0, 1] for 0-indexed optimizer `step` in `[0, total_steps)`."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    decay_steps = max(1, int(round(total_steps * decay_frac)))
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if step < decay_start:
        return 1.0
    rem = max(0, total_steps - step)
    frac = float(rem) / float(max(total_steps - decay_start, 1))
    return float(min_lr_ratio + (1.0 - min_lr_ratio) * frac)


def get_decay_start_step(total_steps: int, warmup_frac: float = 0.03, decay_frac: float = 0.15) -> int:
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    decay_steps = max(1, int(round(total_steps * decay_frac)))
    return max(warmup_steps, total_steps - decay_steps)


def resolve_physical_gpu_id(gpu_idx: int, cuda_visible_devices: str | None = None) -> str:
    """Map logical PyTorch GPU index to nvidia-smi physical GPU identifier under CUDA_VISIBLE_DEVICES."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES") if cuda_visible_devices is None else cuda_visible_devices
    if cvd:
        entries = [x.strip() for x in cvd.split(",") if x.strip()]
        if not (0 <= gpu_idx < len(entries)):
            raise ValueError(
                f"Logical GPU index {gpu_idx} out of range for CUDA_VISIBLE_DEVICES={cvd!r} ({len(entries)} GPUs)"
            )
        return entries[gpu_idx]
    return str(gpu_idx)


def query_gpu_temp(gpu_idx: int) -> int | None:
    phys_id = resolve_physical_gpu_id(gpu_idx)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits", "-i", phys_id],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def file_sha256(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    """Compute full-file SHA-256 hex digest in streaming chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def build_sequence_order(n_seqs: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 1337)
    return rng.permutation(n_seqs).astype(np.int64)


def load_batch_from_memmap(
    mm: np.memmap,
    seq_order: np.ndarray,
    start_seq: int,
    batch_seqs: int,
    seq_len: int,
) -> torch.Tensor:
    idxs = seq_order[start_seq : start_seq + batch_seqs]
    arr = np.empty((batch_seqs, seq_len), dtype=np.int64)
    for i, seq_idx in enumerate(idxs):
        off = int(seq_idx) * seq_len
        arr[i] = mm[off : off + seq_len]
    return torch.from_numpy(arr)


def compute_holdout_bytes(holdout_mm: np.memmap, tok, val_seqs: int, seq_len: int) -> int:
    """Compute UTF-8 byte length of decoded non-special target text (`seq[1:]`) across `val_seqs`.

    Because the numerator scores every token position (including EOS) while the denominator measures
    UTF-8 bytes of decoded non-special text, this is an exact shared scale across all arms using the
    same holdout bin and tokenizer (not raw-corpus uncompressed BPB).
    """
    total_bytes = 0
    for i in range(val_seqs):
        seq = holdout_mm[i * seq_len : (i + 1) * seq_len].tolist()
        text = tok.decode(seq[1:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        total_bytes += len(text.encode("utf-8"))
    return max(total_bytes, 1)


@torch.no_grad()
def eval_holdout_bpb(
    raw_model: SentinelForCausalLM,
    holdout_mm: np.memmap,
    val_seqs: int,
    seq_len: int,
    val_total_bytes: int,
    device: torch.device,
    eval_mbs: int = 8,
    num_loops: int | None = None,
) -> tuple[float, float]:
    """Exact IEEE fp32 cross-entropy and holdout bits-per-byte on the first `val_seqs` sequences."""
    if val_seqs <= 0:
        raise ValueError(f"val_seqs must be positive, got {val_seqs}")
    was_training = raw_model.training
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    raw_model.eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    total_nll = 0.0
    total_pred_toks = 0
    fwd_kwargs: dict[str, Any] = {"chunked_loss": True, "loss_chunk_tokens": 2048}
    if num_loops is not None:
        fwd_kwargs["num_loops"] = int(num_loops)
    try:
        for start in range(0, val_seqs, eval_mbs):
            end = min(start + eval_mbs, val_seqs)
            bs = end - start
            arr = np.asarray(holdout_mm[start * seq_len : end * seq_len], dtype=np.int64).reshape(bs, seq_len)
            x = torch.from_numpy(arr).to(device, non_blocking=True)
            with torch.no_grad(), torch.amp.autocast(device.type, enabled=False):
                out = raw_model(input_ids=x, labels=x, **fwd_kwargs)
            n_pred = bs * (seq_len - 1)
            total_nll += float(out.loss.item()) * n_pred
            total_pred_toks += n_pred
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        if was_training:
            raw_model.train()
    mean_loss = total_nll / max(total_pred_toks, 1)
    bpb = (total_nll / float(val_total_bytes)) / math.log(2.0)
    return mean_loss, bpb


def step_optimizers(
    raw_model: torch.nn.Module,
    opt_muon: torch.optim.Optimizer,
    opt_adam: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    grad_clip: float,
    step_loss: float,
) -> tuple[bool, float | None]:
    """Unscale, clip, and atomically step BOTH optimizers (or neither on overflow/NaN).

    Returns `(stepped, grad_norm_float_or_none)`.
    """
    use_scaler = scaler.is_enabled()
    if use_scaler:
        scaler.unscale_(opt_muon)
        scaler.unscale_(opt_adam)
    grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip)
    grad_finite = bool(torch.isfinite(grad_norm).item()) and math.isfinite(step_loss)
    if grad_finite:
        if use_scaler:
            scaler.step(opt_muon)
            scaler.step(opt_adam)
        else:
            opt_muon.step()
            opt_adam.step()
    if use_scaler:
        scaler.update()
    return grad_finite, (float(grad_norm.item()) if grad_finite else None)


def validate_resume_meta(saved_meta: dict[str, Any], expected_meta: dict[str, Any]) -> None:
    """Reject checkpoint resume if any run-defining hyperparameter, loop config, schedule, precision, or data digest differs."""
    mismatches = []
    for k in RESUME_STRICT_KEYS:
        if k in LEGACY_RESUME_DEFAULTS:
            default_val = LEGACY_RESUME_DEFAULTS[k]
            exp_val = expected_meta.get(k, default_val)
            if k not in saved_meta:
                if exp_val != default_val:
                    mismatches.append(f"{k}: missing in checkpoint (expected {exp_val!r})")
            elif saved_meta[k] != exp_val:
                mismatches.append(f"{k}: saved={saved_meta[k]!r} != requested={exp_val!r}")
        else:
            if k not in saved_meta:
                mismatches.append(f"{k}: missing in checkpoint (expected {expected_meta[k]!r})")
            elif saved_meta[k] != expected_meta[k]:
                mismatches.append(f"{k}: saved={saved_meta[k]!r} != requested={expected_meta[k]!r}")
    if "init_weight_sha256" in expected_meta:
        if "init_weight_sha256" in saved_meta:
            if saved_meta["init_weight_sha256"] != expected_meta["init_weight_sha256"]:
                mismatches.append(
                    f"init_weight_sha256: saved={saved_meta['init_weight_sha256']!r} != requested={expected_meta['init_weight_sha256']!r}"
                )
        elif "num_loops" in saved_meta:
            mismatches.append(
                f"init_weight_sha256: missing in checkpoint (expected {expected_meta['init_weight_sha256']!r})"
            )
    if mismatches:
        raise ValueError("Resume checkpoint metadata mismatch:\n  - " + "\n  - ".join(mismatches))


def check_fresh_out_dir(out_dir: Path, resume_requested: bool = False) -> None:
    """Refuse to overwrite/interleave existing run artifacts when starting without a checkpoint."""
    existing = [
        name
        for name in ("ckpt_latest.pt", "metrics.jsonl", "hf_pre_decay", "hf_final", "summary.json")
        if (out_dir / name).exists()
    ]
    if existing:
        if resume_requested:
            raise FileExistsError(
                f"--resume was passed, but no ckpt_latest.pt exists in {out_dir} while stale artifacts "
                f"({', '.join(existing)}) are present. Remove stale files or use a new --out-dir."
            )
        hint = (
            "Pass --resume to continue from ckpt_latest.pt or use a new --out-dir."
            if "ckpt_latest.pt" in existing
            else "Remove stale files or use a new --out-dir."
        )
        raise FileExistsError(
            f"Output dir {out_dir} already contains existing run artifacts ({', '.join(existing)}). {hint}"
        )


def truncate_metrics_after_step(metrics_path: Path, max_step: int) -> None:
    """Drop any metrics rows with `step > max_step` so resuming never writes duplicate step logs."""
    if not metrics_path.exists():
        return
    kept: list[str] = []
    for line in metrics_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if int(rec.get("step", 0)) <= max_step:
                kept.append(line)
        except json.JSONDecodeError:
            continue
    tmp = metrics_path.with_suffix(".jsonl.tmp")
    tmp.write_text(("\n".join(kept) + "\n") if kept else "")
    os.replace(tmp, metrics_path)


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def export_hf_checkpoint(raw_model: SentinelForCausalLM, tok, out_dir: Path) -> None:
    """Atomically write standalone HuggingFace checkpoint directory via staging dir + rename."""
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir.parent / f".{out_dir.name}.tmp.{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        raw_model.tie_weights()
        raw_model.save_pretrained(tmp_dir, safe_serialization=True)
        tok.save_pretrained(tmp_dir)
        pkg_dir = REPO_ROOT / "sentinel_moe"
        for fname in ("configuration_sentinel.py", "engram.py", "modeling_sentinel.py"):
            shutil.copy2(pkg_dir / fname, tmp_dir / fname)
        if out_dir.exists():
            backup_dir = out_dir.parent / f".{out_dir.name}.old.{os.getpid()}"
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            os.replace(out_dir, backup_dir)
            try:
                os.replace(tmp_dir, out_dir)
            except Exception:
                os.replace(backup_dir, out_dir)
                raise
            shutil.rmtree(backup_dir, ignore_errors=True)
        else:
            os.replace(tmp_dir, out_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def set_optimizer_lrs(
    opt_muon: torch.optim.Optimizer,
    opt_adam: torch.optim.Optimizer,
    lr_muon_base: float,
    lr_adam_base: float,
    scale: float,
) -> None:
    for g in opt_muon.param_groups:
        g["lr"] = lr_muon_base * scale * float(g.get("lr_scale", 1.0))
    for g in opt_adam.param_groups:
        g["lr"] = lr_adam_base * scale * float(g.get("lr_scale", 1.0))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Controlled M1 dense pretraining screen for data curation filters.")
    ap.add_argument("--arm", required=True, help="Arm label (e.g. random, dclm, fineweb_edu, sentinel_overall)")
    ap.add_argument("--train-bin", required=True, type=Path, help="Path to uint16 training token .bin")
    ap.add_argument("--val-bin", type=Path, default=None, help="Optional uint16 holdout .bin for inline BPB eval")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output directory for checkpoints and logs")
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="91m")
    ap.add_argument(
        "--num-loops",
        type=int,
        default=1,
        help="Recurrent core loops (1 = dense non-looped M1 control; >1 = prelude + core*K + coda)",
    )
    ap.add_argument(
        "--num-prelude",
        type=int,
        default=None,
        help="Number of prelude layers (default: 0 when --num-loops 1, 2 when --num-loops > 1)",
    )
    ap.add_argument(
        "--num-coda",
        type=int,
        default=None,
        help="Number of coda layers (default: 0 when --num-loops 1, 2 when --num-loops > 1)",
    )
    ap.add_argument("--max-loops", type=int, default=8, help="Max supported test-time loops (loop_emb/inject table size)")
    ap.add_argument(
        "--loop-clamp-idx",
        type=int,
        default=None,
        help="Clamp loop_emb/inject/v_res index at this 0-based loop index (default: num_loops-1 when num_loops>1, else 3; negative disables clamping)",
    )
    ap.add_argument(
        "--override-config-json",
        type=str,
        default=None,
        help="Optional JSON object string (or path to JSON file) overriding SentinelConfig fields",
    )
    ap.add_argument(
        "--engram-layers",
        type=str,
        default="",
        help="Comma-separated layer indices for DeepSeek Engram N-gram memory (e.g. '2,6' for C1 dense, '2' for C1b looped; '' disables)",
    )
    ap.add_argument(
        "--engram-table-params",
        type=int,
        default=100_000_000,
        help="Total sparse Engram embedding table parameters across all --engram-layers (default 100M)",
    )
    ap.add_argument(
        "--engram-lr-mult",
        type=float,
        default=5.0,
        help="AdamW LR multiplier for sparse Engram embedding tables vs --lr-adam (DeepSeek 2601.07372 default: 5.0)",
    )
    ap.add_argument("--engram-num-heads", type=int, default=8, help="Engram hash heads per N-gram order (default 8)")
    ap.add_argument("--engram-d-head", type=int, default=32, help="Engram embedding dim per head (default 32 -> d_mem=512)")
    ap.add_argument("--engram-max-ngram", type=int, default=3, help="Max Engram suffix N-gram order (default 3 -> 2&3-grams)")
    ap.add_argument("--engram-conv-kernel", type=int, default=4, help="Engram causal depthwise Conv1D kernel size (default 4)")
    ap.add_argument(
        "--early-ckpt-tokens",
        type=int,
        default=0,
        help="Optional early kill-gate token mark (e.g. 500000000 for 0.5B C1 gate) exporting hf_early_<N>m + holdout eval",
    )
    ap.add_argument(
        "--stop-at-early-ckpt",
        action="store_true",
        help="Stop cleanly after exporting & saving resumable checkpoint at --early-ckpt-tokens",
    )
    ap.add_argument("--tokenizer", default="calebt9990/sentinel-looped-moe-222m-a70m")
    ap.add_argument("--gpu", type=int, default=0, help="Logical CUDA GPU index (CUDA_DEVICE_ORDER=PCI_BUS_ID)")
    ap.add_argument(
        "--amp-dtype",
        choices=["fp16", "bf16", "fp32"],
        default="fp16",
        help="Explicit autocast precision (pin the same dtype across all arms being compared)",
    )
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile (recommended on SM >= 80)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--total-tokens", type=int, default=2_000_000_000)
    ap.add_argument("--global-batch-tokens", type=int, default=131_072)
    ap.add_argument("--micro-batch-size", type=int, default=8)
    ap.add_argument("--lr-muon", type=float, default=3e-3)
    ap.add_argument("--lr-adam", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--decay-frac", type=float, default=0.15)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-interval", type=int, default=1000)
    ap.add_argument("--val-seqs", type=int, default=256)
    ap.add_argument("--save-interval", type=int, default=2000)
    ap.add_argument("--log-interval", type=int, default=50)
    ap.add_argument("--max-temp", type=int, default=80, help="Thermal guard threshold in Celsius (0 to disable)")
    ap.add_argument("--resume", action="store_true", help="Resume from out_dir/ckpt_latest.pt if present")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.global_batch_tokens % (args.micro_batch_size * args.seq_len) != 0:
        raise ValueError(
            f"global_batch_tokens ({args.global_batch_tokens}) must be divisible by "
            f"micro_batch_size * seq_len ({args.micro_batch_size * args.seq_len})"
        )
    grad_accum = args.global_batch_tokens // (args.micro_batch_size * args.seq_len)
    global_batch_seqs = args.micro_batch_size * grad_accum
    total_steps = args.total_tokens // args.global_batch_tokens
    if total_steps <= 0:
        raise ValueError("total_tokens must be >= global_batch_tokens")
    decay_start_step = get_decay_start_step(total_steps, args.warmup_frac, args.decay_frac)

    ckpt_latest = args.out_dir / "ckpt_latest.pt"
    if not args.resume:
        check_fresh_out_dir(args.out_dir, resume_requested=False)
    elif not ckpt_latest.exists():
        check_fresh_out_dir(args.out_dir, resume_requested=True)

    use_cuda = torch.cuda.is_available() and args.gpu >= 0
    device = torch.device(f"cuda:{args.gpu}" if use_cuda else "cpu")
    # Explicitly disable TF32 so fp32 Newton-Schulz and fp32 holdout BPB are true IEEE fp32 on all GPUs
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if use_cuda:
        torch.cuda.set_device(device)
        gpu_name = torch.cuda.get_device_name(device)
        if args.amp_dtype == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError(f"--amp-dtype bf16 requested on GPU{args.gpu} ({gpu_name}), which does not support bf16")
    else:
        gpu_name = "cpu"

    if not use_cuda:
        if args.amp_dtype != "fp32":
            raise RuntimeError(
                f"--amp-dtype {args.amp_dtype} requires CUDA, but running on CPU (gpu={args.gpu}). "
                "Pass --amp-dtype fp32 explicitly for CPU runs."
            )
        amp_dtype = torch.float32
        use_amp = False
        amp_label = "fp32"
    elif args.amp_dtype == "fp32":
        amp_dtype = torch.float32
        use_amp = False
        amp_label = "fp32"
    elif args.amp_dtype == "bf16":
        amp_dtype = torch.bfloat16
        use_amp = True
        amp_label = "bf16"
    else:
        amp_dtype = torch.float16
        use_amp = True
        amp_label = "fp16"
    use_scaler = use_cuda and (amp_dtype == torch.float16)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    if not args.train_bin.exists():
        raise FileNotFoundError(f"Training bin not found: {args.train_bin}")
    train_bin_size = args.train_bin.stat().st_size
    train_mm = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
    n_seqs = len(train_mm) // args.seq_len
    needed_seqs = total_steps * global_batch_seqs
    if n_seqs < needed_seqs:
        raise RuntimeError(
            f"Train bin {args.train_bin} has {n_seqs:,} seqs ({len(train_mm):,} tok) < needed {needed_seqs:,} seqs"
        )
    seq_order = build_sequence_order(n_seqs, args.seed)

    val_mm = None
    val_total_bytes = 0
    eff_val_seqs = 0
    val_bin_sha256: str | None = None
    if args.val_bin is not None:
        if not args.val_bin.exists():
            raise FileNotFoundError(f"Validation bin not found: {args.val_bin}")
        val_mm = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
        avail_val_seqs = len(val_mm) // args.seq_len
        eff_val_seqs = min(args.val_seqs, avail_val_seqs)
        if eff_val_seqs <= 0:
            raise ValueError(
                f"Validation bin {args.val_bin} has only {len(val_mm):,} tokens (< seq_len={args.seq_len})"
            )
        val_total_bytes = compute_holdout_bytes(val_mm, tok, eff_val_seqs, args.seq_len)
        val_bin_sha256 = file_sha256(args.val_bin)

    torch.manual_seed(args.seed)
    if use_cuda:
        torch.cuda.manual_seed_all(args.seed)

    vocab_size = 50304
    if hasattr(tok, "__len__") and len(tok) > vocab_size:
        raise ValueError(f"Tokenizer vocab length ({len(tok)}) exceeds model vocab_size ({vocab_size})")
    config_overrides, canonical_override_json = parse_config_overrides(args.override_config_json)
    cfg = build_sentinel_config(
        preset_name=args.preset,
        seq_len=args.seq_len,
        eos_token_id=int(tok.eos_token_id or 0),
        vocab_size=vocab_size,
        num_loops=args.num_loops,
        num_prelude=args.num_prelude,
        num_coda=args.num_coda,
        max_loops=args.max_loops,
        loop_clamp_idx=args.loop_clamp_idx,
        engram_layers=args.engram_layers,
        engram_table_params=args.engram_table_params,
        engram_num_heads=args.engram_num_heads,
        engram_d_head=args.engram_d_head,
        engram_max_ngram=args.engram_max_ngram,
        engram_conv_kernel=args.engram_conv_kernel,
        config_overrides=config_overrides,
    )
    raw_model = SentinelForCausalLM(cfg).to(device)
    engram_canon_stats: dict[str, Any] | None = None
    if raw_model.has_engram:
        canon_lut, engram_canon_stats = build_canonical_lut(tok, vocab_size=vocab_size)
        raw_model.set_engram_canonical_lut(canon_lut)
    init_weight_sha256 = compute_model_weights_sha256(raw_model)
    backbone_init_weight_sha256 = compute_backbone_weights_sha256(raw_model)
    unique_params = count_unique_params(raw_model)
    n_params = unique_params
    n_nonemb = unique_params - raw_model.embed_tokens.weight.numel()
    flops_info = compute_model_flops_per_token(raw_model, args.seq_len)
    backbone_params = unique_params - int(flops_info["engram_sparse_params"]) - int(flops_info["engram_dense_params"])
    n_core_layers = (
        int(cfg.num_hidden_layers - cfg.num_prelude_layers - cfg.num_coda_layers)
        if cfg.num_loops > 1
        else int(cfg.num_hidden_layers)
    )
    early_ckpt_step = (
        max(1, args.early_ckpt_tokens // args.global_batch_tokens)
        if args.early_ckpt_tokens > 0
        else 0
    )

    # IEEE fp32 Newton-Schulz (`muon_use_bf16=False`, `allow_tf32=False`) on all hardware
    opt_muon, opt_adam = build_muon_adamw_optimizers(
        raw_model,
        lr_muon=args.lr_muon,
        lr_adam=args.lr_adam,
        weight_decay=args.weight_decay,
        engram_lr_mult=args.engram_lr_mult,
        muon_use_bf16=False,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    print(f"[hash] computing full SHA-256 of {args.train_bin} ({train_bin_size / (1024**3):.2f} GiB)...", flush=True)
    train_bin_sha256 = file_sha256(args.train_bin)

    meta = {
        "arm": args.arm,
        "preset": args.preset,
        "tokenizer": args.tokenizer,
        "params_total": n_params,
        "unique_params": unique_params,
        "backbone_params": backbone_params,
        "engram_sparse_params": int(flops_info["engram_sparse_params"]),
        "engram_dense_params": int(flops_info["engram_dense_params"]),
        "params_nonemb": n_nonemb,
        "num_loops": int(cfg.num_loops),
        "num_prelude_layers": int(cfg.num_prelude_layers),
        "num_core_layers": n_core_layers,
        "num_coda_layers": int(cfg.num_coda_layers),
        "max_loops": int(cfg.max_loops),
        "loop_clamp_idx": cfg.loop_clamp_idx,
        "engram_layers": list(cfg.engram_layers),
        "engram_table_params": int(cfg.engram_table_params),
        "engram_lr_mult": float(args.engram_lr_mult),
        "engram_canon_stats": engram_canon_stats,
        "override_config_json": canonical_override_json,
        "effective_layers": flops_info["effective_layers"],
        "effective_params": flops_info["effective_params"],
        "flops_per_token": flops_info["flops_per_token"],
        "flops_per_token_matmul": flops_info["flops_per_token_matmul"],
        "flops_per_token_attn": flops_info["flops_per_token_attn"],
        "flops_per_token_engram": flops_info["flops_per_token_engram"],
        "engram_flops_overhead_pct": flops_info["engram_flops_overhead_pct"],
        "init_weight_sha256": init_weight_sha256,
        "backbone_init_weight_sha256": backbone_init_weight_sha256,
        "early_ckpt_step": int(early_ckpt_step),
        "early_ckpt_tokens": int(early_ckpt_step * args.global_batch_tokens),
        "gpu_idx": args.gpu,
        "gpu_name": gpu_name,
        "amp_dtype": amp_label,
        "allow_tf32": False,
        "muon_ns_dtype": "ieee_fp32",
        "compiled": bool(args.compile and use_cuda),
        "seed": args.seed,
        "seq_len": args.seq_len,
        "total_tokens": total_steps * args.global_batch_tokens,
        "total_steps": total_steps,
        "decay_start_step": decay_start_step,
        "warmup_frac": args.warmup_frac,
        "decay_frac": args.decay_frac,
        "global_batch_tokens": args.global_batch_tokens,
        "micro_batch_size": args.micro_batch_size,
        "grad_accum": grad_accum,
        "lr_muon": args.lr_muon,
        "lr_adam": args.lr_adam,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "train_bin": str(args.train_bin),
        "train_bin_size_bytes": int(train_bin_size),
        "train_bin_n_seqs": int(n_seqs),
        "train_bin_sha256": train_bin_sha256,
        "val_bin": str(args.val_bin) if args.val_bin is not None else None,
        "val_bin_sha256": val_bin_sha256,
        "val_seqs": int(eff_val_seqs),
    }

    start_step = 0
    tokens_seen = 0
    skipped_steps = 0
    best_val_bpb = float("inf")
    prev_elapsed_s = 0.0
    stopped_early = False
    metrics_path = args.out_dir / "metrics.jsonl"
    if args.resume and ckpt_latest.exists():
        ckpt = torch.load(ckpt_latest, map_location="cpu", weights_only=False)
        validate_resume_meta(ckpt.get("meta", {}), meta)
        raw_model.load_state_dict(ckpt["model_state"])
        raw_model.tie_weights()
        opt_muon.load_state_dict(ckpt["opt_muon_state"])
        opt_adam.load_state_dict(ckpt["opt_adam_state"])
        if use_scaler and ckpt.get("scaler_state"):
            scaler.load_state_dict(ckpt["scaler_state"])
        start_step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])
        skipped_steps = int(ckpt.get("skipped_steps", 0))
        best_val_bpb = float(ckpt.get("best_val_bpb", float("inf")))
        prev_elapsed_s = float(ckpt.get("elapsed_s", 0.0))
        if "torch_rng" in ckpt:
            torch.set_rng_state(ckpt["torch_rng"])
        if use_cuda and "cuda_rng" in ckpt and ckpt["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng"], device=device)
        truncate_metrics_after_step(metrics_path, start_step)
        print(f"[resume] restored step={start_step:,}/{total_steps:,} tokens={tokens_seen:,} from {ckpt_latest}", flush=True)
        if start_step >= total_steps and (args.out_dir / "hf_final/model.safetensors").exists():
            print(f"[skip] run already completed at step {start_step:,}/{total_steps:,}", flush=True)
            return

    # Disable CUDA graphs under torch.compile so interleaved eager eval_holdout_bpb / export_hf_checkpoint
    # cannot alias or overwrite Inductor static CUDA-graph buffers.
    model: torch.nn.Module = (
        torch.compile(raw_model, options={"triton.cudagraphs": False}) if (args.compile and use_cuda) else raw_model
    )
    (args.out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    arch_desc = (
        f"looped {cfg.num_prelude_layers}+{n_core_layers}x{cfg.num_loops}+{cfg.num_coda_layers} "
        f"(eff_L={flops_info['effective_layers']})"
        if cfg.num_loops > 1
        else f"dense L={cfg.num_hidden_layers}"
    )
    print(
        f"[init] arm={args.arm} preset={args.preset} {arch_desc} "
        f"({unique_params/1e6:.2f}M uniq/{n_nonemb/1e6:.2f}M nonemb, {flops_info['flops_per_token']/1e9:.3f} GF/tok, "
        f"init={init_weight_sha256[:12]}) | "
        f"GPU{args.gpu}={gpu_name} amp={amp_label} tf32=False compile={meta['compiled']} | "
        f"steps={total_steps:,} ({meta['total_tokens']/1e9:.3f}B tok, decay@{decay_start_step:,})",
        flush=True,
    )

    model.train()
    t_run = time.perf_counter()
    t_log = time.perf_counter()
    toks_since_log = 0
    loss_acc = 0.0
    loss_cnt = 0

    for step in range(start_step, total_steps):
        if step == decay_start_step and step > 0:
            pre_decay_dir = args.out_dir / "hf_pre_decay"
            if not (pre_decay_dir / "model.safetensors").exists():
                export_hf_checkpoint(raw_model, tok, pre_decay_dir)
                print(f"[ckpt] saved pre-decay HF checkpoint -> {pre_decay_dir}", flush=True)

        scale = wsd_lr_scale(step, total_steps, args.warmup_frac, args.decay_frac)
        set_optimizer_lrs(opt_muon, opt_adam, args.lr_muon, args.lr_adam, scale)

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)

        step_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        base_seq = step * global_batch_seqs
        for acc_i in range(grad_accum):
            seq_start = base_seq + acc_i * args.micro_batch_size
            x = load_batch_from_memmap(train_mm, seq_order, seq_start, args.micro_batch_size, args.seq_len).to(
                device, non_blocking=True
            )
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(input_ids=x, labels=x, chunked_loss=True, loss_chunk_tokens=2048)
                loss = out.loss / float(grad_accum)
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss_t.add_(loss.detach().float())

        step_loss = float(step_loss_t.item())
        stepped, grad_norm_val = step_optimizers(raw_model, opt_muon, opt_adam, scaler, args.grad_clip, step_loss)
        if not stepped:
            skipped_steps += 1

        tokens_seen += args.global_batch_tokens
        toks_since_log += args.global_batch_tokens
        if math.isfinite(step_loss):
            loss_acc += step_loss
            loss_cnt += 1

        step_num = step + 1
        if step_num % args.log_interval == 0 or step_num == total_steps:
            if use_cuda:
                torch.cuda.synchronize(device)
            dt = max(time.perf_counter() - t_log, 1e-6)
            tps = toks_since_log / dt
            avg_loss = loss_acc / max(loss_cnt, 1)
            eta_h = (total_steps - step_num) * args.global_batch_tokens / max(tps, 1.0) / 3600.0
            temp_c = query_gpu_temp(args.gpu) if use_cuda else None
            rec = {
                "step": step_num,
                "tokens": tokens_seen,
                "train_loss": round(avg_loss, 5),
                "lr_scale": round(scale, 5),
                "grad_norm": round(grad_norm_val, 4) if grad_norm_val is not None else None,
                "skipped_steps": skipped_steps,
                "tok_per_s": round(tps, 1),
                "gpu_temp_c": temp_c,
                "elapsed_s": round(prev_elapsed_s + (time.perf_counter() - t_run), 1),
            }
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"  [{args.arm} {step_num:5d}/{total_steps}] tok={tokens_seen/1e9:.3f}B | "
                f"loss={avg_loss:.4f} lr_s={scale:.3f} gn={rec['grad_norm']} | "
                f"{tps:,.0f} tok/s | ETA={eta_h:.2f}h | temp={temp_c}C | skip={skipped_steps}",
                flush=True,
            )
            t_log = time.perf_counter()
            toks_since_log = 0
            loss_acc = 0.0
            loss_cnt = 0

            if use_cuda and args.max_temp > 0 and temp_c is not None and temp_c >= args.max_temp:
                while (t_now := query_gpu_temp(args.gpu)) is not None and t_now >= args.max_temp - 3:
                    print(f"  [thermal] GPU{args.gpu} at {t_now}C >= {args.max_temp}C; cooling 15s...", flush=True)
                    time.sleep(15)
                t_log = time.perf_counter()

        if val_mm is not None and (step_num % args.eval_interval == 0 or step_num == total_steps):
            val_loss, val_bpb = eval_holdout_bpb(
                raw_model, val_mm, eff_val_seqs, args.seq_len, val_total_bytes, device
            )
            best_val_bpb = min(best_val_bpb, val_bpb)
            rec = {
                "step": step_num,
                "tokens": tokens_seen,
                "val_loss": round(val_loss, 5),
                "val_bpb": round(val_bpb, 5),
                "best_val_bpb": round(best_val_bpb, 5),
            }
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"  [VAL {args.arm} @{step_num}] holdout_loss={val_loss:.4f} | holdout_bpb={val_bpb:.5f} "
                f"(best={best_val_bpb:.5f})",
                flush=True,
            )
            t_log = time.perf_counter()

        if step_num % args.save_interval == 0 or step_num == total_steps or (early_ckpt_step > 0 and step_num == early_ckpt_step):
            payload = {
                "step": step_num,
                "tokens_seen": tokens_seen,
                "skipped_steps": skipped_steps,
                "best_val_bpb": best_val_bpb,
                "elapsed_s": prev_elapsed_s + (time.perf_counter() - t_run),
                "model_state": raw_model.state_dict(),
                "opt_muon_state": opt_muon.state_dict(),
                "opt_adam_state": opt_adam.state_dict(),
                "scaler_state": scaler.state_dict() if use_scaler else None,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if use_cuda else None,
                "meta": meta,
            }
            atomic_torch_save(payload, ckpt_latest)

        if early_ckpt_step > 0 and step_num == early_ckpt_step:
            early_m = round(tokens_seen / 1_000_000)
            early_dir = args.out_dir / f"hf_early_{early_m}m"
            if val_mm is not None and (step_num % args.eval_interval != 0):
                val_loss, val_bpb = eval_holdout_bpb(
                    raw_model, val_mm, eff_val_seqs, args.seq_len, val_total_bytes, device
                )
                best_val_bpb = min(best_val_bpb, val_bpb)
                rec = {
                    "step": step_num,
                    "tokens": tokens_seen,
                    "val_loss": round(val_loss, 5),
                    "val_bpb": round(val_bpb, 5),
                    "best_val_bpb": round(best_val_bpb, 5),
                    "early_ckpt": True,
                }
                with open(metrics_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"  [EARLY-GATE {args.arm} @{step_num}] tok={tokens_seen/1e9:.3f}B | "
                    f"holdout_loss={val_loss:.4f} | holdout_bpb={val_bpb:.5f}",
                    flush=True,
                )
            export_hf_checkpoint(raw_model, tok, early_dir)
            print(f"[ckpt] saved early kill-gate HF checkpoint -> {early_dir}", flush=True)
            t_log = time.perf_counter()
            if args.stop_at_early_ckpt:
                stopped_early = True
                print(f"[stop-at-early-ckpt] stopping cleanly at {tokens_seen/1e9:.3f}B tokens.", flush=True)
                break

    hf_final = args.out_dir / "hf_final"
    if not stopped_early:
        export_hf_checkpoint(raw_model, tok, hf_final)
    total_elapsed_s = prev_elapsed_s + (time.perf_counter() - t_run)
    summary = {
        **meta,
        "final_step": step_num if total_steps > start_step else start_step,
        "final_tokens": tokens_seen,
        "stopped_early": stopped_early,
        "skipped_steps": skipped_steps,
        "best_val_bpb": round(best_val_bpb, 5) if math.isfinite(best_val_bpb) else None,
        "total_elapsed_h": round(total_elapsed_s / 3600.0, 3),
        "hf_final": str(hf_final) if not stopped_early else None,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[DONE {args.arm}] {tokens_seen/1e9:.3f}B tok in {summary['total_elapsed_h']:.2f}h -> {hf_final}", flush=True)


if __name__ == "__main__":
    main()
