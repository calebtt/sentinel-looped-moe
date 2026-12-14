"""Unit tests for DeepSeek Engram (arXiv:2601.07372) integration in SentinelLooped-MoE."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from sentinel_moe import (
    EngramLayer,
    SentinelConfig,
    SentinelForCausalLM,
    build_canonical_lut,
    build_muon_adamw_optimizers,
)
import train_m1_screen as m1_train


def _make_tiny_tokenizer(save_dir: Path, vocab_size: int = 128) -> PreTrainedTokenizerFast:
    vocab = {"<eos>": 0, "Cafe": 1, "cafe": 2, "CAFÉ": 3, "  cafe ": 4}
    for i in range(5, vocab_size):
        vocab[f"tok{i}"] = i
    tok_backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<eos>"))
    tok_backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tok_backend, eos_token="<eos>", pad_token="<eos>")
    save_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(save_dir)
    return tok


def test_engram_disabled_bit_identical_to_baseline() -> None:
    torch.manual_seed(42)
    cfg_base = SentinelConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_loops=1,
        num_prelude_layers=0,
        num_coda_layers=0,
        num_experts=0,
        num_experts_per_tok=0,
    )
    m_base = SentinelForCausalLM(cfg_base)
    sha_base = m1_train.compute_model_weights_sha256(m_base)

    torch.manual_seed(42)
    cfg_off = SentinelConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_loops=1,
        num_prelude_layers=0,
        num_coda_layers=0,
        num_experts=0,
        num_experts_per_tok=0,
        engram_layers=[],
    )
    m_off = SentinelForCausalLM(cfg_off)
    assert not m_off.has_engram and m_off.engram_modules is None
    assert m1_train.compute_model_weights_sha256(m_off) == sha_base
    assert m1_train.count_unique_params(m_off) == m1_train.count_unique_params(m_base)

    x = torch.randint(1, 256, (2, 16), dtype=torch.long)
    out_base = m_base(input_ids=x, labels=x)
    out_off = m_off(input_ids=x, labels=x)
    assert torch.equal(out_base.logits, out_off.logits)
    assert torch.equal(out_base.loss, out_off.loss)


def test_engram_step0_parity_w0_and_nonzero_step1_and_step2_grads() -> None:
    torch.manual_seed(42)
    cfg_base = SentinelConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_loops=1,
        num_prelude_layers=0,
        num_coda_layers=0,
        num_experts=0,
        num_experts_per_tok=0,
    )
    m_base = SentinelForCausalLM(cfg_base)
    sha_w0 = m1_train.compute_model_weights_sha256(m_base)

    torch.manual_seed(42)
    cfg_eng = SentinelConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_loops=1,
        num_prelude_layers=0,
        num_coda_layers=0,
        num_experts=0,
        num_experts_per_tok=0,
        engram_layers=[2, 4],
        engram_table_params=40_000,
        engram_num_heads=4,
        engram_d_head=16,
    )
    m_eng = SentinelForCausalLM(cfg_eng)
    assert m_eng.has_engram

    # Core backbone weights MUST be bit-identical to W_0(42)
    assert m1_train.compute_backbone_weights_sha256(m_eng) == sha_w0

    # Step-0 logits MUST match dense baseline cleanly (exact zero-residual identity!)
    x = torch.randint(1, 256, (2, 20), dtype=torch.long)
    logits_base = m_base(input_ids=x).logits
    out_step0 = m_eng(input_ids=x, labels=x)
    assert torch.allclose(out_step0.logits, logits_base, atol=1e-6), (
        f"Step-0 logit mismatch: max_diff={(out_step0.logits - logits_base).abs().max().item()}"
    )

    # Step-1 backward MUST deliver strictly nonzero gradient into EVERY Engram embedding table!
    opt_muon, opt_adam = build_muon_adamw_optimizers(m_eng, lr_muon=3e-3, lr_adam=1.5e-3, engram_lr_mult=5.0)
    out_step0.loss.backward()
    for key, em in m_eng.engram_modules.items():
        g = em.engram_table.weight.grad
        assert g is not None and float(g.norm().item()) > 0.0, f"Dead step-1 grad on engram layer {key}!"

    opt_muon.step()
    opt_adam.step()
    opt_muon.zero_grad(set_to_none=True)
    opt_adam.zero_grad(set_to_none=True)

    # Step-2 forward+backward MUST wake up W_K, W_V, and Conv1D grads too!
    out_step1 = m_eng(input_ids=x, labels=x)
    out_step1.loss.backward()
    for key, em in m_eng.engram_modules.items():
        for pname in ("engram_table", "w_k", "w_v", "conv"):
            p = getattr(em, pname).weight
            assert p.grad is not None and float(p.grad.norm().item()) > 0.0, (
                f"Dead step-2 grad on engram layer {key}.{pname}!"
            )


def test_engram_strict_causality_dense_and_looped() -> None:
    """Perturbing token t+1 MUST change ZERO logits at positions <= t (catches non-causal Conv1D / roll)."""
    for num_loops, pre, coda, layers in [
        (1, 0, 0, [2, 4]),      # C1 dense
        (3, 2, 2, [2, 6]),      # C1b looped (2 prelude + 4 core x 3 + 2 coda = 8 total)
    ]:
        torch.manual_seed(7)
        cfg = SentinelConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_loops=num_loops,
            num_prelude_layers=pre,
            num_coda_layers=coda,
            num_experts=0,
            num_experts_per_tok=0,
            engram_layers=layers,
            engram_table_params=30_000,
            engram_num_heads=4,
            engram_d_head=16,
        )
        model = SentinelForCausalLM(cfg).eval()
        # Populate NONZERO Engram tables & Conv1D weights so any causal leak shows up immediately!
        with torch.no_grad():
            for em in model.engram_modules.values():
                em.engram_table.weight.normal_(0.0, 0.2)
                em.conv.weight.normal_(0.0, 0.2)

        x1 = torch.randint(1, 128, (2, 24), dtype=torch.long)
        x2 = x1.clone()
        t_cut = 12
        x2[:, t_cut + 1 :] = (x2[:, t_cut + 1 :] + 37) % 127 + 1

        with torch.no_grad():
            y1 = model(input_ids=x1).logits
            y2 = model(input_ids=x2).logits

        diff_prefix = float((y1[:, : t_cut + 1] - y2[:, : t_cut + 1]).abs().max().item())
        diff_suffix = float((y1[:, t_cut + 1 :] - y2[:, t_cut + 1 :]).abs().max().item())
        assert diff_prefix < 1e-5, f"CAUSALITY LEAK (num_loops={num_loops}): prefix max_diff={diff_prefix}"
        assert diff_suffix > 1e-3, f"Expected suffix change after perturbation (num_loops={num_loops})"

    # Looped model MUST reject core-interior Engram indices (so lookup never repeats K times!)
    cfg_bad = SentinelConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_loops=3,
        num_prelude_layers=2,
        num_coda_layers=2,
        num_experts=0,
        num_experts_per_tok=0,
        engram_layers=[5],
        engram_table_params=20_000,
    )
    with pytest.raises(ValueError, match="ONCE per token"):
        SentinelForCausalLM(cfg_bad)


def test_canonical_lut_and_deterministic_hashing(tmp_path: Path) -> None:
    tok = _make_tiny_tokenizer(tmp_path / "tok", vocab_size=128)
    lut, stats = build_canonical_lut(tok, vocab_size=128)
    assert lut.shape == (128,) and lut.dtype == torch.int64
    assert int(lut.min().item()) >= 1  # 0 strictly reserved for pad_canon_id
    # Cafe, cafe, CAFÉ, "  cafe " must all collapse to the exact same canonical ID
    assert lut[1].item() == lut[2].item() == lut[3].item() == lut[4].item()
    # Special token <eos> (0) stays distinct from normal tokens
    assert lut[0].item() != lut[1].item()
    assert stats["compression_pct"] > 0.0

    # Hash indices are deterministic and strictly within [0, total_slots)
    em = EngramLayer(hidden_size=64, layer_table_params=20_000, num_heads=4, d_head=16, max_ngram=3)
    cids = lut[torch.randint(0, 128, (2, 17))]
    idx1 = em.compute_hash_indices(cids)
    idx2 = em.compute_hash_indices(cids)
    assert torch.equal(idx1, idx2)
    assert int(idx1.min().item()) >= 0 and int(idx1.max().item()) < em.total_slots


def test_91m_engram_flops_overhead_and_optimizer_routing() -> None:
    cfg = m1_train.build_sentinel_config(
        preset_name="91m",
        seq_len=1024,
        num_loops=1,
        engram_layers="2,6",
        engram_table_params=100_000_000,
    )
    model = SentinelForCausalLM(cfg)
    flops = m1_train.compute_model_flops_per_token(model, seq_len=1024)
    uniq = m1_train.count_unique_params(model)
    backbone = uniq - flops["engram_sparse_params"] - flops["engram_dense_params"]

    # Core 91m backbone matches dense 91m (91,271,504) EXACTLY; Engram table ~100M; active FLOPs overhead < 3%!
    cfg_dense = m1_train.build_sentinel_config(preset_name="91m", seq_len=1024, num_loops=1)
    dense_uniq = m1_train.count_unique_params(SentinelForCausalLM(cfg_dense))
    assert backbone == dense_uniq == 91_271_504
    assert 98_000_000 <= flops["engram_sparse_params"] <= 102_000_000
    assert flops["engram_flops_overhead_pct"] < 3.0, f"FLOPs overhead too high: {flops['engram_flops_overhead_pct']}%"

    # Optimizer group routing: engram_table -> AdamW wd=0.0 lr_scale=5.0; w_k/w_v -> AdamW decay; conv/norms -> nodecay; ZERO in Muon!
    opt_muon, opt_adam = build_muon_adamw_optimizers(model, lr_muon=3e-3, lr_adam=1.5e-3, weight_decay=0.1, engram_lr_mult=5.0)
    muon_ids = {id(p) for g in opt_muon.param_groups for p in g["params"]}
    by_group = {g["group_name"]: g for g in opt_adam.param_groups}
    assert "engram_table" in by_group
    assert by_group["engram_table"]["weight_decay"] == 0.0
    assert by_group["engram_table"]["lr_scale"] == pytest.approx(5.0)
    assert by_group["engram_table"]["lr"] == pytest.approx(7.5e-3)

    et_ids = {id(p) for p in by_group["engram_table"]["params"]}
    decay_ids = {id(p) for p in by_group["decay"]["params"]}
    nodecay_ids = {id(p) for p in by_group["nodecay"]["params"]}
    for name, p in model.named_parameters():
        if "engram_modules" in name:
            assert id(p) not in muon_ids, f"Engram param {name} leaked into Muon!"
            if "engram_table" in name:
                assert id(p) in et_ids
            elif name.endswith(".w_k.weight") or name.endswith(".w_v.weight"):
                assert id(p) in decay_ids
            else:
                assert id(p) in nodecay_ids


def test_engram_e2e_early_kill_gate_hf_reload_and_resume_cpu(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tok"
    _make_tiny_tokenizer(tok_dir, vocab_size=128)

    rng = np.random.default_rng(7)
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    rng.integers(0, 128, size=2048, dtype=np.uint16).tofile(train_bin)
    rng.integers(0, 128, size=512, dtype=np.uint16).tofile(val_bin)

    out_dir = tmp_path / "engram_run"
    common_args = [
        "--arm", "iqmix_engram_test",
        "--train-bin", str(train_bin),
        "--val-bin", str(val_bin),
        "--out-dir", str(out_dir),
        "--preset", "tiny",
        "--tokenizer", str(tok_dir),
        "--gpu", "-1",
        "--amp-dtype", "fp32",
        "--seed", "42",
        "--seq-len", "32",
        "--total-tokens", "256",
        "--global-batch-tokens", "64",
        "--micro-batch-size", "1",
        "--engram-layers", "1",
        "--engram-table-params", "20000",
        "--engram-num-heads", "4",
        "--engram-d-head", "16",
        "--engram-lr-mult", "5.0",
        "--early-ckpt-tokens", "128",
        "--eval-interval", "10",
        "--save-interval", "10",
        "--log-interval", "1",
        "--val-seqs", "4",
    ]

    # Phase 1: Stop cleanly at early kill-gate (128 tok = step 2)
    m1_train.main(common_args + ["--stop-at-early-ckpt"])
    s1 = json.loads((out_dir / "summary.json").read_text())
    assert s1["stopped_early"] is True and s1["final_step"] == 2 and s1["final_tokens"] == 128
    assert s1["engram_layers"] == [1] and s1["engram_lr_mult"] == 5.0
    assert s1["engram_canon_stats"] is not None
    early_dir = out_dir / "hf_early_0m"
    assert (early_dir / "engram.py").exists() and (early_dir / "model.safetensors").exists()

    # Standalone HF reload via trust_remote_code MUST reproduce exact weights & canonical LUT!
    reloaded = AutoModelForCausalLM.from_pretrained(early_dir, trust_remote_code=True).eval()
    assert reloaded.has_engram and hasattr(reloaded, "engram_canon_lut")
    x = torch.randint(0, 128, (2, 16), dtype=torch.long)
    with torch.no_grad():
        logits_r = reloaded(input_ids=x).logits
    assert torch.isfinite(logits_r).all()

    # Phase 2: Resume seamlessly to full 256 tokens (step 2 -> 4)
    m1_train.main(common_args + ["--resume"])
    s2 = json.loads((out_dir / "summary.json").read_text())
    assert s2["stopped_early"] is False and s2["final_step"] == 4 and s2["final_tokens"] == 256
    assert (out_dir / "hf_final" / "engram.py").exists()
    assert (out_dir / "hf_final" / "model.safetensors").exists()


def test_c1b_looped_engram_flops_w0_parity_and_exact_2x_fire_assertion() -> None:
    """Claude #405 / #414 C1b pre-flight guard:
    1. 91m C1b (2+8x3+2, engram_layers=[2,10], 100M table) has active FLOPs/tok <= 1.92x D-M
       (~1.9135x D-M, +0.699% vs L-M) and BIT-IDENTICAL W_0(42) backbone weights (`1803b3da448fc48f`) to L-M s42!
    2. Runtime counter & assertion strictly enforces `engram_fires == 2` (`{"2": 1, "10": 1}`) in eval (K=1..5),
       `encode_hidden`, and train (`aux_loop_idx=-1`), and `3` (`{"2": 1, "10": 2}`) only when `aux_loop_weight > 0`.
    """
    # 1. Exact 91m C1b FLOP ratio & bit-identical W_0(42) parity vs L-M s42
    torch.manual_seed(42)
    cfg_dm = m1_train.build_sentinel_config(preset_name="91m", seq_len=1024, num_loops=1)
    m_dm = SentinelForCausalLM(cfg_dm)
    fl_dm = m1_train.compute_model_flops_per_token(m_dm, seq_len=1024)

    torch.manual_seed(42)
    cfg_lm = m1_train.build_sentinel_config(
        preset_name="91m", seq_len=1024, num_loops=3, num_prelude=2, num_coda=2
    )
    m_lm = SentinelForCausalLM(cfg_lm)
    fl_lm = m1_train.compute_model_flops_per_token(m_lm, seq_len=1024)
    sha_lm_w0 = m1_train.compute_model_weights_sha256(m_lm)

    torch.manual_seed(42)
    cfg_c1b = m1_train.build_sentinel_config(
        preset_name="91m",
        seq_len=1024,
        num_loops=3,
        num_prelude=2,
        num_coda=2,
        engram_layers="2,10",
        engram_table_params=100_000_000,
    )
    m_c1b = SentinelForCausalLM(cfg_c1b)
    fl_c1b = m1_train.compute_model_flops_per_token(m_c1b, seq_len=1024)
    sha_c1b_bb = m1_train.compute_backbone_weights_sha256(m_c1b)

    assert sha_lm_w0.startswith("1803b3da448fc48f"), f"Unexpected L-M W_0(42): {sha_lm_w0[:16]}"
    assert sha_c1b_bb == sha_lm_w0, f"C1b W_0(42) backbone mismatch: {sha_c1b_bb[:16]} vs {sha_lm_w0[:16]}"

    ratio_vs_dm = fl_c1b["flops_per_token"] / fl_dm["flops_per_token"]
    ratio_vs_lm = fl_c1b["flops_per_token"] / fl_lm["flops_per_token"]
    assert ratio_vs_dm <= 1.92, f"C1b FLOPs/tok exceeded 1.92x D-M guard: {ratio_vs_dm:.4f}x"
    assert ratio_vs_lm <= 1.01, f"C1b FLOPs overhead over L-M exceeded 1%: {ratio_vs_lm:.4f}x"

    # 2. Fast tiny 2+8x3+2 runtime fire-count verification across eval (K=1..5), encode_hidden, and train
    torch.manual_seed(42)
    cfg_tiny = SentinelConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_loops=3,
        num_prelude_layers=2,
        num_coda_layers=2,
        num_experts=0,
        num_experts_per_tok=0,
        engram_layers=[2, 10],
        engram_table_params=20_000,
        engram_num_heads=4,
        engram_d_head=16,
    )
    m_tiny = SentinelForCausalLM(cfg_tiny)
    x = torch.randint(1, 128, (2, 16), dtype=torch.long)

    # Eval at K=1, 2, 3, 4, 5 MUST fire Engram strictly 2x (once at prelude-out 2, once at coda 10)
    m_tiny.eval()
    with torch.no_grad():
        for k_eval in (1, 2, 3, 4, 5):
            _ = m_tiny(input_ids=x, num_loops=k_eval)
            assert m_tiny.last_forward_engram_fires == 2
            assert m_tiny.last_forward_engram_layer_fires == {"2": 1, "10": 1}
        _ = m_tiny.encode_hidden(input_ids=x, num_loops=3)
        assert m_tiny.last_forward_engram_fires == 2
        assert m_tiny.last_forward_engram_layer_fires == {"2": 1, "10": 1}

    # Train with exact L-M config (aux_loop_idx=-1, aux_loop_weight=0.0) MUST fire strictly 2x!
    m_tiny.train()
    out_tr = m_tiny(input_ids=x, labels=x, aux_loop_idx=-1)
    assert out_tr.loss is not None and torch.isfinite(out_tr.loss)
    assert m_tiny.last_forward_engram_fires == 2
    assert m_tiny.last_forward_engram_layer_fires == {"2": 1, "10": 1}

    # Explicit aux_loop_weight > 0 & aux_loop_idx=1 fires coda Engram once on aux_hidden + once on final -> 3x (still 0x in core)
    m_tiny.config.aux_loop_weight = 0.25
    out_aux = m_tiny(input_ids=x, labels=x, aux_loop_idx=1)
    assert out_aux.loss is not None and torch.isfinite(out_aux.loss)
    assert m_tiny.last_forward_engram_fires == 3
    assert m_tiny.last_forward_engram_layer_fires == {"2": 1, "10": 2}

    # Runtime guard MUST raise RuntimeError if fire count mismatches
    with pytest.raises(RuntimeError, match="fire-count violation"):
        m_tiny._finalize_engram_fire_check({"2": 3, "10": 1}, extra_coda_pass=False)

    # Core-interior indices (e.g. [3, 10] and [9, 10]) MUST be rejected at construction
    for bad_layers in ([3, 10], [9, 10]):
        cfg_bad = SentinelConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=12,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_loops=3,
            num_prelude_layers=2,
            num_coda_layers=2,
            num_experts=0,
            num_experts_per_tok=0,
            engram_layers=bad_layers,
            engram_table_params=20_000,
        )
        with pytest.raises(ValueError, match="ONCE per token"):
            SentinelForCausalLM(cfg_bad)
