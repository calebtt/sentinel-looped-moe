"""Smoke tests for SentinelLooped-MoE architecture, curator head, Muon NS-5, and preprocessing."""
from __future__ import annotations

import torch

from sentinel_moe import (
    SentinelConfig,
    SentinelCuratorConfig,
    SentinelCuratorModel,
    SentinelForCausalLM,
    SentinelMoE,
    build_muon_adamw_optimizers,
    strip_latex_preamble,
)


def _tiny_cfg(**overrides) -> SentinelConfig:
    params = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        num_loops=3,
        num_prelude_layers=2,
        num_coda_layers=2,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_intermediate_size=64,
        aux_loop_weight=0.0,
    )
    params.update(overrides)
    return SentinelConfig(**params)


def test_looped_moe_forward_backward_and_bias_update():
    cfg = _tiny_cfg()
    model = SentinelForCausalLM(cfg)
    assert model.is_looped
    assert len(model.prelude) == 2 and len(model.core) == 2 and len(model.coda) == 2
    assert sum(isinstance(m, SentinelMoE) for m in model.modules()) == 2

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    out = model(x, labels=x)
    assert out.logits.shape == (2, 16, cfg.vocab_size)
    assert out.loss is not None and torch.isfinite(out.loss)

    opt_muon, opt_adam = build_muon_adamw_optimizers(model)
    out.loss.backward()
    opt_muon.step()
    opt_adam.step()
    mx, mn = model.update_moe_biases()
    assert mx >= 1.0 and mn <= 1.0

    # Variable test-time K works cleanly
    out_k1 = model(x, num_loops=1)
    out_k4 = model(x, num_loops=4)
    assert out_k1.logits.shape == out_k4.logits.shape
    assert not torch.allclose(out_k1.logits, out_k4.logits)


def test_k1_respects_prelude_coda_moe_boundaries():
    cfg = _tiny_cfg(num_loops=1)
    model = SentinelForCausalLM(cfg)
    assert not model.is_looped
    moe_flags = [isinstance(blk.mlp, SentinelMoE) for blk in model.layers]
    assert moe_flags == [False, False, True, True, False, False]


def test_curator_forward_and_raw_scores():
    cfg = SentinelCuratorConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        num_loops=3,
        num_prelude_layers=2,
        num_coda_layers=2,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_intermediate_size=64,
        score_mean=[2.0, 2.0, 1.5, 3.0, 1.5],
        score_std=[1.5, 1.5, 1.5, 1.5, 1.5],
    )
    curator = SentinelCuratorModel(cfg).eval()
    assert not hasattr(curator.backbone, "lm_head")

    x = torch.randint(0, 256, (2, 12))
    lengths = torch.tensor([10, 8])
    with torch.no_grad():
        z = curator(x, lengths=lengths, num_loops=3)
        raw = curator(x, lengths=lengths, num_loops=1, return_raw_scores=True)
    assert z.shape == (2, 5)
    assert raw.shape == (2, 5)
    assert float(raw.min()) >= 0.0 and float(raw.max()) <= 10.0


def test_strip_latex_preamble():
    doc = "\\documentclass{article}\n\\usepackage{amsmath}\n\\begin{document}\n\\begin{abstract}\nMain theorem.\n\\end{abstract}\n"
    stripped = strip_latex_preamble(doc)
    assert stripped.startswith("\\begin{abstract}")
    assert "\\documentclass" not in stripped
    plain = "Regular math problem: find all primes p."
    assert strip_latex_preamble(plain) == plain


def test_chunked_ce_and_recompute_safe_load():
    # Use num_loops=5 > loop_clamp_idx + 1 (=4) to ensure clamped deeper loops still record load once!
    cfg = _tiny_cfg(num_experts=8, num_experts_per_tok=2, num_loops=5, loop_clamp_idx=3, aux_loop_weight=0.15)
    torch.manual_seed(7)
    m = SentinelForCausalLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    labels = x.clone()
    labels[:, -3:] = -100  # verify ignore_index=-100 normalization matches exactly

    m.zero_grad()
    m.reset_moe_loads()
    l_full = m(x, labels=labels, aux_loop_idx=1, chunked_loss=False).loss
    l_full.backward()
    g_full = m.embed_tokens.weight.grad.detach().clone()
    moes = [mod for mod in m.modules() if isinstance(mod, SentinelMoE)]
    loads_nockpt = [mod.expert_load.clone() for mod in moes]
    per_loop_nockpt = [mod.per_loop_load.clone() for mod in moes]

    m.zero_grad()
    m.reset_moe_loads()
    m.gradient_checkpointing = True
    out_chunk = m(x, labels=labels, aux_loop_idx=1, chunked_loss=True, loss_chunk_tokens=7)
    assert out_chunk.logits is None
    l_chunk = out_chunk.loss
    l_chunk.backward()
    g_chunk = m.embed_tokens.weight.grad.detach().clone()
    loads_ckpt = [mod.expert_load.clone() for mod in moes]
    per_loop_ckpt = [mod.per_loop_load.clone() for mod in moes]

    assert abs(float(l_full.detach() - l_chunk.detach())) < 1e-5
    assert float((g_full - g_chunk).abs().max()) < 1e-5
    for a, b in zip(loads_nockpt, loads_ckpt):
        assert torch.equal(a, b)
    for a, b in zip(per_loop_nockpt, per_loop_ckpt):
        assert torch.equal(a, b)
    # All 5 distinct passes (0..4) must be recorded separately without aliasing on loop_clamp_idx=3!
    diag = m.get_moe_diagnostics()
    assert set(diag["per_loop_min_mean"].keys()) == {0, 1, 2, 3, 4}


def test_muon_skips_empty_experts_and_bias_clamps_centered():
    cfg = _tiny_cfg(num_experts=8, num_experts_per_tok=2)
    torch.manual_seed(11)
    m = SentinelForCausalLM(cfg)
    moe = next(mod for mod in m.modules() if isinstance(mod, SentinelMoE))

    # Default build_muon_adamw_optimizers keeps 2 AdamW groups for checkpoint compatibility
    opt_m_compat, opt_a_compat = build_muon_adamw_optimizers(m)
    assert len(opt_a_compat.param_groups) == 2

    opt_m, opt_a = build_muon_adamw_optimizers(m, lr_muon=1e-2, lr_adam=1e-3, weight_decay=0.1, router_lr_scale=0.3)
    assert len(opt_a.param_groups) == 3
    router_grp = [g for g in opt_a.param_groups if g["group_name"] == "router"][0]
    assert router_grp["lr_scale"] == 0.3 and router_grp["weight_decay"] == 0.0

    # Step 1: route tokens to experts 0..2 first so their momentum_buffer becomes strictly NON-ZERO!
    moe.expert_bias.data[:3] = 5.0
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    opt_m.zero_grad(); opt_a.zero_grad()
    m(x, labels=x, chunked_loss=True).loss.backward()
    opt_m.step(); opt_a.step()
    mom_before = opt_m.state[moe.experts_w_up]["momentum_buffer"].detach().clone()
    assert float(mom_before[:3].abs().max()) > 0.0

    # Step 2: asymmetrically starve experts 0..2 while 3..7 receive tokens
    moe.expert_bias.data[:3] = -5.0
    moe.expert_bias.data[3:] = 0.0
    before_up = moe.experts_w_up.detach().clone()
    before_dn = moe.experts_w_down.detach().clone()
    m.reset_moe_loads()
    opt_m.zero_grad(); opt_a.zero_grad()
    m(x, labels=x, chunked_loss=True).loss.backward()
    assert float(moe.experts_w_up.grad[:3].abs().max()) == 0.0
    assert float(moe.experts_w_down.grad[:3].abs().max()) == 0.0
    opt_m.step(); opt_a.step()

    # Starved experts (0..2) keep bit-for-bit identical weights AND non-zero frozen momentum; active (3..7) updated!
    assert torch.equal(moe.experts_w_up.detach()[:3], before_up[:3])
    assert torch.equal(moe.experts_w_down.detach()[:3], before_dn[:3])
    assert torch.equal(opt_m.state[moe.experts_w_up]["momentum_buffer"].detach()[:3], mom_before[:3])
    assert not torch.equal(moe.experts_w_up.detach()[3:], before_up[3:])

    diag = m.get_moe_diagnostics()
    assert set(diag["per_loop_min_mean"].keys()) == {0, 1, 2}
    assert 0.0 <= diag["bias_flip_frac"] <= 1.0

    # Asymmetric bias clamp + zero-centering keeps max<=1, min>=-1, mean==0, and non-trivial spread!
    m.update_moe_biases(bias_lr_override=0.5, proportional=True, bias_clamp=1.0, zero_center=True)
    assert float(moe.expert_bias.max()) <= 1.0 + 1e-6
    assert float(moe.expert_bias.min()) >= -1.0 - 1e-6
    assert abs(float(moe.expert_bias.mean())) < 1e-4
    assert float(moe.expert_bias.abs().max()) > 0.5


def test_m1_wsd_schedule_and_dense_screen_helpers(tmp_path):
    import numpy as np
    from scripts.train_m1_screen import (
        build_sequence_order,
        eval_holdout_bpb,
        get_decay_start_step,
        load_batch_from_memmap,
        wsd_lr_scale,
    )

    total = 1000
    assert wsd_lr_scale(0, total, warmup_frac=0.03, decay_frac=0.15) == 1.0 / 30.0
    assert wsd_lr_scale(29, total, warmup_frac=0.03, decay_frac=0.15) == 1.0
    decay_start = get_decay_start_step(total, warmup_frac=0.03, decay_frac=0.15)
    assert decay_start == 850
    assert wsd_lr_scale(decay_start - 1, total, warmup_frac=0.03, decay_frac=0.15) == 1.0
    assert wsd_lr_scale(decay_start, total, warmup_frac=0.03, decay_frac=0.15) == 1.0
    assert 0.0 < wsd_lr_scale(total - 1, total, warmup_frac=0.03, decay_frac=0.15) < 0.02

    # Deterministic permutation + exact dense fp32 holdout BPB evaluation on CPU
    bin_path = tmp_path / "toy.bin"
    arr = np.arange(512, dtype=np.uint16) % 200
    arr.tofile(bin_path)
    mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
    order_a = build_sequence_order(16, seed=42)
    order_b = build_sequence_order(16, seed=42)
    order_c = build_sequence_order(16, seed=99)
    assert np.array_equal(order_a, order_b)
    assert not np.array_equal(order_a, order_c)

    batch = load_batch_from_memmap(mm, order_a, start_seq=0, batch_seqs=2, seq_len=32)
    assert batch.shape == (2, 32) and batch.dtype == torch.int64

    cfg = _tiny_cfg(num_loops=1, num_experts=0, num_prelude_layers=0, num_coda_layers=0, num_hidden_layers=2)
    dense = SentinelForCausalLM(cfg)
    assert not dense.is_looped
    opt_m, _ = build_muon_adamw_optimizers(dense, muon_use_bf16=False)
    assert all(g["use_bf16"] is False for g in opt_m.param_groups)
    val_loss, val_bpb = eval_holdout_bpb(dense, mm, val_seqs=4, seq_len=32, val_total_bytes=400, device=torch.device("cpu"))
    assert val_loss > 0.0 and val_bpb > 0.0


