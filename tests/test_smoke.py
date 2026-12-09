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
