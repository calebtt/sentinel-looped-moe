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
    import json
    import math
    import numpy as np
    import pytest
    import torch.nn.functional as F
    from scripts.eval_m1_screen import CORE9_KEYS, compute_core9_avg
    from scripts.train_m1_screen import (
        build_sequence_order,
        compute_holdout_bytes,
        eval_holdout_bpb,
        get_decay_start_step,
        load_batch_from_memmap,
        resolve_physical_gpu_id,
        truncate_metrics_after_step,
        validate_resume_meta,
        wsd_lr_scale,
    )

    total = 1000
    assert wsd_lr_scale(0, total, warmup_frac=0.03, decay_frac=0.15) == pytest.approx(1.0 / 30.0)
    assert wsd_lr_scale(29, total, warmup_frac=0.03, decay_frac=0.15) == 1.0
    decay_start = get_decay_start_step(total, warmup_frac=0.03, decay_frac=0.15)
    assert decay_start == 850
    assert wsd_lr_scale(decay_start, total, warmup_frac=0.03, decay_frac=0.15) == 1.0
    assert wsd_lr_scale(925, total, warmup_frac=0.03, decay_frac=0.15) == pytest.approx(0.5)
    assert wsd_lr_scale(total - 1, total, warmup_frac=0.03, decay_frac=0.15) == pytest.approx(1.0 / 150.0)

    # Deterministic permutation + exact row content verification
    bin_path = tmp_path / "toy.bin"
    arr = np.arange(512, dtype=np.uint16) % 200
    arr.tofile(bin_path)
    mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
    order_a = build_sequence_order(16, seed=42)
    order_b = build_sequence_order(16, seed=42)
    order_c = build_sequence_order(16, seed=99)
    assert np.array_equal(order_a, order_b)
    assert not np.array_equal(order_a, order_c)

    batch = load_batch_from_memmap(mm, order_a, start_seq=2, batch_seqs=2, seq_len=32)
    assert batch.shape == (2, 32) and batch.dtype == torch.int64
    for r in range(2):
        expected = arr[int(order_a[2 + r]) * 32 : (int(order_a[2 + r]) + 1) * 32]
        assert np.array_equal(batch[r].numpy(), expected)

    # compute_holdout_bytes counts decoded non-special target bytes over seq[1:]
    class _MockTok:
        def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
            return "".join("ab" for t in ids if not (skip_special_tokens and t == 0))

    n_bytes = compute_holdout_bytes(mm, _MockTok(), val_seqs=2, seq_len=16)
    expected_non_zero = sum(int(x != 0) for x in mm[1:16]) + sum(int(x != 0) for x in mm[17:32])
    assert n_bytes == 2 * expected_non_zero

    # eval_holdout_bpb matches exact non-chunked fp32 cross-entropy AND exact loss->BPB conversion
    cfg = _tiny_cfg(num_loops=1, num_experts=0, num_prelude_layers=0, num_coda_layers=0, num_hidden_layers=2)
    torch.manual_seed(123)
    dense = SentinelForCausalLM(cfg).eval()
    assert not dense.is_looped
    opt_m, _ = build_muon_adamw_optimizers(dense, muon_use_bf16=False)
    assert all(g["use_bf16"] is False for g in opt_m.param_groups)
    val_loss, val_bpb = eval_holdout_bpb(
        dense, mm, val_seqs=4, seq_len=32, val_total_bytes=400, device=torch.device("cpu"), eval_mbs=2
    )
    x_ref = torch.from_numpy(np.asarray(mm[: 4 * 32], dtype=np.int64).reshape(4, 32))
    with torch.no_grad():
        logits_ref = dense(input_ids=x_ref).logits
        ref_loss = float(F.cross_entropy(logits_ref[:, :-1, :].reshape(-1, cfg.vocab_size), x_ref[:, 1:].reshape(-1)))
    assert val_loss == pytest.approx(ref_loss, abs=1e-5)
    assert val_bpb == pytest.approx((ref_loss * (4 * 31) / 400.0) / math.log(2.0), abs=1e-5)

    # Strict resume metadata validation rejects mismatches and missing keys
    good_meta = {
        "arm": "a", "preset": "91m", "tokenizer": "tok-v1", "seq_len": 1024, "total_steps": 100,
        "decay_start_step": 85, "warmup_frac": 0.03, "decay_frac": 0.15, "global_batch_tokens": 131072,
        "grad_accum": 8, "seed": 42, "lr_muon": 3e-3, "lr_adam": 1.5e-3, "weight_decay": 0.1,
        "grad_clip": 1.0, "amp_dtype": "fp16", "allow_tf32": False, "muon_ns_dtype": "ieee_fp32",
        "compiled": False, "train_bin_size_bytes": 4096, "train_bin_n_seqs": 2,
        "train_bin_sha256": "deadbeef" * 8, "val_bin_sha256": "cafebabe" * 8, "val_seqs": 4,
    }
    validate_resume_meta(good_meta, dict(good_meta))
    for bad_k, bad_v in [
        ("total_steps", 200),
        ("seed", 99),
        ("amp_dtype", "bf16"),
        ("grad_clip", 0.5),
        ("tokenizer", "tok-v2"),
        ("compiled", True),
        ("val_bin_sha256", "1111" * 16),
        ("val_seqs", 8),
        ("train_bin_n_seqs", 3),
        ("train_bin_sha256", "0000" * 16),
    ]:
        bad_meta = dict(good_meta, **{bad_k: bad_v})
        with pytest.raises(ValueError, match=bad_k):
            validate_resume_meta(bad_meta, good_meta)
    missing_key_meta = dict(good_meta)
    missing_key_meta.pop("compiled")
    with pytest.raises(ValueError, match="compiled"):
        validate_resume_meta(missing_key_meta, good_meta)

    # Fresh output directory guard refuses to interleave existing runs (with or without --resume)
    from scripts.train_m1_screen import check_fresh_out_dir
    used_dir = tmp_path / "existing_run"
    used_dir.mkdir()
    (used_dir / "metrics.jsonl").write_text('{"step": 1}\n')
    with pytest.raises(FileExistsError):
        check_fresh_out_dir(used_dir, resume_requested=False)
    with pytest.raises(FileExistsError, match="no ckpt_latest.pt"):
        check_fresh_out_dir(used_dir, resume_requested=True)

    # Physical GPU mapping under CUDA_VISIBLE_DEVICES (including out-of-range rejection)
    assert resolve_physical_gpu_id(0, "1,0") == "1"
    assert resolve_physical_gpu_id(1, "1,0") == "0"
    assert resolve_physical_gpu_id(1, "") == "1"
    with pytest.raises(ValueError, match="out of range"):
        resolve_physical_gpu_id(2, "1,0")

    # Metrics log truncation prevents duplicate rows on resume
    mpath = tmp_path / "metrics.jsonl"
    mpath.write_text("\n".join(json.dumps({"step": s}) for s in [1, 2, 3, 4]) + "\n")
    truncate_metrics_after_step(mpath, 2)
    assert [json.loads(ln)["step"] for ln in mpath.read_text().splitlines()] == [1, 2]

    # Core-9 average requires all 9 tasks & extract_metric respects fallback order
    from scripts.eval_m1_screen import _eval_config_sig, build_lmeval_env, extract_metric, lmeval_cache_key
    full_m = {k: 50.0 for k in CORE9_KEYS}
    assert compute_core9_avg(full_m) == (50.0, 9)
    partial_m = dict(full_m, mmlu=None)
    assert compute_core9_avg(partial_m) == (None, 8)
    assert extract_metric({"acc_norm,none": 0.42, "acc,none": 0.35}, ("acc_norm,none", "acc,none")) == 42.0
    assert extract_metric({"acc,none": 0.35}, ("acc_norm,none", "acc,none")) == 35.0
    assert extract_metric({}, ("acc_norm,none", "acc,none")) is None

    # Eval cache key invalidates on weight OR tokenizer file edits; TF32 disabled in child env
    ckpt_a = tmp_path / "ckpt_a"
    ckpt_a.mkdir()
    (ckpt_a / "model.safetensors").write_bytes(b"weights_v1")
    (ckpt_a / "config.json").write_text('{"a": 1}')
    (ckpt_a / "merges.txt").write_text("a b\n")
    hold_p = tmp_path / "hold.bin"
    hold_p.write_bytes(b"12345678")
    sig1 = _eval_config_sig(ckpt_a, hold_p, 4, 16, "arc_easy,piqa", 16)
    key1 = lmeval_cache_key(sig1)
    assert "lm_eval_version" in sig1 and sig1["seed"] == 1234
    (ckpt_a / "model.safetensors").write_bytes(b"weights_v2")
    sig2 = _eval_config_sig(ckpt_a, hold_p, 4, 16, "arc_easy,piqa", 16)
    assert sig1["ckpt_digest"] != sig2["ckpt_digest"]
    assert lmeval_cache_key(sig2) != key1
    (ckpt_a / "merges.txt").write_text("a b\nc d\n")
    sig3 = _eval_config_sig(ckpt_a, hold_p, 4, 16, "arc_easy,piqa", 16)
    assert sig2["ckpt_digest"] != sig3["ckpt_digest"]
    assert lmeval_cache_key(sig3) != lmeval_cache_key(sig2)
    with pytest.raises(FileNotFoundError):
        _eval_config_sig(ckpt_a, tmp_path / "missing.bin", 4, 16, "arc_easy", 16)
    child_env = build_lmeval_env(0, {"CUDA_VISIBLE_DEVICES": "1,0"})
    assert child_env["NVIDIA_TF32_OVERRIDE"] == "0"
    assert child_env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert child_env["CUDA_VISIBLE_DEVICES"] == "1"
    cpu_env = build_lmeval_env(-1, {"CUDA_VISIBLE_DEVICES": "0,1"})
    assert cpu_env["CUDA_VISIBLE_DEVICES"] == ""
    assert cpu_env["NVIDIA_TF32_OVERRIDE"] == "0"

    from scripts.eval_m1_screen import _lookup_task_res, build_lmeval_cmd, format_markdown, validate_arm_name
    with pytest.raises(ValueError, match="commas"):
        build_lmeval_cmd(tmp_path / "a,b", "arc_easy", 8, 1234, False, tmp_path / "out")
    assert _lookup_task_res({"results": {"mmlu": {"acc,none": 0.5}}, "groups": {"mmlu": {"acc,none": 0.2}}}, "mmlu") == {
        "acc,none": 0.5
    }
    assert _lookup_task_res({"results": {}, "groups": {"mmlu": {"acc,none": 0.2}}}, "mmlu") == {"acc,none": 0.2}
    with pytest.raises(ValueError, match="Invalid arm name"):
        validate_arm_name("../escape")
    md_out = format_markdown([{"arm": "a", "holdout_bpb": 1.23456, "metrics": {**full_m, "avg_core9": 50.0}}])
    assert "| a | 1.23456 |" in md_out and "| 50.00 |" in md_out


def test_m1_main_cpu_kill_resume_and_legacy_muon(tmp_path, monkeypatch):
    """End-to-end CPU test of train_m1_screen.main() kill-resume parity, dirty-dir guard, and legacy MuonNS5."""
    import json
    import numpy as np
    import pytest
    import scripts.train_m1_screen as tms

    class _DummyTok:
        eos_token_id = 0

        def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
            return " ".join(str(i) for i in ids if not (skip_special_tokens and i == 0))

        def save_pretrained(self, out_dir):
            (tmp_path / "_unused").parent.mkdir(parents=True, exist_ok=True)
            (tms.Path(out_dir) / "tokenizer_config.json").write_text('{"eos_token_id": 0}')

    monkeypatch.setattr(tms.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _DummyTok()))

    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    np.random.default_rng(7).integers(1, 200, size=2048, dtype=np.uint16).tofile(train_bin)
    np.random.default_rng(8).integers(1, 200, size=512, dtype=np.uint16).tofile(val_bin)

    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    try:
        base_args = [
            "--arm", "tiny_test", "--train-bin", str(train_bin), "--val-bin", str(val_bin),
            "--preset", "tiny", "--gpu", "-1", "--amp-dtype", "fp32", "--seed", "42",
            "--seq-len", "16", "--global-batch-tokens", "64", "--micro-batch-size", "2",
            "--total-tokens", "256", "--warmup-frac", "0.25", "--decay-frac", "0.25",
            "--eval-interval", "2", "--val-seqs", "4", "--save-interval", "2", "--log-interval", "1",
            "--max-temp", "0",
        ]
        # 1. Uninterrupted 4-step run
        out_full = tmp_path / "full"
        tms.main(base_args + ["--out-dir", str(out_full)])
        assert (out_full / "hf_pre_decay/model.safetensors").exists()
        assert (out_full / "hf_final/model.safetensors").exists()

        # 2. Simulate kill right after step 2 checkpoint save + extra uncheckpointed metrics line
        out_res = tmp_path / "resumed"
        tms.main(base_args + ["--out-dir", str(out_res)])
        ck = torch.load(out_res / "ckpt_latest.pt", map_location="cpu", weights_only=False)
        assert ck["step"] == 4
        # Build a clean step-2 checkpoint by stopping after step 2 via monkeypatch on atomic_torch_save
        out_kill = tmp_path / "killed"
        orig_save = tms.atomic_torch_save

        def _stop_after_step2(payload, path):
            orig_save(payload, path)
            if payload["step"] == 2:
                raise RuntimeError("simulated kill at step 2")

        monkeypatch.setattr(tms, "atomic_torch_save", _stop_after_step2)
        with pytest.raises(RuntimeError, match="simulated kill at step 2"):
            tms.main(base_args + ["--out-dir", str(out_kill)])
        monkeypatch.setattr(tms, "atomic_torch_save", orig_save)

        # Append a fake step-3 metrics row that must be truncated on resume
        with open(out_kill / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"step": 3, "train_loss": 999.0}) + "\n")

        # Resume to step 4 and verify bit-exact weight & optimizer parity with uninterrupted run + no duplicate step-3 row
        tms.main(base_args + ["--out-dir", str(out_kill), "--resume"])
        m_full = SentinelForCausalLM.from_pretrained(out_full / "hf_final")
        m_kill = SentinelForCausalLM.from_pretrained(out_kill / "hf_final")
        sd_full, sd_kill = m_full.state_dict(), m_kill.state_dict()
        assert set(sd_full.keys()) == set(sd_kill.keys())
        for k in sd_full:
            assert torch.equal(sd_full[k], sd_kill[k]), f"Resume weight mismatch on {k}"
        ck_full = torch.load(out_full / "ckpt_latest.pt", map_location="cpu", weights_only=False)
        ck_kill = torch.load(out_kill / "ckpt_latest.pt", map_location="cpu", weights_only=False)
        assert all(g.get("use_bf16") is False for g in ck_kill["opt_muon_state"]["param_groups"])
        for opt_key in ("opt_muon_state", "opt_adam_state"):
            assert set(ck_full[opt_key]["state"].keys()) == set(ck_kill[opt_key]["state"].keys())
            for pid, st1 in ck_full[opt_key]["state"].items():
                st2 = ck_kill[opt_key]["state"][pid]
                for sk, sv in st1.items():
                    if torch.is_tensor(sv):
                        assert torch.equal(sv, st2[sk]), f"Optimizer {opt_key}[{pid}][{sk}] mismatch"

        # Verify AutoModelForCausalLM remote-code load path preserves tied weights and matches holdout loss
        from transformers import AutoModelForCausalLM
        m_auto = AutoModelForCausalLM.from_pretrained(out_full / "hf_final", trust_remote_code=True).to(dtype=torch.float32)
        assert m_auto.lm_head.weight.data_ptr() == m_auto.embed_tokens.weight.data_ptr()
        val_mm = np.memmap(val_bin, dtype=np.uint16, mode="r")
        l_ref, _ = tms.eval_holdout_bpb(m_full, val_mm, 4, 16, 100, torch.device("cpu"))
        l_auto, _ = tms.eval_holdout_bpb(m_auto, val_mm, 4, 16, 100, torch.device("cpu"))
        assert abs(l_ref - l_auto) < 1e-6

        step_rows = [json.loads(ln) for ln in (out_kill / "metrics.jsonl").read_text().splitlines() if "train_loss" in ln]
        assert [r["step"] for r in step_rows] == [1, 2, 3, 4]
        assert all(r["train_loss"] != 999.0 for r in step_rows)

        # No-op resume after completion succeeds cleanly
        tms.main(base_args + ["--out-dir", str(out_kill), "--resume"])

        # --amp-dtype fp16 on CPU must fail loudly rather than silently downgrading
        with pytest.raises(RuntimeError, match="requires CUDA"):
            tms.main(
                [a if a != "fp32" else "fp16" for a in base_args]
                + ["--out-dir", str(tmp_path / "bad_cpu_fp16")]
            )

        # --resume in a dirty dir without ckpt_latest.pt raises FileExistsError
        dirty_dir = tmp_path / "dirty_no_ckpt"
        dirty_dir.mkdir()
        (dirty_dir / "metrics.jsonl").write_text('{"step": 1}\n')
        with pytest.raises(FileExistsError, match="no ckpt_latest.pt"):
            tms.main(base_args + ["--out-dir", str(dirty_dir), "--resume"])
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn

    # Verify eval_single_ckpt end-to-end with mocked lm_eval subprocess: argv, groups fallback, cache hit, --force
    import scripts.eval_m1_screen as ems
    calls: list[tuple[list[str], dict[str, str]]] = []

    def _fake_subproc(cmd, env=None, check=True):
        calls.append((cmd, dict(env or {})))
        out_idx = cmd.index("--output_path") + 1
        out_p = tms.Path(cmd[out_idx])
        out_p.mkdir(parents=True, exist_ok=True)
        payload = {
            "results": {
                "arc_easy": {"acc_norm,none": 0.50},
                "arc_challenge": {"acc_norm,none": 0.30},
                "hellaswag": {"acc_norm,none": 0.40},
                "piqa": {"acc_norm,none": 0.60},
                "winogrande": {"acc,none": 0.55},
                "openbookqa": {"acc_norm,none": 0.35},
                "sciq": {"acc_norm,none": 0.70},
                "boolq": {"acc,none": 0.65},
                "lambada_openai": {"acc,none": 0.25},
            },
            "groups": {"mmlu": {"acc,none": 0.45}},
        }
        (out_p / "results.json").write_text(json.dumps(payload))

    monkeypatch.setattr(ems.subprocess, "run", _fake_subproc)
    monkeypatch.setattr(ems.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _DummyTok()))
    eval_out = tmp_path / "eval_out"
    prev_m, prev_c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    r1 = ems.eval_single_ckpt(
        "tiny", out_full / "hf_final", eval_out, gpu_idx=-1, holdout_bin=val_bin,
        holdout_seqs=4, seq_len=16, tasks=ems.DEFAULT_TASKS, batch_size=8, force=False,
    )
    # eval_single_ckpt must not leak global TF32 flag mutations
    assert torch.backends.cuda.matmul.allow_tf32 == prev_m
    assert torch.backends.cudnn.allow_tf32 == prev_c
    assert r1["holdout_loss"] > 0.0 and r1["holdout_bpb"] > 0.0
    assert len(calls) == 1
    cmd0, env0 = calls[0]
    assert "allow_tf32 = False" in cmd0[2] and "runpy.run_module" in cmd0[2]
    assert "dtype=float32" in cmd0[cmd0.index("--model_args") + 1]
    assert env0["NVIDIA_TF32_OVERRIDE"] == "0"
    assert r1["metrics"]["mmlu"] == 45.0
    assert r1["metrics"]["avg_core9"] == 50.0
    # Second call with identical config hits cache (no new subprocess call)
    ems.eval_single_ckpt(
        "tiny", out_full / "hf_final", eval_out, gpu_idx=-1, holdout_bin=val_bin,
        holdout_seqs=4, seq_len=16, tasks=ems.DEFAULT_TASKS, batch_size=8, force=False,
    )
    assert len(calls) == 1
    # force=True bypasses cache
    ems.eval_single_ckpt(
        "tiny", out_full / "hf_final", eval_out, gpu_idx=-1, holdout_bin=val_bin,
        holdout_seqs=4, seq_len=16, tasks=ems.DEFAULT_TASKS, batch_size=8, force=True,
    )
    assert len(calls) == 2
    # Missing core-9 metric raises RuntimeError AND cleans up stale lm_out so retry runs subprocess again
    missing_calls = 0

    def _fake_subproc_missing(cmd, env=None, check=True):
        nonlocal missing_calls
        missing_calls += 1
        out_p = tms.Path(cmd[cmd.index("--output_path") + 1])
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "results_bad.json").write_text(json.dumps({"results": {"arc_easy": {"acc_norm,none": 0.5}}}))

    monkeypatch.setattr(ems.subprocess, "run", _fake_subproc_missing)
    with pytest.raises(RuntimeError, match="missing metrics"):
        ems.eval_single_ckpt(
            "tiny_bad", out_full / "hf_final", eval_out, gpu_idx=-1, holdout_bin=None,
            holdout_seqs=4, seq_len=16, tasks=ems.DEFAULT_TASKS, batch_size=8, force=False,
        )
    # Second call without --force must re-run subprocess rather than reusing the broken cache dir
    with pytest.raises(RuntimeError, match="missing metrics"):
        ems.eval_single_ckpt(
            "tiny_bad", out_full / "hf_final", eval_out, gpu_idx=-1, holdout_bin=None,
            holdout_seqs=4, seq_len=16, tasks=ems.DEFAULT_TASKS, batch_size=8, force=False,
        )
    assert missing_calls == 2

    # Verify MuonNS5 backward compatibility when legacy checkpoint param_group lacks `use_bf16`
    cfg = _tiny_cfg(num_loops=1, num_experts=0, num_prelude_layers=0, num_coda_layers=0, num_hidden_layers=2)
    m_leg = SentinelForCausalLM(cfg)
    opt_m_leg, _ = build_muon_adamw_optimizers(m_leg)
    before_w = opt_m_leg.param_groups[0]["params"][0].detach().clone()
    sd = opt_m_leg.state_dict()
    for g in sd["param_groups"]:
        g.pop("use_bf16", None)
    opt_m_leg.load_state_dict(sd)
    assert opt_m_leg.param_groups[0].get("use_bf16") is None
    x_leg = torch.randint(0, cfg.vocab_size, (2, 16))
    m_leg(input_ids=x_leg, labels=x_leg).loss.backward()
    opt_m_leg.step()
    assert not torch.equal(opt_m_leg.param_groups[0]["params"][0].detach(), before_w)


def test_m1_cuda_fp16_scaler_overflow_and_recovery():
    """Verify atomic dual-opt GradScaler skips BOTH optimizers (weights & moments) on inf grad and recovers next step."""
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for fp16 GradScaler overflow test")
    from scripts.train_m1_screen import step_optimizers

    cfg = _tiny_cfg(num_loops=1, num_experts=0, num_prelude_layers=0, num_coda_layers=0, num_hidden_layers=2)
    m_ov = SentinelForCausalLM(cfg).cuda()
    opt_m_ov, opt_a_ov = build_muon_adamw_optimizers(m_ov, lr_muon=1e-2, lr_adam=1e-2, muon_use_bf16=False)
    sc = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=True)
    x_ov = torch.randint(0, cfg.vocab_size, (2, 16), device="cuda")

    # Warmup 1 clean step so Muon momentum_buffer and Adam exp_avg are populated before overflow test
    opt_m_ov.zero_grad(set_to_none=True)
    opt_a_ov.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        loss0 = m_ov(input_ids=x_ov, labels=x_ov, chunked_loss=True).loss
    sc.scale(loss0).backward()
    stepped0, _ = step_optimizers(m_ov, opt_m_ov, opt_a_ov, sc, 1.0, float(loss0.item()))
    assert stepped0

    before = {k: v.detach().clone() for k, v in m_ov.state_dict().items()}
    muon_p0 = opt_m_ov.param_groups[0]["params"][0]
    before_muon_mom = opt_m_ov.state[muon_p0]["momentum_buffer"].detach().clone()
    before_adam_exp = opt_a_ov.state[m_ov.embed_tokens.weight]["exp_avg"].detach().clone()

    # Step 1: inject inf ONLY into a Muon 2D weight grad -> BOTH optimizers must skip (weights + moments) & scale halves
    opt_m_ov.zero_grad(set_to_none=True)
    opt_a_ov.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        loss1 = m_ov(input_ids=x_ov, labels=x_ov, chunked_loss=True).loss
    sc.scale(loss1).backward()
    muon_p0.grad.fill_(float("inf"))
    stepped1, gn1 = step_optimizers(m_ov, opt_m_ov, opt_a_ov, sc, 1.0, float(loss1.item()))
    assert not stepped1 and gn1 is None
    assert sc.get_scale() == 512.0
    for k, v in m_ov.state_dict().items():
        assert torch.equal(v, before[k]), f"Parameter {k} mutated despite overflow!"
    assert torch.equal(opt_m_ov.state[muon_p0]["momentum_buffer"], before_muon_mom)
    assert torch.equal(opt_a_ov.state[m_ov.embed_tokens.weight]["exp_avg"], before_adam_exp)

    # Step 2: clean backward -> GradScaler unscales cleanly and BOTH Muon & AdamW weights update!
    opt_m_ov.zero_grad(set_to_none=True)
    opt_a_ov.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        loss2 = m_ov(input_ids=x_ov, labels=x_ov, chunked_loss=True).loss
    sc.scale(loss2).backward()
    stepped2, gn2 = step_optimizers(m_ov, opt_m_ov, opt_a_ov, sc, 1.0, float(loss2.item()))
    assert stepped2 and gn2 is not None
    assert not torch.equal(muon_p0.detach(), before[next(
        k for k, v in m_ov.named_parameters() if v is muon_p0
    )])
    assert not torch.equal(m_ov.embed_tokens.weight.detach(), before["embed_tokens.weight"])


def test_m2_91m_looped_param_parity_and_flops():
    """Verify 91m looped (2+8x3+2) matches dense 91m unique params within <0.01% and logs exact FLOPs/tok."""
    import pytest
    from scripts.train_m1_screen import (
        build_sentinel_config,
        compute_model_flops_per_token,
        count_unique_params,
        parse_config_overrides,
    )

    cfg_dense = build_sentinel_config("91m", seq_len=1024, num_loops=1)
    cfg_looped = build_sentinel_config("91m", seq_len=1024, num_loops=3, num_prelude=2, num_coda=2)
    cfg_looped_default = build_sentinel_config("91m", seq_len=1024, num_loops=3)
    assert cfg_dense.loop_clamp_idx == 3  # M1 (6102a32) SentinelConfig default parity
    assert cfg_looped_default.num_prelude_layers == 2
    assert cfg_looped_default.num_coda_layers == 2
    assert cfg_looped_default.max_loops == 8
    assert cfg_looped_default.loop_clamp_idx == 2  # num_loops - 1 for fixed K=3
    assert cfg_looped.loop_clamp_idx == 2

    m_dense = SentinelForCausalLM(cfg_dense)
    m_looped = SentinelForCausalLM(cfg_looped)
    assert not m_dense.is_looped
    assert m_looped.is_looped
    assert len(m_looped.prelude) == 2 and len(m_looped.core) == 8 and len(m_looped.coda) == 2
    assert sum(isinstance(mod, SentinelMoE) for mod in m_looped.modules()) == 0

    n_dense = count_unique_params(m_dense)
    n_looped = count_unique_params(m_looped)
    # Exact extra params: loop_emb (8*640) + inject_norm (640) + inject_logits (8) = 5,768
    assert n_looped - n_dense == (cfg_looped.max_loops * cfg_looped.hidden_size + cfg_looped.hidden_size + cfg_looped.max_loops)
    rel_diff = abs(n_looped - n_dense) / float(n_dense)
    assert rel_diff < 1e-4, f"Unique param parity exceeded 0.01%: {rel_diff:.6%}"

    fl_dense = compute_model_flops_per_token(m_dense, seq_len=1024)
    fl_looped = compute_model_flops_per_token(m_looped, seq_len=1024)
    assert fl_dense["effective_layers"] == 12
    assert fl_looped["effective_layers"] == 28
    assert fl_dense["effective_params"] > 90_000_000  # includes tied lm_head matmul
    assert 1.85 < (fl_looped["flops_per_token_matmul"] / fl_dense["flops_per_token_matmul"]) < 1.90
    assert 1.85 < (fl_looped["flops_per_token"] / fl_dense["flops_per_token"]) < 1.95

    # Invalid loop configs, dense nonzero splits, MoE overrides, and unknown config override keys fail loudly
    with pytest.raises(ValueError, match="num_loops"):
        build_sentinel_config("91m", seq_len=1024, num_loops=0)
    with pytest.raises(ValueError, match="max_loops"):
        build_sentinel_config("91m", seq_len=1024, num_loops=9, max_loops=8)
    with pytest.raises(ValueError, match="prelude>=1"):
        build_sentinel_config("91m", seq_len=1024, num_loops=3, num_prelude=0, num_coda=2)
    with pytest.raises(ValueError, match="Dense num_loops=1"):
        build_sentinel_config("91m", seq_len=1024, num_loops=1, num_prelude=2, num_coda=0)
    with pytest.raises(ValueError, match="Dense num_loops=1"):
        build_sentinel_config("91m", seq_len=1024, num_loops=1, num_prelude=0, num_coda=2)
    with pytest.raises(ValueError, match="num_experts=0"):
        build_sentinel_config("91m", seq_len=1024, num_loops=3, config_overrides={"num_experts": 8})
    with pytest.raises(ValueError, match="loop_clamp_idx"):
        build_sentinel_config("91m", seq_len=1024, num_loops=3, max_loops=8, loop_clamp_idx=8)
    with pytest.raises(ValueError, match="Unknown SentinelConfig key"):
        parse_config_overrides('{"not_a_real_key": 123}')


def test_m2_loop_clamp_default_blocks_untrained_slots_at_k5():
    """Verify default loop_clamp_idx=num_loops-1 (=2 for K=3) prevents K=4/5 sweeps from reading untrained slots >=3."""
    from scripts.train_m1_screen import build_sentinel_config

    torch.manual_seed(1234)
    cfg = build_sentinel_config(
        "tiny",
        seq_len=32,
        vocab_size=256,
        num_loops=3,
        num_prelude=1,
        num_coda=1,
        config_overrides={"num_hidden_layers": 4},
    )
    assert cfg.loop_clamp_idx == 2
    model = SentinelForCausalLM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 16))

    with torch.no_grad():
        logits_k4 = model(x, num_loops=4).logits.clone()
        logits_k5_before = model(x, num_loops=5).logits.clone()
        # Perturb all untrained loop slots (>= 3) aggressively
        model.loop_emb.weight[3:].add_(10.0)
        model.inject_logits[3:].add_(10.0)
        for blk in list(model.prelude) + list(model.core) + list(model.coda):
            if hasattr(blk.attn, "v_res_logits"):
                blk.attn.v_res_logits[3:].add_(10.0)
        logits_k5_after = model(x, num_loops=5).logits.clone()

    assert torch.equal(logits_k5_before, logits_k5_after), "K=5 read untrained loop slots >= 3!"
    assert not torch.allclose(logits_k4, logits_k5_before), "K=4 and K=5 should remain distinct depths"


def test_m2_looped_muon_adamw_param_routing():
    """Verify every looped parameter routes strictly to AdamW (loop_emb, inject_logits, inject_norm) vs Muon (2D hidden)."""
    from scripts.train_m1_screen import build_sentinel_config

    cfg = build_sentinel_config(
        "tiny",
        seq_len=64,
        num_loops=3,
        num_prelude=1,
        num_coda=1,
        max_loops=8,
        loop_clamp_idx=3,
        config_overrides={"num_hidden_layers": 4},
    )
    model = SentinelForCausalLM(cfg)
    opt_muon, opt_adam = build_muon_adamw_optimizers(model, muon_use_bf16=False)

    muon_ids = {id(p) for g in opt_muon.param_groups for p in g["params"]}
    adam_decay_ids = {id(p) for g in opt_adam.param_groups if g["group_name"] == "decay" for p in g["params"]}
    adam_nodecay_ids = {id(p) for g in opt_adam.param_groups if g["group_name"] == "nodecay" for p in g["params"]}

    # Disjoint partition covering every unique trainable parameter
    assert muon_ids.isdisjoint(adam_decay_ids)
    assert muon_ids.isdisjoint(adam_nodecay_ids)
    assert adam_decay_ids.isdisjoint(adam_nodecay_ids)

    all_assigned = muon_ids | adam_decay_ids | adam_nodecay_ids
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        assert id(p) in all_assigned, f"Parameter {name} missing from both optimizers"

        if any(k in name for k in ("loop_emb", "inject_logits", "inject_norm", "v_res_logits", "head_gate")):
            assert id(p) in adam_nodecay_ids, f"Looped/gate param {name} must route to AdamW nodecay"
            assert id(p) not in muon_ids, f"Looped/gate param {name} must NEVER route to Muon"
        elif "embed_tokens" in name or "lm_head" in name:
            assert id(p) in adam_decay_ids, f"Embedding param {name} must route to AdamW decay"
            assert id(p) not in muon_ids
        elif p.ndim == 2:
            assert id(p) in muon_ids, f"2D hidden matrix {name} ({tuple(p.shape)}) must route to Muon"
        else:
            assert id(p) in adam_nodecay_ids, f"1D/norm param {name} must route to AdamW nodecay"
            assert id(p) not in muon_ids

    # Explicit spot checks on the 3 dedicated looped parameters
    assert id(model.loop_emb.weight) in adam_nodecay_ids
    assert id(model.inject_logits) in adam_nodecay_ids
    assert id(model.inject_norm.weight) in adam_nodecay_ids


def test_m2_looped_cpu_train_save_resume_and_meta_validation(tmp_path, monkeypatch):
    """End-to-end CPU looped (K=3) forward+backward+Muon step+save/resume parity and strict loop resume validation."""
    import json
    import numpy as np
    import pytest
    import scripts.train_m1_screen as tms

    class _DummyTok:
        eos_token_id = 0

        def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
            return " ".join(str(i) for i in ids if not (skip_special_tokens and i == 0))

        def save_pretrained(self, out_dir):
            (tms.Path(out_dir) / "tokenizer_config.json").write_text('{"eos_token_id": 0}')

    monkeypatch.setattr(tms.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _DummyTok()))

    for k in ("num_loops", "num_prelude_layers", "num_coda_layers", "max_loops", "loop_clamp_idx", "override_config_json"):
        assert k in tms.RESUME_CONFIG_KEYS
        assert k in tms.RESUME_STRICT_KEYS

    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    np.random.default_rng(17).integers(1, 200, size=2048, dtype=np.uint16).tofile(train_bin)
    np.random.default_rng(18).integers(1, 200, size=512, dtype=np.uint16).tofile(val_bin)

    base_args = [
        "--arm", "tiny_looped", "--train-bin", str(train_bin), "--val-bin", str(val_bin),
        "--preset", "tiny", "--num-loops", "3", "--num-prelude", "1", "--num-coda", "1",
        "--max-loops", "8",
        "--override-config-json", '{"num_hidden_layers": 4}',
        "--gpu", "-1", "--amp-dtype", "fp32", "--seed", "42",
        "--seq-len", "16", "--global-batch-tokens", "64", "--micro-batch-size", "2",
        "--total-tokens", "256", "--warmup-frac", "0.25", "--decay-frac", "0.25",
        "--eval-interval", "2", "--val-seqs", "4", "--save-interval", "2", "--log-interval", "1",
        "--max-temp", "0",
    ]
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    try:
        out_full = tmp_path / "loop_full"
        tms.main(base_args + ["--out-dir", str(out_full)])
        train_meta = json.loads((out_full / "train_meta.json").read_text())
        summary = json.loads((out_full / "summary.json").read_text())
        for doc in (train_meta, summary):
            assert doc["num_loops"] == 3
            assert doc["num_prelude_layers"] == 1
            assert doc["num_core_layers"] == 2
            assert doc["num_coda_layers"] == 1
            assert doc["loop_clamp_idx"] == 2
            assert doc["effective_layers"] == 8  # 1 + 2*3 + 1
            assert doc["unique_params"] == doc["params_total"] > 0
            assert doc["flops_per_token"] == doc["flops_per_token_matmul"] + doc["flops_per_token_attn"]
            assert len(doc["init_weight_sha256"]) == 64

        # Simulated kill at step 2 + resume to step 4 -> bit-exact weights & optimizer states
        out_kill = tmp_path / "loop_kill"
        orig_save = tms.atomic_torch_save

        def _stop_step2(payload, path):
            orig_save(payload, path)
            if payload["step"] == 2:
                raise RuntimeError("simulated looped kill at step 2")

        monkeypatch.setattr(tms, "atomic_torch_save", _stop_step2)
        with pytest.raises(RuntimeError, match="simulated looped kill at step 2"):
            tms.main(base_args + ["--out-dir", str(out_kill)])
        monkeypatch.setattr(tms, "atomic_torch_save", orig_save)

        # Resume with ONLY --num-loops changed (preserving --loop-clamp-idx=2 explicitly) must be rejected
        bad_loops_args = list(base_args)
        bad_loops_args[bad_loops_args.index("--num-loops") + 1] = "2"
        with pytest.raises(ValueError, match="num_loops"):
            tms.main(bad_loops_args + ["--loop-clamp-idx", "2", "--out-dir", str(out_kill), "--resume"])
        # Resume with ONLY --loop-clamp-idx changed must also be rejected
        with pytest.raises(ValueError, match="loop_clamp_idx"):
            tms.main(base_args + ["--loop-clamp-idx", "3", "--out-dir", str(out_kill), "--resume"])

        # Resume with matching args succeeds with bit-exact parity
        tms.main(base_args + ["--out-dir", str(out_kill), "--resume"])
        m_full = SentinelForCausalLM.from_pretrained(out_full / "hf_final")
        m_kill = SentinelForCausalLM.from_pretrained(out_kill / "hf_final")
        assert m_full.is_looped and m_kill.is_looped
        sd_full, sd_kill = m_full.state_dict(), m_kill.state_dict()
        assert set(sd_full.keys()) == set(sd_kill.keys())
        for k in sd_full:
            assert torch.equal(sd_full[k], sd_kill[k]), f"Looped resume weight mismatch on {k}"

        # Unit validation of every loop key + missing init_weight_sha256 on new ckpt + legacy M1 resume
        tms.validate_resume_meta(train_meta, dict(train_meta))
        for bad_k, bad_v in [
            ("num_loops", 1),
            ("num_prelude_layers", 2),
            ("num_coda_layers", 2),
            ("max_loops", 6),
            ("loop_clamp_idx", 3),
            ("override_config_json", None),
            ("init_weight_sha256", "0" * 64),
        ]:
            with pytest.raises(ValueError, match=bad_k):
                tms.validate_resume_meta(dict(train_meta, **{bad_k: bad_v}), train_meta)
        # New checkpoint (has num_loops) with deleted init_weight_sha256 must fail resume strictly
        no_sha_new = dict(train_meta)
        no_sha_new.pop("init_weight_sha256")
        with pytest.raises(ValueError, match="init_weight_sha256"):
            tms.validate_resume_meta(no_sha_new, train_meta)
        # Legacy M1 checkpoint (missing loop keys & init_weight_sha256) cannot be resumed as num_loops=3...
        legacy_meta = {k: v for k, v in train_meta.items() if k not in tms.LEGACY_RESUME_DEFAULTS and k != "init_weight_sha256"}
        with pytest.raises(ValueError, match="num_loops"):
            tms.validate_resume_meta(legacy_meta, train_meta)
        # ...but DOES resume cleanly when requested with M1 dense defaults (LEGACY_RESUME_DEFAULTS)
        dense_expected = dict(legacy_meta, **tms.LEGACY_RESUME_DEFAULTS, init_weight_sha256="a" * 64)
        tms.validate_resume_meta(legacy_meta, dense_expected)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def test_m2_eval_loop_sweep_k1_to_k5(tmp_path, monkeypatch):
    """Verify test-time K=1..5 holdout BPB sweep and optional lm-eval sweep on a looped checkpoint."""
    import json
    import numpy as np
    import pytest
    import scripts.eval_m1_screen as ems
    import scripts.train_m1_screen as tms

    class _DummyTok:
        eos_token_id = 0

        def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
            return " ".join(str(i) for i in ids if not (skip_special_tokens and i == 0))

        def save_pretrained(self, out_dir):
            (tms.Path(out_dir) / "tokenizer_config.json").write_text('{"eos_token_id": 0}')

    monkeypatch.setattr(ems.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _DummyTok()))

    torch.manual_seed(99)
    cfg = tms.build_sentinel_config(
        "tiny",
        seq_len=32,
        vocab_size=256,
        num_loops=3,
        num_prelude=1,
        num_coda=1,
        max_loops=8,
        config_overrides={"num_hidden_layers": 4},
    )
    assert cfg.loop_clamp_idx == 2
    model = SentinelForCausalLM(cfg)
    ckpt_dir = tmp_path / "hf_looped"
    tms.export_hf_checkpoint(model, _DummyTok(), ckpt_dir)

    hold_bin = tmp_path / "holdout.bin"
    np.random.default_rng(21).integers(1, 200, size=256, dtype=np.uint16).tofile(hold_bin)

    # 1. Holdout-only K=1..5 sweep
    eval_out = tmp_path / "eval_sweep"
    res = ems.eval_single_ckpt(
        name="looped_k3",
        ckpt_dir=ckpt_dir,
        out_dir=eval_out,
        gpu_idx=-1,
        holdout_bin=hold_bin,
        holdout_seqs=4,
        seq_len=32,
        tasks="",
        batch_size=8,
        force=False,
        loop_sweep=[1, 2, 3, 4, 5],
    )
    assert res["trained_num_loops"] == 3
    assert res["loop_clamp_idx"] == 2
    assert set(res["loop_sweep"].keys()) == {"1", "2", "3", "4", "5"}
    losses = [res["loop_sweep"][str(k)]["holdout_loss"] for k in range(1, 6)]
    bpbs = [res["loop_sweep"][str(k)]["holdout_bpb"] for k in range(1, 6)]
    assert all(x > 0.0 for x in losses) and all(x > 0.0 for x in bpbs)
    assert len(set(losses)) == 5, f"Expected 5 distinct holdout losses across K=1..5, got {losses}"
    assert res["holdout_loss"] == res["loop_sweep"]["3"]["holdout_loss"]
    assert res["holdout_bpb"] == res["loop_sweep"]["3"]["holdout_bpb"]
    saved = json.loads((eval_out / "looped_k3" / "m1_eval_summary.json").read_text())
    assert saved == res
    md = ems.format_markdown([res])
    assert "### Loop Sweep (Holdout BPB)" in md
    assert "| Arm | Trained K | Clamp Idx | K=1 | K=2 | K=3 | K=4 | K=5 |" in md
    assert "| looped_k3 | 3 | 2 |" in md

    # 2. lm-eval sweep across K=[1, 3, 5] with mocked subprocess verifies distinct cache keys & bootstrap K overrides
    calls: list[list[str]] = []

    def _fake_subproc(cmd, env=None, check=True):
        calls.append(cmd)
        out_p = tms.Path(cmd[cmd.index("--output_path") + 1])
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "results.json").write_text(json.dumps({"results": {"arc_easy": {"acc_norm,none": 0.42}}}))

    monkeypatch.setattr(ems.subprocess, "run", _fake_subproc)
    res_lm = ems.eval_single_ckpt(
        name="looped_k3_lm",
        ckpt_dir=ckpt_dir,
        out_dir=eval_out,
        gpu_idx=-1,
        holdout_bin=hold_bin,
        holdout_seqs=4,
        seq_len=32,
        tasks="arc_easy",
        batch_size=8,
        force=False,
        loop_sweep=[1, 3, 5],
        sweep_lmeval=True,
    )
    assert len(calls) == 3
    bootstraps = [c[2] for c in calls]
    assert all("allow_tf32 = False" in b for b in bootstraps)
    assert any("m.config.num_loops = 1" in b for b in bootstraps)
    assert any("m.config.num_loops = 3" in b for b in bootstraps)
    assert any("m.config.num_loops = 5" in b for b in bootstraps)
    # Compile & execute the generated bootstrap (with mocked runpy.run_module) to verify it patches
    # AutoModelForCausalLM.from_pretrained cleanly without syntax errors and overrides config.num_loops post-load!
    import runpy
    import sys
    from transformers import AutoModelForCausalLM
    orig_auto_fp = AutoModelForCausalLM.from_pretrained
    orig_run_module = runpy.run_module
    orig_argv = list(sys.argv)
    prev_m, prev_c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    loaded_models: list[torch.nn.Module] = []

    def _mock_run_module(mod_name, run_name=None):
        assert mod_name == "lm_eval"
        loaded_models.append(AutoModelForCausalLM.from_pretrained(ckpt_dir, trust_remote_code=True))

    try:
        runpy.run_module = _mock_run_module
        for b in bootstraps:
            compile(b, "<lmeval_bootstrap>", "exec")
        exec(compile(ems._build_lmeval_bootstrap(1), "<lmeval_bootstrap_k1>", "exec"), {})
    finally:
        AutoModelForCausalLM.from_pretrained = orig_auto_fp
        runpy.run_module = orig_run_module
        sys.argv = orig_argv
        torch.backends.cuda.matmul.allow_tf32 = prev_m
        torch.backends.cudnn.allow_tf32 = prev_c
    assert len(loaded_models) == 1
    assert loaded_models[0].is_looped and loaded_models[0].config.num_loops == 1
    out_paths = [c[c.index("--output_path") + 1] for c in calls]
    assert len(set(out_paths)) == 3
    assert res_lm["metrics"]["arc_e"] == 42.0
    assert all(res_lm["loop_sweep"][str(k)]["metrics"]["arc_e"] == 42.0 for k in (1, 3, 5))

    # Cache hit on repeat call makes zero new subprocess calls
    ems.eval_single_ckpt(
        name="looped_k3_lm",
        ckpt_dir=ckpt_dir,
        out_dir=eval_out,
        gpu_idx=-1,
        holdout_bin=hold_bin,
        holdout_seqs=4,
        seq_len=32,
        tasks="arc_easy",
        batch_size=8,
        force=False,
        loop_sweep=[1, 3, 5],
        sweep_lmeval=True,
    )
    assert len(calls) == 3

    # Reject K > max_loops and reject K > 1 on a non-looped checkpoint
    with pytest.raises(ValueError, match="max_loops"):
        ems.eval_single_ckpt(
            name="looped_bad_k", ckpt_dir=ckpt_dir, out_dir=eval_out, gpu_idx=-1,
            holdout_bin=hold_bin, holdout_seqs=4, seq_len=32, tasks="", batch_size=8,
            loop_sweep=[1, 9],
        )
    dense_cfg = tms.build_sentinel_config("tiny", seq_len=32, vocab_size=256, num_loops=1)
    dense_dir = tmp_path / "hf_dense"
    tms.export_hf_checkpoint(SentinelForCausalLM(dense_cfg), _DummyTok(), dense_dir)
    with pytest.raises(ValueError, match="non-looped"):
        ems.eval_single_ckpt(
            name="dense_bad_sweep", ckpt_dir=dense_dir, out_dir=eval_out, gpu_idx=-1,
            holdout_bin=hold_bin, holdout_seqs=4, seq_len=32, tasks="", batch_size=8,
            loop_sweep=[1, 2],
        )


def test_m2_init_weight_sha256_m1_bit_identical_determinism(tmp_path, monkeypatch):
    """Verify --num-loops 1 produces exact bit-identical init_weight_sha256 as M1 main (6102a32) for the same seed."""
    import json
    import numpy as np
    import scripts.train_m1_screen as tms

    # Reference M1 main (6102a32) exact SentinelConfig instantiation for tiny & 91m
    for preset_name, seq_len in (("tiny", 16), ("91m", 1024)):
        preset = tms.PRESETS[preset_name]
        torch.manual_seed(42)
        cfg_m1_ref = SentinelConfig(
            vocab_size=50304,
            hidden_size=preset["hidden_size"],
            intermediate_size=preset["intermediate_size"],
            num_hidden_layers=preset["num_hidden_layers"],
            num_attention_heads=preset["num_attention_heads"],
            num_key_value_heads=preset["num_key_value_heads"],
            max_position_embeddings=seq_len,
            tie_word_embeddings=True,
            num_loops=1,
            num_prelude_layers=0,
            num_coda_layers=0,
            num_experts=0,
            num_experts_per_tok=0,
            bos_token_id=0,
            eos_token_id=0,
            pad_token_id=0,
        )
        m_ref = SentinelForCausalLM(cfg_m1_ref)
        ref_sha = tms.compute_model_weights_sha256(m_ref)

        torch.manual_seed(42)
        cfg_new = tms.build_sentinel_config(preset_name, seq_len=seq_len, eos_token_id=0, num_loops=1)
        m_new = SentinelForCausalLM(cfg_new)
        new_sha = tms.compute_model_weights_sha256(m_new)
        assert new_sha == ref_sha, f"init_weight_sha256 drifted for {preset_name} num_loops=1"
        for k, v in m_ref.state_dict().items():
            assert torch.equal(v, m_new.state_dict()[k]), f"Init weight mismatch on {preset_name}.{k}"

        torch.manual_seed(137)
        m_other = SentinelForCausalLM(tms.build_sentinel_config(preset_name, seq_len=seq_len, eos_token_id=0, num_loops=1))
        assert tms.compute_model_weights_sha256(m_other) != ref_sha

    # End-to-end train_m1_screen.main() logs the exact same init_weight_sha256 in train_meta.json
    class _DummyTok:
        eos_token_id = 0

        def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
            return " ".join(str(i) for i in ids if not (skip_special_tokens and i == 0))

        def save_pretrained(self, out_dir):
            (tms.Path(out_dir) / "tokenizer_config.json").write_text('{"eos_token_id": 0}')

    monkeypatch.setattr(tms.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _DummyTok()))
    train_bin = tmp_path / "train.bin"
    np.random.default_rng(5).integers(1, 200, size=512, dtype=np.uint16).tofile(train_bin)

    torch.manual_seed(42)
    expected_tiny_sha = tms.compute_model_weights_sha256(
        SentinelForCausalLM(tms.build_sentinel_config("tiny", seq_len=16, eos_token_id=0, num_loops=1))
    )
    out_dir = tmp_path / "m1_compat_run"
    prev_m, prev_c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        tms.main([
            "--arm", "m1_compat", "--train-bin", str(train_bin), "--out-dir", str(out_dir),
            "--preset", "tiny", "--num-loops", "1", "--gpu", "-1", "--amp-dtype", "fp32",
            "--seed", "42", "--seq-len", "16", "--global-batch-tokens", "64", "--micro-batch-size", "2",
            "--total-tokens", "64", "--save-interval", "1", "--log-interval", "1", "--max-temp", "0",
        ])
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_m
        torch.backends.cudnn.allow_tf32 = prev_c

    meta = json.loads((out_dir / "train_meta.json").read_text())
    assert meta["init_weight_sha256"] == expected_tiny_sha

    # Direct comparison against the actual git commit 6102a32:scripts/train_m1_screen.py for seed=42 and seed=137
    import subprocess
    repo_root = tms.REPO_ROOT
    chk = subprocess.run(
        ["git", "-C", str(repo_root), "cat-file", "-e", "6102a32:scripts/train_m1_screen.py"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if chk.returncode == 0:
        old_src = subprocess.check_output(
            ["git", "-C", str(repo_root), "show", "6102a32:scripts/train_m1_screen.py"],
            text=True,
        )
        old_ns: dict = {"__file__": str(repo_root / "scripts/train_m1_screen.py"), "__name__": "_m1_6102a32"}
        exec(compile(old_src, "6102a32:scripts/train_m1_screen.py", "exec"), old_ns)
        old_ns["AutoTokenizer"] = type(
            "_OldAutoTok", (), {"from_pretrained": classmethod(lambda cls, *a, **kw: _DummyTok())}
        )
        captured_6102a32_shas: dict[int, str] = {}
        orig_cls = old_ns["SentinelForCausalLM"]

        class _StopAfterInit(RuntimeError):
            pass

        prev_m2, prev_c2 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        try:
            for seed in (42, 137):
                def _make_interceptor(s: int):
                    def _ctor(cfg):
                        m = orig_cls(cfg)
                        captured_6102a32_shas[s] = tms.compute_model_weights_sha256(m)
                        raise _StopAfterInit()
                    return _ctor

                old_ns["SentinelForCausalLM"] = _make_interceptor(seed)
                out_old = tmp_path / f"old_6102a32_s{seed}"
                try:
                    old_ns["main"]([
                        "--arm", f"m1_s{seed}", "--train-bin", str(train_bin), "--out-dir", str(out_old),
                        "--preset", "tiny", "--gpu", "-1", "--amp-dtype", "fp32",
                        "--seed", str(seed), "--seq-len", "16", "--global-batch-tokens", "64", "--micro-batch-size", "2",
                        "--total-tokens", "64", "--max-temp", "0",
                    ])
                except _StopAfterInit:
                    pass
                torch.manual_seed(seed)
                m_new_s = SentinelForCausalLM(tms.build_sentinel_config("tiny", seq_len=16, eos_token_id=0, num_loops=1))
                assert captured_6102a32_shas[seed] == tms.compute_model_weights_sha256(m_new_s)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_m2
            torch.backends.cudnn.allow_tf32 = prev_c2
        assert captured_6102a32_shas[42] != captured_6102a32_shas[137]







