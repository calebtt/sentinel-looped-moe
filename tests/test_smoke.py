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






