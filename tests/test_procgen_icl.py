"""Offline CPU unit tests for scripts/procgen_icl.py (v1b format neutrality, determinism, balance, scoring)."""
from __future__ import annotations

import json
import re
from collections import Counter

import pytest
import torch

import scripts.procgen_icl as picl
from sentinel_moe.configuration_sentinel import SentinelConfig
from sentinel_moe.modeling_sentinel import SentinelForCausalLM


class _MockBPETokenizer:
    """Fast, offline deterministic mock tokenizer with Pythia-like 2-token 3-letter nonces."""

    def __init__(self) -> None:
        self.vocab_size = 512
        self.eos_token_id = 0
        self._special = {
            "\n": 187,
            " ->": 300,
            " =": 301,
            "[": 302,
            "]": 303,
        }
        self._pat = re.compile(r"\n| ->| =|\[|\]| [a-z]{3}(?![a-z])| [a-z0-9]+|[a-z0-9]+|.")

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for m in self._pat.finditer(text):
            tok = m.group(0)
            if tok in self._special:
                ids.append(self._special[tok])
            elif len(tok) == 4 and tok[0] == " " and tok[1:].isalpha() and tok[1:].islower():
                # 3-letter word with leading space -> deterministic 2 tokens (matches Pythia CVC nonces)
                b1 = 10 + (ord(tok[1]) - ord("a"))
                b2 = 50 + ((ord(tok[2]) - ord("a")) * 7 + (ord(tok[3]) - ord("a"))) % 120
                ids.extend([b1, b2])
            else:
                # Stable single-token hash for letters, digits, punctuation, words
                h = 200 + (sum(ord(ch) * (i + 1) for i, ch in enumerate(tok)) % 95)
                ids.append(h)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(str(i) for i in ids)


def test_procgen_v1b_format_neutrality_determinism_and_balance():
    tok = _MockBPETokenizer()
    suite_v1b = picl.generate_suite(tok, seed=20261212, n_per_subscale=40, variant="v1b")
    checks = picl.verify_suite_invariants(suite_v1b, tok)

    assert suite_v1b["version"] == "procgen_icl_v1b"
    assert list(suite_v1b["subscales"].keys()) == picl.ALL_SUBSCALES

    # Strict v1b format-neutrality guarantees: ZERO \n\n, ->, =, [, ] anywhere in prompts or choices
    fmt = checks["format_token_audit"]
    assert fmt["blank_line_tokens"] == 0
    assert fmt["blank_line_str"] == 0
    assert fmt["arrow_str"] == 0
    assert fmt["eq_str"] == 0
    assert fmt["bracket_str"] == 0
    assert fmt["arrow_tok"] == 0
    assert fmt["eq_tok"] == 0

    for name, items in suite_v1b["subscales"].items():
        assert len(items) == 40
        golds = Counter(it["gold"] for it in items)
        assert set(golds.keys()) == {0, 1, 2, 3}
        assert checks[name]["chi2_gold"] < 16.27
        for it in items:
            for ch in it["choices"]:
                full = it["prompt"] + ch
                assert "\n\n" not in full, f"v1b {name} contained '\\n\\n'"
                assert "->" not in full, f"v1b {name} contained '->'"
                assert "=" not in full, f"v1b {name} contained '='"
                assert "[" not in full and "]" not in full, f"v1b {name} contained brackets"

    # Determinism across repeated calls & sensitivity to seed
    suite_repeat = picl.generate_suite(tok, seed=20261212, n_per_subscale=40, variant="v1b")
    assert suite_repeat["suite_sha256"] == suite_v1b["suite_sha256"]
    suite_other_seed = picl.generate_suite(tok, seed=137, n_per_subscale=40, variant="v1b")
    assert suite_other_seed["suite_sha256"] != suite_v1b["suite_sha256"]


def test_procgen_v1_vs_v1b_item_parity():
    tok = _MockBPETokenizer()
    s_v1 = picl.generate_suite(tok, seed=20261212, n_per_subscale=20, variant="v1")
    s_v1b = picl.generate_suite(tok, seed=20261212, n_per_subscale=20, variant="v1b")
    c_v1 = picl.verify_suite_invariants(s_v1, tok)
    c_v1b = picl.verify_suite_invariants(s_v1b, tok)

    # v1 intentionally contains symbolic formatting whereas v1b strips all of it
    assert c_v1["format_token_audit"]["blank_line_str"] > 0
    assert c_v1["format_token_audit"]["arrow_str"] > 0
    assert c_v1["format_token_audit"]["eq_str"] > 0
    assert c_v1["format_token_audit"]["bracket_str"] > 0
    assert c_v1b["format_token_audit"]["blank_line_str"] == 0
    assert c_v1b["format_token_audit"]["arrow_str"] == 0
    assert c_v1b["format_token_audit"]["eq_str"] == 0
    assert c_v1b["format_token_audit"]["bracket_str"] == 0

    # Exact item-for-item gold index, choice values (modulo brackets), and metadata parity
    for name in picl.ALL_SUBSCALES:
        for it1, it1b in zip(s_v1["subscales"][name], s_v1b["subscales"][name]):
            assert it1["gold"] == it1b["gold"]
            assert it1["meta"] == it1b["meta"]
            norm1 = [c.replace("[", "").replace("]", "") for c in it1["choices"]]
            assert norm1 == it1b["choices"]


def test_procgen_fp32_scoring_and_loop_override_cpu(tmp_path, monkeypatch):
    tok = _MockBPETokenizer()
    suite = picl.generate_suite(tok, seed=20261212, n_per_subscale=8, variant="v1b")

    torch.manual_seed(7)
    cfg = SentinelConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=512,
        tie_word_embeddings=True,
        num_loops=3,
        num_prelude_layers=1,
        num_coda_layers=1,
        max_loops=6,
        loop_clamp_idx=2,
        num_experts=0,
        num_experts_per_tok=0,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
    )
    model = SentinelForCausalLM(cfg).eval()

    res_k1 = picl.eval_procgen_on_model(model, suite, torch.device("cpu"), max_batch_tokens=2048, num_loops=1)
    assert model.config.num_loops == 3, "eval_procgen_on_model must restore config.num_loops"
    res_k3 = picl.eval_procgen_on_model(model, suite, torch.device("cpu"), max_batch_tokens=2048, num_loops=3)
    assert model.config.num_loops == 3

    assert res_k1["eval_num_loops"] == 1
    assert res_k3["eval_num_loops"] == 3
    assert set(res_k3["subscales"].keys()) == set(picl.ALL_SUBSCALES)
    assert res_k1["non_math_mean"]["gold_margin"] != res_k3["non_math_mean"]["gold_margin"]

    # CLI --generate-only smoke test with mocked tokenizer
    monkeypatch.setattr(picl.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: tok))
    out_suite = tmp_path / "suite_v1b.json"
    picl.main(["--generate-only", "--variant", "v1b", "--n-per-subscale", "12", "--suite-path", str(out_suite)])
    loaded = json.loads(out_suite.read_text(encoding="utf-8"))
    assert loaded["version"] == "procgen_icl_v1b"
    assert loaded["n_per_subscale"] == 12
    assert len(loaded["subscales"]["kv_lookup"]) == 12

    # Unknown variant rejected
    with pytest.raises(AssertionError, match="Unknown variant"):
        picl.generate_suite(tok, seed=1, n_per_subscale=4, variant="v99")
