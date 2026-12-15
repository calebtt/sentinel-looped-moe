"""HuggingFace PretrainedConfig for SentinelLooped-MoE language models and curators."""
from __future__ import annotations

from transformers import PretrainedConfig

DEFAULT_CURATOR_AXES = [
    "reasoning_depth",
    "knowledge_importance",
    "procedural_transfer",
    "signal_density",
    "overall_iq_utility",
]


class SentinelConfig(PretrainedConfig):
    """Configuration for SentinelLooped-MoE causal language models.

    Locked architectural stack:
      - RMSNorm + QK-Norm
      - Value Residual Learning (V-Res) anchored on Layer 0 values
      - Headwise Gated Attention
      - ReLU^2 2-matrix MLPs (dense prelude/coda)
      - Fine-grained Aux-Loss-Free MoE (shared + routed ReLU^2 experts) in core layers
      - Recurrent-depth looping (`num_loops` iterations over core with `inject_norm(h + alpha * x0)`)
      - `aux_loop_weight=0.0` by default (removes intermediate coda/vocab overhead for +53% training speed)
    """

    model_type = "sentinel_moe"

    def __init__(
        self,
        vocab_size: int = 50304,
        hidden_size: int = 512,
        intermediate_size: int = 2560,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 8,
        max_position_embeddings: int = 1024,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        tie_word_embeddings: bool = True,
        use_qk_norm: bool = True,
        use_v_res: bool = True,
        use_headwise_gate: bool = True,
        mlp_act: str = "relu2",
        # Recurrent-depth looping parameters
        num_loops: int = 3,
        num_prelude_layers: int = 2,
        num_coda_layers: int = 2,
        max_loops: int = 8,
        aux_loop_weight: float = 0.0,
        loop_clamp_idx: int | None = 3,
        # Fine-grained Aux-Loss-Free MoE parameters
        num_experts: int = 32,
        num_experts_per_tok: int = 3,
        moe_intermediate_size: int = 640,
        shared_intermediate_size: int = 640,
        moe_bias_lr: float = 1e-3,
        moe_in_prelude_coda: bool = False,
        # DeepSeek Engram O(1) N-gram conditional memory parameters (arXiv:2601.07372)
        engram_layers: list[int] | None = None,
        engram_table_params: int = 100_000_000,
        engram_num_heads: int = 8,
        engram_d_head: int = 32,
        engram_max_ngram: int = 3,
        engram_conv_kernel: int = 4,
        initializer_range: float = 0.02,
        bos_token_id: int = 0,
        eos_token_id: int = 0,
        pad_token_id: int = 0,
        **kwargs,
    ):
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_theta = float(rope_theta)
        self.rms_norm_eps = float(rms_norm_eps)
        self.use_qk_norm = bool(use_qk_norm)
        self.use_v_res = bool(use_v_res)
        self.use_headwise_gate = bool(use_headwise_gate)
        self.mlp_act = str(mlp_act)
        self.num_loops = int(num_loops)
        self.num_prelude_layers = int(num_prelude_layers)
        self.num_coda_layers = int(num_coda_layers)
        self.max_loops = int(max_loops)
        self.aux_loop_weight = float(aux_loop_weight)
        self.loop_clamp_idx = int(loop_clamp_idx) if loop_clamp_idx is not None else None
        self.num_experts = int(num_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.shared_intermediate_size = int(shared_intermediate_size)
        self.moe_bias_lr = float(moe_bias_lr)
        self.moe_in_prelude_coda = bool(moe_in_prelude_coda)
        self.engram_layers = [int(i) for i in engram_layers] if engram_layers else []
        self.engram_table_params = int(engram_table_params)
        self.engram_num_heads = int(engram_num_heads)
        self.engram_d_head = int(engram_d_head)
        self.engram_max_ngram = int(engram_max_ngram)
        self.engram_conv_kernel = int(engram_conv_kernel)
        self.initializer_range = float(initializer_range)
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )
        self.auto_map = {
            "AutoConfig": "configuration_sentinel.SentinelConfig",
            "AutoModelForCausalLM": "modeling_sentinel.SentinelForCausalLM",
        }


class SentinelCuratorConfig(SentinelConfig):
    """Configuration for SentinelLooped-MoE multi-axis C1 data curators."""

    model_type = "sentinel_curator"

    def __init__(
        self,
        curator_axes: list[str] | None = None,
        score_mean: list[float] | None = None,
        score_std: list[float] | None = None,
        max_chars: int = 3200,
        max_len: int = 768,
        head_dropout: float = 0.1,
        **kwargs,
    ):
        # Curators drop lm_head, so never tie output embeddings
        kwargs["tie_word_embeddings"] = False
        super().__init__(**kwargs)
        self.curator_axes = list(curator_axes) if curator_axes is not None else list(DEFAULT_CURATOR_AXES)
        self.num_axes = len(self.curator_axes)
        self.score_mean = [float(x) for x in score_mean] if score_mean is not None else [0.0] * self.num_axes
        self.score_std = [float(x) for x in score_std] if score_std is not None else [1.0] * self.num_axes
        self.max_chars = int(max_chars)
        self.max_len = int(max_len)
        self.head_dropout = float(head_dropout)
        self.auto_map = {
            "AutoConfig": "configuration_sentinel.SentinelCuratorConfig",
            "AutoModel": "modeling_sentinel.SentinelCuratorModel",
        }
