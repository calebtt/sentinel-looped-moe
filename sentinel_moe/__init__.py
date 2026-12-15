"""SentinelLooped-MoE: Recurrent-depth Mixture-of-Experts LMs and Data Curators."""
from .configuration_sentinel import SentinelConfig, SentinelCuratorConfig
from .engram import EngramLayer, build_canonical_lut, build_identity_lut, compute_engram_head_primes
from .modeling_sentinel import (
    SentinelAttention,
    SentinelBlock,
    SentinelCuratorModel,
    SentinelForCausalLM,
    SentinelMLP,
    SentinelMoE,
    strip_latex_preamble,
)
from .muon import MuonNS5, build_muon_adamw_optimizers, zeropower_via_newtonschulz5

__all__ = [
    "SentinelConfig",
    "SentinelCuratorConfig",
    "EngramLayer",
    "build_canonical_lut",
    "build_identity_lut",
    "compute_engram_head_primes",
    "SentinelAttention",
    "SentinelMLP",
    "SentinelMoE",
    "SentinelBlock",
    "SentinelForCausalLM",
    "SentinelCuratorModel",
    "strip_latex_preamble",
    "MuonNS5",
    "build_muon_adamw_optimizers",
    "zeropower_via_newtonschulz5",
]
