# SentinelLooped-MoE Research & Ablation Log

This document summarizes the controlled experiments that shaped the locked **SentinelLooped-MoE** architecture and **C1 Data Curator** stack, including **negative results** we tested and discarded.

All small-scale ablations were run under matched token/FLOP/parameter budgets using a fixed 4-domain Bits-Per-Byte (BPB) panel (`v4_holdout`, `pile_math`, `pile_code`, `pile_wikipedia`) and zero-leakage multi-seed verification.

---

## 1. Locked Architecture Summary

- **Topology:** `2` dense prelude layers → `N_core` looped MoE layers (`× K`, default `K=3`) → `2` dense coda layers.
- **Per-block components:** `RMSNorm`, `QK-Norm`, Layer-0 Value Residual (`V-Res`) with per-loop learned gates, Headwise Gated Attention, `ReLU²` 2-matrix MLPs.
- **MoE formulation:** `32` routed `ReLU²` experts (`top-3`) + `1` always-active shared `ReLU²` expert, balanced via DeepSeek-V3-style **aux-loss-free dynamic router bias** (`expert_bias`, zero auxiliary loss term).
- **Recurrent-depth injection:** `h = inject_norm(h + sigmoid(alpha_k) * x0) + loop_emb[k]` for `k >= 1`.
- **No auxiliary early-exit loss (`aux_loop_weight = 0.0`):** Removing the intermediate coda+vocab auxiliary pass increases training throughput by **`+53%`** with slightly better BPB (`-0.00143`).
- **Optimizer & Schedule:** Batched 3D **Muon NS-5** (`q/k/v/o`, dense MLPs, 3D expert weights) + **AdamW** (embeddings, routers, norms, gates), trained with a Warmup-Stable-Decay (WSD) schedule.

---

## 2. Controlled Ablation Scorecard (Wins & Killed Bets)

| Experiment | Hypothesis Tested | Result (Macro BPB `Δ` vs Control) | Verdict | Key Takeaway |
|---|---|---:|---|---|
| **222M-A70M Scale-Up** | Looped MoE (`222M` total / `~70M` active) vs Dense Looped (`69.9M`) on `1.5B` curated tokens | `Macro-10`: `1.0910` vs `1.1275` (`-0.0365`); `Deriv-5`: `0.7837` vs `0.8241` | **KEEP** | Strict dominance at matched active FLOPs; `85.2%` of experts self-organized into specialists with zero dead experts (`0.69–1.71×` load). |
| **Phase 2 (Iso-FLOP w/ aux=0.15)** | Does `K=3` (`aux=0.15`) beat `K=1` at equal training FLOPs (`R_flops = 2.10×`)? | `+0.03950` (`K=1` won `4/4` domains) | **FINDING** | With `aux=0.15`, the extra coda+vocab forward/backward pass taxed `K=3` by ~50% FLOPs. |
| **Iter 8A (`aux=0.0` Iso-FLOP)** | Drop `aux_loop_weight=0.15 → 0.0` and re-test `K=3` vs `K=1` at equal FLOPs (`R_flops = 1.39×`) | `aux=0` vs `0.15`: **`-0.00143`** at **`+53%` tok/s**; Pure `K=3` vs `K=1`: **`-0.00005`** (tie; `pile_math -0.02540`) | **KEEP `aux=0.0`** | Dropping the aux loss is a free `+53%` speedup. Pure `K=3` ties `K=1` at equal FLOPs while giving a strong per-parameter capacity win and a `-0.0254` math gain. |
| **Phase 3 (498M Unique `v4-C1`)** | Does `34.4M-A19.2M` scale cleanly on `498M` unique curated tokens (WSD)? | Stable-LR `120M → 360M`: **`-0.07019` BPB**; Final cooled: **`1.29042`** | **KEEP** | Monotonic scaling; `0.93–1.07×` load balance across all 32×4 experts; `K=1 → K=3` loop gain `-0.0564` BPB. |
| **Iter 8C (Seed Noise Floor)** | Multi-seed variance check (`s42` vs `s137`) | Macro `|Δ| = 0.00481` (`v4 +0.0008`, `wiki +0.0007`, `code -0.0037`, `math -0.0170`) | **VALID** | Macro gate noise floor is `≤ 0.005` BPB; note `pile_math` has higher per-seed variance (~`0.017`). |
| **Iter 4 (64×128 MoE)** | Finer MoE granularity (`64×128` top-6 vs `32×256` top-3) | `+0.009` BPB, slower | **KILL** | `32×256` top-3 hit the sweet spot for this width. |
| **Iter 5 (Drop `x0` Injection)** | Remove `inject_norm(h + α x0)` on loops `k ≥ 1` | Degraded stability & BPB | **KILL** | Anchoring each loop to prelude state `x0` is essential for recurrent-depth stability. |
| **Iter 6 (Hashed Bigram Emb)** | Trade half MLP capacity for hashed n-gram table | Worse Macro BPB | **KILL** | Standard token embeddings + full MLP/MoE width won cleanly. |
| **Iter 7 (Factorized `V×128` Emb)** | Rank-128 tied embedding (`128 ↔ 256`) to double core MLP width at exact 0-param delta | `+0.00300` (`math -0.0155`, `wiki +0.0159`, `v4 +0.0105`), `-18%` tok/s | **KILL** | Bottlenecking the tied softmax head choked vocabulary-heavy domains (`wiki`, `v4`). Keep full-rank embeddings. |
| **Iter 8B (Var-`K ~ U{2,3,4}`)** | Does variable-depth training unlock test-time scaling beyond `K=3` at `34M` scale? | Cut `K=6` drift `6.5×` (`+0.0087` vs `+0.0567`), but still peaked at `K=3` | **KILL** | Useful for preventing divergence if extrapolating `K`, but does not improve `K=3` or unlock `K>3` gains at small scale. |

---

## 3. All-Sentinel Multi-Axis `C1` Data Curator

Instead of training a separate encoder (like ModernBERT) to filter pretraining data, we repurposed our pretrained `SentinelLooped-MoE` causal backbones directly as **5-axis document quality scorers** (`reasoning_depth`, `knowledge_importance`, `procedural_transfer`, `signal_density`, `overall_iq_utility` on a `0–10` scale):

- **Design:** Keep causal attention (zero right-pad leakage), drop `lm_head` completely (no 50K-vocab matmul), freeze `expert_bias`, pool `concat[masked_mean, last_nonpad]` → `LayerNorm → MLP(2h → h → 5)`.
- **Zero-leakage protocol:** `11,935` train / `1,326` internal dev (checkpoint selection only) / `1,473` untouched Val + external `Pile-200` and `Blind Human-200`, matched `MAX_CHARS = 3200` across tokenizers.

### Head-to-Head vs `ModernBERT-base (149M)` (`overall_iq_utility`)

| Model (Inference Depth) | Val-1473 `ρ` ↑ | Val MAE ↓ | Pile-200 `ρ` ↑ | Human-200 vs Human `ρ` ↑ | Throughput (RTX 3060 `docs/s`) |
|---|---:|---:|---:|---:|---:|
| `ModernBERT-base (149M)` *(baseline)* | **+0.9041** | 0.3776 | **+0.9133** | +0.5667 | `101.7` (`1.00×`) |
| **`Sentinel-Curator-222M-A70M`** (`K=3`) | **+0.8989** | **0.3721** | +0.9066 | +0.5803 | `63.5` (`0.62×`) |
| **`Sentinel-Curator-222M-A70M`** (`K=1`) | +0.8828 | 0.4096 | +0.8898 | **+0.5942** | `155.5` (`1.53×`) |
| **`Sentinel-Curator-34M-A19M`** (`K=3`) | +0.8762 | 0.4064 | +0.8978 | +0.5783 | `217.1` (`2.13×`) |
| **`Sentinel-Curator-34M-A19M`** (`K=1`) | +0.8528 | 0.4733 | +0.8704 | +0.5694 | **`460.2` (`4.53×`)** |
| *Control: `34M` Random-Init (`K=3`)* | +0.8106 | 0.4700 | +0.8552 | +0.5335 | `218.3` (`2.15×`) |
| *Control: `34M` Random-Init (`K=1`)* | +0.8099 | 0.4777 | +0.8524 | +0.5378 | `466.1` (`4.58×`) |

Two mechanistic observations stand out:
1. **Pretraining lift:** `+0.0656` Val Spearman `ρ` over the identical random-init control.
2. **Pretraining-dependent looping lift:** Looping `K=1 → K=3` improves Val `ρ` by **`+0.0234`** on the pretrained `34M` model vs **`+0.0007`** on the random-init control — showing the curator actively uses the recurrent-depth representations learned during pretraining.

---

## 4. 800-Document Out-of-Distribution High-IQ Audit

We evaluated the curators out-of-distribution on `100` random unseen documents from each of `8` external corpora (`n = 800`):

| Dataset (`n = 100` each) | `Sentinel-222M K=3` (`μ / med / %≥5`) | `Sentinel-34M K=1` (`μ / med / %≥5`) | `ModernBERT-149M` (`μ / med / %≥5`) |
|---|---:|---:|---:|
| **LIMO (Olympiad CoT)** | `4.88 / 4.99 / 50%` | `4.46 / 4.53 / 21%` | `4.67 / 4.79 / 39%` |
| **s1K-1.1 (DeepSeek CoT)** | `4.84 / 5.03 / 52%` | `4.56 / 4.70 / 34%` | `4.63 / 4.76 / 39%` |
| **StackMathQA** | `4.21 / 4.16 / 30%` | `4.34 / 4.48 / 38%` | `4.33 / 4.29 / 38%` |
| **OpenR1-Math-220k** | `4.09 / 4.20 / 26%` | `4.31 / 4.43 / 34%` | `3.96 / 4.00 / 26%` |
| **s1K-1.1 (Ref Solution)** | `3.65 / 3.34 / 32%` | `3.95 / 3.87 / 32%` | `3.48 / 2.95 / 31%` |
| **arXiv-Math (raw LaTeX)** | `3.38 / 3.28 /  4%` | `3.28 / 3.27 /  6%` | `3.29 / 3.28 /  3%` |
| **OpenWebMath (Web Math)** | `2.54 / 2.28 /  8%` | `2.77 / 2.52 /  7%` | `2.51 / 2.09 / 10%` |
| **pile-dedup (Raw Web)** | `0.91 / 0.92 /  0%` | `1.07 / 1.05 /  0%` | `0.92 / 0.90 /  0%` |

- **High-IQ (`s1K + LIMO`) vs Raw (`pile-dedup`) AUROC:** `Sentinel-34M K=1` **`0.9840`**, `Sentinel-34M K=3` **`0.9787`**, `Sentinel-222M K=3` **`0.9786`** — all three beat `ModernBERT-149M` (`0.9638`).
- **OOD agreement:** `Sentinel-222M K=3` tracks `ModernBERT-149M` at **`+0.9469` Spearman `ρ`** across all 800 unseen documents (`+0.9575` inside `pile-dedup`, `+0.9039` inside `OpenWebMath`).
- **Two-stage cascade recall (`34M K=1` → `222M K=3` on `OpenWebMath + pile-dedup`):** Keeping top `35%` in Stage 1 retains **`96.0%`** of `Sentinel-222M`'s top-25% documents; keeping top `50%` retains **`100.0%`** of both `Sentinel-222M` and `ModernBERT`.
- **Practical preprocessing catch:** Raw `arXiv-Math` LaTeX preambles (`\documentclass` + macro headers) eat up the first `3,200` characters before the abstract/proof begins; `strip_latex_preamble()` in `sentinel_moe` fixes this automatically.
