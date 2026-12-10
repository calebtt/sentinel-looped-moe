# Hypothesis Ledger

Every architectural, training, and data-curation hypothesis we tested for **SentinelLooped-MoE**, with exact measured numbers, verdict, reason, and conditions under which it should be revisited.

Verdicts: `✅` kept / validated, `❌` killed / did not pay, `◐` conditional or narrow win.

All controlled small-scale ablations use the fixed 4-domain BPB panel (`v4_holdout`, `pile_math`, `pile_code`, `pile_wikipedia`) unless noted otherwise. Macro BPB noise floor across seeds (`s42` vs `s137`) is `0.00481` (`H-05`); `pile_math` alone has higher seed variance (`~0.017`).

## Filter by Tag

```bash
grep "❌" docs/HYPOTHESES.md                   # every killed idea
grep "#looping" docs/HYPOTHESES.md             # recurrent-depth experiments
grep "#moe" docs/HYPOTHESES.md                 # MoE routing and granularity
grep "#curator" docs/HYPOTHESES.md             # multi-axis C1 curator results
```

| Group | Tags |
|---|---|
| Architecture | `#looping`, `#moe`, `#embedding`, `#mtp`, `#aux-loss` |
| Data & Curation | `#curator`, `#cascade`, `#data-hygiene`, `#splicing` |
| Scaling & Control | `#iso-flop`, `#iso-param`, `#scaling`, `#noise-floor` |

---

## Architecture & Training Mechanics

| ID | Hypothesis | Verdict | Numbers | Why, and when to revisit | Tags |
|---|---|---|---|---|---|
| `AR-01` | Replace dense FFN with fine-grained Aux-Loss-Free MoE (`32` routed + `1` shared `ReLU²`, `top-3`) inside looped core (`222M-A70M` vs `69.9M` dense looped, `1.5B` tok) | ✅ | `Macro-10`: `1.0910` vs `1.1275` (`-0.0365`); `Deriv-5`: `0.7837` vs `0.8241`; `SciQ`: `78.6%` vs `76.9%`; `LAMBADA`: `30.4%` vs `28.7%`; load `0.69–1.71×` | Strict iso-active dominance across every benchmark with zero dead experts (`85.2%` specialist experts). Revisit expert count `E` at `≥ 1B` total params. | `#moe` `#looping` `#scaling` |
| `AR-02` | `K=3` looping with `aux_loop_weight=0.15` beats `K=1` at equal training FLOPs (`R_flops = 2.10×`, `120M` vs `252M` tok) | ❌ | `K=1` won `4/4` domains by `-0.03950` Macro BPB (`R_wall = 2.12×`) | Auxiliary early-exit loss ran an extra coda + 50K-vocab projection every step (~50% FLOP tax). Resolved by `AR-03`. | `#looping` `#aux-loss` `#iso-flop` |
| `AR-03` | Drop `aux_loop_weight = 0.15 → 0.0` (remove intermediate early-exit loss) | ✅ | `-0.00143` Macro BPB at **`+53%` training speed** (`86K` vs `61K tok/s` on RTX 3060) | Intermediate coda + softmax head was pure compute overhead with no quality benefit. Revisit only if explicit early-exit serving is required. | `#looping` `#aux-loss` `#iso-flop` |
| `AR-04` | Pure `K=3` (`aux=0.0`, `120.1M` tok) matches `K=1` (`167.4M` tok) at equal training FLOPs (`R_flops = 1.39×`, `R_wall = 1.42×`) | ✅ | `-0.00005` Macro BPB tie (`pile_math -0.02540`, `code +0.00228`, `wiki +0.00879`, `v4 +0.01413`) | Once aux overhead is removed, `K=3` breaks even on FLOPs while giving a large per-parameter win and stronger math BPB. Revisit at `≥ 1B` scale where memory bandwidth dominates. | `#looping` `#iso-flop` |
| `AR-05` | Scale `34.4M-A19.2M` `SentinelLooped-MoE` on `497.88M` unique curated `v4-C1` tokens (WSD) | ✅ | Stable-LR `120M → 360M`: `-0.07019` BPB (gate `≤ -0.020`); cooled final: `1.29042` Macro BPB; load `0.93–1.07×`; `K=1 → K=3` gain `-0.0564` BPB | Monotonic scaling and near-perfect load balance across all `32 × 4` experts. | `#moe` `#looping` `#scaling` |
| `AR-06` | Multi-seed variance check (`s42` vs `s137`) on `34.4M-A19.2M` | ✅ | Macro `|Δ| = 0.00481` (`v4 +0.00080`, `wiki +0.00065`, `code -0.00366`, `math -0.01703`) | Confirms `0.005` Macro BPB noise floor; never make decisions on single-seed `pile_math` deltas `< 0.02`. | `#noise-floor` |
| `AR-07` | Finer MoE granularity (`64×128` top-6 vs `32×256` top-3, matched active width) | ❌ | `+0.009` Macro BPB regression and slower step time | At `d=256`, `128`-wide experts were too narrow and added routing/dispatch overhead. Revisit at `d ≥ 1024`. | `#moe` `#iso-param` |
| `AR-08` | Remove prelude input injection `inject_norm(h + α x0)` on loops `k ≥ 1` | ❌ | Degraded convergence stability and worse BPB | Re-anchoring each loop iteration to `x0` prevents deep recurrent drift. Do not remove. | `#looping` |
| `AR-09` | Replace half of MLP capacity with a hashed bigram embedding table | ❌ | Worse Macro BPB than full dense/MoE MLP | At small hidden widths, active MLP/MoE capacity matters more than n-gram memorization. Revisit only with external RAM/NVMe tables at large scale. | `#embedding` `#iso-param` |
| `AR-10` | Factorized tied embedding (`V×128` + tied `128↔256`) to double core MLP width (`inter_core=4152`) at exact `0`-param delta | ❌ | `+0.00300` Macro BPB (`math -0.01549`, `wiki +0.01594`, `v4 +0.01053`), `-18%` tok/s | Rank-128 tied softmax bottlenecked vocabulary-heavy domains. Revisit only if `vocab_size ≥ 128K` and `embed_rank ≥ 512` (untied). | `#embedding` `#iso-param` |
| `AR-11` | Variable-depth training `K ~ U{2,3,4}` at `34.4M` scale to unlock test-time scaling beyond `K=3` | ❌ | Cut `K=6` drift `6.5×` (`+0.0087` vs `+0.0567`), but still peaked at `K=3` (`1.42693`) | Stabilizes extrapolation if you need `K > 3`, but gives no `K=3` or `K>3` accuracy gain at `34M`. Note `222M-A70M` *did* extrapolate cleanly to `K=5` (`MMLU BPB 1.0966 → 1.0899`), so revisit at `≥ 200M` active. | `#looping` |
| `AR-12` | Multi-Token Prediction (MTP) auxiliary heads at `34M` scale | ❌ | No Macro BPB gain over single-token CE at extra compute cost | Small models are capacity-bound on next-token prediction; revisit at `≥ 1B` params or specifically for speculative decoding heads. | `#mtp` |
| `AR-13` | Synthetic math-code splicing / transitive bridging at small scale | ❌ | No unbiased holdout gain over curated organic mixtures | Artificial document stitching diluted natural context structure. Revisit only as targeted post-training SFT. | `#splicing` |

---

## All-Sentinel Multi-Axis `C1` Data Curation

| ID | Hypothesis | Verdict | Numbers | Why, and when to revisit | Tags |
|---|---|---|---|---|---|
| `CU-01` | Pretrained causal `SentinelLooped-MoE` (dropped `lm_head`, `concat[mean, last]`, frozen `expert_bias`) matches `ModernBERT-base (149M)` on 5-axis `C1` scoring | ✅ | `222M K=3`: Val `ρ = +0.8989`, **MAE `0.3721`** (vs ModernBERT `+0.9041`, `0.3776`), `reasoning_depth +0.9205`, **Human-200 `+0.5803`** (vs `+0.5667`) | Causal backbone + `concat[mean, last]` matches bidirectional encoder accuracy and beats it on MAE and blind human correlation without a separate encoder stack. | `#curator` |
| `CU-02` | Pretraining (not just architecture) drives both curator accuracy and `K=1 → K=3` looping lift | ✅ | Pretrained `34M` vs RandInit `34M`: **`+0.0656`** Val `ρ` (`+0.8762` vs `+0.8106`); `K=1 → K=3` gain **`+0.0234`** on pretrained vs **`+0.0007`** on RandInit | Recurrent-depth representations learned during LM pretraining transfer directly to document quality assessment. | `#curator` `#looping` |
| `CU-03` | Zero-shot OOD separation of High-IQ (`s1K + LIMO`) vs raw web (`pile-dedup`) across 800 unseen docs | ✅ | AUROC: `34M K=1 = 0.9840`, `34M K=3 = 0.9787`, `222M K=3 = 0.9786` vs `ModernBERT = 0.9638`; `222M` OOD `ρ = +0.9469` vs ModernBERT | All three Sentinel curators generalize out-of-distribution better than ModernBERT on high-IQ vs raw separation. | `#curator` |
| `CU-04` | Two-stage All-Sentinel cascade (`34M K=1` at `460 docs/s` → `222M K=3` on top `35–50%` survivors) | ✅ | Top-35% Stage-1 retains **`96.0%`** of `222M` top-25% docs (`90%` ModernBERT); top-50% retains **`100.0%`** of both | Cuts scoring compute by >2× with zero recall loss at 50% keep fraction. | `#curator` `#cascade` |
| `CU-05` | Raw `arXiv-Math` LaTeX preambles depress curator scores when unstripped | ✅ | Raw `arXiv-Math` scored `3.38` mean (`4% ≥ 5`) because `\documentclass` + macro headers filled the `3,200`-char window | Fixed by `strip_latex_preamble()` (jumps to `\begin{abstract}` or `\begin{document}` before truncation). Always enable for `.tex` corpora. | `#curator` `#data-hygiene` |
