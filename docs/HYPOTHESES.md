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
| Data & Curation | `#curator`, `#cascade`, `#data-hygiene`, `#splicing`, `#m1-screen`, `#eval` |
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

---

## M1 Controlled Curation Screen (`91.3M` Dense, `2.0B` Tokens) & Eval Diagnostics

| ID | Hypothesis | Verdict | Numbers | Why, and when to revisit | Tags |
|---|---|---|---|---|---|
| `M1-01` | Multi-axis `Sentinel-34M` web filtering separates from `FineWeb-Edu 109M` on aggregate benchmarks at `91.3M / 2.0B` (`10` matched top-30% runs on `FineWeb-10BT`) | ❌ | No web filter separates on aggregate benchmarks: every filtered arm's `avg_core8` is within `~1pp` (`40.3–41.3%`) vs `~0.6pp` paired seed SD, and all sit near chance on `MMLU-Cloze` (`~26.5%`). `sentinel_overall`/`reasoning`/`kr_composite` match `fineweb_edu`; `sentinel_knowledge` sits below on `Margin6`, `avg_core8`, and `LAMBADA` on both seeds | `Sentinel-34M` matches a `3.17×` larger BERT curator on aggregate benchmarks while exposing 5 axes, but aggregate benchmarks at `91M / 2B` do not separate web filters beyond seed noise. Revisit at larger scale or with domain-targeted mixtures. | `#curator` `#m1-screen` |
| `M1-02` | `sentinel_knowledge` `pile_code` BPB gain vs `fineweb_edu` sits on code tokens (`81.4%`), not comments (2 paired seeds `s42`/`s137`) | ✅ | `pile_code` `Δ = -0.0336` BPB (`221/256` = **`86.3%`** win rate, `t = -16.30`, `p = 2.0e-41`); **`81.4%`** of gain on code identifiers/syntax/indent (`low-comment <5%` `-0.0469` vs `high ≥25%` `-0.0236`); trades off `LAMBADA -1.71pp` & `Margin6 -0.0033` | Both arms come from FineWeb extracted web text—which strips `{`, tabs, and indentation (`0` raw `{` in `50M` tok)—so this compares *which* web code pages were selected (`7.0×` C/C++ & `2.9×` API/systems vs `2.1×` K-12 / `2.6×` Wikipedia / `4.3×` FanFiction in `fineweb_edu`), not raw code formatting. Clean domain trade-off. | `#curator` `#m1-screen` |
| `M1-03` | `Sentinel-34M` (`19.4M` active, 5 axes) outpaces `FineWeb-Edu 109M` (1 axis) on identical `4,096` FineWeb docs (`max_len=512`, `bs=256`) across 3 GPUs | ✅ | Eager: **`2.04×`** RTX 3060 `bf16` (`760` vs `373 docs/s`), **`2.16×`** V100 `fp16` (`1,601` vs `741`), **`1.51×`** A100 `bf16` (`2,808` vs `1,863`); compiled A100 (`dynamic=True`): **`3.54×`** docs/s (`7,183` vs `2,028`, **`17.7×`** axis-scores/s) at **`-41.9%`** VRAM | `6.47M` non-embed active params make `Sentinel-34M` kernel-launch-bound in A100 eager mode; `torch.compile` removes launch overhead (`+2.56×`) while `BERT 109M` is already compute-bound (`+1.09×`). | `#curator` `#m1-screen` |
| `M1-04` | `BoolQ` is a reliable curation-screen benchmark at `91M / 2B` scale | ❌ | On the `1,000`-item diagnostic (`gold-yes = 62.5%`), `fineweb_edu` flipped from `33.6%` predicted-yes (`49.3%` acc) at `s42` to `94.6%` predicted-yes (`62.9%` acc, essentially the always-yes baseline) at `s137` | Degenerate yes-bias instability dominates binary accuracy at small scale (`+13.6pp` swing). Excluded from `core7` and all future small-LM gates. | `#eval` `#noise-floor` `#m1-screen` |
| `M1-05` | Composing `Sentinel` axes (`sentinel_kr_composite` = equal z-sum of `knowledge_importance + reasoning_depth`, single seed `s42`) recovers prose guards while keeping code gains | ◐ | `s42`: `41.11%` `avg_core8` (matching `fineweb_edu` `s42`'s `41.11%`) and `29.17%` `LAMBADA` (vs `fineweb_edu` `s42`'s `29.09%`), retaining `pile_code -0.0293` BPB (`1.5527` vs `1.5820`); **formally failed one pre-registered sub-gate** (`Margin6 -0.00137` vs `-0.001` limit, inside `~0.0023` seed noise) | Demonstrates flexible post-hoc axis composition without re-scoring corpora, but `s137` was never run (M1 closed after `s42`). Revisit with multi-seed replication before claiming a general win. | `#curator` `#m1-screen` |

*Queued & active work:* A matched `10,000`-doc FineWeb Shard-0 comparison against [`princeton-nlp/QuRater-1.3B`](https://huggingface.co/princeton-nlp/QuRater-1.3B) (`1.28B` dense params, `37×` total / `66×` active vs `Sentinel-34M`; omitted from the `14.87M`-doc full-corpus M0 screen due to compute cost) reporting per-axis-pair rank correlation, top-30% overlap against both `Sentinel-34M` and `FineWeb-Edu 109M`, and same-GPU throughput is queued next, alongside Phase-2 `2×2` factorial runs (`Web` vs organic `STEM+Code+Web` mixture × dense `K=1` vs recurrent-depth `K=3` `2+8×3+2`, with prompt-format confound controls).
