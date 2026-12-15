# SentinelLooped-MoE

**SentinelLooped-MoE** is a small from-scratch **Recurrent-Depth Mixture-of-Experts** Transformer family and an accompanying **all-Sentinel multi-axis data curation stack**, built to pack maximum reasoning and educational density per parameter without knowledge distillation.

- **Architecture:** Dense Prelude (`2L`) → Looped Aux-Loss-Free MoE Core (`32` routed + `1` shared `ReLU²` experts, `top-3`, looped `K=3` times with learned `x0` input injection) → Dense Coda (`2L`), trained with batched 3D **Muon NS-5** + **AdamW**.
- **Self-contained Hugging Face models:** Both base language models and 5-axis `C1` data curators load directly via `transformers` (`safetensors`, Apache-2.0).
- **Honest engineering log:** Includes a grep-able hypothesis ledger with exact numbers, verdicts, and *"revisit when"* conditions in [`docs/HYPOTHESES.md`](docs/HYPOTHESES.md) alongside full tables in [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md).

---

## Status & Practical Usability (Read First)

- **The two Data Curators (`sentinel-curator-222m-a70m-c1` and `sentinel-curator-34m-a19m-c1`) are usable today** for ranking and filtering English/math/code pretraining corpora on educational and reasoning density (`0.979–0.984` High-IQ AUROC, `+0.947` OOD Spearman vs ModernBERT, up to `460 docs/s` on an RTX 3060). They only inspect the first `3,200` chars (`768` tokens) and do **not** filter toxicity, PII, or factual accuracy.
- **The two Base Language Models (`sentinel-looped-moe-222m-a70m` and `sentinel-looped-moe-34m-a19m-c1`) are early research checkpoints — NOT production chatbots, coding assistants, or general text generators.** They were trained from scratch on `1.5B` and `498M` tokens respectively with no chat/instruction SFT and a `1024`-token context window. Expect hallucinations, factual errors, and repetition loops (especially on the `34M` model under greedy decoding). They are published for architectural study, mechanistic inspection, benchmarking, and fine-tuning (e.g., as curator backbones).

---

## Released Models (Hugging Face)

| Model | Role | Params (Active) | Headline Results | Hugging Face |
|---|---|---:|---|---|
| **SentinelLooped-MoE-222M-A70M** | Base LM (`1.5B` tok) | `222M` (`~70M`) | `SciQ 78.6%`, `LAMBADA 30.4%`, `Macro-10 BPB 1.0910`, `MMLU BPB 1.0922` (beats matched-active dense looped `70M` on every axis) | [`calebt9990/sentinel-looped-moe-222m-a70m`](https://huggingface.co/calebt9990/sentinel-looped-moe-222m-a70m) |
| **SentinelLooped-MoE-34M-A19M-C1** | Base LM (`498M` unique `C1` tok) | `34.4M` (`19.2M`) | `1.2904` 4-domain Macro BPB, `0.93–1.07×` expert load balance, `-0.0564` BPB loop gain (`K=1 → K=3`) | [`calebt9990/sentinel-looped-moe-34m-a19m-c1`](https://huggingface.co/calebt9990/sentinel-looped-moe-34m-a19m-c1) |
| **Sentinel-Curator-222M-A70M-C1** | Stage-2 Data Curator | `222M` (`~70M`) | Val `ρ = +0.8989`, `MAE = 0.3721`, `Human-200 ρ = +0.5803`, High-IQ AUROC `0.9786`, OOD `ρ = +0.9469` vs ModernBERT | [`calebt9990/sentinel-curator-222m-a70m-c1`](https://huggingface.co/calebt9990/sentinel-curator-222m-a70m-c1) |
| **Sentinel-Curator-34M-A19M-C1** | Fast Stage-1/2 Curator | `34.4M` (`19.2M`) | **`460 docs/s`** at `K=1` (`4.53×` ModernBERT on RTX 3060), High-IQ AUROC **`0.9840`**, `96–100%` Stage-1 recall | [`calebt9990/sentinel-curator-34m-a19m-c1`](https://huggingface.co/calebt9990/sentinel-curator-34m-a19m-c1) |

### Released Datasets (Hugging Face)

| Dataset | Contents | Size / Format | License | Hugging Face |
|---|---|---:|---|---|
| **Sentinel FineWeb-10BT Scores** | All `14,868,862` docs of `HuggingFaceFW/fineweb` `sample/10BT` scored on 5 canonical `C1` axes (`reasoning_depth`, `knowledge_importance`, `procedural_transfer`, `signal_density`, `overall_iq_utility`) by `Sentinel-Curator-34M-A19M-C1` (`K=1`), row-aligned scores-only | `471 MB` Parquet | ODC-By 1.0 | [`calebt9990/sentinel-fineweb10bt-scores`](https://huggingface.co/datasets/calebt9990/sentinel-fineweb10bt-scores) |

---

## Controlled M1 Curation Screen (`91.3M` Dense, `2.0B` Tokens, 10 Runs)

To test multi-axis Sentinel curation end-to-end without circularity, we trained **10 matched `91.3M` dense `SentinelForCausalLM` runs** (`2.000B` tokens each, identical `FineWeb-10BT` shards `000..013`, strictly holding out shard `014`, matched global top-`30%` keep rate, 13-gram benchmark decontamination, Colab A100 `bf16` + `torch.compile` + IEEE `fp32` NS-5 Muon, `skipped_steps=0`, evaluated in exact IEEE `fp32`):

| Arm | Seed | Holdout BPB ↓ | Clean8 Pile BPB ↓ | Pile-Code BPB ↓ | Pile-Wiki BPB ↓ | Deriv5 BPB ↓ | Margin6 ↑ | `avg_core8` ↑ | `LAMBADA` ↑ | `BoolQ` Pred-Yes% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random` | 42 | 1.09093 | 1.52791 | 1.6529 | 1.2050 | 1.7635 | +0.02323 | 40.22% | 29.36% | 53.2% |
| `dclm` | 42 | 1.10443 | 1.48258 | 1.5826 | 1.2058 | 1.6595 | +0.02607 | 40.81% | 30.80% | 93.1% |
| `fineweb_edu` | 42 | 1.11352 | 1.48183 | 1.5820 | 1.1852 | 1.6501 | +0.02606 | 41.11% | 29.09% | **33.6%** |
| `fineweb_edu` | 137 | 1.11258 | 1.49287 | 1.5940 | 1.2022 | 1.6475 | +0.02796 | 41.31% | 29.42% | **94.6%** |
| `sentinel_overall` | 42 | 1.10944 | 1.47734 | 1.5842 | 1.1859 | 1.6700 | +0.02520 | 41.09% | 29.59% | 89.2% |
| `sentinel_reasoning` | 42 | 1.10901 | 1.47283 | 1.5688 | 1.2080 | 1.6455 | +0.02695 | 41.27% | 30.39% | 89.6% |
| `sentinel_reasoning` | 137 | 1.10809 | 1.48977 | 1.5846 | 1.2123 | 1.6617 | +0.02508 | 40.26% | 29.69% | 84.4% |
| `sentinel_knowledge` | 42 | 1.11199 | 1.46235 | **1.5468** | 1.1924 | 1.6304 | +0.02400 | 40.42% | 27.11% | 87.5% |
| `sentinel_knowledge` | 137 | 1.11158 | 1.48254 | **1.5619** | 1.2049 | 1.6603 | +0.02335 | 40.74% | 27.98% | 81.9% |
| `sentinel_kr_composite` | 42 | 1.11009 | 1.47077 | **1.5527** | 1.1994 | 1.6416 | +0.02469 | 41.11% | 29.17% | 87.6% |

*Paired seed noise (`s42` vs `s137`): `Clean8 ≈ 0.005`, `Margin6 ≈ 0.0023`, `avg_core8 ≈ 0.6pp` (`fineweb_edu` itself moved `+0.011` `Clean8` between seeds).*

**Honest M1 verdict:**
- **No aggregate separation across web filters at `91M / 2B`:** Every filtered arm's `avg_core8` sits within `~1pp` (`40.3–41.3%`) against a paired seed SD of `~0.6pp`, and all sit near chance on `MMLU-Cloze` (`~26.5%`). `Sentinel-34M` (`19.4M` active, 5 axes) matches `FineWeb-Edu 109M` (1 axis) on aggregate benchmarks via `sentinel_overall`, `sentinel_reasoning`, and `sentinel_kr_composite`, while `sentinel_knowledge` sits below `fineweb_edu` on `Margin6`, `avg_core8`, and `LAMBADA` on both seeds.
- **Replicated technical-code specialization (`sentinel_knowledge`):** Across paired seeds `42` and `137`, `sentinel_knowledge` beats `fineweb_edu` by **`-0.0336` BPB** on `pile_code` (`221/256` = **`86.3%`** sequence win rate, paired `t = -16.30`, `p = 2.0e-41`) and `-0.0149` `Clean8`. A per-document and per-token autopsy confirmed the gain sits on code tokens (**`81.4%`** on identifiers/syntax/indentation, not comments; low-comment `<5%` code gained `-0.0469` vs `-0.0236` for high-comment `>=25%`). Both arms come from FineWeb extracted web text—which strips `{`, tabs, and indentation (`0` raw `{` tokens in `50M` tokens)—so this compares *which* web code pages were selected (`7.0×` C/C++ and `2.9×` API/systems enrichment vs `FineWeb-Edu`'s `2.1×` K-12 / `2.6×` Wikipedia / `4.3×` FanFiction enrichment), not raw code formatting; it trades off **`-1.71pp` LAMBADA** (`27.55%` vs `29.26%`) and `-0.0033` `Margin6`.
- **Axis composition (`sentinel_kr_composite`, single seed `s42` only):** An equal z-sum of `knowledge_importance + reasoning_depth` reached `41.11%` `avg_core8` (matching `fineweb_edu` `s42`'s `41.11%`) and `29.17%` `LAMBADA` (vs `fineweb_edu` `s42`'s `29.09%`), while retaining `-0.0293` `pile_code` BPB (`1.5527` vs `1.5820`) and `Clean8 1.4708`. However, it **formally failed one pre-registered sub-gate** (`Margin6 -0.00137` against a `-0.001` limit, which sits inside the `~0.0023` paired seed noise), and `seed 137` was never run because M1 closed after `s42`.
- **`BoolQ` yes-rate collapse:** On `91M / 2B`, `BoolQ` is dominated by yes-bias instability—on the `1,000`-item diagnostic subsample (`gold-yes = 62.5%`), `fineweb_edu` flipped from `33.6%` predicted-yes (`49.3%` acc) at `s42` to `94.6%` predicted-yes (`62.9%` acc, essentially the always-yes baseline) at `s137`. Exclude `BoolQ` from small-LM curation gates.

### Same-GPU `2×2` Classifier Throughput (`Sentinel-34M` vs `FineWeb-Edu 109M`)

Benchmarked on **identical `4,096` FineWeb-10BT Shard-0 documents** (`max_length=512`, `bs=256`, bit-identical input digest across all 3 GPUs, all outputs verified finite). `Sentinel-34M` (`34.6M` total / `19.4M` active / `6.47M` non-embed active) emits **5 axes** per pass vs **1 axis** for `FineWeb-Edu 109M` (`109.5M` dense):

| GPU | Mode & Precision | Sentinel-34M (5 axes) | FineWeb-Edu 109M (1 axis) | Docs/s Speedup | Axis-Scores/s Speedup | Peak VRAM (Sentinel vs FW-Edu) |
|---|---|---:|---:|---:|---:|---:|
| **RTX 3060 12GB** | eager `bf16` | `760.4 ± 5.9` docs/s | `372.6 ± 5.3` docs/s | **`2.04×`** | **`10.2×`** | `2,459` vs `3,553 MiB` (`-30.8%`) |
| **V100-SXM2-16GB** | eager `fp16` | `1,601.3 ± 21.5` docs/s | `740.5 ± 3.4` docs/s | **`2.16×`** | **`10.8×`** | `2,212` vs `3,553 MiB` (`-37.7%`) |
| **A100-SXM4-40GB** | eager `bf16` | `2,808.1 ± 13.9` docs/s | `1,862.7 ± 0.5` docs/s | **`1.51×`** | **`7.5×`** | `2,458` vs `3,552 MiB` (`-30.8%`) |
| **A100-SXM4-40GB** | `torch.compile(dynamic=True)` `bf16` | **`7,182.5 ± 18.3`** docs/s | `2,028.0 ± 3.5` docs/s | **`3.54×`** | **`17.7×`** | `1,181` vs `2,033 MiB` (**`-41.9%`**) |

### Head-to-Head vs `QuRater-1.3B` (`10,000` Shard-0 Docs, Same-GPU A100)

On the first `10,000` FineWeb-10BT Shard-0 docs (same-GPU Colab A100-40GB `bf16`, `max_length=512`, full tables in [`docs/PHASE2_RESULTS.md`](docs/PHASE2_RESULTS.md)):
- **Throughput & VRAM:** `Sentinel-34M` (`19.35M` active, 5 axes) runs **`17.44×`** faster eager (`2,808.1` vs `161.1 docs/s`, `21.79×`/axis) and **`33.90×`** faster compiled (`7,182.5` vs `211.9 docs/s`, **`42.37×`** axis-scores/s) at **`4.4×` lower peak VRAM** (`1,181` vs `5,159 MiB`) than [`princeton-nlp/QuRater-1.3B`](https://huggingface.co/princeton-nlp/QuRater-1.3B) (`1.28B` dense, 4 axes).
- **Rank correlation & overlap (`N = 10,000`):** `sentinel_knowledge` (`knowledge_importance`) beats `FineWeb-Edu 109M` on `QuRater:Required Expertise` (`ρ = +0.766` / `70.1%` top-30% overlap vs `+0.686` / `62.3%`), while `FineWeb-Edu 109M` leads on `QuRater:Educational Value` (`+0.712` vs `+0.620`) and `QuRater:Facts and Trivia` (`+0.615` vs `+0.584`), and `QuRater`'s 4 axes are more mutually orthogonal (`ρ = 0.425–0.735`) than `Sentinel-34M`'s (`ρ = 0.723–0.972`). Downstream `2.0B`-token LM pretraining was not run for `QuRater-1.3B`.

---

## Phase-2 Complete 2-Seed `2×2` Factorial (`Arch × Data`, `8/8` Cells)

To separate organic domain data from recurrent depth at fixed parameter count, we ran a complete 2-seed paired `2×2` factorial (`91.28M` unique params [`+0.0063%` vs dense], `2.000B` tokens, 2 paired seeds `42`/`137`, fixed `K=3` [`2+8×3+2`, `loop_clamp_idx=2`] costing **`1.90×` training AND inference FLOPs**, bit-identical `W_0` within architecture, `skipped_steps=0`, exact IEEE `fp32` evaluation). The organic STEM+Code+Web diet (`iqmix_v1`: `50%` FineWeb-Edu top-30%, `25%` OpenWebMath, `15%` `codeparrot-clean`, `5%` Proof-Pile-2 `algebraic-stack`, `5%` preamble-stripped arXiv-math; strictly non-synthetic, Pile-decontaminated) is a **hand-built domain mix**—not selected by Sentinel or QuRater. Full tables, bootstrap CIs, blank-line masks, and gate scorecards are in [`docs/PHASE2_RESULTS.md`](docs/PHASE2_RESULTS.md).

| Cell (`91.28M` uniq, `2.0B` tok, 2 seeds) | `ProcGen-ICL v1b` Acc% ↑ | `v1b` Margin ↑ | `core7` ↑ | `LAMBADA` ↑ | `Margin6` ↑ | `CSQA` Margin ↑ | Masked `Clean8` BPB ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `D-W` (Dense `12L`, Web) | `39.42 ± 0.26` | `0.11535` | `43.81 ± 0.12` | `29.26 ± 0.17` | `0.02701` | `0.12499` | `1.44977` |
| `D-M` (Dense `12L`, Organic Mix) | `52.76 ± 0.20` | `0.27180` | `42.85 ± 0.16` | `26.88 ± 0.55` | `0.02250` | `0.09746` | `1.10902` |
| `L-W` (Looped `K=3`, `1.90×` FLOPs, Web) | `40.38 ± 0.38` | `0.11377` | **`44.48 ± 0.11`** | **`30.39 ± 0.19`** | **`0.02782`** | **`0.12581`** | `1.42312` |
| `L-M` (Looped `K=3`, `1.90×` FLOPs, Mix) | **`57.54 ± 0.10`** | **`0.33315`** | `43.29 ± 0.31` | `29.52 ± 0.38` | `0.02613` | `0.09669` | **`1.08968`** |
| *`P2` (Dense `300M` Anneal — **FAIL**)* | `48.70 ± 1.74` | `0.21644` | `43.45 ± 0.13` | `27.73 ± 0.76` | `0.02522` | `0.10545` | `1.13272` |

- **Honest Phase-2 takeaways (all caveats attached):**
  - **Organic domain mix drives in-context retrieval & pattern induction (`v1b`):** On the format-neutral `ProcGen-ICL v1b` probe (`scripts/procgen_icl.py`, zero `\n\n`/`->`/`=`/`[]`), `iqmix_v1` lifts non-math accuracy by **`+13.34 ± 0.46pp`** (`D-M − D-W`), with `K=3` looping (`1.90×` training & inference FLOPs) adding `+4.78 ± 0.30pp` on mix vs `+0.96 ± 0.64pp` on web — an ordinal interaction `I = +3.82pp` (`+4.76 / +2.88`; paired-seed SE `±0.94pp`, conservative 4-cell SE `±2.03pp`; paired item-level bootstrap 95% CI `[+1.68, +5.92]`, `p = 0.0008`, noting finite-item vs seed uncertainty) and continuous margin `I` of `+0.06293` (`v1b`) / `+0.06540 ± 0.00020` (`v1`). Seed-level uncertainty dominates (conservative 4-cell SE gives `1.9σ`); with `n = 2` seeds the interaction is suggestive, not established. Per-parameter parity is exact; **iso-FLOP parity is untested**.
  - **What did NOT work or replicate:** `D-M` swaps `kv_lookup` / `list_ops` across seeds (`56.4/61.0` vs `72.8/46.2`) while `L-M` holds both (`77.0/58.2` & `73.2/64.2`), so `I_kv = +7.5 ± 15.7pp` flipped sign (no replicated `kv_lookup` circuit); `p_hop` remains dead at chance (`26.5%`) through `410M`; `L-M` matches `D-W` on `LAMBADA` (`+0.26pp` is noise), **does NOT rescue `CSQA` (`-0.0283` vs `D-W`, identical to `D-M`'s `-0.0275`)**, and trails on `core7` (`L-W 44.48% > D-W 43.81% > L-M 43.29%`); evaluating `L-M` at `K=4` drops **`-10.76pp`** (no test-time depth extrapolation); FineWeb's stripped `\n\n` (`187,187`) tokens caused apparent prose Pile-BPB gains that flip sign to `+0.014`..`+0.029` when masked; and `P2` (`300M`-tok anneal) kept `~70%` of `v1b` (`48.70%`) but **failed** its `CSQA`/`LAMBADA`/`core7` gates. Dual pre-registered audit scorecards split accordingly: **4/4 composite gates PASS**, **strict mechanism + CSQA-rescue gates FAIL**.

---

## Stage C1: 2-Seed Replicated DeepSeek Engram (`O(1)` Conditional Memory)

To test whether `O(1)` sparse N-gram conditional memory ([`sentinel_moe/engram.py`](sentinel_moe/engram.py)) relieves small-model capacity pressure without paying looped-depth compute (`1.90×` FLOPs), we trained **2 paired seeds (`s42`, `s137`)** of `iqmix_v1_engram_c1` (`91.27M` bit-identical `W_0(seed)` dense backbone + `100M` sparse canonical N-gram lookup table at `engram_layers=[2, 6]`, **`1.013×` FLOPs**, `2.000B` tokens of `iqmix_v1`, exact IEEE `fp32` evaluation). Full tables and mechanistic diagnostics are in [`docs/C1_ENGRAM_2SEED_REPORT.md`](docs/C1_ENGRAM_2SEED_REPORT.md) and [`docs/C1_DIAGNOSTICS.md`](docs/C1_DIAGNOSTICS.md).

| Model (`2.000B` `iqmix_v1`, 2 Seeds) | FLOPs | FineWeb Holdout BPB ↓ | `Wiki entity_cont` BPB ↓ | `ProcGen-ICL v1b` ↑ | `LAMBADA` ↑ | `core7` (no BoolQ) ↑ | `CSQA` Margin ↑ | `TriviaQA` 4-Choice Acc ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `D-M` (Dense `91.3M`) | `1.000×` | `1.15505` | `1.17180` | `52.76%` | `26.88%` | `42.85%` | `0.09746` | `43.70%` |
| **`C1 Engram`** (`91.3M` + `100M` sparse) | **`1.013×`** | **`1.13941`** (`-0.01564`) | **`1.12275`** (`-0.04906`) | **`56.38%`** (`+3.62pp`) | **`28.41%`** (`+1.54pp`) | **`43.20%`** (`+0.35pp`) | `0.09846` (`+0.0010`) | `43.40%` (`-0.30pp`) |
| `L-M` (Looped `K=3`, `91.3M` uniq) | `1.900×` | `1.13880` | `1.15740` | `57.54%` | `29.52%` | `43.30%` | `0.09669` | `43.40%` |

- **What replicated cleanly (`iso-FLOP`):** Across both paired seeds (`s42`/`s137`), `C1 Engram` matches `1.90×`-FLOP looped `L-M` on Holdout BPB (`1.13941` vs `1.13880`) at `1.013×` FLOPs, cuts `Pile-Wiki entity_continuation` BPB by **`-0.04906`** (`60.5%` of the `D-M − D-W` entity tax rescued; `L6` gates **`2.85×`** harder on entities than non-entities), improves `10/10` Pile domains (`Clean8 -0.01372`), and lifts `ProcGen-ICL v1b` by **`+3.62pp`** (`+2.44pp` s42 / `+4.80pp` s137), `LAMBADA` by **`+1.54pp`**, and `core7` by **`+0.35pp`**.
- **Explicit caveats:** (1) **`+100M` sparse parameters** (`~2.1×` stored RAM) — strictly **iso-FLOP (`1.013×`), NOT iso-param**; (2) **`CSQA` is flat** (`+0.00100`); (3) **`TriviaQA` 4-choice accuracy is flat (`43.40%` vs `43.70%`, `-0.30pp`)** because ~95% of Engram's BPB drop is shared equally with distractors (surface entity fluency, not closed-book QA recall rescue); (4) **`BoolQ` remains collapsed** (`95.8% / 88.3%` pred-yes) and is excluded from `core7`.

---

## Hybrid Text-Diffusion & Latent-Prediction Campaign (`$0` V100 Ledger)

Using frozen/starting `C1 Engram s137` (`1.13920` BPB, weight SHA256 `29069ec8ad198fac`), the exact same `50.1M`-token unseen tail of `iqmix_v1` (`stream_sha = d638f5888ddff8a5`), and `180` decode prompts (`60` FineWeb + `60` Wiki + `60` Pile-Code, `64` tok), we tested `S0 ADS` (zero-AR-tax draft-only LoRA) plus 6 pre-registered architectures/decoders. Full tables and raw JSONs: [`docs/HYBRID_TEXT_DIFFUSION_LEDGER.md`](docs/HYBRID_TEXT_DIFFUSION_LEDGER.md) and [`results/pr7_engram_hybrid/`](results/pr7_engram_hybrid/).

### Zero-AR-Tax `S0 ADS` (`2.22M` Rank-16 Draft LoRA) — Matched Equal-Engineering V100 Table

`S0 ADS` freezes 100% of `C1 s137` (`0.00000` AR BPB tax, bit-identical weight SHA `29069ec8ad198fac`) and achieves **`2.044` greedy / `1.569` sampled `tok/NFE`** (`98.6%` of full-backbone `TiDAR`) with **`180/180` (`100.0%`) `fp32` exact lossless parity** (`99.06%–99.25%` live `fp16` token agreement). However, benchmarking against **matched equal-engineering 1-slot AR baselines** (identical fused QKV, `F.rms_norm`, precomputed RoPE, static KV/Live-Engram buffers) proves that **`91M` V100 wall-clock speedup is `KILL`** once kernel launch overhead is removed:

| Optimization Tier (`180` Prompts × `64` Tok, V100 `fp16` Batch-1) | `AR` Mean/Med `ms/NFE` (`tok/s`) | `ADS` Mean/Med `ms/NFE` (`tok/s`) | Greedy `tok/NFE` | **Greedy Speedup** (Med) | **Sampled `T=1.0` Speedup** | `Δ VRAM` |
|---|---:|---:|---:|---:|---:|---:|
| `eager` | `7.766 / 7.775` (`128.8`) | `12.638 / 12.637` (`161.7`) | `2.044` | `1.25×` (`1.26×`) | `0.95×` | `+10.0 MiB` |
| `fused_inplace` | `3.802 / 3.802` (`263.0`) | `5.965 / 5.967` (`341.4`) | `2.036` | `1.30×` (`1.31×`) | `0.98×` | `+1.5 MiB` |
| `cudagraph` (`sm_70`) | `2.765 / 2.765` (`361.7`) | `4.461 / 4.463` (`456.5`) | `2.036` | **`1.26×`** (`1.28×`) | **`0.95×`** | `+0.5 MiB` |
| **`compile` (fastest)** | **`1.679 / 1.680` (`595.6`)** | **`3.897 / 3.895` (`522.6`)** | `2.037` | **`0.88×`** (`0.88×`) | **`0.65×`** | `+0.8 MiB` |

*Equal-engineering verdict (`PASS >= 1.50× greedy & >= 1.20× sampled`; `KILL < 1.30× greedy`): **`KILL` at `91M` on V100.** Comparing `ads_compile` (`522.6 tok/s`) against eager `ar_base` (`128.8 tok/s`) is an unequal launch-overhead comparison and is not a valid speedup claim. `S0 ADS` remains a verified `0.00000`-tax `2.04 tok/NFE` drafter for larger HBM-bandwidth-bound models (`>= 1B`), untested here.*

### Pre-Registered Negative-Results Ledger (Hybrid Diffusion & Latent Prediction)

- **Full-backbone `TiDAR` (`L'=4, α=2.0`, `H0`):** Hit `2.072 tok/NFE`, but paid a real AR tax (`+0.00290` Holdout BPB `1.14475` vs `1.14185`, `-0.72pp` `ProcGen v1b` `57.76%` vs `58.48%`); eager-only speed (`284.0` vs `147.4 tok/s`).
- **`65`-Slot Path-Causal Tree (`tree_ads` / `tree_mtp`, `H1`) — `KILL`:** Added only `+0.052` greedy `tok/NFE` (`2.096`), hurt sampled `T=1.0` (`1.371` vs `1.569`), and ran slower (`159.9 < 170 tok/s`, `31.6%` pre-draft leaf misses).
- **`ECAD` Linear Engram Readout (`0.66M` on frozen `E_L2, E_L6`, `H1`) — `KILL`:** Plateaued at `loss = 7.08`, hurt `tok/NFE` by `-0.0353` (`-0.0184` Wiki) with `+20.1%` per-NFE overhead (`130.8 tok/s`).
- **`Plan-KV` Draft-Conditioned Exact AR (`H2`) — `KILL`:** `plan_mass = 1.60%` (`< 2%` kill bar); `BPB 1.14327 == plan_zeroed (g:=0) 1.14327` to 5 decimals (`+0.00142` vs `ar_ctrl`); `ProcGen v1b` `58.92%` vs `58.96%` zeroed.
- **`DP-SMC` (`K=4, L=4`, `H3`) — `KILL` on open syntax:** Even with trained `ads_lora_L4.pt`, factorized `L=4` proposals collapsed to `20.0%` Python AST (`11%→20%`) and `17.0%` JSON (`29%→17%`) vs `AR-SMC 78.0% / 95.0%` (`mean Δ = -33.88pp`).
- **`8×4` Checked Causal Lookahead Beams (`H3`) — Scoped syntax filter on toys only:** Reached `70.0%` Python AST (parse-only, behind `AR-SMC 78.0%`) and `100.0%` JSON (`N=100` from **10 unique templates**, `1.86×` wall-clock vs `AR-SMC 95.0%`). Zero reasoning claim (`ProcGen v1b +2.0pp` and `TriviaQA -2.0pp` are noise; ordinary 8-wide constrained AR beam baseline not yet run).
- **`DLCM` `J-A` & `J-A v2` (`31.8M` from scratch) — `KILL`:** Deterministic & flow `DLCM` trailed `dense` by `+0.380` / `+0.607` nats (`pos > 64`) with non-monotonic `K=4/8` degradation; fixed `dlcm_v2_unet` (`0.956×` FLOPs) still trailed by `+0.34869` nats.
- **`LLM-JEPA + SIGReg` `J-B` (`31.8M`, `1.57×` train FLOPs) — `KILL`:** `P(B|A)` NLL (`2.28740`) trailed iso-FLOP NTP (`2.07843`, `+0.20896` nats worse) and iso-token NTP (`2.28091`), with projector partial collapse (`z_std = 0.114`, `jepa_pred R@1 = 0.1%`).

---

## Architecture Overview

```
input_ids ─▶ Embed (tied) ─▶ Prelude (2 dense blocks) ─▶ x0
                                                         │
        ┌────────────────────────────────────────────────┘
        ▼   repeat K times (default K=3, variable at test time)
  ┌───────────────────────────────────────────────────────────┐
  │  k == 0: h = x0 + loop_emb[0]                             │
  │  k >= 1: h = inject_norm(h + sigmoid(α_k) * x0) + emb[k]  │
  │  Core Blocks (4 or 8 layers):                             │
  │    • RMSNorm + QK-Norm + RoPE + Layer-0 V-Res + Head Gate │
  │    • Aux-Loss-Free MoE (1 shared + 32 routed ReLU², top-3)│
  └───────────────────────────────────────────────────────────┘
        │
        ▼
  Coda (2 dense blocks) ─▶ RMSNorm ─▶ lm_head (Base LM)
                                   └─▶ concat[mean, last] ─▶ MLP(2h→h→5) (Curator)
```

Key empirical takeaways from our ablations (full tables in [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md)):
1. **Drop auxiliary early-exit loss (`aux_loop_weight=0.0`):** Removing the intermediate coda+vocab loss pass accelerates training by **`+53%`** with slightly better BPB (`-0.00143`), and brings pure `K=3` to an exact iso-FLOP tie with `K=1` (`-0.00005` Macro BPB, `-0.0254` on math) while giving substantial per-parameter capacity savings.
2. **Pretraining drives the looping gain in curation:** On the 5-axis `C1` curation benchmark, looping `K=1 → K=3` lifts Val Spearman `ρ` by **`+0.0234`** on pretrained `34M` weights vs **`+0.0007`** on random-init weights.
3. **All-Sentinel 2-stage cascade:** Running `Sentinel-Curator-34M` at `K=1` (`460 docs/s`) to keep the top `35–50%` of raw documents, then rescoring survivors with `Sentinel-Curator-222M` at `K=3`, retains **`96–100%`** of top-25% high-IQ documents while cutting compute by more than half.

### Negative Results (What We Tried and Killed)

Full ledger with numbers, reasons, and *"revisit when"* conditions: [`docs/HYPOTHESES.md`](docs/HYPOTHESES.md).

- **Auxiliary early-exit loop loss (`aux_loop_weight=0.15`):** Taxed `K=3` by ~50% training FLOPs so `K=1` beat `K=3` across all 4 domains (`-0.0395` BPB). Dropping `aux_loop_weight → 0.0` gave **`+53%` training speed** at `-0.0014` BPB and brought pure `K=3` to an exact iso-FLOP tie with `K=1`.
- **Factorized rank-128 tied embeddings (`V×128`, `128↔256`):** Doubling core MLP width at exact `0`-param delta hurt Macro BPB (`+0.0030`, choking `wikipedia` by `+0.0159`) and slowed training by `-18%`.
- **Finer `64×128` top-6 MoE at `d=256`:** Regressed Macro BPB by `+0.009` vs `32×256` top-3.
- **Variable-depth `K ~ U{2,3,4}` at `34M` scale:** Stabilized `K=6` drift `6.5×`, but still peaked at `K=3` and did not unlock test-time scaling gains at small scale.
- **Dropping `x0` loop injection, hashed bigram embeddings, small-scale MTP, and synthetic math-code splicing:** All regressed or failed to beat controls on unbiased holdout BPB.
- **Separating web filters on aggregate benchmarks at `91M / 2B`:** Every top-30% web filter (`FineWeb-Edu`, `DCLM`, and all 5 Sentinel axes) landed within `~1pp` `avg_core8` (`40.3–41.3%`) against a `~0.6pp` paired seed SD, with all arms near chance on `MMLU-Cloze`.
- **Gating small-LM curation on `BoolQ`:** Yes-rate collapse (`33.6% → 94.6%` predicted-yes across paired seeds of `fineweb_edu`, where `gold-yes = 62.5%`) produces `>13pp` accuracy swings unrelated to comprehension.
- **Test-time depth extrapolation beyond trained `K=3` on fixed-`K` `91M` models:** Evaluating `L-M` at `K=4` drops `ProcGen-ICL v1b` by **`-10.76pp`** (`-8.56 / -12.96`) on both seeds.
- **Rescuing world-knowledge commonsense (`CSQA`) via `K=3` looping or `300M`-token mid-training anneal (`P2`):** `L-M` leaves `CSQA` unchanged (`-0.0283` vs `D-W`, identical to `D-M`'s `-0.0275`), and `P2` failed its `CSQA` (`-0.0195`), `LAMBADA` (`-1.53pp`), and `core7` (`-0.35pp`) gates.
- **Unmasked cross-corpus Pile prose BPB comparisons against FineWeb:** FineWeb strips `\n\n` (`9 / 50M` vs `214K / 50M` in `iqmix_v1`), creating fake `-0.02` to `-0.03` prose BPB gains that flip sign (`+0.014`..`+0.029`) when `187,187` is masked.

---

## Quickstart

### Install

```bash
git clone https://github.com/calebtt/sentinel-looped-moe.git
cd sentinel-looped-moe
pip install -e .
```

### 1. Run a SentinelLooped-MoE Base LM (with Test-Time Depth `K`)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "calebt9990/sentinel-looped-moe-222m-a70m"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    repo,
    dtype=torch.bfloat16,  # or torch.float32 on CPU / older GPUs
    trust_remote_code=True,
).to("cuda").eval()

ids = tok("def is_prime(n: int) -> bool:\n", return_tensors="pt")["input_ids"].to("cuda")
out = model.generate_text(ids, max_new_tokens=64, temperature=0.0, num_loops=3)
print(tok.decode(out[0], skip_special_tokens=True))
```

### 2. Score Documents with a Sentinel C1 Data Curator

```python
import torch
from transformers import AutoModel, AutoTokenizer

repo = "calebt9990/sentinel-curator-222m-a70m-c1"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
curator = AutoModel.from_pretrained(repo, trust_remote_code=True).to("cuda").eval()

docs = [
    "Prove that if KL(p || q) = 0 for discrete distributions p, q, then p = q everywhere.",
    "Copyright 2024 Example Corp. Licensed under the Apache License, Version 2.0.",
]
scores = curator.score_texts(docs, tok, tracks="MATH", num_loops=3)
for s in scores:
    print(s)
```

### 3. Curate a Corpus with the Two-Stage All-Sentinel Cascade CLI

```bash
python scripts/score_corpus.py \
  --input corpus.jsonl \
  --output curated.jsonl \
  --track MATH \
  --stage1-model calebt9990/sentinel-curator-34m-a19m-c1 \
  --stage1-loops 1 \
  --stage1-keep-frac 0.50 \
  --stage2-model calebt9990/sentinel-curator-222m-a70m-c1 \
  --stage2-loops 3 \
  --min-score 3.5
```

### 4. Generate & Run Format-Neutral `ProcGen-ICL` (`v1b` Primary / `v1` Secondary)

```bash
# Generate & verify deterministic 3,000-item format-neutral v1b suite on CPU
python scripts/procgen_icl.py --variant v1b --generate-only --suite-path procgen_icl_v1b.json

# Evaluate any HF causal LM in exact IEEE fp32 (with optional --loop-sweep for looped models)
python scripts/procgen_icl.py \
  --variant v1b \
  --suite-path procgen_icl_v1b.json \
  --model calebt9990/sentinel-looped-moe-222m-a70m \
  --loop-sweep 1 2 3 4 \
  --output-json procgen_v1b_results.json
```

---

## Repository Layout

```
sentinel-looped-moe/
├── sentinel_moe/
│   ├── configuration_sentinel.py   # SentinelConfig & SentinelCuratorConfig (incl. Engram config)
│   ├── engram.py                   # DeepSeek-style O(1) canonical N-gram conditional memory module
│   ├── modeling_sentinel.py        # SentinelForCausalLM, SentinelCuratorModel, Engram fire-count guards
│   └── muon.py                     # Batched 2D/3D Muon NS-5 + AdamW hybrid optimizer (bf16/fp32 safe)
├── scripts/
│   ├── score_corpus.py             # 1-stage / 2-stage cascade corpus curation CLI
│   ├── train_m1_screen.py          # Controlled M1/Phase-2/C1 Engram dense & looped (2+8xK+2) trainer
│   ├── eval_m1_screen.py           # Exact IEEE fp32 holdout BPB, lm-eval & K-sweep evaluator
│   └── procgen_icl.py              # Standalone ProcGen-ICL (v1b/v1) generator & exact fp32 evaluator
├── docs/
│   ├── HYPOTHESES.md               # Grep-able hypothesis ledger (verdict, numbers, why, revisit-when)
│   ├── PHASE2_RESULTS.md           # QuRater-1.3B comparison, 8-cell 2x2 factorial, controls & P2 anneal
│   ├── C1_ENGRAM_2SEED_REPORT.md   # Complete 2-seed paired C1 Engram replication report & caveats
│   ├── C1_DIAGNOSTICS.md           # C1 layer ablations, gate telemetry, occupancy, collision & gold/dist split
│   ├── HYBRID_TEXT_DIFFUSION_LEDGER.md # Master $0 V100 ledger (H0 TiDAR, H1 S0 ADS/Matched-AR/Tree/ECAD, H2 Plan-KV, H3 Beams/DP-SMC, J-A, J-B)
│   └── RESEARCH_LOG.md             # Full ablation tables, negative results, curator & OOD audits
├── results/
│   └── pr7_engram_hybrid/          # Leak-free raw JSON ledgers for C1 Engram & all H0/H1/H2/H3/J-A/J-B runs
├── tests/
│   ├── test_engram.py              # Engram causality, W0 parity, FLOPs/routing, fire-count & early kill-gate tests
│   ├── test_smoke.py               # Architecture, MoE, Muon, M1/looped trainer & eval smoke tests
│   └── test_procgen_icl.py         # ProcGen-ICL v1b format neutrality, determinism, balance & scoring tests
├── pyproject.toml
└── LICENSE                         # Apache-2.0
```

---

## License

Apache-2.0. Use, modify, fine-tune, and redistribute freely.
