# Phase-2 Results: QuRater-1.3B Comparison, Complete 2-Seed `2×2` Factorial (`Arch × Data`), Format Controls & Mid-Training Anneal

All evaluations below use exact IEEE `float32` (`NVIDIA_TF32_OVERRIDE=0`, `allow_tf32=False`) with zero synthetic or distilled training data.

---

## 1. QuRater-1.3B 10,000-Doc Shard-0 Head-to-Head & Same-GPU A100 Throughput

Direct rank-correlation, top-30% overlap, and same-GPU Colab A100-SXM4-40GB (`bf16`, `max_length=512`) throughput comparison against [`princeton-nlp/QuRater-1.3B`](https://huggingface.co/princeton-nlp/QuRater-1.3B) (`1,279,895,552` dense params = `37.0×` total / `66.1×` active vs `Sentinel-34M`, 4 axes) on the first `10,000` documents of `HuggingFaceFW/fineweb` `sample/10BT` Shard 0 (`000_00000.parquet`, exact row-ID aligned to `calebt9990/sentinel-fineweb10bt-scores`; throughput measured on the identical `4,096`-doc subset `sha256=6678c65860927e1f`):

### A. Same-GPU A100-SXM4-40GB Throughput & Peak VRAM (`bf16`, `max_length=512`)

| Classifier | Total / Active Params | Axes / Pass | Mode / Batch | Docs/s (mean ± sd) | Peak VRAM Alloc | Speedup vs QuRater (Docs/s) | Axis-Scores/s vs QuRater |
|---|---:|---:|---|---:|---:|---:|---:|
| **Sentinel-34M (`K=1`)** | `34.56M` / `19.35M` | **5** | eager `bs=256` | **`2,808.1 ± 13.9`** | `2,458.2 MiB` | **`17.44×`** | **`21.79×`** |
| **FineWeb-Edu 109M (BERT)** | `109.48M` / `109.48M` | **1** | eager `bs=256` | `1,862.7 ± 0.5` | `3,552.4 MiB` | `11.57×` | `2.89×` |
| **QuRater-1.3B (best eager)** | `1.28B` / `1.28B` | **4** | eager `bs=64` | `161.1 ± 0.5` | `4,030.8 MiB` | `1.00×` | `1.00×` |
| **Sentinel-34M (`torch.compile`)** | `34.56M` / `19.35M` | **5** | compiled `bs=256` | **`7,182.5 ± 18.3`** | **`1,180.5 MiB`** | **`33.90×`** | **`42.37×`** |
| **FineWeb-Edu 109M (`torch.compile`)** | `109.48M` / `109.48M` | **1** | compiled `bs=256` | `2,028.0 ± 3.5` | `2,032.9 MiB` | `9.57×` | `2.39×` |
| **QuRater-1.3B (`torch.compile`)** | `1.28B` / `1.28B` | **4** | compiled `bs=128` | `211.9 ± 0.4` | `5,159.3 MiB` | `1.00×` | `1.00×` |

At compiled steady state on A100, `Sentinel-34M` runs **`33.90×`** faster in docs/s (**`42.37×`** faster per axis-score) at **`4.4×` lower peak VRAM** (`1,180.5` vs `5,159.3 MiB`).

### B. Best Match per QuRater-1.3B Axis (`N = 10,000` Shard-0 Docs)

| QuRater-1.3B Axis | Best `Sentinel-34M` Axis (`ρ` / Jaccard / Top-30% Overlap%) | `FineWeb-Edu 109M` (`ρ` / Jaccard / Overlap%) | `DCLM` fastText (`ρ` / Jaccard / Overlap%) |
|---|---|---|---|
| `Writing Style` | `sentinel_overall` (`+0.328` / `0.281` / `43.9%`) | **`+0.339`** / `0.272` / `42.8%` | `+0.173` / `0.211` / `34.9%` |
| `Required Expertise` | **`sentinel_knowledge`** (`+0.766` / `0.540` / `70.1%`) | `+0.686` / `0.452` / `62.3%` | `+0.367` / `0.294` / `45.4%` |
| `Facts and Trivia` | `sentinel_signal` (`+0.584` / `0.392` / `56.4%`) | **`+0.615`** / `0.418` / `59.0%` | `+0.241` / `0.241` / `38.9%` |
| `Educational Value` | `sentinel_knowledge` (`+0.620` / `0.432` / `60.3%`) | **`+0.712`** / `0.500` / `66.7%` | `+0.234` / `0.251` / `40.1%` |

**Honest takeaways & scope caveat:**
- `sentinel_knowledge` (`knowledge_importance`, `19.35M` active) beats `FineWeb-Edu 109M` on `QuRater:Required Expertise` (`ρ = +0.766` / `70.1%` overlap vs `+0.686` / `62.3%`).
- `FineWeb-Edu 109M` leads on `QuRater:Educational Value` (`+0.712` vs `+0.620`) and `QuRater:Facts and Trivia` (`+0.615` vs `+0.584`).
- `QuRater-1.3B`'s 4 axes are more mutually orthogonal (`ρ = 0.425–0.735`) than `Sentinel-34M`'s 5 axes (`ρ = 0.723–0.972`).
- Downstream `2.0B`-token LM pretraining was not run for `QuRater-1.3B`.

---

## 2. Phase-2 Complete 2-Seed Paired `2×2` Factorial (`Arch × Data`, `8/8` Cells)

**Experimental specification (must stay attached to every result below):**
- **Models:** `91.28M` unique parameters — Dense `D` (`12L`, `91,271,504` params) vs Looped `L` (`2+8×3+2`, `eff_L=28`, `91,277,272` params [`+0.0063%`], fixed `K=3`, `loop_clamp_idx=2`), costing **`1.90×` training AND inference FLOPs** (`1.130` vs `0.595 GF/tok`). Per-parameter parity is exact; **iso-FLOP parity is untested** in this matrix.
- **Data & Training:** Exact `2.000B` tokens (1 epoch, zero repetition), 2 paired seeds (`42`, `137`), bit-identical initial weights `W_0(seed)` within architecture (`L-W == L-M`: `s42 = 1803b3da448fc48f`, `s137 = 011313a1d58322d4`), `skipped_steps=0` on all 8 cells, exact IEEE `fp32` evaluation (`allow_tf32=False`).
- **Diets:**
  - `W` (`fineweb_edu`): FineWeb-10BT top-30% (`shards 000..013`, holdout `014` excluded).
  - `M` (`iqmix_v1`): **Hand-built organic domain mix** (`50%` FineWeb-Edu top-30%, `25%` OpenWebMath, `15%` `codeparrot-clean-train`, `5%` Proof-Pile-2 `algebraic-stack`, `5%` preamble-stripped Proof-Pile-2 `arxiv-math`; strictly zero synthetic/distilled data; extended 13-word-gram decontamination against all 12 M1 benchmarks, `LAMBADA`, all E3 tasks, and all 10 E1 Pile eval caches). **`iqmix_v1` was NOT selected by the Sentinel or QuRater curators.**
- **Primary probe:** Format-neutral `ProcGen-ICL v1b` (`scripts/procgen_icl.py`, `5 × 500 = 2,500` non-math items measuring **in-context retrieval and pattern induction** with zero `\n\n`, `->`, `=`, `[`, `]`; `arith_2d` reported separately and excluded from the non-math mean). Secondary symbolic `v1` is reported alongside it.

### A. Complete 2-Seed Means ± Paired SE (`D-W`, `D-M`, `L-W`, `L-M`, `P2`) & Interaction `I`

*(Interaction `I = (L-M − D-M) − (L-W − D-W)`. All Pile BPB rows use the `187,187` blank-line mask; see Section 3. `lm-eval` MMLU sits at `23–24%`—below 25% random chance—and is not cited as a capability signal; `MMLU-Cloze` sits near chance at `~26.6%`.)*

| Metric | `D-W` (Dense Web) | `D-M` (Dense Mix) | `L-W` (Loop Web) | `L-M` (Loop Mix) | `P2` (300M Anneal) | `L-W − D-W` | `L-M − D-M` | **Interaction `I` (`s42` / `s137`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ProcGen-ICL v1b` Non-Math Acc% ↑** | 39.42 ± 0.26 | 52.76 ± 0.20 | 40.38 ± 0.38 | **57.54 ± 0.10** | 48.70 ± 1.74 | +0.96 ± 0.64 | +4.78 ± 0.30 | **+3.82 ± 0.94pp** (+4.76 / +2.88) |
| **`ProcGen-ICL v1b` Non-Math Margin ↑** | 0.11535 ± 0.00078 | 0.27180 ± 0.01213 | 0.11377 ± 0.01293 | **0.33315 ± 0.00221** | 0.21644 ± 0.01466 | -0.00158 ± 0.01215 | +0.06135 ± 0.01434 | **+0.06293 ± 0.02650** (+0.08943 / +0.03643) |
| `ProcGen-ICL v1` Non-Math Acc% *(sec.)* | 43.16 ± 0.84 | 55.30 ± 2.42 | 42.48 ± 0.20 | 58.40 ± 0.12 | — | -0.68 ± 1.04 | +3.10 ± 2.54 | +3.78 ± 3.58pp (+0.20 / +7.36) |
| `ProcGen-ICL v1` Non-Math Margin *(sec.)* | 0.16051 ± 0.00242 | 0.29170 ± 0.01466 | 0.15364 ± 0.00940 | **0.35025 ± 0.00748** | — | -0.00686 ± 0.00697 | +0.05854 ± 0.00717 | **+0.06540 ± 0.00020** (+0.06521 / +0.06560) |
| `v1b kv_lookup` Acc% | 37.0 ± 2.6 | 64.6 ± 8.2 | 40.0 ± 3.0 | 75.1 ± 1.9 | 62.4 ± 2.4 | +3.0 ± 5.6 | +10.5 ± 10.1 | +7.5 ± 15.7pp (+23.2 / -8.2) |
| `v1b transitive` Acc% | 30.8 ± 1.2 | 43.6 ± 0.8 | 27.1 ± 0.7 | 45.1 ± 1.7 | 39.7 ± 0.9 | -3.7 ± 0.5 | +1.5 ± 2.5 | +5.2 ± 2.0pp (+3.2 / +7.2) |
| `v1b letter_analogy` Acc% | 59.6 ± 2.8 | 76.8 ± 1.8 | 64.3 ± 1.5 | 79.8 ± 1.6 | 70.8 ± 3.2 | +4.7 ± 4.3 | +3.0 ± 3.4 | -1.7 ± 0.9pp (-2.6 / -0.8) |
| `v1b list_ops` Acc% | 46.5 ± 1.5 | 53.6 ± 7.4 | 44.5 ± 1.1 | 61.2 ± 3.0 | 49.7 ± 1.1 | -2.0 ± 2.6 | +7.6 ± 10.4 | +9.6 ± 7.8pp (+1.8 / +17.4) |
| `v1b p_hop` Acc% *(dead ≤410M)* | 23.2 ± 1.2 | 25.2 ± 0.8 | 26.0 ± 0.0 | 26.5 ± 1.7 | 20.9 ± 1.1 | +2.8 ± 1.2 | +1.3 ± 0.9 | -1.5 ± 0.3pp (-1.8 / -1.2) |
| `v1b arith_2d` Acc% *(excl.)* | 23.8 ± 1.8 | 26.4 ± 1.8 | 24.6 ± 1.6 | 24.7 ± 0.3 | 26.6 ± 0.4 | +0.8 ± 3.4 | -1.7 ± 1.5 | -2.5 ± 1.9pp (-4.4 / -0.6) |
| **`core7` ↑** | 43.81 ± 0.12 | 42.85 ± 0.16 | **44.48 ± 0.11** | 43.29 ± 0.31 | 43.45 ± 0.13 | +0.68 ± 0.24 | +0.44 ± 0.15 | -0.23 ± 0.38pp (-0.61 / +0.15) |
| **`LAMBADA` ↑** | 29.26 ± 0.17 | 26.88 ± 0.55 | **30.39 ± 0.19** | 29.52 ± 0.38 | 27.73 ± 0.76 | +1.13 ± 0.36 | +2.64 ± 0.93 | +1.51 ± 0.58pp (+2.08 / +0.93) |
| **`Margin6` ↑** | 0.02701 ± 0.00095 | 0.02250 ± 0.00243 | **0.02782 ± 0.00232** | 0.02613 ± 0.00045 | 0.02522 ± 0.00084 | +0.00081 ± 0.00327 | +0.00363 ± 0.00198 | +0.00282 ± 0.00129 (+0.00153 / +0.00411) |
| `CSQA` Margin *(unrescued)* ↑ | 0.12499 ± 0.00304 | 0.09746 ± 0.00612 | **0.12581 ± 0.00435** | **0.09669 ± 0.00264** | 0.10545 ± 0.00680 | +0.00082 ± 0.00740 | -0.00077 ± 0.00876 | -0.00159 ± 0.00136 (-0.00023 / -0.00295) |
| `ARC-C` / `COPA` Margin ↑ | -0.0386 / +0.0197 | -0.0278 / +0.0122 | -0.0355 / +0.0185 | -0.0207 / +0.0248 | -0.0267 / +0.0191 | +0.0031 / -0.0012 | +0.0072 / +0.0127 | +0.0041 / +0.0138 |
| `MMLU-Cloze` Acc% *(near chance)* | 26.73 ± 0.11 | 26.64 ± 0.11 | 26.76 ± 0.01 | 26.58 ± 0.10 | 26.91 ± 0.12 | +0.03 ± 0.12 | -0.06 ± 0.21 | -0.10 ± 0.33pp |
| FineWeb Holdout BPB ↓ | 1.11305 | 1.15504 | **1.09425** | 1.13877 | 1.13638 | -0.01880 | -0.01627 | +0.00252 |
| **Clean8 Pile BPB ↓** *(excl. `187,187`)* | 1.44977 | 1.10902 | 1.42312 | **1.08968** | 1.13272 | -0.02665 | -0.01934 | +0.00731 |
| `pile_wikipedia` ↓ *(excl. `187,187`)* | 1.14672 | 1.16107 | **1.12657** | 1.14387 | 1.14112 | -0.02015 | -0.01720 | +0.00296 |
| `pile_code` / `math` / `arxiv` ↓ *(excl. `187,187`)* | 1.543 / 1.878 / 2.033 | 0.781 / 1.461 / 1.058 | 1.495 / 1.877 / 1.993 | 0.761 / 1.437 / 1.039 | 0.844 / 1.524 / 1.115 | -0.049 / -0.000 / -0.041 | -0.019 / -0.024 / -0.019 | +0.029 / -0.024 / +0.022 |
| `Deriv5` / `GSM8K` / `HumanEval` BPB ↓ | 1.649 / 1.431 / 2.028 | 0.893 / 1.133 / 0.515 | 1.604 / 1.383 / 1.967 | 0.864 / 1.082 / 0.494 | 0.966 / 1.223 / 0.595 | -0.045 / -0.048 / -0.061 | -0.029 / -0.051 / -0.020 | +0.016 / -0.003 / +0.040 |

### B. Uncertainty Estimators & Paired Item-Level Bootstrap for Interaction `I`

Because `n = 2` paired training seeds (`df = 1`) leaves small-sample uncertainty, we report BOTH across-seed estimators (paired-seed SE and conservative 4-cell mix-SD SE) AND a deterministic `10,000`-resample stratified paired item-level bootstrap over all `2,500` identical non-math items (`5 × 500`; note the item bootstrap fixes the 2 training seeds and measures finite-item evaluation uncertainty, complementing across-seed SEs). Seed-level uncertainty dominates (conservative 4-cell SE gives `1.9σ`); with `n = 2` seeds the interaction is suggestive, not established:

| `ProcGen-ICL` Endpoint | `s42` / `s137` | **2-Seed `I`** | Paired-Seed SE (`df=1`) | Conservative 4-Cell Mix-SD SE | Paired Item Bootstrap 95% CI (`N=2,500`) |
|---|---:|---:|---:|---:|---|
| **`v1b` Non-Math Acc% (pp)** | `+4.76` / `+2.88` | **`+3.82pp`** | `± 0.94pp` (`+4.06σ`) | `± 2.03pp` (`+1.89σ`) | **`[+1.68, +5.92]`** (SE `1.08`, `p = 0.0008`) |
| **`v1b` Non-Math Margin** | `+0.08943` / `+0.03643` | **`+0.06293`** | `± 0.02650` (`+2.37σ`) | `± 0.02212` (`+2.85σ`) | **`[+0.04793, +0.07810]`** (SE `0.00766`, `p < 0.0001`) |
| `v1` Non-Math Acc% *(sec., unstable)* | `+0.20` / `+7.36` | `+3.78pp` | `± 3.58pp` (`+1.06σ`) | `± 3.43pp` (`+1.10σ`) | `[+1.74, +5.80]` (SE `1.03`, `p < 0.0001`) |
| **`v1` Non-Math Margin** *(sec.)* | `+0.06521` / `+0.06560` | **`+0.06540`** | `± 0.00020` | — | **`[+0.05175, +0.07931]`** (SE `0.00705`, `p < 0.0001`) |

### C. Key Mechanistic, Trade-Off & Gate Findings (Zero Overclaiming)

1. **Ordinal interaction at `1.90×` FLOPs (NOT a claimed synergy mechanism; iso-FLOP parity is untested):** At `91.28M` unique params (`+0.0063%`) and `2.000B` tokens across 2 paired seeds, organic `iqmix_v1` drives the primary in-context retrieval/pattern-induction gain (`D-M − D-W = +13.34 ± 0.46pp` on `v1b`). Fixed `K=3` looping (`loop_clamp_idx=2`, costing **`1.90×` training and inference FLOPs**) adds **`+4.78 ± 0.30pp`** on the mix vs **`+0.96 ± 0.64pp`** on web, yielding an ordinal interaction `I = +3.82pp` (paired SE `±0.94pp`, conservative 4-cell SE `±2.03pp`, item bootstrap 95% CI `[+1.68, +5.92]`).
2. **Subscale seed swap — NO replicated `kv_lookup` circuit:** `D-M` swaps `kv_lookup` and `list_ops` across seeds (`s42`: `kv 56.4% / list 61.0%`; `s137`: `kv 72.8% / list 46.2%`), whereas `L-M` holds both simultaneously (`s42`: `77.0% / 58.2%`; `s137`: `73.2% / 64.2%`). Consequently, `I_kv = +7.5 ± 15.7pp` (`+23.2 / -8.2pp`) flipped sign across seeds. Multi-hop variable binding (`p_hop`, `26.5%` on `L-M`) remains dead at chance through `410M` scale, and `arith_2d` stays flat (`24.7%`).
3. **Tax rescue splits cleanly (`LAMBADA` matched; `CSQA` unrescued; `L-M` is NOT the best general model):**
   - `LAMBADA`: `L-M` (`29.52%`) **matches** `D-W` (`29.26%`; `+0.26pp` is within noise: `+0.81 / -0.29`), removing `D-M`'s `-2.38pp` penalty (partly via the `+1.13pp` loop main effect already seen on `L-W`).
   - `Margin6` & `CSQA`: `L-M`'s `Margin6` mean (`-0.00088` vs `D-W`) recovers only because `ARC-C` and `COPA` offset **`CSQA` (`-0.0283` vs `D-W`), which is NOT rescued at all** (identical to `D-M`'s `-0.0275`; `I = -0.00159`).
   - `core7`: Order is **`L-W (44.48%) > D-W (43.81%) > L-M (43.29%) > D-M (42.85%)`**.
   - STEM/code BPBs (`pile_code`, `pile_math`, `pile_arxiv`, `GSM8K`, `HumanEval`, `MBPP`): Driven by domain data (`iqmix_v1`), not architecture interaction.
4. **Depth peaks at trained `K=3` (no test-time depth extrapolation):** Evaluating `L-M` across `K=1..4` (`32.74% -> 43.02% -> 57.54% -> 46.78%`) shows a **`-10.76pp` drop at `K=4`** (`s42: -8.56pp`, `s137: -12.96pp`). The fixed-`K` loop behaves as a learned 3-step unroll, not a converging test-time iteration.
5. **Pre-registered dual scorecards:** Under two independent pre-registered audit rubrics, the composite interaction passed **4/4** composite gates (`v1b I >= +3.0pp`, `3/4` live subscales positive, `v1b` margin `I >= 2 SE`, `v1 I >= 0`), while the stricter mechanism + commonsense-rescue rubric **FAILED** (`I_kv` flipped sign and `CSQA` was not rescued).

---

## 3. FineWeb Blank-Line (`187,187`) Formatting Confound Control

FineWeb's HTML text extractor strips consecutive newlines (`\n\n`, tokenized as `187, 187`): the first `50M` tokens of `fineweb_edu.bin` contain only **`9`** occurrences of `187, 187` vs **`214,269`** in `iqmix_v1.bin`. Consequently, unmasked Pile BPB evaluations create spurious apparent gains on prose domains (`wikipedia`, `books`, `web_prose`) simply because `D-W` never saw blank lines during training. Masking target positions where `(prev_tok == 187 and target_tok == 187)` flips all three non-STEM prose domains to the expected prose trade-off (`+0.014` to `+0.029` BPB), while STEM/code domains remain large domain+format gains:

| Pile Domain | Blank-Line Tok% (`187,187`) | Unmasked `D-M − D-W` ΔBPB | **Masked (Excl. `187,187`) ΔBPB** | % of ΔBPB from `187,187` | Excl. ANY `\n` (`187`) ΔBPB |
|---|---:|---:|---:|---:|---:|
| `wikipedia` | 1.543% | -0.03263 | **+0.01435** | **144.0%** | +0.03983 |
| `books` | 1.914% | -0.01968 | **+0.02903** | **247.5%** | +0.03446 |
| `web_prose` | 1.600% | -0.02284 | **+0.02191** | **195.9%** | +0.02581 |
| `pubmed` | 0.719% | -0.14780 | **-0.12131** | 17.9% | -0.11225 |
| `stackexchange` | 1.589% | -0.56993 | **-0.48625** | 14.7% | -0.44342 |
| `math` | 0.000% | -0.41641 | **-0.41641** | 0.0% | -0.35181 |
| `code` | 0.895% | -0.80605 | **-0.76222** | 5.4% | -0.72591 |
| `arxiv` | 0.674% | -1.00684 | **-0.97551** | 3.1% | -0.96253 |
| **Clean8 Mean** | — | -0.37809 | **-0.34075** | 9.9% | -0.31543 |

---

## 4. `P2` Dense `300M`-Token Mid-Training Anneal (`FAIL`)

To test whether switching from `FineWeb-Edu` to `iqmix_v1` only during the final `300M`-token cooldown (`1.700B -> 2.000B`, exact iso-token parity with `D-W` and `D-M`) preserves world knowledge while capturing the in-context retrieval lift, we resumed `D-W` `hf_pre_decay` (`s42` and `s137`) with a 50-step optimizer re-warm + linear decay over `300.0M` tokens. An optimizer-reset control annealing on `FineWeb-Edu` (`p2_fwedu_ctrl_s42`) matched `D-W s42` cleanly (`ΔClean8 = +0.00035`, `Δv1b = -0.28pp`, `ΔCSQA = -0.00109`).

**Outcome (`FAIL` on both pre-registered rubrics):**
- `P2` retained `~70%` of `D-M`'s `v1b` lift (`48.70 ± 1.74%`, `+9.28pp` vs `D-W`), passing its `v1b` threshold (`>= +6.7pp` / `>= +6.0pp`) and `Margin6` (`-0.00179`).
- However, `P2` **FAILED** its pre-registered prose and commonsense gates: **`CSQA -0.01954`** (gate `>= -0.010`, `0.10545` vs `0.12499`), **`LAMBADA -1.53pp`** (`-0.60 / -2.45`, gate `>= -1.0pp` / `>= -1.5pp`), and **`core7 -0.35pp`** (gate `>= -0.30pp`).
