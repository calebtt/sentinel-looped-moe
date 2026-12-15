# Hybrid Text-Diffusion & Latent-Prediction Experimental Ledger (`$0` Local V100)

All experiments in this ledger were executed at `$0` on a single local `Tesla V100-SXM2-16GB` (`allow_tf32=False`, exact IEEE `fp32` BPB/NLL evaluation, zero distillation) with pre-registered PASS/KILL gates. All hybrid text-diffusion warm-start runs (`H0`, `H1`, `H2`, `H3`) share the **exact same frozen/starting `C1 Engram s137` checkpoint** (`91.27M` active + `100M` Engram lookup, baseline Holdout BPB `1.13920`, weight SHA256 `29069ec8ad198fac`), the **exact same `0%`-overlap `50.1M`-token unseen tail** of `iqmix_v1` (`stream_prefix_sha256 = d638f5888ddff8a5`), and the **exact same `180` decode prompts** (`60` FineWeb + `60` Wiki + `60` Pile-Code, `max_new_tokens=64`).

**Scope Notice:** All speed, acceptance, and decode-time validity results below are for a **single `91M`-active model (`C1 s137`), single seed, batch-1 decoding on V100 (`sm_70`)**. No claims are made for batch `> 1` serving, larger HBM-bound models (`>= 1B`), or general reasoning improvements.

---

## 1. Master PASS / KILL Scorecard

| Track | Method | AR BPB Tax ↓ | Key Quantitative Result | Pre-Registered Verdict | Raw JSON |
|---|---|---:|---|---|---|
| **H0** | Full-backbone `TiDAR` (`L'=4, α=2.0`) | `+0.00290` (`1.14475` vs `1.14185`) | `2.072` greedy / `1.596` sampled `tok/NFE` (`284.0 tok/s` eager, `1.93×` vs eager `ar_ctrl`); `-0.72pp` `ProcGen v1b` (`57.76%` vs `58.48%`). Beats `mtp4_frozen` (`1.281 tok/NFE`). | **PASS (H0 NFE gate)** — small AR tax, superseded by `S0 ADS` on AR tax | [`h0_tidar_report.json`](../results/pr7_engram_hybrid/h0_tidar_report.json) |
| **H1 (ADS)** | **`S0 ADS`** (`2.22M` rank-16 draft-only LoRA on frozen `C1 s137`) | **`0.00000`** (`1.13920`, bit-identical SHA `29069ec8ad198fac`) | **`2.044` greedy / `1.569` sampled `tok/NFE`** (`98.6%` of full `TiDAR`, `2.443` Code); **`180/180` (`100.0%`) `fp32` exact lossless parity** (`99.06%–99.25%` live `fp16` token agreement). | **PASS on `0.00000` AR tax & `tok/NFE`** · **`KILL` on `91M` equal-eng V100 wall-clock** (see Section 3) | [`h1_ads_ecad_report.json`](../results/pr7_engram_hybrid/h1_ads_ecad_report.json) · [`h1_ads_matched_ar_report.json`](../results/pr7_engram_hybrid/h1_ads_matched_ar_report.json) |
| **H1 (Tree)** | `65`-Slot Path-Causal Tree (`tree_ads`, `tree_mtp`) + live `C1 Engram` | `0.00000` | `tree_ads` `2.096` greedy (`+0.052` vs `ads_L4_chain`), hurt sampled `T=1.0` (`1.371` vs `1.569`), slower wall-clock (`159.9 < 170 tok/s`, `31.6%` pre-draft leaf misses). | **`KILL`** | [`h1_ads_ecad_report.json`](../results/pr7_engram_hybrid/h1_ads_ecad_report.json) |
| **H1 (ECAD)** | `ECAD` (`0.66M` linear readout on frozen `100M` `E_L2, E_L6`) | `0.00000` | Plateaued at `loss = 7.0765` on heavily collided tables; **hurt** `tok/NFE` by `-0.0353` (`-0.0184` Wiki) with `+20.13%` per-NFE overhead (`130.8 tok/s`). | **`KILL`** | [`h1_ads_ecad_report.json`](../results/pr7_engram_hybrid/h1_ads_ecad_report.json) |
| **H2** | `Plan-KV` (`L'=4, r=16`, draft-conditioned exact AR) | `+0.00142` (`1.14327` vs `ar_ctrl 1.14185`) | **`plan_mass = 1.60%` (`< 2%` kill bar)**; `BPB 1.14327 == plan_zeroed (g:=0) 1.14327` to 5 decimals; `ProcGen v1b` `58.92%` vs `58.96%` zeroed. Clean AR ignored stale plan states. | **`KILL`** | [`h2_plankv_report.json`](../results/pr7_engram_hybrid/h2_plankv_report.json) |
| **H3 (Beams)** | `8×4` Free-Slot Checked Causal Lookahead Beams (zero retrain) | `0.00000` | `python_ast` `70.0%` vs `43.0%` `greedy_ar` / `51.0%` `greedy_masked` (behind `ar_smc 78.0%`); `json_brackets` `100.0%` (`N=100` from **10 unique templates**, `1.86×` wall-clock vs `ar_smc 95.0%`); `v1b` `+2.0pp` / `TriviaQA` `-2.0pp` (both noise). | **Scoped syntax-filter pass on toys** (NOT an intelligence claim; see Section 5 caveats) | [`h3_dpsmc_untrained_report.json`](../results/pr7_engram_hybrid/h3_dpsmc_untrained_report.json) |
| **H3 (DP-SMC)** | `DP-SMC` (`K=4, L=4`, untrained & `+ ads_lora_L4.pt`) | `0.00000` | Open NFE ratio `0.267–0.277×` & `ESS/K = 0.569–0.576`, **but collapsed on open syntax even with trained `ADS`**: `python_ast 20.0%` (`11%→20%`), `json_brackets 17.0%` (`29%→17%`) vs `ar_smc 78%/95%` (`mean Δ = -33.88pp`). | **`KILL` on open syntax** | [`h3_dpsmc_untrained_report.json`](../results/pr7_engram_hybrid/h3_dpsmc_untrained_report.json) · [`h3_dpsmc_ads_report.json`](../results/pr7_engram_hybrid/h3_dpsmc_ads_report.json) |
| **J-A / J-A v2** | `DLCM` (`R=4` latent concept model, Flow-JEPA & U-Net v2) | — (`31.8M` from scratch) | `dlcm_det` trailed iso-param `dense` by `+0.380` nats (`pos > 64`), `dlcm_flow` by `+0.607` nats (non-monotonic `K=4/8` worse than trained `K=2`); fixed `dlcm_v2_unet` still trailed by `+0.34869` nats (`noglobal - v2 = +0.07814 < +0.10`). | **`KILL`** | [`ja_dlcm_v1_report.json`](../results/pr7_engram_hybrid/ja_dlcm_v1_report.json) · [`ja_dlcm_v2_report.json`](../results/pr7_engram_hybrid/ja_dlcm_v2_report.json) |
| **J-B** | `LLM-JEPA + SIGReg` (`1.00×` inference FLOPs, `1.57×` train FLOPs) | — (`31.8M` from scratch) | Conditional `P(B\|A)` NLL `2.28740` vs iso-FLOP NTP `2.07843` (`+0.20896` nats worse) and iso-token NTP `2.28091` (`+0.00649` worse); projector partial collapse (`z_std = 0.114`, `jepa_pred R@1 = 0.1%`). | **`KILL`** | [`jb_jepa_sigreg_report.json`](../results/pr7_engram_hybrid/jb_jepa_sigreg_report.json) |

---

## 2. Stage H0: Full-Backbone `TiDAR` vs 4-Head Frozen-Trunk MTP/Medusa

Source: [`results/pr7_engram_hybrid/h0_tidar_report.json`](../results/pr7_engram_hybrid/h0_tidar_report.json)

- **Microbenchmark (`G1`):** `2S` vs `S` training step cost ratio (`seq=512, mbs=4`) = `1.362×` (`L'=4`) / `1.361×` (`L'=8`); eager batch-1 V100 slot latency stayed flat from `1` slot (`6.61 ms`) to `72` slots (`6.68 ms`) because eager Python/kernel launch overhead dominated `91M` compute; oracle-draft speedup vs eager `C1` AR (`145.2 tok/s`) = `3.75×` (`L'=4`) / `7.11×` (`L'=8`).
- **`50M`-Tok Warm-Start Pilot (`G2`, `stream_sha = d638f5888ddff8a5`, exact IEEE `fp32`):**

| Arm | Holdout BPB ↓ | `Δ BPB` vs `ar_ctrl` | `Wiki entity_cont` ↓ | `ProcGen v1b` ↑ | Greedy `tok/NFE` (`tok/s` eager) | Sampled `T=1.0` `tok/NFE` (`tok/s` eager) |
|---|---:|---:|---:|---:|---:|---:|
| `ar_ctrl` | `1.14185` | `+0.00000` | `1.13438` | `58.48%` | `1.000` (`147.4`) | `1.000` (`144.9`) |
| `mtp4_frozen` (`0.00000` tax) | `1.13920` | `-0.00265` | `1.12383` | `57.76%` | `1.281` (`144.2`) | `1.353` (`146.1`) |
| `tidar_L4_a2` | `1.14475` | `+0.00290` | `1.13896` | `57.76%` | `2.072` (`284.0`) | `1.596` (`210.4`) |
| `tidar_L8_a2` | `1.14474` | `+0.00289` | `1.13861` | `55.68%` | `2.087` (`280.4`) | `1.605` (`207.6`) |

*Caveat:* `tidar_L4_a2` incurred a small but real AR tax (`+0.00290` BPB, `-0.72pp` `ProcGen v1b`, single seed), and its `1.93×` wall-clock ratio (`284.0 / 147.4`) was measured in eager mode only (not compiled/CUDA-graphed).

---

## 3. Track 1 (`H1`): `S0 ADS` Zero-AR-Tax Draft LoRA + Matched Equal-Engineering V100 Benchmark

Sources: [`results/pr7_engram_hybrid/h1_ads_ecad_report.json`](../results/pr7_engram_hybrid/h1_ads_ecad_report.json) · [`results/pr7_engram_hybrid/h1_ads_matched_ar_report.json`](../results/pr7_engram_hybrid/h1_ads_matched_ar_report.json)

### 3.1 Zero-AR-Tax Proof & Lossless Parity (`180` Prompts × `64` Tokens = `11,520` Tokens)
- **Frozen `C1 s137` trunk weight SHA256:** `29069ec8ad198fac -> 29069ec8ad198fac` (**bit-identical**); Holdout BPB **`1.13920 -> 1.13920` (`+0.00000` AR tax)**.
- **Adapter (`2.22M` rank-16 draft-only LoRA on `Q/K/V/O + MLP` applied strictly to masked rows, trained on `50M` unseen tokens with forward KL + CE):** reaches **`2.044` greedy / `1.569` sampled `tok/NFE`** (`98.6%` of full-backbone `tidar_L4_a2`; `1.845` FineWeb, `1.937` Wiki, `2.443` Code; commit histogram `{1: 2093, 2: 1544, 3: 1015, 4: 824}`).
- **Full-suite `fp32` lossless parity:** **`180/180` (`100.0%` exact prompt and positional token match, mean prefix `64.0/64.0`)** (`ads_fp32 == ar_fp32`, plus `12/12` `ar_fp32 == eager ar_base`).
- **Live `fp16` greedy agreement:** `ads_cudagraph vs ar_cudagraph = 176/180` (`97.78%` prompts / `99.062%` positional tokens, mean prefix `63.38`); `ads_compile vs ar_compile = 177/180` (`98.33%` / `99.253%`, mean prefix `63.39`); `cudagraph == fused_inplace = 180/180` (`100.0%`) for both AR and ADS. *(Stochastic `T=1.0` uses exact likelihood-ratio rejection sampling; empirical `T=1.0` distributional equivalence was not separately hypothesis-tested beyond unit tests.)*

### 3.2 Matched Equal-Engineering Wall-Clock Speedup (`ADS / AR` at Identical Optimization Tier)

Why equal-engineering baselines are mandatory: comparing `ads_compile` (`522.6 tok/s`) against eager `ar_base` (`128.8 tok/s`) creates a misleading `~4×` mirage because eager `91M` AR is launch-bound (`7.77 ms/NFE`). Once both 1-slot AR and 20-slot ADS use the **identical fused QKV + `F.rms_norm` + precomputed RoPE + static KV/Live-Engram path**, the true `91M` V100 wall-clock picture is:

| Optimization Tier | `AR` Mean/Med `ms/NFE` (`tok/s`) | `ADS` Mean/Med `ms/NFE` (`tok/s`) | Greedy `tok/NFE` | **Greedy Speedup** (Med) | **Sampled `T=1.0`** (`AR` vs `ADS` `tok/s`) | `Δ VRAM` (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `eager` | `7.766 / 7.775` (`128.8`) | `12.638 / 12.637` (`161.7`) | `2.044` | **`1.25×`** (`1.26×`) | **`0.95×`** (`126.8` vs `121.1`) | `+10.0` |
| `fused_inplace` | `3.802 / 3.802` (`263.0`) | `5.965 / 5.967` (`341.4`) | `2.036` | **`1.30×`** (`1.31×`) | **`0.98×`** (`254.2` vs `249.8`) | `+1.5` |
| `cudagraph` (`sm_70`) | `2.765 / 2.765` (`361.7`) | `4.461 / 4.463` (`456.5`) | `2.036` | **`1.26×`** (`1.28×`) | **`0.95×`** (`349.2` vs `331.8`) | `+0.5` |
| **`compile` (fastest)** | **`1.679 / 1.680` (`595.6`)** | **`3.897 / 3.895` (`522.6`)** | `2.037` | **`0.88×`** (`0.88×`) | **`0.65×`** (`559.2` vs `365.1`) | `+0.8` |

- **Per-domain (`compile` mean / median `tok/s`):** `ar_compile` FineWeb `596.3 / 596.4`, Wiki `594.6 / 594.0`, Code `595.9 / 595.5` vs `ads_compile` FineWeb `475.8 / 470.3` (`0.80×`), Wiki `493.0 / 497.2` (`0.83×`), Code `621.1 / 651.2` (`1.04×`).
- **Pre-registered equal-engineering gate (`PASS >= 1.50× greedy & >= 1.20× sampled`; `KILL < 1.30× greedy`):** **`KILL` at `91M` on V100.** Once kernel launch overhead is stripped, compiled 1-slot `91M` AR runs in `1.68 ms/NFE` (`595.6 tok/s`), whereas 20-slot `ADS` (rank-16 LoRA + 16-row `lm_head` + masked SDPA) takes `3.90 ms/NFE` (`2.32×` per-NFE cost), canceling out its `2.04 tok/NFE` gain. `S0 ADS` remains a valid `0.00000`-AR-tax `2.04 tok/NFE` drafter whose wall-clock payoff requires a larger, genuinely HBM-bandwidth-bound backbone (`>= 1B`).

### 3.3 `65`-Slot Path-Causal Tree & `ECAD` Linear Engram Readout (Both `KILL`)

| Mode (`0.00000` AR Tax, Eager V100) | Greedy `tok/NFE` | Greedy `tok/s` | FineWeb / Wiki / Code `tok/NFE` | Sampled `T=1.0` `tok/NFE` (`tok/s`) | Pre-Draft Hit | Gate Verdict |
|---|---:|---:|---:|---:|---:|---|
| `ar_base` | `1.000` | `129.8` | `1.000 / 1.000 / 1.000` | `1.000` (`127.6`) | — | Baseline |
| `ads_L4_chain` | `2.044` | `164.9` | `1.845 / 1.937 / 2.443` | `1.569` (`123.4`) | — | Reference |
| `tree_mtp` (`33` nodes) | `1.658` | `146.6` | `1.701 / 1.641 / 1.635` | `1.346` (`117.5`) | `100.0%` | `KILL` |
| `tree_ads` (`33` nodes + `32` pre-draft = `65` slots) | `2.096` | `159.9` | `1.928 / 1.988 / 2.444` | `1.371` (`97.6`) | `68.4%` | **`KILL`** (`< 170 tok/s`) |
| `ecad_tree` (`+ 0.66M` readout, `λ = 0.15`) | `2.061` | `130.8` | `1.920 / 1.969 / 2.343` | `1.382` (`79.6`) | `65.6%` | **`KILL`** (`-0.035 tok/NFE`, `+20.1%` overhead) |

---

## 4. Track 2 (`H2`): `Plan-KV` Draft-Conditioned Exact AR (`KILL`)

Source: [`results/pr7_engram_hybrid/h2_plankv_report.json`](../results/pr7_engram_hybrid/h2_plankv_report.json)

Trained `plankv_L4_r16` (`L'=4, r=16`, upper layers `L6..11` gated cross-attention from clean AR tokens to strictly past block plans `P_b` via zero-init `tanh(g_l)`) for `50M` unseen tokens (`stream_sha = d638f5888ddff8a5`, exact Stage-H0 `_warmstart_lr_mult` schedule):
- **Holdout BPB (IEEE `fp32`):** `1.14327` vs `ar_ctrl 1.14185` (`+0.00142` worse) — and **`plan_zeroed (g_l := 0)` = `1.14327` (`+0.00000` difference to 5 decimals)**.
- **Plan attention mass (`L6..11`):** `1.99%, 1.22%, 0.88%, 1.76%, 1.09%, 2.64%` (**mean `1.60%`**, below the `< 2%` pre-registered kill bar); `|tanh(g_l)| = 0.0109`.
- **`ProcGen-ICL v1b`:** `58.92%` active vs `58.96%` `plan_zeroed` (`-0.04pp`).
- **Free-draft decode:** `1.763` greedy / `1.330` sampled `tok/NFE` (strictly dominated by `S0 ADS` `2.044 / 1.569`).
- **Diagnosis:** A pretrained AR trunk ignores stale prefix-only plan states `P_b` during warm-start fine-tuning.

---

## 5. Track 3 (`H3`): `8×4` Checked Causal Lookahead Beams & `DP-SMC` (Frozen `C1 s137`, `0.00000` AR Tax)

Sources: [`results/pr7_engram_hybrid/h3_dpsmc_untrained_report.json`](../results/pr7_engram_hybrid/h3_dpsmc_untrained_report.json) · [`results/pr7_engram_hybrid/h3_dpsmc_ads_report.json`](../results/pr7_engram_hybrid/h3_dpsmc_ads_report.json)

| Benchmark (`N`) | `greedy_ar` | `greedy_masked` | `checked_beams_8x4` | `ar_smc_k4` (`ESS/K`) | `dp_smc_k4` Untrained (`ESS/K`) | `dp_smc_k4` `+ ads_lora_L4` (`ESS/K`) |
|---|---:|---:|---:|---:|---:|---:|
| `python_ast` (`100`) | `43.0%` (`143` t/s) | `51.0%` (`139` t/s) | `70.0%` (`114` t/s, `27.3` NFE) | **`78.0%`** (`58` t/s, `0.90`) | `11.0%` (`8.8` NFE, `0.32`) | `20.0%` (`8.5` NFE, `0.30`) |
| `json_brackets` (`100`, **10 unique templates**) | `36.0%` (`144` t/s) | `55.0%` (`142` t/s) | **`100.0%`** (`63` t/s, `5.1` NFE) | `95.0%` (`34` t/s, `22.0` NFE, `0.86`) | `29.0%` (`5.7` NFE, `0.28`) | `17.0%` (`6.3` NFE, `0.29`) |
| `procgen_v1b` (`200`, 4-choice) | `34.0%` *(unconstrained)* | `53.5%` (`150` t/s) | `55.5%` (`179` t/s) | `54.5%` (`133` t/s, `0.97`) | `52.0%` (`0.87`) | `54.0%` (`0.92`) |
| `triviaqa` (`100`, 4-choice) | *excluded* (`0%` broken extraction) | `43.0%` (`146` t/s) | `41.0%` (`234` t/s) | `45.0%` (`115` t/s, `0.91`) | `45.0%` (`0.81`) | `46.0%` (`0.80`) |

**Strict Claim Scoping & Mandatory Caveats:**
1. **`DP-SMC` (`KILL` on open syntax):** Even after plugging in Track 1's trained `ads_lora_L4.pt` diffusion proposal, factorized `L=4` block proposals collapsed on strict open-ended syntax (`20.0%` Python AST, `17.0%` JSON vs `AR-SMC` `78.0%` / `95.0%`, `mean Δ = -33.88pp`).
2. **`8×4` Checked Beams is a syntactic validity filter on toys, NOT an intelligence result:**
   - `json_brackets` repeats **10 unique templates** across `N=100` (effective `N = 10`), and its `4.3×` NFE ratio (`5.10` vs `21.95`) corresponds to **`1.86×` wall-clock** (`62.7` vs `33.7 tok/s`) because each batched pass evaluates 8 beams.
   - `python_ast` scores `ast.parse` syntactic validity on truncated `32`-token completions (NOT execution / unit-test `pass@1`), and `ar_smc_k4` still wins (`78.0%` vs `70.0%`).
   - An **ordinary 8-wide constrained AR beam search baseline** with the identical checker was NOT run, so the gain cannot yet be attributed specifically to lookahead slots versus beam width + checker.
   - `procgen_v1b` (`+2.0pp` at `N=200`, SE `~3.5pp`) and `triviaqa` (`-2.0pp` at `N=100`, SE `~5pp`) are pure noise.

---

## 6. Earlier `$0` Latent-Prediction Negative Results (`J-A` DLCM & `J-B` LLM-JEPA + SIGReg)

Sources: [`results/pr7_engram_hybrid/ja_dlcm_v1_report.json`](../results/pr7_engram_hybrid/ja_dlcm_v1_report.json) · [`results/pr7_engram_hybrid/ja_dlcm_v2_report.json`](../results/pr7_engram_hybrid/ja_dlcm_v2_report.json) · [`results/pr7_engram_hybrid/jb_jepa_sigreg_report.json`](../results/pr7_engram_hybrid/jb_jepa_sigreg_report.json)

- **`J-A` (`DLCM` fixed `R=4` & `LoopedFlow-JEPA`, `31.8M` iso-param):** Both arms used latent `z` (`G1` swap `Δ_far = +0.1659 / +0.1365` nats), but `dlcm_det` trailed `dense` by `+0.38025` nats (`pos > 64`: `5.42972` vs `5.04947`), `dlcm_flow` trailed by `+0.60708` nats (`5.65655`), and `dlcm_flow` degraded monotonically at `K=4` (`+0.04253`) and `K=8` (`+0.09660`) vs trained `K=2`.
- **`J-A v2` (Fixed Deterministic U-Net / BLT-Lite `DLCM`, `0.956×` FLOPs):** Still trailed `dense` by **`+0.34869` nats** (`5.40166` vs `5.05297`, failing Gate A `<= +0.05`), and removing the global backbone (`dlcm_v2_noglobal`) only cost `+0.07814` nats (failing Gate B `>= +0.10`) -> **`KILL_JA_PERMANENTLY`**.
- **`J-B` (`LLM-JEPA + SIGReg`, `31.8M` `1.00×` inference FLOPs / `1.569×` train FLOPs):** Conditional `P(B|A)` NLL (`2.28740`) was **`+0.20896` nats worse** than iso-FLOP NTP (`2.07843`) and `+0.00649` nats worse than iso-token NTP (`2.28091`); FineWeb NLL (`5.42420`) trailed iso-FLOP NTP (`5.19292`) by `+0.23128` nats; raw backbone `A<->B` retrieval dropped (`9.2%` vs `11.1%` iso-tok / `13.9%` iso-flop), and the JEPA projector suffered partial collapse (`z_std = 0.114`, `jepa_pred pos_cos = neg_cos = 0.9995`, `R@1 = 0.1%`) -> **`KILL`**.
