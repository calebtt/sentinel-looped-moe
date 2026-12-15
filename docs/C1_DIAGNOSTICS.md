# Stage C1 Engram `2.000B` Diagnostic Ablations (Local V100, Exact IEEE `fp32`)

Raw JSON ledger: [`results/pr7_engram_hybrid/c1_diagnostics.json`](../results/pr7_engram_hybrid/c1_diagnostics.json) · 2-Seed Replication: [`docs/C1_ENGRAM_2SEED_REPORT.md`](C1_ENGRAM_2SEED_REPORT.md)

## 1. Inference Layer Ablation (`L2` vs `L6` vs Both Off) & Gate Telemetry

| Config | FineWeb BPB ↓ (`Δ` vs Both On) | Wiki Overall BPB ↓ | Wiki `entity_cont` BPB ↓ (`Δ`) | Wiki `non_entity` BPB ↓ (`Δ`) |
|---|---:|---:|---:|---:|
| Both ON (`L2 + L6`) | 1.13413 (`+0.00000`) | 1.13716 | 1.12166 (`+0.00000`) | 1.09877 (`+0.00000`) |
| Only `L2` ON (`L6` zeroed) | 1.15815 (`+0.02402`) | 1.16230 | 1.23540 (`+0.11374`) | 1.11236 (`+0.01359`) |
| Only `L6` ON (`L2` zeroed) | 1.19893 (`+0.06480`) | 1.18565 | 1.21636 (`+0.09470`) | 1.14124 (`+0.04247`) |
| Both OFF (`L2, L6` zeroed) | 1.22446 (`+0.09033`) | 1.21592 | 1.32413 (`+0.20247`) | 1.16185 (`+0.06308`) |

**Gate `alpha` & Residual Norm `||y||/||h||` (`pile_wikipedia`, 64 blocks):**

| Layer | `alpha` All (mean ± std) | `alpha` `ent_cont` vs `non_ent` | `\|\|y\|\|/\|\|h\|\|` `ent_cont` vs `non_ent` |
|---|---:|---:|---:|
| `layer_2` | 0.2278 ± 0.2132 | 0.2854 vs 0.2189 (`1.30×`) | 0.2174 vs 0.1971 |
| `layer_6` | 0.1005 ± 0.2635 | **0.2286 vs 0.0802 (`2.85×`)** | 0.2086 vs 0.1266 |

## 2. Table Occupancy (`2.000B`), Hash Collision Rate (`20M`), & Train-Overlap Split

**Full `2.000B` Trained Slot Occupancy (exact nonzero rows in zero-init `engram_table`):**

| Layer | Total Slots | Overall Occ% | 2-Gram Prime / Occ% | 3-Gram Prime / Occ% |
|---|---:|---:|---:|---:|
| `layer_2` | 1,563,102 | 100.00% | 65,138 / 100.00% | 130,249 / 100.00% |
| `layer_6` | 1,563,534 | 100.00% | 65,170 / 100.00% | 130,271 / 100.00% |

**`20M`-Token `iqmix_v1` Canonical N-Gram Collision Stats** (canonical vocab `32,703`):
- **2-Gram (`L2` head 0, `P=65,111`):** `2,858,662` unique 2-grams, load factor `43.90`, occupied `100.00%`, colliding slots `100.00%` (`43.90` n-grams/occ slot).
- **3-Gram (`L2` head 8, `P=130,211`):** `9,676,203` unique 3-grams, load factor `74.31`, occupied `100.00%`, colliding slots `100.00%` (`74.31` n-grams/occ slot).

**`Pile-Wiki entity_continuation` BPB Gain (`C1 − D-M s42`) Split by `20M`-Token `iqmix_v1` Overlap:**

| Slice | Tokens (% of `ent_cont`) | `C1 s42` BPB | `D-M s42` BPB | `Δ (C1 − D-M)` ↓ |
|---|---:|---:|---:|---:|
| `ent_cont` ALL | 33,432 (100.0%) | 1.12166 | 1.17322 | **`-0.05156`** |
| `ent_cont` lookup 2-gram `(c_{t-1}, c_t)` SEEN | 23,706 (70.9%) | 1.07821 | 1.12832 | **`-0.05011`** |
| `ent_cont` lookup 2-gram `(c_{t-1}, c_t)` UNSEEN | 9,726 (29.1%) | 1.23170 | 1.28692 | **`-0.05522`** |
| `ent_cont` lookup 3-gram `(c_{t-2}, c_{t-1}, c_t)` SEEN | 7,168 (21.4%) | 0.86069 | 0.91245 | **`-0.05175`** |
| `ent_cont` lookup 3-gram `(c_{t-2}, c_{t-1}, c_t)` UNSEEN | 26,264 (78.6%) | 1.20656 | 1.25805 | **`-0.05149`** |
| `ent_cont` target pair `(c_t, c_{t+1})` SEEN | 22,793 (68.2%) | 0.88685 | 0.93902 | **`-0.05217`** |
| `ent_cont` target pair `(c_t, c_{t+1})` UNSEEN | 10,639 (31.8%) | 1.51087 | 1.56141 | **`-0.05054`** |
| `non_ent` lookup 3-gram SEEN | 78,693 (—) | 1.10310 | 1.11509 | **`-0.01199`** |
| `non_ent` lookup 3-gram UNSEEN | 122,972 (—) | 1.09571 | 1.11168 | **`-0.01597`** |

## 3. Gold vs Distractor BPB Delta (`C1 s42` vs `D-M s42`)

| Suite | Model | Acc% | Margin ↑ | Gold BPB ↓ | Mean Dist BPB ↓ | Best Dist BPB ↓ |
|---|---|---:|---:|---:|---:|---:|
| TriviaQA (500) | `C1_s42` | 43.20% | -0.28690 | 2.16836 | 2.57461 | 1.80827 |
| TriviaQA (500) | `DM_s42` | 43.00% | -0.30099 | 2.25390 | 2.65615 | 1.88936 |
| TriviaQA (500) | **`Δ (C1 − D-M)`** | `+0.20pp` | `+0.01409` | **`-0.08554`** | **`-0.08154`** | **`-0.08109`** |
| MMLU-Cloze (14,042) | `C1_s42` | 26.63% | -0.18021 | 1.12897 | 1.14896 | 0.99099 |
| MMLU-Cloze (14,042) | `DM_s42` | 26.54% | -0.18405 | 1.14971 | 1.16804 | 1.01026 |
| MMLU-Cloze (14,042) | **`Δ (C1 − D-M)`** | `+0.09pp` | `+0.00384` | **`-0.02074`** | **`-0.01908`** | **`-0.01927`** |

## 4. Exact `lm-eval` Task Breakdown (`core7` Excludes `BoolQ`)

`core7 = mean(arc_e, arc_c, hellaswag, piqa, winogrande, openbookqa, sciq)` excludes `BoolQ`. `avg_core9 = mean(core7 + boolq + lambada)`. `core8_no_boolq = mean(core7 + lambada)`.

| Model | Holdout BPB ↓ | `core7` (NO BoolQ) ↑ | `core8` (`core7`+LAMBADA) ↑ | `avg_core9` (w/ BoolQ) ↑ | `BoolQ` (collapsed) | `LAMBADA` ↑ |
|---|---:|---:|---:|---:|---:|---:|
| `C1_s42` | 1.13961 | **43.22%** | **41.33%** | 43.02% | 61.31% | 28.14% |
| `DM_s42` | 1.15587 | **42.69%** | **40.64%** | 42.45% | 59.33% | 26.33% |
| `DM_s137` | 1.15422 | **43.01%** | **41.06%** | 42.91% | 61.77% | 27.42% |
| `DM_2seed` | 1.15504 | **42.85%** | **40.85%** | 42.68% | 60.55% | 26.88% |
| `LM_s42` | 1.13980 | **42.99%** | **41.35%** | 42.89% | 60.80% | 29.90% |
| `DW_s42` | 1.11352 | **43.69%** | **41.86%** | 41.85% | 47.83% | 29.09% |
| `DW_s137` | 1.11258 | **43.93%** | **42.12%** | 43.50% | 61.01% | 29.42% |
| `DW_2seed` | 1.11305 | **43.81%** | **41.99%** | 42.67% | 54.42% | 29.26% |

## 5. Runtime Verification of `engram_layers=[2, 10]` in `2+8×3+2` Looped Forward

Enforced by `_finalize_engram_fire_check` in [`sentinel_moe/modeling_sentinel.py`](../sentinel_moe/modeling_sentinel.py) and unit-tested in [`tests/test_engram.py`](../tests/test_engram.py):
- **`eval()` (`K=3`):** `{'2': 1, '10': 1}` (total = `2` fires/forward — strictly outside the core loop).
- **`encode_hidden()` (`K=3`):** `{'2': 1, '10': 1}` (total = `2`).
- **`train()` (`aux_loop_idx=-1`):** `{'2': 1, '10': 1}` (total = `2`).
- **`train()` (`aux_loop_idx=1, aux_loop_weight=0.2`):** `{'2': 1, '10': 2}` (total = `3` — coda `L10` runs once on `aux_hidden` and once on final `K-1`).
- **Core-layer rejection (`engram_layers=[3, 10]`):** rejected at config/init validation so O(1) lookup runs once per token, never inside the core loop.
