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

---

## Repository Layout

```
sentinel-looped-moe/
├── sentinel_moe/
│   ├── configuration_sentinel.py   # SentinelConfig & SentinelCuratorConfig
│   ├── modeling_sentinel.py        # SentinelForCausalLM, SentinelCuratorModel, strip_latex_preamble
│   └── muon.py                     # Batched 2D/3D Muon NS-5 + AdamW hybrid optimizer (bf16/fp32 safe)
├── scripts/
│   └── score_corpus.py             # 1-stage / 2-stage cascade corpus curation CLI
├── docs/
│   ├── HYPOTHESES.md               # Grep-able hypothesis ledger (verdict, numbers, why, revisit-when)
│   └── RESEARCH_LOG.md             # Full ablation tables, negative results, curator & OOD audits
├── tests/
│   └── test_smoke.py               # Architecture, MoE, Muon, and curator smoke tests
├── pyproject.toml
└── LICENSE                         # Apache-2.0
```

---

## License

Apache-2.0. Use, modify, fine-tune, and redistribute freely.
