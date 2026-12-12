#!/usr/bin/env python3
"""Standardized M1 evaluation harness for comparing trained data-curation checkpoints.

Runs:
  1. Exact IEEE fp32 (TF32 disabled) holdout cross-entropy & bits-per-byte (BPB) on `fineweb_holdout.bin`.
  2. Standard `lm-eval` FineWeb early-signal zero-shot suite in IEEE fp32 (`NVIDIA_TF32_OVERRIDE=0`,
     `trust_remote_code=True`): `arc_easy`, `arc_challenge`, `hellaswag`, `piqa`, `winogrande`,
     `openbookqa`, `sciq`, `boolq`, `lambada_openai`, `mmlu`.
  3. Writes per-arm JSON and content-hashed `lm-eval` output dirs keyed on exact checkpoint and
     holdout content digests so stale caches are never reused even when checkpoints are overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

# Force PCI_BUS_ID unconditionally before importing torch so parent and child processes agree on GPU order
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_m1_screen import (  # noqa: E402
    compute_holdout_bytes,
    eval_holdout_bpb,
    file_sha256,
    resolve_physical_gpu_id,
)

DEFAULT_TASKS = (
    "arc_easy,arc_challenge,hellaswag,piqa,winogrande,openbookqa,sciq,boolq,lambada_openai,mmlu"
)
CORE9_TASK_NAMES: tuple[str, ...] = (
    "arc_easy",
    "arc_challenge",
    "hellaswag",
    "piqa",
    "winogrande",
    "openbookqa",
    "sciq",
    "boolq",
    "mmlu",
)
CORE9_KEYS: tuple[str, ...] = (
    "arc_e",
    "arc_c",
    "hellaswag",
    "piqa",
    "winogrande",
    "openbookqa",
    "sciq",
    "boolq",
    "mmlu",
)
LMEVAL_IEEE_FP32_BOOTSTRAP = (
    "import runpy, sys, torch; "
    "torch.backends.cuda.matmul.allow_tf32 = False; "
    "torch.backends.cudnn.allow_tf32 = False; "
    "sys.argv = ['lm_eval'] + sys.argv[1:]; "
    "runpy.run_module('lm_eval', run_name='__main__')"
)


def extract_metric(task_res: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for k in keys:
        if k in task_res and task_res[k] is not None:
            return round(100.0 * float(task_res[k]), 2)
    return None


def compute_core9_avg(metrics: dict[str, float | None]) -> tuple[float | None, int]:
    """Return `(avg_core9, n_present)`. Only computes an average when all 9 core tasks are present."""
    vals = [metrics[k] for k in CORE9_KEYS if metrics.get(k) is not None]
    if len(vals) != len(CORE9_KEYS):
        return None, len(vals)
    return round(sum(vals) / float(len(CORE9_KEYS)), 2), len(vals)


def get_lmeval_version() -> str:
    for pkg in ("lm-eval", "lm_eval"):
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "unknown"


def checkpoint_content_digest(ckpt_dir: Path) -> str:
    """Compute a deterministic SHA-256 digest over all non-hidden files recursively under `ckpt_dir`."""
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")
    h = hashlib.sha256()
    files = sorted(
        p
        for p in ckpt_dir.rglob("*")
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(ckpt_dir).parts)
    )
    if not files:
        raise FileNotFoundError(f"No checkpoint files found in {ckpt_dir}")
    for p in files:
        rel = p.relative_to(ckpt_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(file_sha256(p).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()[:24]


def normalize_loop_sweep(loop_sweep: Sequence[int] | None) -> list[int] | None:
    """Validate and deduplicate optional test-time loop counts K (sorted ascending)."""
    if loop_sweep is None:
        return None
    vals: list[int] = []
    for k in loop_sweep:
        ki = int(k)
        if ki < 1:
            raise ValueError(f"--loop-sweep values must be >= 1, got {ki}")
        vals.append(ki)
    if not vals:
        return None
    return sorted(set(vals))


def _eval_config_sig(
    ckpt_dir: Path,
    holdout_bin: Path | None,
    holdout_seqs: int,
    seq_len: int,
    tasks: str,
    batch_size: int,
    seed: int = 1234,
    loop_sweep: Sequence[int] | None = None,
    sweep_lmeval: bool = False,
) -> dict[str, Any]:
    if holdout_bin is not None and not holdout_bin.exists():
        raise FileNotFoundError(f"Holdout bin not found: {holdout_bin}")
    sig: dict[str, Any] = {
        "ckpt": str(ckpt_dir.resolve()),
        "ckpt_digest": checkpoint_content_digest(ckpt_dir),
        "holdout_bin": str(holdout_bin.resolve()) if holdout_bin is not None else None,
        "holdout_digest": file_sha256(holdout_bin)[:24] if holdout_bin is not None else None,
        "holdout_seqs": int(holdout_seqs),
        "seq_len": int(seq_len),
        "tasks": ",".join(sorted(t.strip() for t in tasks.split(",") if t.strip())),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "lm_eval_version": get_lmeval_version(),
        "allow_tf32": False,
    }
    norm_sweep = normalize_loop_sweep(loop_sweep)
    if norm_sweep is not None:
        sig["loop_sweep"] = norm_sweep
        sig["sweep_lmeval"] = bool(sweep_lmeval)
    return sig


def lmeval_cache_key(eval_sig: dict[str, Any], num_loops: int | None = None) -> str:
    """Hash checkpoint content digest + task list + batch size + seed + lm_eval version + TF32 (+ optional K)."""
    data: dict[str, Any] = {
        "ckpt_digest": eval_sig["ckpt_digest"],
        "tasks": eval_sig["tasks"],
        "batch_size": eval_sig["batch_size"],
        "seed": eval_sig["seed"],
        "lm_eval_version": eval_sig["lm_eval_version"],
        "allow_tf32": eval_sig["allow_tf32"],
    }
    if num_loops is not None:
        data["num_loops"] = int(num_loops)
    payload = json.dumps(data, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_lmeval_env(gpu_idx: int, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build subprocess environment enforcing PCI_BUS_ID GPU mapping and IEEE fp32 (TF32 disabled)."""
    env = dict(os.environ if base_env is None else base_env)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if gpu_idx < 0:
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        env["CUDA_VISIBLE_DEVICES"] = resolve_physical_gpu_id(gpu_idx, env.get("CUDA_VISIBLE_DEVICES"))
    env["NVIDIA_TF32_OVERRIDE"] = "0"
    return env


def _build_lmeval_bootstrap(num_loops: int | None = None) -> str:
    """Return python -c bootstrap script enforcing IEEE fp32 and optional post-load test-time num_loops."""
    if num_loops is None:
        return LMEVAL_IEEE_FP32_BOOTSTRAP
    k = int(num_loops)
    if k < 1:
        raise ValueError(f"num_loops must be >= 1, got {k}")
    return (
        "import runpy, sys, torch\n"
        "from transformers import AutoModelForCausalLM\n"
        "torch.backends.cuda.matmul.allow_tf32 = False\n"
        "torch.backends.cudnn.allow_tf32 = False\n"
        "_orig_fp = AutoModelForCausalLM.from_pretrained.__func__\n"
        "def _patched_fp(cls, *a, **kw):\n"
        "    m = _orig_fp(cls, *a, **kw)\n"
        f"    assert {k} == 1 or getattr(m, 'is_looped', False), 'num_loops>1 requires a looped checkpoint'\n"
        f"    assert {k} <= int(getattr(m.config, 'max_loops', 1)), 'num_loops exceeds model max_loops'\n"
        f"    m.config.num_loops = {k}\n"
        "    return m\n"
        "AutoModelForCausalLM.from_pretrained = classmethod(_patched_fp)\n"
        "sys.argv = ['lm_eval'] + sys.argv[1:]\n"
        "runpy.run_module('lm_eval', run_name='__main__')\n"
    )


def build_lmeval_cmd(
    ckpt_dir: Path,
    tasks: str,
    batch_size: int,
    seed: int,
    use_cuda: bool,
    lm_out: Path,
    num_loops: int | None = None,
) -> list[str]:
    ckpt_str = str(ckpt_dir)
    if "," in ckpt_str:
        raise ValueError(f"Checkpoint path cannot contain commas for lm_eval --model_args: {ckpt_str!r}")
    return [
        sys.executable,
        "-c",
        _build_lmeval_bootstrap(num_loops),
        "--model",
        "hf",
        "--model_args",
        f"pretrained={ckpt_str},dtype=float32,trust_remote_code=True",
        "--tasks",
        tasks,
        "--batch_size",
        str(batch_size),
        "--seed",
        str(seed),
        "--device",
        "cuda:0" if use_cuda else "cpu",
        "--output_path",
        str(lm_out),
    ]


def _lookup_task_res(lm_payload: dict[str, Any], task_name: str) -> dict[str, Any]:
    results = lm_payload.get("results", {})
    if task_name in results and isinstance(results[task_name], dict):
        return results[task_name]
    groups = lm_payload.get("groups", {})
    if task_name in groups and isinstance(groups[task_name], dict):
        return groups[task_name]
    return {}


def validate_arm_name(name: str) -> None:
    if not name or "/" in name or "\\" in name or ".." in name or name in (".",):
        raise ValueError(f"Invalid arm name {name!r}: must be a simple directory-safe identifier")


def _validate_sweep_against_model(
    norm_sweep: list[int],
    is_looped: bool,
    max_loops: int,
    ckpt_dir: Path,
) -> None:
    for k in norm_sweep:
        if not is_looped and k != 1:
            raise ValueError(
                f"--loop-sweep requested K={k} on non-looped checkpoint {ckpt_dir} (is_looped=False)"
            )
        if is_looped and k > max_loops:
            raise ValueError(
                f"--loop-sweep requested K={k} exceeding checkpoint max_loops={max_loops} ({ckpt_dir})"
            )


def _run_lmeval_for_k(
    name: str,
    ckpt_dir: Path,
    arm_out: Path,
    gpu_idx: int,
    tasks: str,
    batch_size: int,
    eval_sig: dict[str, Any],
    force: bool,
    num_loops: int | None = None,
) -> dict[str, Any]:
    lm_out = arm_out / f"lmeval_{lmeval_cache_key(eval_sig, num_loops=num_loops)}"

    def _find_results_jsons(root: Path) -> list[Path]:
        if not root.exists():
            return []
        return sorted(
            p for p in root.rglob("*.json")
            if p.is_file() and (p.name.startswith("results") or p.name == "results.json")
        )

    jsons = [] if force else _find_results_jsons(lm_out)
    if not jsons:
        if force and lm_out.exists():
            shutil.rmtree(lm_out, ignore_errors=True)
        env = build_lmeval_env(gpu_idx)
        use_cuda = torch.cuda.is_available() and gpu_idx >= 0
        cmd = build_lmeval_cmd(
            ckpt_dir, tasks, batch_size, eval_sig["seed"], use_cuda, lm_out, num_loops=num_loops
        )
        k_tag = f" K={num_loops}" if num_loops is not None else ""
        print(
            f"[lm_eval] {name}{k_tag}: running {tasks} on GPU{gpu_idx} (IEEE fp32, allow_tf32=False)...",
            flush=True,
        )
        subprocess.run(cmd, env=env, check=True)
        jsons = _find_results_jsons(lm_out)
    if not jsons:
        shutil.rmtree(lm_out, ignore_errors=True)
        raise RuntimeError(f"lm_eval produced no results*.json under {lm_out}")

    latest_json = max(jsons, key=lambda p: p.stat().st_mtime)
    lm_payload = json.loads(latest_json.read_text())
    metrics: dict[str, Any] = {
        "arc_e": extract_metric(_lookup_task_res(lm_payload, "arc_easy"), ("acc_norm,none", "acc,none")),
        "arc_c": extract_metric(_lookup_task_res(lm_payload, "arc_challenge"), ("acc_norm,none", "acc,none")),
        "hellaswag": extract_metric(_lookup_task_res(lm_payload, "hellaswag"), ("acc_norm,none", "acc,none")),
        "piqa": extract_metric(_lookup_task_res(lm_payload, "piqa"), ("acc_norm,none", "acc,none")),
        "winogrande": extract_metric(_lookup_task_res(lm_payload, "winogrande"), ("acc,none",)),
        "openbookqa": extract_metric(_lookup_task_res(lm_payload, "openbookqa"), ("acc_norm,none", "acc,none")),
        "sciq": extract_metric(_lookup_task_res(lm_payload, "sciq"), ("acc_norm,none", "acc,none")),
        "boolq": extract_metric(_lookup_task_res(lm_payload, "boolq"), ("acc,none",)),
        "lambada": extract_metric(_lookup_task_res(lm_payload, "lambada_openai"), ("acc,none",)),
        "mmlu": extract_metric(_lookup_task_res(lm_payload, "mmlu"), ("acc,none",)),
    }
    avg_core9, n_present = compute_core9_avg(metrics)
    metrics["n_core9_present"] = n_present
    metrics["avg_core9"] = avg_core9
    requested_set = {t.strip() for t in tasks.split(",") if t.strip()}
    if set(CORE9_TASK_NAMES).issubset(requested_set) and avg_core9 is None:
        missing = [k for k in CORE9_KEYS if metrics.get(k) is None]
        shutil.rmtree(lm_out, ignore_errors=True)
        raise RuntimeError(
            f"All 9 core tasks were requested for {name}, but lm_eval output ({latest_json}) "
            f"was missing metrics for: {missing}"
        )
    return metrics


def eval_single_ckpt(
    name: str,
    ckpt_dir: Path,
    out_dir: Path,
    gpu_idx: int,
    holdout_bin: Path | None,
    holdout_seqs: int,
    seq_len: int,
    tasks: str,
    batch_size: int,
    force: bool = False,
    loop_sweep: Sequence[int] | None = None,
    sweep_lmeval: bool = False,
) -> dict[str, Any]:
    validate_arm_name(name)
    norm_sweep = normalize_loop_sweep(loop_sweep)
    if norm_sweep is not None and holdout_bin is None and not (sweep_lmeval and tasks.strip()):
        raise ValueError("--loop-sweep requires --holdout-bin and/or --sweep-lmeval with non-empty --tasks")
    arm_out = out_dir / name
    arm_out.mkdir(parents=True, exist_ok=True)
    eval_sig = _eval_config_sig(
        ckpt_dir,
        holdout_bin,
        holdout_seqs,
        seq_len,
        tasks,
        batch_size,
        loop_sweep=norm_sweep,
        sweep_lmeval=sweep_lmeval,
    )
    res_json = arm_out / "m1_eval_summary.json"
    if not force and res_json.exists():
        cached = json.loads(res_json.read_text())
        if cached.get("eval_config") == eval_sig:
            print(f"[skip] already evaluated {name} with matching config ({res_json})", flush=True)
            return cached
        print(f"[re-eval] checkpoint or eval config changed for {name}; recomputing...", flush=True)

    row: dict[str, Any] = {"arm": name, "ckpt": str(ckpt_dir), "eval_config": eval_sig}
    trained_k: int | None = None
    loop_sweep_out: dict[str, dict[str, Any]] = {}

    # 1. Exact IEEE fp32 holdout BPB (eval_holdout_bpb disables and restores TF32 flags in try/finally)
    if holdout_bin is not None:
        use_cuda = torch.cuda.is_available() and gpu_idx >= 0
        device = torch.device(f"cuda:{gpu_idx}" if use_cuda else "cpu")
        if use_cuda:
            torch.cuda.set_device(device)
        tok = AutoTokenizer.from_pretrained(ckpt_dir, trust_remote_code=True)
        if hasattr(tok, "__len__") and len(tok) > 65536:
            raise ValueError(f"Tokenizer vocab length ({len(tok)}) exceeds uint16 holdout bin capacity (65536)")
        # Cast explicitly via .to(dtype=torch.float32) for transformers 4.45+ and 5.x compatibility
        model = AutoModelForCausalLM.from_pretrained(ckpt_dir, trust_remote_code=True).to(
            device=device, dtype=torch.float32
        )
        max_pos = getattr(model.config, "max_position_embeddings", None)
        if max_pos is not None and seq_len > int(max_pos):
            raise ValueError(f"Requested seq_len={seq_len} exceeds model max_position_embeddings={max_pos}")
        mm = np.memmap(holdout_bin, dtype=np.uint16, mode="r")
        eff_seqs = min(holdout_seqs, len(mm) // seq_len)
        if eff_seqs <= 0:
            raise ValueError(f"Holdout bin {holdout_bin} has only {len(mm):,} tokens (< seq_len={seq_len})")
        total_bytes = compute_holdout_bytes(mm, tok, eff_seqs, seq_len)
        trained_k = int(getattr(model.config, "num_loops", 1))
        if norm_sweep is not None:
            is_looped = bool(getattr(model, "is_looped", trained_k > 1))
            max_loops = int(getattr(model.config, "max_loops", max(trained_k, 1)))
            _validate_sweep_against_model(norm_sweep, is_looped, max_loops, ckpt_dir)
            for k in norm_sweep:
                loss_k, bpb_k = eval_holdout_bpb(model, mm, eff_seqs, seq_len, total_bytes, device, num_loops=k)
                loop_sweep_out[str(k)] = {
                    "num_loops": k,
                    "holdout_loss": round(loss_k, 5),
                    "holdout_bpb": round(bpb_k, 5),
                }
                print(
                    f"[holdout {name} K={k}] loss={loss_k:.4f} | bpb={bpb_k:.5f}",
                    flush=True,
                )
            if str(trained_k) in loop_sweep_out:
                val_loss = loop_sweep_out[str(trained_k)]["holdout_loss"]
                val_bpb = loop_sweep_out[str(trained_k)]["holdout_bpb"]
            else:
                raw_loss, raw_bpb = eval_holdout_bpb(model, mm, eff_seqs, seq_len, total_bytes, device)
                val_loss, val_bpb = round(raw_loss, 5), round(raw_bpb, 5)
            row["trained_num_loops"] = trained_k
            row["loop_clamp_idx"] = getattr(model.config, "loop_clamp_idx", None)
            row["loop_sweep"] = loop_sweep_out
        else:
            raw_loss, raw_bpb = eval_holdout_bpb(model, mm, eff_seqs, seq_len, total_bytes, device)
            val_loss, val_bpb = round(raw_loss, 5), round(raw_bpb, 5)
        row["holdout_loss"] = val_loss
        row["holdout_bpb"] = val_bpb
        row["holdout_eff_seqs"] = int(eff_seqs)
        row["holdout_total_bytes"] = int(total_bytes)
        del model
        if use_cuda:
            torch.cuda.empty_cache()

    # 2. Exact IEEE fp32 lm-eval suite keyed by checkpoint content digest + task set + batch size (+ K)
    if tasks.strip():
        if norm_sweep is not None and sweep_lmeval:
            if trained_k is None:
                cfg = AutoConfig.from_pretrained(ckpt_dir, trust_remote_code=True)
                trained_k = int(getattr(cfg, "num_loops", 1))
                max_loops = int(getattr(cfg, "max_loops", max(trained_k, 1)))
                _validate_sweep_against_model(norm_sweep, trained_k > 1, max_loops, ckpt_dir)
                row["trained_num_loops"] = trained_k
                row["loop_clamp_idx"] = getattr(cfg, "loop_clamp_idx", None)
            for k in norm_sweep:
                m_k = _run_lmeval_for_k(
                    name, ckpt_dir, arm_out, gpu_idx, tasks, batch_size, eval_sig, force, num_loops=k
                )
                entry = loop_sweep_out.setdefault(str(k), {"num_loops": k})
                entry["metrics"] = m_k
            row["loop_sweep"] = loop_sweep_out
            if str(trained_k) in loop_sweep_out and "metrics" in loop_sweep_out[str(trained_k)]:
                row["metrics"] = loop_sweep_out[str(trained_k)]["metrics"]
            else:
                row["metrics"] = _run_lmeval_for_k(
                    name, ckpt_dir, arm_out, gpu_idx, tasks, batch_size, eval_sig, force, num_loops=None
                )
        else:
            row["metrics"] = _run_lmeval_for_k(
                name, ckpt_dir, arm_out, gpu_idx, tasks, batch_size, eval_sig, force, num_loops=None
            )
    else:
        row["metrics"] = {}

    tmp_json = res_json.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(row, indent=2))
    os.replace(tmp_json, res_json)
    return row


def format_markdown(rows: list[dict[str, Any]]) -> str:
    cols = list(CORE9_KEYS) + ["avg_core9"]
    header = "| Arm | Holdout BPB | " + " | ".join(cols) + " |"
    sep = "|---|---:|" + "|".join(["---:"] * len(cols)) + "|"
    lines = [header, sep]
    for r in rows:
        bpb = f"{r['holdout_bpb']:.5f}" if "holdout_bpb" in r else "-"
        m = r.get("metrics", {})
        vals = [f"{m[c]:.2f}" if m.get(c) is not None else "-" for c in cols]
        lines.append(f"| {r['arm']} | {bpb} | " + " | ".join(vals) + " |")
    sweep_rows = [r for r in rows if r.get("loop_sweep")]
    if sweep_rows:
        all_ks = sorted({int(k) for r in sweep_rows for k in r["loop_sweep"].keys()})
        lines.append("")
        lines.append("### Loop Sweep (Holdout BPB)")
        lines.append("| Arm | Trained K | Clamp Idx | " + " | ".join(f"K={k}" for k in all_ks) + " |")
        lines.append("|---|---:|---:|" + "|".join(["---:"] * len(all_ks)) + "|")
        for r in sweep_rows:
            sw = r["loop_sweep"]
            tk = r.get("trained_num_loops", "-")
            c_idx = r.get("loop_clamp_idx", "-")
            c_str = "none" if c_idx is None else str(c_idx)
            vals = [
                f"{sw[str(k)]['holdout_bpb']:.5f}" if str(k) in sw and "holdout_bpb" in sw[str(k)] else "-"
                for k in all_ks
            ]
            lines.append(f"| {r['arm']} | {tk} | {c_str} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate trained M1/M2 checkpoints on holdout BPB + lm-eval suite.")
    ap.add_argument("--ckpts", nargs="+", required=True, help="Pairs of name=path_to_hf_dir")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--holdout-bin", type=Path, default=None)
    ap.add_argument("--holdout-seqs", type=int, default=1024)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tasks", default=DEFAULT_TASKS)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument(
        "--loop-sweep",
        nargs="+",
        type=int,
        default=None,
        help="Optional test-time loop counts K to sweep on looped checkpoints (e.g. --loop-sweep 1 2 3 4 5)",
    )
    ap.add_argument(
        "--sweep-lmeval",
        action="store_true",
        help="When --loop-sweep is set, also run lm-eval at each K (default: holdout BPB sweep + lm-eval at trained K)",
    )
    ap.add_argument("--force", action="store_true", help="Ignore cached m1_eval_summary.json / lm-eval outputs")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seen_names: set[str] = set()
    parsed_ckpts: list[tuple[str, Path]] = []
    for item in args.ckpts:
        if "=" not in item:
            raise ValueError(f"Expected name=path, got {item}")
        name, path_s = item.split("=", 1)
        validate_arm_name(name)
        if name in seen_names:
            raise ValueError(f"Duplicate arm name in --ckpts: {name!r}")
        seen_names.add(name)
        parsed_ckpts.append((name, Path(path_s)))

    rows = []
    for name, ckpt_path in parsed_ckpts:
        rows.append(
            eval_single_ckpt(
                name=name,
                ckpt_dir=ckpt_path,
                out_dir=args.out_dir,
                gpu_idx=args.gpu,
                holdout_bin=args.holdout_bin,
                holdout_seqs=args.holdout_seqs,
                seq_len=args.seq_len,
                tasks=args.tasks,
                batch_size=args.batch_size,
                force=args.force,
                loop_sweep=args.loop_sweep,
                sweep_lmeval=args.sweep_lmeval,
            )
        )
    md = format_markdown(rows)
    tmp_md = args.out_dir / ".M1_RESULTS.md.tmp"
    tmp_md.write_text(md)
    os.replace(tmp_md, args.out_dir / "M1_RESULTS.md")
    tmp_js = args.out_dir / ".m1_results.json.tmp"
    tmp_js.write_text(json.dumps(rows, indent=2))
    os.replace(tmp_js, args.out_dir / "m1_results.json")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
