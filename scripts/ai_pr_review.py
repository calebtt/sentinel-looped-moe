#!/usr/bin/env python3
"""Multi-Model PR Reviewer (Grok + Claude in parallel, GitHub PR or local git diff).

Runs local Grok CLI and Claude Code CLI in parallel as strict code reviewers on any
GitHub PR (`--pr <num>`) or local git diff (`--diff main...HEAD`), enforces a structured
`VERDICT: APPROVE | REQUEST_CHANGES` format, and optionally posts verbatim reviews back
to the GitHub PR via `gh pr comment`.

Examples:
  # Review GitHub PR #1 and post both reviews as PR comments
  python scripts/ai_pr_review.py --pr 1 --post-to-github

  # Purely local branch diff review (no GitHub required)
  python scripts/ai_pr_review.py --diff main...HEAD --out review.md
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

REVIEW_TEMPLATE = """You are reviewing a small, surgical Pull Request for `{repo_name}` (`{ref_label}`).

## PR Context
{pr_context}

## Automated Test Output
```
{test_output}
```

## Exact Unified Diff
```diff
{diff_text}
```

## Review Instructions
Do NOT edit files or run pytest/shell tests (test output is already attached above).
Be strict, concise, and concrete. Check for:
1. Silent numerical/ML bugs (autograd, dtype/bf16/fp16, activation checkpointing recompute, MoE routing/bias drift, optimizer state/empty slices).
2. Edge cases, API/checkpoint backward-compatibility breaks, or subtle PyTorch/torch.compile traps.
3. Missing or weak unit test assertions.

Start your response with EXACTLY one of:
- `VERDICT: APPROVE`
- `VERDICT: REQUEST_CHANGES`

Then list findings in priority order (`[P0]` blocker, `[P1]` important, `[P2]` minor/nit) with exact file & symbol names. If clean, say why in 3 bullets max. Do not rewrite unchanged files.
"""


def run_capture(cmd: list[str], cwd: Path, stdin_text: str | None = None, timeout: int = 300) -> tuple[int, str]:
    kwargs = dict(
        cwd=str(cwd),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    if stdin_text is None:
        kwargs["stdin"] = subprocess.DEVNULL
    else:
        kwargs["input"] = stdin_text
    p = subprocess.run(cmd, **kwargs)
    return p.returncode, p.stdout


def extract_verdict(text: str) -> str:
    m = re.match(r"^\s*`?VERDICT:\s*(APPROVE|REQUEST_CHANGES)`?", text.strip())
    if m:
        return m.group(1)
    m2 = re.search(r"(?m)^`?VERDICT:\s*(APPROVE|REQUEST_CHANGES)`?\s*$", text)
    return m2.group(1) if m2 else "UNKNOWN"


def clean_cli_noise(text: str) -> str:
    text = re.sub(r'^Session ".*?" found locally.*?\n', "", text)
    text = re.sub(r"^Auto-compacting conversation.*?\nConversation compacted\.\n", "", text)
    return text.strip()


def run_grok(
    prompt_file: Path,
    cwd: Path,
    grok_bin: str,
    grok_model: str,
    reasoning_effort: str,
    session_id: str | None,
    fork_session: bool,
    timeout: int,
) -> tuple[str, str, float]:
    t0 = time.time()
    cmd = [grok_bin]
    if grok_model:
        cmd += ["-m", grok_model]
    if reasoning_effort:
        cmd += ["--reasoning-effort", reasoning_effort]
    if session_id:
        cmd += ["-r", session_id]
        if fork_session:
            cmd += ["--fork-session"]
    # Restrict to read-only inspection tools only (no Bash/Write/Edit) + auto-approve so headless review never blocks
    cmd += [
        "--tools", "Read,Grep,Glob",
        "--always-approve",
        "--no-subagents",
        "--no-plan",
        "--prompt-file", str(prompt_file),
    ]
    try:
        rc, out = run_capture(cmd, cwd=cwd, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "Grok", f"VERDICT: REQUEST_CHANGES\n\n[P0] Grok CLI timed out after {timeout}s.", time.time() - t0
    dt = time.time() - t0
    cleaned = clean_cli_noise(out)
    if rc != 0 and not cleaned:
        cleaned = f"VERDICT: REQUEST_CHANGES\n\n[P0] Grok CLI failed with exit code {rc}."
    return "Grok", cleaned, dt


def run_claude(prompt_text: str, cwd: Path, claude_bin: str, session_id: str | None, timeout: int) -> tuple[str, str, float]:
    t0 = time.time()
    cmd = [claude_bin, "-p", "--allowedTools", "Read,Grep,Glob"]
    if session_id:
        cmd += ["-r", session_id]
    try:
        rc, out = run_capture(cmd, cwd=cwd, stdin_text=prompt_text, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "Claude", f"VERDICT: REQUEST_CHANGES\n\n[P0] Claude CLI timed out after {timeout}s.", time.time() - t0
    dt = time.time() - t0
    cleaned = clean_cli_noise(out)
    if rc != 0 and not cleaned:
        cleaned = f"VERDICT: REQUEST_CHANGES\n\n[P0] Claude CLI failed with exit code {rc}."
    return "Claude", cleaned, dt


def main() -> None:
    ap = argparse.ArgumentParser(description="Run parallel Grok + Claude PR review on a GitHub PR or local git diff.")
    ap.add_argument("--repo", default=".", help="Path to git repository (default: .)")
    ap.add_argument("--pr", type=int, default=None, help="GitHub PR number (uses `gh pr diff` & `gh pr view`)")
    ap.add_argument("--diff", default="main...HEAD", help="Local git diff range if --pr is not set")
    ap.add_argument("--test-cmd", default="", help="Optional test command to run and attach output")
    ap.add_argument("--grok-bin", default=os.environ.get("GROK_BIN", shutil.which("grok") or "grok"))
    ap.add_argument("--grok-model", default=os.environ.get("GROK_REVIEW_MODEL", "grok-4.7-build-fast"))
    ap.add_argument("--grok-effort", default=os.environ.get("GROK_REVIEW_EFFORT", "high"))
    ap.add_argument("--claude-bin", default=os.environ.get("CLAUDE_BIN", shutil.which("claude") or "claude"))
    ap.add_argument("--grok-session", default=os.environ.get("GROK_REVIEW_SESSION", ""))
    ap.add_argument("--fork-grok-session", action="store_true", help="Pass --fork-session when resuming a warm Grok session")
    ap.add_argument("--claude-session", default=os.environ.get("CLAUDE_REVIEW_SESSION", ""))
    ap.add_argument("--post-to-github", action="store_true", help="Post each model review as a GitHub PR comment")
    ap.add_argument("--out", default="", help="Optional path to save combined markdown review")
    ap.add_argument("--timeout", type=int, default=900, help="Per-reviewer timeout in seconds (default: 900 for high reasoning)")
    args = ap.parse_args()

    cwd = Path(args.repo).resolve()
    repo_name = cwd.name

    if args.pr is not None:
        ref_label = f"PR #{args.pr}"
        rc, pr_context = run_capture(
            ["gh", "pr", "view", str(args.pr), "--json", "title,body,baseRefName,headRefName", "--template",
             "Title: {{.title}}\nBranch: {{.headRefName}} -> {{.baseRefName}}\n\n{{.body}}"],
            cwd=cwd,
        )
        if rc != 0:
            raise RuntimeError(f"gh pr view failed: {pr_context}")
        # Only use local three-dot git diff when local HEAD strictly matches PR headRefOid (avoids reviewing wrong branch)
        rc_m, meta_out = run_capture(
            ["gh", "pr", "view", str(args.pr), "--json", "baseRefName,headRefOid", "--template",
             "{{.baseRefName}} {{.headRefOid}}"],
            cwd=cwd,
        )
        rc_h, local_head = run_capture(["git", "rev-parse", "HEAD"], cwd=cwd)
        diff_text = ""
        if rc_m == 0 and rc_h == 0:
            parts = meta_out.strip().split()
            if len(parts) == 2 and parts[1] == local_head.strip():
                base_ref = f"origin/{parts[0]}"
                rc_d, local_diff = run_capture(["git", "diff", f"{base_ref}...HEAD"], cwd=cwd)
                if rc_d == 0 and local_diff.strip():
                    diff_text = local_diff
        if not diff_text.strip():
            rc, diff_text = run_capture(["gh", "pr", "diff", str(args.pr)], cwd=cwd)
            if rc != 0:
                raise RuntimeError(f"gh pr diff failed: {diff_text}")
    else:
        ref_label = args.diff
        rc_log, pr_context = run_capture(["git", "log", "--oneline", args.diff], cwd=cwd)
        if rc_log != 0:
            raise RuntimeError(f"git log failed: {pr_context}")
        rc, diff_text = run_capture(["git", "diff", args.diff], cwd=cwd)
        if rc != 0:
            raise RuntimeError(f"git diff failed: {diff_text}")

    if not diff_text.strip():
        print("Empty diff — nothing to review.")
        return

    test_output = "(not run)"
    if args.test_cmd:
        rc, test_output = run_capture(["bash", "-lc", args.test_cmd], cwd=cwd)
        test_output = f"(exit={rc})\n{test_output.strip()}"

    # Keep prompt bounded for very large diffs, cutting cleanly on file boundary
    if len(diff_text) > 45000:
        cut = diff_text.rfind("\ndiff --git ", 0, 45000)
        cut = cut if cut > 0 else 45000
        diff_text = diff_text[:cut] + "\n... [diff truncated cleanly at file boundary] ..."

    prompt_text = REVIEW_TEMPLATE.format(
        repo_name=repo_name,
        ref_label=ref_label,
        pr_context=pr_context.strip(),
        test_output=test_output.strip(),
        diff_text=diff_text.strip(),
    )

    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as tf:
        tf.write(prompt_text)
        prompt_path = Path(tf.name)

    try:
        print(f"[review] dispatching Grok + Claude in parallel for {repo_name} ({ref_label})...", flush=True)
        results: list[tuple[str, str, float]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            futs = [
                ex.submit(
                    run_grok,
                    prompt_path,
                    cwd,
                    args.grok_bin,
                    args.grok_model,
                    args.grok_effort,
                    args.grok_session or None,
                    args.fork_grok_session,
                    args.timeout,
                ),
                ex.submit(run_claude, prompt_text, cwd, args.claude_bin, args.claude_session or None, args.timeout),
            ]
            for fut in concurrent.futures.as_completed(futs):
                name, body, dt = fut.result()
                verdict = extract_verdict(body)
                print(f"  [{name}] {verdict} ({dt:.1f}s)", flush=True)
                results.append((name, body, dt))
    finally:
        prompt_path.unlink(missing_ok=True)

    results.sort(key=lambda r: r[0])
    combined_parts = [f"# Multi-Model Code Review — `{repo_name}` ({ref_label})\n"]
    for name, body, dt in results:
        verdict = extract_verdict(body)
        badge = "✅" if verdict == "APPROVE" else "⚠️"
        comment = f"## {badge} {name} Review — `{verdict}` ({dt:.1f}s)\n\n{body}\n"
        combined_parts.append(comment)
        if args.post_to_github and args.pr is not None:
            gh_body = comment if len(comment) <= 60000 else (comment[:59950] + "\n\n... [truncated for GitHub comment limit]")
            rc, cout = run_capture(["gh", "pr", "comment", str(args.pr), "--body-file", "-"], cwd=cwd, stdin_text=gh_body)
            if rc != 0:
                print(f"  [WARN] failed to post {name} comment to PR #{args.pr}: {cout}", flush=True)
            else:
                print(f"  [posted] {name} review -> GitHub PR #{args.pr}", flush=True)

    combined = "\n---\n\n".join(combined_parts)
    if args.out:
        Path(args.out).write_text(combined)
        print(f"[saved] {args.out}", flush=True)
    else:
        print("\n" + combined)

    verdicts = [extract_verdict(body) for _, body, _ in results]
    if any(v != "APPROVE" for v in verdicts):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
