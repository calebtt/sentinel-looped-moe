#!/usr/bin/env python3
"""ProcGen-ICL: Contamination-Free Procedural In-Context Retrieval & Pattern-Induction Suite.

Generates a deterministic 4-way multiple-choice continuation suite (`seed=20261212`,
default `6 subscales x 500 items = 3,000 items`) in either:
  - `v1b` (PRIMARY, format-neutral FineWeb-native prose: ZERO `\\n\\n`, `->`, `=`, `[`, `]`)
  - `v1`  (secondary, original symbolic formatting)

Scores any Hugging Face causal LM in exact IEEE float32 (`allow_tf32=False`) using
byte-normalized gold margin, `P(gold)`, and `acc_byte_norm`.

Subscales:
  Non-math in-context retrieval & pattern-induction subscales (5):
    1. p_hop          : 2-to-3 hop variable binding chains with fresh nonce values (3-shot)
    2. kv_lookup      : 6-entry in-context key-value table lookup with fresh nonce k/v (2-shot)
    3. transitive     : 4-entity balanced transitive ordering (largest/smallest) (3-shot)
    4. letter_analogy : space-separated letter-string pattern analogies (3-shot)
    5. list_ops       : in-context list operations (first/last/max/min/reverse, 3-shot)

  Separate arithmetic subscale (1, EXCLUDED from non-math mean):
    6. arith_2d       : 2-digit addition & subtraction with sign-symmetric distractors (3-shot)

Symmetry & audit invariants enforced by `verify_suite_invariants`:
  - Identical UTF-8 byte length and identical token count across all 4 choices in every item
  - Zero adjacent-token self-repeat asymmetries in `letter_analogy`
  - Balanced entity mention counts (every entity appears exactly twice in `transitive`)
  - Uniformly randomized gold option slots (`chi2 < 16.27` across all 4 slots)
  - Bit-exact deterministic regeneration verified by `suite_sha256`
  - Strict format-token audit for `v1b` (zero `\\n\\n`, `->`, `=`, `[`, `]`)

Supports test-time loop-depth sweeps (`--loop-sweep 1 2 3 4`) on recurrent-depth
`SentinelForCausalLM` checkpoints via `eval_procgen_on_model(..., num_loops=K)`.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import hashlib
import json
import math
import random
import string
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_SEED = 20261212
DEFAULT_N_PER_SUBSCALE = 500
DEFAULT_VARIANT = "v1b"
DEFAULT_TOKENIZER_ID = "calebt9990/sentinel-looped-moe-222m-a70m"

NON_MATH_SUBSCALES = ["p_hop", "kv_lookup", "transitive", "letter_analogy", "list_ops"]
MATH_SUBSCALES = ["arith_2d"]
ALL_SUBSCALES = NON_MATH_SUBSCALES + MATH_SUBSCALES

# Common English 3-letter words / acronyms excluded from the CVC nonce pool.
_ENGLISH_3_BLOCKLIST = {
    "bad", "bag", "ban", "bar", "bat", "bay", "bed", "beg", "bet", "bib", "bid", "big",
    "bin", "bit", "boa", "bob", "bod", "bog", "bon", "boo", "bop", "bot", "bow", "box",
    "boy", "bud", "bug", "bum", "bun", "bus", "but", "buy", "cab", "cad", "cam", "can",
    "cap", "car", "cat", "caw", "cob", "cod", "cog", "col", "con", "coo", "cop", "cot",
    "cow", "cox", "coy", "cub", "cud", "cue", "cup", "cur", "cut", "dab", "dad", "dam",
    "dan", "day", "deb", "den", "dew", "dib", "did", "die", "dig", "dim", "din", "dip",
    "doc", "doe", "dog", "don", "dot", "dow", "dry", "dub", "dud", "due", "dug", "dun",
    "duo", "dye", "fad", "fan", "far", "fat", "fax", "fed", "fee", "fen", "few", "fib",
    "fid", "fig", "fin", "fir", "fit", "fix", "fob", "foe", "fog", "fop", "for", "fox",
    "fub", "fud", "fug", "fun", "fur", "gab", "gad", "gag", "gal", "gam", "gan", "gap",
    "gar", "gas", "gat", "gay", "gel", "gem", "gen", "get", "gib", "gid", "gig", "gin",
    "gip", "git", "gnu", "gob", "god", "goo", "got", "gum", "gun", "gut", "guv", "guy",
    "gym", "had", "hag", "hah", "haj", "ham", "hap", "has", "hat", "haw", "hay", "hem",
    "hen", "hep", "her", "hes", "het", "hew", "hex", "hey", "hic", "hid", "hie", "him",
    "hin", "hip", "his", "hit", "hob", "hod", "hoe", "hog", "hon", "hop", "hot", "how",
    "hoy", "hub", "hue", "hug", "huh", "hum", "hun", "hup", "hut", "jab", "jag", "jam",
    "jar", "jaw", "jay", "jet", "jeu", "jew", "jib", "jig", "jin", "job", "joe", "jog",
    "jot", "jow", "joy", "jug", "jun", "jus", "jut", "kab", "kae", "kaf", "kas", "kat",
    "kay", "kea", "kef", "keg", "ken", "kep", "kex", "key", "khi", "kid", "kif", "kin",
    "kip", "kir", "kis", "kit", "koa", "kob", "koi", "kop", "kor", "kos", "kue", "lab",
    "lac", "lad", "lag", "lam", "lap", "lar", "las", "lat", "lav", "law", "lax", "lay",
    "lea", "led", "lee", "leg", "lei", "lek", "let", "leu", "lev", "lex", "ley", "lez",
    "lib", "lid", "lie", "lin", "lip", "lis", "lit", "lob", "log", "loo", "lop", "lot",
    "low", "lox", "lug", "lum", "luv", "lux", "lye", "mac", "mad", "mae", "mag", "man",
    "map", "mar", "mas", "mat", "maw", "max", "may", "med", "meg", "mel", "mem", "men",
    "met", "mew", "mib", "mic", "mid", "mig", "mil", "mim", "mir", "mis", "mix", "moa",
    "mob", "moc", "mod", "mog", "mol", "mom", "mon", "moo", "mop", "mor", "mos", "mot",
    "mow", "mud", "mug", "mum", "mun", "mus", "mut", "nab", "nae", "nag", "nah", "nam",
    "nan", "nap", "naw", "nay", "neb", "nee", "net", "new", "nib", "nil", "nim", "nip",
    "nit", "nix", "nob", "nod", "nog", "noh", "nom", "noo", "nor", "nos", "not", "now",
    "nth", "nub", "nun", "nus", "nut", "pac", "pad", "pah", "pal", "pam", "pan", "pap",
    "par", "pas", "pat", "paw", "pax", "pay", "pea", "pec", "ped", "pee", "peg", "peh",
    "pen", "pep", "per", "pes", "pet", "pew", "phi", "pht", "pia", "pic", "pie", "pig",
    "pin", "pip", "pis", "pit", "piu", "pix", "ply", "pod", "poh", "poi", "pol", "pom",
    "pop", "pot", "pow", "pox", "pro", "pry", "psi", "pub", "pud", "pug", "pul", "pun",
    "pup", "pur", "pus", "put", "pya", "pye", "pyx", "qat", "qis", "qua", "rad", "rag",
    "rah", "rai", "raj", "ram", "ran", "rap", "ras", "rat", "raw", "rax", "ray", "reb",
    "rec", "red", "ree", "ref", "reg", "rei", "rem", "rep", "res", "ret", "rev", "rex",
    "rho", "ria", "rib", "rid", "rif", "rig", "rim", "rin", "rip", "rob", "roc", "rod",
    "roe", "rom", "roo", "rot", "row", "rub", "rue", "rug", "rum", "run", "rut", "rya",
    "rye", "sab", "sac", "sad", "sae", "sag", "sal", "sap", "sat", "sau", "saw", "sax",
    "say", "sea", "sec", "see", "seg", "sei", "sel", "sen", "ser", "set", "sew", "sex",
    "sha", "she", "shh", "shy", "sib", "sic", "sim", "sin", "sip", "sir", "sis", "sit",
    "six", "ska", "ski", "sky", "sly", "sob", "sod", "sol", "som", "son", "sop", "sos",
    "sot", "sou", "sow", "sox", "soy", "spa", "spy", "sri", "sty", "sub", "sud", "sue",
    "sum", "sun", "sup", "suq", "syn", "tab", "tad", "tae", "tag", "taj", "tam", "tan",
    "tao", "tap", "tar", "tas", "tat", "tau", "tav", "taw", "tax", "tea", "ted", "tee",
    "teg", "tel", "ten", "tet", "tew", "the", "tho", "thy", "tic", "tie", "til", "tin",
    "tip", "tis", "tit", "tod", "toe", "tog", "tom", "ton", "too", "top", "tor", "tot",
    "tow", "toy", "try", "tsk", "tub", "tug", "tui", "tun", "tup", "tut", "tux", "twa",
    "two", "vac", "van", "var", "vas", "vat", "vau", "vav", "vaw", "vee", "veg", "vet",
    "vex", "via", "vid", "vie", "vig", "vim", "vis", "voe", "vow", "vox", "vug", "vum",
    "wab", "wad", "wae", "wag", "wan", "wap", "war", "was", "wat", "waw", "wax", "way",
    "web", "wed", "wee", "wen", "wet", "wha", "who", "why", "wig", "win", "wis", "wit",
    "wiz", "woe", "wog", "wok", "won", "woo", "wop", "wos", "wot", "wow", "wry", "wud",
    "wye", "wyn", "xed", "xix", "xis", "yah", "yak", "yam", "yap", "yar", "yaw", "yay",
    "yea", "yeh", "yen", "yep", "yes", "yet", "yew", "yid", "yin", "yip", "yob", "yod",
    "yok", "yom", "yon", "you", "yow", "yuk", "yum", "yup", "zag", "zap", "zas", "zax",
    "zed", "zee", "zek", "zep", "zig", "zin", "zip", "zit", "zoa", "zoo", "zuz", "zzz",
    "api", "app", "asm", "awk", "bak", "bat", "bin", "bmp", "cfg", "cgi", "cli", "com",
    "cpu", "csv", "dat", "deb", "dev", "dll", "dns", "doc", "dom", "dos", "eof", "err",
    "etc", "exe", "faq", "ftp", "gcc", "gif", "git", "gnu", "gpu", "gui", "hex", "htm",
    "img", "inc", "ini", "int", "ios", "iso", "jar", "jpg", "jwt", "key", "lan", "len",
    "lib", "log", "mac", "man", "map", "max", "md5", "mem", "min", "mod", "mov", "mp3",
    "mp4", "msg", "net", "new", "nil", "npm", "obj", "opt", "org", "out", "pad", "pdf",
    "php", "pid", "pkg", "png", "pop", "pos", "pow", "ptr", "pub", "pwd", "ram", "raw",
    "ref", "reg", "rel", "rem", "rep", "req", "res", "ret", "rgb", "rom", "row", "rpc",
    "rpm", "rsa", "rss", "run", "sdk", "sec", "sed", "seq", "set", "sha", "sim", "sql",
    "src", "ssh", "ssl", "std", "str", "sub", "sum", "svg", "sys", "tab", "tag", "tar",
    "tax", "tcp", "tel", "tmp", "top", "txt", "udp", "uid", "uri", "url", "usb", "usr",
    "utc", "utf", "val", "var", "vec", "ver", "vid", "vim", "vpn", "wan", "war", "wav",
    "web", "win", "xml", "xor", "zip",
}

# Unambiguous single-letter variable names (excluding i, l, o)
_VAR_LETTERS = list("abcdefghjkmnpqrstuvwxyz")


def _tok_pair(tok: Any, ctx: str, cont: str, max_len: int = 1024) -> tuple[list[int], int, int]:
    """Return (full_ids, cont_start_idx, cont_utf8_bytes) safely truncated to max_len."""
    ctx_ids = tok.encode(ctx, add_special_tokens=False)
    cont_ids = tok.encode(cont, add_special_tokens=False)
    if not cont_ids:
        return [], 0, 0
    if len(ctx_ids) + len(cont_ids) > max_len:
        keep_ctx = max(16, max_len - len(cont_ids))
        ctx_ids = ctx_ids[-keep_ctx:]
        if len(ctx_ids) + len(cont_ids) > max_len:
            cont_ids = cont_ids[: max_len - len(ctx_ids)]
            cont = tok.decode(cont_ids)
    full = ctx_ids + cont_ids
    return full, len(ctx_ids), max(1, len(cont.encode("utf-8")))


@torch.inference_mode()
def score_sequences_fp32(
    model: torch.nn.Module,
    seqs: list[tuple[list[int], int, int]],
    device: torch.device,
    max_batch_tokens: int = 8192,
) -> list[tuple[float, int, int]]:
    """Return [(sum_nll_nats, n_cont_tok, n_cont_bytes), ...] in exact float32."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]), reverse=True)
    results: list[tuple[float, int, int]] = [(0.0, 0, 0)] * len(seqs)

    i = 0
    while i < len(order):
        max_len = len(seqs[order[i]][0])
        bs = max(1, min(64, max_batch_tokens // max(max_len, 1)))
        batch_idxs = order[i : i + bs]
        i += bs

        pad_len = max(len(seqs[idx][0]) for idx in batch_idxs)
        inp = torch.zeros((len(batch_idxs), pad_len), dtype=torch.long, device=device)
        attn = torch.zeros((len(batch_idxs), pad_len), dtype=torch.long, device=device)
        for bi, idx in enumerate(batch_idxs):
            ids = seqs[idx][0]
            seq_len = len(ids)
            inp[bi, :seq_len] = torch.tensor(ids, dtype=torch.long, device=device)
            attn[bi, :seq_len] = 1

        logits = model(input_ids=inp, attention_mask=attn).logits.float()
        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
        targets = inp[:, 1:]
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

        for bi, idx in enumerate(batch_idxs):
            ids, st, nb = seqs[idx]
            seq_len = len(ids)
            c_start = max(0, st - 1)
            c_end = seq_len - 1
            if c_end <= c_start:
                results[idx] = (0.0, 0, nb)
            else:
                nll = float(-tok_lp[bi, c_start:c_end].sum().item())
                results[idx] = (nll, c_end - c_start, nb)
    return results


def build_nonce_pool(tok: Any) -> list[str]:
    """Deterministic pool of pure 3-letter CVC nonce words that tokenize to exactly 2 tokens."""
    cons = "bcdfghjklmnpqrstvwxz"
    vows = "aeiou"
    pool: list[str] = []
    for c1 in cons:
        for v in vows:
            for c2 in cons:
                if c1 == c2:
                    continue
                w = c1 + v + c2
                if w in _ENGLISH_3_BLOCKLIST:
                    continue
                ids = tok.encode(" " + w, add_special_tokens=False)
                if len(ids) == 2:
                    pool.append(w)
    assert len(pool) >= 500, f"Expected >= 500 nonce words, got {len(pool)}"
    return pool


def _shuffle_choices(rng: random.Random, gold_text: str, distractors: list[str]) -> tuple[list[str], int]:
    assert len(distractors) == 3, f"Expected 3 distractors, got {len(distractors)}"
    all_c = [gold_text] + list(distractors)
    assert len(set(all_c)) == 4, f"Duplicate choices detected: {all_c}"
    order = [0, 1, 2, 3]
    rng.shuffle(order)
    choices = [all_c[i] for i in order]
    gold_idx = order.index(0)
    return choices, gold_idx


def _make_item(
    tok: Any,
    prompt: str,
    choices: list[str],
    gold_idx: int,
    meta: dict[str, Any],
) -> dict[str, Any]:
    tok_choices = []
    for c in choices:
        ids, st, nb = _tok_pair(tok, prompt, c)
        assert ids, f"Empty tokenization for choice {c!r}"
        tok_choices.append({"ids": ids, "st": st, "nb": nb})
    nbs = {ch["nb"] for ch in tok_choices}
    ntoks = {len(ch["ids"]) - ch["st"] for ch in tok_choices}
    assert len(nbs) == 1, f"Byte-length mismatch across choices {choices}: {nbs}"
    assert len(ntoks) == 1, f"Token-length mismatch across choices {choices}: {ntoks}"
    return {
        "prompt": prompt,
        "choices": choices,
        "gold": gold_idx,
        "tokenized_choices": tok_choices,
        "meta": meta,
    }


def generate_p_hop(
    rng: random.Random, tok: Any, nonce_pool: list[str], n: int, variant: str = DEFAULT_VARIANT
) -> list[dict[str, Any]]:
    """3-shot 2-to-3 hop variable binding with 4 distinct base nonce values & 2 active chains."""
    items: list[dict[str, Any]] = []
    for i in range(n):
        hops = 2 if (i % 2 == 0) else 3
        picked = rng.sample(nonce_pool, 16)
        shot_texts: list[str] = []
        q_choices: list[str] = []
        q_gold = 0
        q_chain_idx = 0

        for s in range(4):
            vals = picked[s * 4 : (s + 1) * 4]
            n_vars = 4 + 2 * (hops - 1)
            vnames = rng.sample(_VAR_LETTERS, n_vars)
            base_vars = vnames[:4]
            active = rng.sample(range(4), 2)

            eq = " is " if variant == "v1b" else " = "
            sep = ", " if variant == "v1b" else "; "
            stmts = [f"{base_vars[c]}{eq}{vals[c]}" for c in range(4)]
            rng.shuffle(stmts)
            cur = [base_vars[c] for c in active]
            idx = 4
            for _ in range(1, hops):
                nxt = vnames[idx : idx + 2]
                idx += 2
                hop_stmts = [f"{nxt[k]}{eq}{cur[k]}" for k in range(2)]
                rng.shuffle(hop_stmts)
                stmts.extend(hop_stmts)
                cur = nxt

            pick_k = rng.randrange(2)
            q_c = active[pick_k]
            q_var = cur[pick_k]
            gold_val = vals[q_c]
            body = sep.join(stmts)
            if s < 3:
                shot_texts.append(f"{body}. What is {q_var}? {gold_val}")
            else:
                shot_texts.append(f"{body}. What is {q_var}?")
                distractors = [" " + vals[c] for c in range(4) if c != q_c]
                q_choices, q_gold = _shuffle_choices(rng, " " + gold_val, distractors)
                q_chain_idx = q_c

        prompt = "\n".join(shot_texts)
        items.append(_make_item(tok, prompt, q_choices, q_gold, {"hops": hops, "chain_idx": q_chain_idx}))
    return items


def generate_kv_lookup(
    rng: random.Random, tok: Any, nonce_pool: list[str], n: int, variant: str = DEFAULT_VARIANT
) -> list[dict[str, Any]]:
    """2-shot 6-entry key-value table lookup with fresh random nonce keys and values."""
    items: list[dict[str, Any]] = []
    table_size = 6
    arrow = " becomes " if variant == "v1b" else " -> "
    arrow_end = " becomes" if variant == "v1b" else " ->"
    shot_sep = "\n" if variant == "v1b" else "\n\n"
    for _ in range(n):
        picked = rng.sample(nonce_pool, 3 * table_size * 2)
        shot_texts: list[str] = []
        q_choices: list[str] = []
        q_gold = 0
        q_pos = 0

        for s in range(3):
            chunk = picked[s * table_size * 2 : (s + 1) * table_size * 2]
            keys = chunk[:table_size]
            vals = chunk[table_size:]
            pairs_str = ", ".join(f"{k}{arrow}{v}" for k, v in zip(keys, vals))
            pos = rng.randrange(table_size)
            if s < 2:
                shot_texts.append(f"Table: {pairs_str}\nLookup: {keys[pos]}{arrow}{vals[pos]}")
            else:
                shot_texts.append(f"Table: {pairs_str}\nLookup: {keys[pos]}{arrow_end}")
                other_vals = [vals[j] for j in range(table_size) if j != pos]
                dist_vals = rng.sample(other_vals, 3)
                q_choices, q_gold = _shuffle_choices(rng, " " + vals[pos], [" " + v for v in dist_vals])
                q_pos = pos

        prompt = shot_sep.join(shot_texts)
        items.append(_make_item(tok, prompt, q_choices, q_gold, {"table_size": table_size, "query_pos": q_pos}))
    return items


def generate_transitive(
    rng: random.Random, tok: Any, nonce_pool: list[str], n: int, variant: str = DEFAULT_VARIANT
) -> list[dict[str, Any]]:
    """3-shot 4-entity transitive ordering where every entity appears exactly twice."""
    items: list[dict[str, Any]] = []
    shot_sep = "\n" if variant == "v1b" else "\n\n"
    for i in range(n):
        pred = "largest" if (i % 2 == 0) else "smallest"
        picked = rng.sample(nonce_pool, 16)
        shot_texts: list[str] = []
        q_choices: list[str] = []
        q_gold = 0

        for s in range(4):
            ents = picked[s * 4 : (s + 1) * 4]
            facts = [
                f"{ents[0]} is larger than {ents[1]}.",
                f"{ents[1]} is larger than {ents[2]}.",
                f"{ents[2]} is larger than {ents[3]}.",
                f"{ents[0]} is larger than {ents[3]}.",
            ]
            rng.shuffle(facts)
            ans = ents[0] if pred == "largest" else ents[3]
            if s < 3:
                shot_texts.append(f"Facts: {' '.join(facts)}\nWhich is the {pred}? {ans}")
            else:
                shot_texts.append(f"Facts: {' '.join(facts)}\nWhich is the {pred}?")
                distractors = [" " + e for e in ents if e != ans]
                q_choices, q_gold = _shuffle_choices(rng, " " + ans, distractors)

        prompt = shot_sep.join(shot_texts)
        items.append(_make_item(tok, prompt, q_choices, q_gold, {"predicate": pred}))
    return items


def generate_letter_analogy(
    rng: random.Random, tok: Any, n: int, variant: str = DEFAULT_VARIANT
) -> list[dict[str, Any]]:
    """3-shot space-separated letter analogies with zero self-repeat or identity-copy distractors."""
    alpha = string.ascii_lowercase
    patterns = ["reverse3", "rotate3", "shift1_3", "repeat3", "palin3"]
    arrow = " becomes " if variant == "v1b" else " -> "
    arrow_end = " becomes" if variant == "v1b" else " ->"
    items: list[dict[str, Any]] = []

    for i in range(n):
        pat = patterns[i % len(patterns)]
        shot_texts: list[str] = []
        q_choices: list[str] = []
        q_gold = 0

        if pat in ("reverse3", "rotate3", "repeat3", "palin3"):
            lets = rng.sample(alpha, 12)
            for s in range(4):
                a, b, c = lets[3 * s], lets[3 * s + 1], lets[3 * s + 2]
                inp = f"{a} {b} {c}"
                if pat == "reverse3":
                    out = f"{c} {b} {a}"
                    dists = [f" {b} {a} {c}", f" {a} {c} {b}", f" {b} {c} {a}"]
                elif pat == "rotate3":
                    out = f"{b} {c} {a}"
                    dists = [f" {c} {a} {b}", f" {c} {b} {a}", f" {b} {a} {c}"]
                elif pat == "repeat3":
                    out = f"{a} {b} {c} {a} {b} {c}"
                    dists = [
                        f" {c} {b} {a} {c} {b} {a}",
                        f" {b} {a} {c} {b} {a} {c}",
                        f" {a} {c} {b} {a} {c} {b}",
                    ]
                else:
                    out = f"{a} {b} {c} {b} {a}"
                    dists = [
                        f" {a} {c} {b} {c} {a}",
                        f" {b} {a} {c} {a} {b}",
                        f" {c} {b} {a} {b} {c}",
                    ]
                if s < 3:
                    shot_texts.append(f"Pattern: {inp}{arrow}{out}")
                else:
                    shot_texts.append(f"Pattern: {inp}{arrow_end}")
                    q_choices, q_gold = _shuffle_choices(rng, f" {out}", dists)
        else:
            starts = rng.sample(range(2, 21), 4)
            for s, st_idx in enumerate(starts):
                inp = f"{alpha[st_idx]} {alpha[st_idx + 1]} {alpha[st_idx + 2]}"
                out = f"{alpha[st_idx + 1]} {alpha[st_idx + 2]} {alpha[st_idx + 3]}"
                if s < 3:
                    shot_texts.append(f"Pattern: {inp}{arrow}{out}")
                else:
                    shot_texts.append(f"Pattern: {inp}{arrow_end}")
                    dists = [
                        f" {alpha[st_idx - 1]} {alpha[st_idx]} {alpha[st_idx + 1]}",
                        f" {alpha[st_idx + 2]} {alpha[st_idx + 3]} {alpha[st_idx + 4]}",
                        f" {alpha[st_idx - 2]} {alpha[st_idx - 1]} {alpha[st_idx]}",
                    ]
                    q_choices, q_gold = _shuffle_choices(rng, f" {out}", dists)

        prompt = "\n".join(shot_texts)
        items.append(_make_item(tok, prompt, q_choices, q_gold, {"pattern": pat}))
    return items


def generate_list_ops(
    rng: random.Random, tok: Any, n: int, variant: str = DEFAULT_VARIANT
) -> list[dict[str, Any]]:
    """3-shot list operations balanced across first/last/max/min/reverse."""
    ops = ["first", "last", "max", "min", "reverse"]
    digits = list(range(1, 10))
    shot_sep = "\n" if variant == "v1b" else "\n\n"
    items: list[dict[str, Any]] = []

    def _fmt_list(xs: list[int]) -> str:
        inner = ", ".join(str(x) for x in xs)
        return inner if variant == "v1b" else f"[{inner}]"

    for i in range(n):
        op = ops[i % len(ops)]
        shot_texts: list[str] = []
        q_choices: list[str] = []
        q_gold = 0

        for s in range(4):
            if op in ("first", "last", "max", "min"):
                lst = rng.sample(digits, 4)
                if op == "first":
                    ans = lst[0]
                elif op == "last":
                    ans = lst[-1]
                elif op == "max":
                    ans = max(lst)
                else:
                    ans = min(lst)
                lst_str = _fmt_list(lst)
                if s < 3:
                    shot_texts.append(f"List: {lst_str}\nOperation: {op}\nResult: {ans}")
                else:
                    shot_texts.append(f"List: {lst_str}\nOperation: {op}\nResult:")
                    dists = [f" {x}" for x in lst if x != ans]
                    q_choices, q_gold = _shuffle_choices(rng, f" {ans}", dists)
            else:
                a, b, c = rng.sample(digits, 3)
                lst_str = _fmt_list([a, b, c])
                rev_str = _fmt_list([c, b, a])
                if s < 3:
                    shot_texts.append(f"List: {lst_str}\nOperation: reverse\nResult: {rev_str}")
                else:
                    shot_texts.append(f"List: {lst_str}\nOperation: reverse\nResult:")
                    dists = [
                        f" {_fmt_list([b, a, c])}",
                        f" {_fmt_list([a, c, b])}",
                        f" {_fmt_list([b, c, a])}",
                    ]
                    q_choices, q_gold = _shuffle_choices(rng, f" {rev_str}", dists)

        prompt = shot_sep.join(shot_texts)
        items.append(_make_item(tok, prompt, q_choices, q_gold, {"op": op}))
    return items


def _sample_arith_pair(rng: random.Random, op: str) -> tuple[int, int, int]:
    """Sample (a, b, ans) with a, b in [10, 99] and ans strictly in [31, 78]."""
    while True:
        ans = rng.randint(31, 78)
        if op == "+":
            a = rng.randint(10, ans - 10)
            b = ans - a
            if 10 <= b <= 89:
                return a, b, ans
        else:
            b = rng.randint(10, 99 - ans)
            a = ans + b
            if 20 <= a <= 99:
                return a, b, ans


def generate_arith_2d(
    rng: random.Random, tok: Any, n: int, variant: str = DEFAULT_VARIANT
) -> list[dict[str, Any]]:
    """3-shot 2-digit +/- with sign-symmetric plausible distractors in [11, 98]."""
    items: list[dict[str, Any]] = []
    for i in range(n):
        op = "+" if (i % 2 == 0) else "-"
        op_txt = ("plus" if op == "+" else "minus") if variant == "v1b" else op
        eq_txt = "is" if variant == "v1b" else "="
        shot_texts: list[str] = []
        used_pairs: set[tuple[int, int]] = set()
        q_choices: list[str] = []
        q_gold = 0
        q_ans = 0

        for s in range(4):
            while True:
                a, b, ans = _sample_arith_pair(rng, op)
                if (a, b) not in used_pairs:
                    used_pairs.add((a, b))
                    break
            if s < 3:
                shot_texts.append(f"{a} {op_txt} {b} {eq_txt} {ans}")
            else:
                shot_texts.append(f"{a} {op_txt} {b} {eq_txt}")
                d1 = ans + rng.choice([-10, 10])
                d2 = ans + rng.choice([-20, 20])
                d3 = ans + rng.choice([-15, -5, 5, 15])
                dists = [f" {d1}", f" {d2}", f" {d3}"]
                q_choices, q_gold = _shuffle_choices(rng, f" {ans}", dists)
                q_ans = ans

        prompt = "\n".join(shot_texts)
        items.append(_make_item(tok, prompt, q_choices, q_gold, {"op": op, "ans": q_ans}))
    return items


def generate_suite(
    tok: Any,
    seed: int = DEFAULT_SEED,
    n_per_subscale: int = DEFAULT_N_PER_SUBSCALE,
    variant: str = DEFAULT_VARIANT,
) -> dict[str, Any]:
    assert variant in ("v1", "v1b"), f"Unknown variant: {variant}"
    nonce_pool = build_nonce_pool(tok)
    subscales: dict[str, list[dict[str, Any]]] = {}

    def sub_rng(name: str) -> random.Random:
        h = hashlib.sha256(f"{seed}:{name}".encode("utf-8")).digest()
        return random.Random(int.from_bytes(h[:8], "big"))

    subscales["p_hop"] = generate_p_hop(sub_rng("p_hop"), tok, nonce_pool, n_per_subscale, variant=variant)
    subscales["kv_lookup"] = generate_kv_lookup(sub_rng("kv_lookup"), tok, nonce_pool, n_per_subscale, variant=variant)
    subscales["transitive"] = generate_transitive(sub_rng("transitive"), tok, nonce_pool, n_per_subscale, variant=variant)
    subscales["letter_analogy"] = generate_letter_analogy(sub_rng("letter_analogy"), tok, n_per_subscale, variant=variant)
    subscales["list_ops"] = generate_list_ops(sub_rng("list_ops"), tok, n_per_subscale, variant=variant)
    subscales["arith_2d"] = generate_arith_2d(sub_rng("arith_2d"), tok, n_per_subscale, variant=variant)

    payload = {
        "version": f"procgen_icl_{variant}",
        "seed": seed,
        "n_per_subscale": n_per_subscale,
        "non_math_subscales": NON_MATH_SUBSCALES,
        "math_subscales": MATH_SUBSCALES,
        "nonce_pool_size": len(nonce_pool),
        "vocab_size": int(tok.vocab_size),
        "subscales": subscales,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["suite_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def verify_suite_invariants(suite: dict[str, Any], tok: Any) -> dict[str, Any]:
    """Run strict unit checks on symmetry, balance, determinism, and format neutrality."""
    checks: dict[str, Any] = {}
    assert list(suite["subscales"].keys()) == ALL_SUBSCALES
    for name, items in suite["subscales"].items():
        assert len(items) == suite["n_per_subscale"], f"{name}: wrong item count {len(items)}"
        gold_counts = Counter(it["gold"] for it in items)
        max_len = 0
        for idx, it in enumerate(items):
            assert len(it["choices"]) == 4
            assert len(set(it["choices"])) == 4, f"{name}[{idx}]: duplicate choices"
            assert it["gold"] in (0, 1, 2, 3)
            tcs = it["tokenized_choices"]
            assert len(tcs) == 4
            nbs = {c["nb"] for c in tcs}
            ntoks = {len(c["ids"]) - c["st"] for c in tcs}
            assert len(nbs) == 1, f"{name}[{idx}]: byte len mismatch {nbs}"
            assert len(ntoks) == 1, f"{name}[{idx}]: tok len mismatch {ntoks}"
            for c in tcs:
                max_len = max(max_len, len(c["ids"]))
                assert len(c["ids"]) <= 512, f"{name}[{idx}]: seq too long ({len(c['ids'])})"
            if name == "letter_analogy":
                for c_str in it["choices"]:
                    toks = c_str.strip().split()
                    for a, b in zip(toks, toks[1:]):
                        assert a != b, f"letter_analogy[{idx}] has adjacent repeat: {c_str!r}"
        exp = len(items) / 4.0
        chi2 = sum((gold_counts[k] - exp) ** 2 / exp for k in range(4))
        assert chi2 < 16.27, f"{name}: gold index imbalance chi2={chi2:.2f}, counts={dict(gold_counts)}"

        extra: dict[str, Any] = {}
        if name == "arith_2d":
            offs = []
            for it in items:
                g = int(it["choices"][it["gold"]].strip())
                for j, c in enumerate(it["choices"]):
                    if j != it["gold"]:
                        offs.append(int(c.strip()) - g)
            extra["mean_distractor_offset"] = round(float(np.mean(offs)), 4)

        checks[name] = {
            "n": len(items),
            "gold_counts": {str(k): gold_counts[k] for k in range(4)},
            "chi2_gold": round(chi2, 3),
            "max_seq_tokens": max_len,
            **extra,
        }

    variant = "v1b" if suite.get("version", "").endswith("_v1b") else "v1"
    suite2 = generate_suite(tok, seed=suite["seed"], n_per_subscale=suite["n_per_subscale"], variant=variant)
    assert suite2["suite_sha256"] == suite["suite_sha256"], "Suite generation is not deterministic!"
    checks["determinism_sha256"] = suite["suite_sha256"]

    # Format-token audit (critical for v1b FineWeb-native prose control)
    nl_ids = tok.encode("\n", add_special_tokens=False)
    nl_id = nl_ids[0] if len(nl_ids) == 1 else -1
    arrow_ids = tok.encode(" ->", add_special_tokens=False)
    eq_ids = tok.encode(" =", add_special_tokens=False)
    fmt_counts = {
        "blank_line_tokens": 0,
        "blank_line_str": 0,
        "arrow_str": 0,
        "eq_str": 0,
        "bracket_str": 0,
        "arrow_tok": 0,
        "eq_tok": 0,
    }
    for items in suite["subscales"].values():
        for it in items:
            ids = it["tokenized_choices"][it["gold"]]["ids"]
            if nl_id >= 0:
                for a, b in zip(ids, ids[1:]):
                    if a == nl_id and b == nl_id:
                        fmt_counts["blank_line_tokens"] += 1
            if len(arrow_ids) == 1:
                fmt_counts["arrow_tok"] += ids.count(arrow_ids[0])
            if len(eq_ids) == 1:
                fmt_counts["eq_tok"] += ids.count(eq_ids[0])
            full_txt = it["prompt"] + it["choices"][it["gold"]]
            fmt_counts["blank_line_str"] += full_txt.count("\n\n")
            fmt_counts["arrow_str"] += full_txt.count("->")
            fmt_counts["eq_str"] += full_txt.count("=")
            fmt_counts["bracket_str"] += full_txt.count("[") + full_txt.count("]")
    if variant == "v1b":
        assert fmt_counts["blank_line_tokens"] == 0, f"v1b contains adjacent newline tokens: {fmt_counts}"
        assert fmt_counts["blank_line_str"] == 0, f"v1b contains '\\n\\n': {fmt_counts}"
        assert fmt_counts["arrow_str"] == 0, f"v1b contains '->': {fmt_counts}"
        assert fmt_counts["eq_str"] == 0, f"v1b contains '=': {fmt_counts}"
        assert fmt_counts["bracket_str"] == 0, f"v1b contains brackets: {fmt_counts}"
    checks["format_token_audit"] = fmt_counts
    return checks


def score_mc_items_e3(
    model: torch.nn.Module,
    items: list[dict[str, Any]],
    device: torch.device,
    tok: Any | None = None,
    max_batch_tokens: int = 8192,
) -> dict[str, Any]:
    """Score 4-way MC items with exact IEEE fp32 byte-normalized gold margin & P(gold)."""
    flat_seqs: list[tuple[list[int], int, int]] = []
    offsets: list[tuple[int, int, int]] = []
    for it in items:
        s0 = len(flat_seqs)
        if tok is None and "tokenized_choices" in it:
            for ch in it["tokenized_choices"]:
                flat_seqs.append((ch["ids"], ch["st"], ch["nb"]))
        else:
            assert tok is not None
            for c_text in it["choices"]:
                ids, st, nb = _tok_pair(tok, it["prompt"], c_text)
                flat_seqs.append((ids, st, nb))
        offsets.append((s0, len(flat_seqs), int(it["gold"])))

    scored = score_sequences_fp32(model, flat_seqs, device, max_batch_tokens=max_batch_tokens)

    acc_n_arr: list[float] = []
    acc_b_arr: list[float] = []
    p_golds: list[float] = []
    margins: list[float] = []
    g_nll = 0.0
    g_b = 0

    for s0, s1, gold in offsets:
        ct: list[float] = []
        cb: list[float] = []
        for j in range(s0, s1):
            nll, ntok, nb = scored[j]
            ct.append(-nll / max(ntok, 1))
            cb.append(-nll / max(nb, 1))
            if (j - s0) == gold:
                g_nll += nll
                g_b += nb
        acc_n_arr.append(100.0 if int(np.argmax(ct)) == gold else 0.0)
        acc_b_arr.append(100.0 if int(np.argmax(cb)) == gold else 0.0)

        arr = np.asarray(cb, dtype=np.float64)
        m = arr.max()
        exps = np.exp(arr - m)
        probs = exps / exps.sum()
        p_golds.append(100.0 * float(probs[gold]))

        others = np.delete(arr, gold)
        lme = float(others.max() + np.log(np.mean(np.exp(others - others.max()))))
        margins.append(float(arr[gold] - lme))

    n = len(offsets)
    acc_b_mean = float(np.mean(acc_b_arr))
    acc_b_se = float(np.std(acc_b_arr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    acc_b_null_se = 100.0 * math.sqrt(0.25 * 0.75 / max(n, 1))

    p_mean = float(np.mean(p_golds))
    p_se = float(np.std(p_golds, ddof=1) / math.sqrt(n)) if n > 1 else 0.0

    m_mean = float(np.mean(margins))
    m_se = float(np.std(margins, ddof=1) / math.sqrt(n)) if n > 1 else 0.0

    return {
        "n": n,
        "acc_norm": round(float(np.mean(acc_n_arr)), 3),
        "acc_byte_norm": round(acc_b_mean, 3),
        "acc_byte_se": round(acc_b_se, 3),
        "acc_byte_z_vs_chance": round((acc_b_mean - 25.0) / max(acc_b_se, 1e-12), 2),
        "acc_byte_z_vs_null": round((acc_b_mean - 25.0) / acc_b_null_se, 2),
        "p_gold": round(p_mean, 3),
        "p_gold_se": round(p_se, 3),
        "p_gold_z_vs_chance": round((p_mean - 25.0) / max(p_se, 1e-12), 2),
        "gold_margin": round(m_mean, 5),
        "gold_margin_se": round(m_se, 5),
        "gold_margin_z_vs_chance": round(m_mean / max(m_se, 1e-12), 2),
        "gold_bpb": round((g_nll / max(g_b, 1)) / math.log(2.0), 5),
    }


def eval_procgen_on_model(
    model: torch.nn.Module,
    suite: dict[str, Any],
    device: torch.device,
    tok: Any | None = None,
    max_batch_tokens: int = 8192,
    num_loops: int | None = None,
) -> dict[str, Any]:
    """Evaluate all 6 ProcGen-ICL subscales + non-math and arithmetic summaries."""
    had_loops = hasattr(getattr(model, "config", None), "num_loops")
    prev_loops = getattr(model.config, "num_loops", None) if had_loops else None
    if num_loops is not None:
        if not had_loops:
            raise ValueError("num_loops override requested on a model whose config has no num_loops attribute")
        model.config.num_loops = int(num_loops)

    try:
        per_sub: dict[str, Any] = {}
        for name in ALL_SUBSCALES:
            per_sub[name] = score_mc_items_e3(
                model, suite["subscales"][name], device, tok=tok, max_batch_tokens=max_batch_tokens
            )

        nm_acc = float(np.mean([per_sub[k]["acc_byte_norm"] for k in NON_MATH_SUBSCALES]))
        nm_pgold = float(np.mean([per_sub[k]["p_gold"] for k in NON_MATH_SUBSCALES]))
        nm_margin = float(np.mean([per_sub[k]["gold_margin"] for k in NON_MATH_SUBSCALES]))

        out: dict[str, Any] = {
            "subscales": per_sub,
            "non_math_mean": {
                "subscales": NON_MATH_SUBSCALES,
                "acc_byte_norm": round(nm_acc, 3),
                "p_gold": round(nm_pgold, 3),
                "gold_margin": round(nm_margin, 5),
            },
            "math_skill": per_sub["arith_2d"],
        }
        if had_loops:
            out["eval_num_loops"] = int(model.config.num_loops)
        return out
    finally:
        if num_loops is not None and had_loops:
            model.config.num_loops = prev_loops


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="ProcGen-ICL standalone generator & exact IEEE fp32 evaluator.")
    ap.add_argument(
        "--variant",
        choices=["v1b", "v1"],
        default=DEFAULT_VARIANT,
        help="Prompt variant: 'v1b' (primary format-neutral prose) or 'v1' (secondary symbolic).",
    )
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--n-per-subscale", type=int, default=DEFAULT_N_PER_SUBSCALE)
    ap.add_argument("--tokenizer", type=str, default=DEFAULT_TOKENIZER_ID, help="HF tokenizer ID or local path.")
    ap.add_argument("--suite-path", type=Path, default=None, help="Path to load/save frozen ProcGen-ICL suite JSON.")
    ap.add_argument("--regenerate", action="store_true", help="Force regenerating the suite JSON.")
    ap.add_argument("--generate-only", action="store_true", help="Generate & verify suite invariants on CPU only.")
    ap.add_argument("--model", type=str, default=None, help="HF repo ID or local checkpoint directory to evaluate.")
    ap.add_argument("--output-json", type=Path, default=None, help="Optional JSON path to save evaluation results.")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA device index (-1 for CPU).")
    ap.add_argument("--max-batch-tokens", type=int, default=8192)
    ap.add_argument("--loop-sweep", type=int, nargs="+", default=None, help="Optional test-time K values for looped models.")
    args = ap.parse_args(argv)

    tok_src = args.model if (args.model is not None and args.tokenizer == DEFAULT_TOKENIZER_ID) else args.tokenizer
    tok = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)

    if args.suite_path is not None and args.suite_path.exists() and not args.regenerate:
        print(f"[suite] Loading frozen suite: {args.suite_path}", flush=True)
        suite = json.loads(args.suite_path.read_text(encoding="utf-8"))
    else:
        t0 = time.time()
        print(
            f"[suite] Generating ProcGen-ICL {args.variant} (seed={args.seed}, n={args.n_per_subscale}/subscale)...",
            flush=True,
        )
        suite = generate_suite(tok, seed=args.seed, n_per_subscale=args.n_per_subscale, variant=args.variant)
        if args.suite_path is not None:
            args.suite_path.parent.mkdir(parents=True, exist_ok=True)
            args.suite_path.write_text(json.dumps(suite), encoding="utf-8")
            print(
                f"[suite] Saved -> {args.suite_path} ({args.suite_path.stat().st_size / 1e6:.2f} MB, "
                f"sha256={suite['suite_sha256'][:16]}..., {time.time() - t0:.2f}s)",
                flush=True,
            )

    invariants = verify_suite_invariants(suite, tok)
    print(f"[verify] All invariants PASSED (sha256={invariants['determinism_sha256'][:16]}...)", flush=True)

    if args.generate_only or args.model is None:
        return

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    print(f"[eval] Loading model '{args.model}' on {device} (exact IEEE fp32)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True).to(
        device=device, dtype=torch.float32
    ).eval()

    ks: list[int | None] = list(args.loop_sweep) if args.loop_sweep is not None else [None]
    results: dict[str, Any] = {
        "model": args.model,
        "variant": suite.get("version"),
        "suite_sha256": suite["suite_sha256"],
        "device": str(device),
        "runs": {},
    }
    for k in ks:
        t0 = time.time()
        res = eval_procgen_on_model(
            model, suite, device, max_batch_tokens=args.max_batch_tokens, num_loops=k
        )
        key = f"k{k}" if k is not None else "default"
        res["elapsed_s"] = round(time.time() - t0, 2)
        results["runs"][key] = res
        nm = res["non_math_mean"]
        ms = res["math_skill"]
        print(
            f"  [{key}] non_math_mean: acc={nm['acc_byte_norm']:.2f}% "
            f"p_gold={nm['p_gold']:.2f}% margin={nm['gold_margin']:+.5f} | "
            f"arith_2d: acc={ms['acc_byte_norm']:.2f}% margin={ms['gold_margin']:+.5f} ({res['elapsed_s']}s)",
            flush=True,
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[eval] Saved results -> {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
