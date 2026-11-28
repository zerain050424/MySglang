#!/usr/bin/env python3
"""Build enhanced 3-axis drift workloads (drift-enhance) reusing build_drift3_data & build_freq_data.

Axis 1 (P1): Super-capacity Zipf struct templates (K=150, 2k prefix, alpha=1.0).
Axis 2 (P2): ShareGPT + tail-stress-style warm_chat (8 turns 1.5k->12k, 45s gap).
Axis 3 (P3): High-frequency short-gap agentic + background trans bursts.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import shutil
import sys
from typing import Any, Dict, List, Tuple

HERE = pathlib.Path(__file__).resolve().parent
BENCH_DIR = HERE.parent
MIXEXP_TOOLS = BENCH_DIR / "mixexp" / "tools"
FREQ_DIR = BENCH_DIR / "FrequenceExp"

for _p in (str(MIXEXP_TOOLS), str(FREQ_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_drift3_data as d3  # noqa: E402
from build_freq_data import ZipfSampler, _build_struct_prefixes  # noqa: E402


def _rel_or_abs(path: pathlib.Path, base: pathlib.Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(base.resolve()))
    except ValueError:
        return str(resolved)


def _target_shares(warm_chat_ratio: float) -> Dict[str, Dict[str, float]]:
    r = max(0.0, min(1.0, float(warm_chat_ratio)))
    raw = {
        "p1": {"struct": 0.55, "chat": 0.10 * (1.0 - r), "warm_chat": 0.10 * r, "agentic": 0.10, "trans": 0.25},
        "p2": {"chat": 0.55 * (1.0 - r), "warm_chat": 0.55 * r, "struct": 0.10, "agentic": 0.10, "trans": 0.25},
        "p3": {"agentic": 0.55, "struct": 0.10, "chat": 0.10 * (1.0 - r), "warm_chat": 0.10 * r, "trans": 0.25},
        "warmup": {"struct": 0.25, "chat": 0.25 * (1.0 - r), "warm_chat": 0.25 * r, "agentic": 0.25, "trans": 0.25},
        "cooldown": {"struct": 0.25, "chat": 0.25 * (1.0 - r), "warm_chat": 0.25 * r, "agentic": 0.25, "trans": 0.25},
    }
    out: Dict[str, Dict[str, float]] = {}
    for sl, row in raw.items():
        out[sl] = {k: v for k, v in row.items() if v > 1e-9}
    return out


def _make_warm_chat_session(sid: str, rng: random.Random) -> Tuple[dict, int]:
    """8-turn private long-chain session: 1.5k -> 12k tokens (disjoint IDs [4M, 5M))."""
    def _tk(n: int) -> List[int]:
        return [rng.randrange(4_000_000, 5_000_000) for _ in range(n)]

    cur = _tk(1500)
    sess: Dict[str, Any] = {"id": sid, "num_turns": 8}
    total_prompt = 0
    for t_idx in range(1, 9):
        resp = _tk(200)
        sess[f"turn_{t_idx}"] = {"input_ids": list(cur), "response_ids": resp}
        total_prompt += len(cur)
        cur = cur + resp + _tk(1300)
    return sess, total_prompt


def _make_synth_row(cls: str, sid: str, rng: random.Random) -> Tuple[dict, int]:
    """Synthetic fallback for --synth-only local smoke tests."""
    if cls == "trans":
        plen = rng.choice(list(range(256, 769, 8)))
        inp = [rng.randrange(2_000_000, 3_000_000) for _ in range(plen)]
        return {"id": sid, "num_turns": 1, "turn_1": {"input_ids": inp, "response_ids": [13, 271, 488]}}, plen
    if cls == "chat":
        n_turns, base, step, lo, hi = 6, 500, 400, 5_000_000, 6_000_000
    else:  # agentic
        n_turns, base, step, lo, hi = 20, 400, 200, 6_000_000, 7_000_000
    cur = [rng.randrange(lo, hi) for _ in range(base)]
    sess: Dict[str, Any] = {"id": sid, "num_turns": n_turns}
    tot = 0
    for t_idx in range(1, n_turns + 1):
        resp = [rng.randrange(lo, hi) for _ in range(64)]
        sess[f"turn_{t_idx}"] = {"input_ids": list(cur), "response_ids": resp}
        tot += len(cur)
        cur = cur + resp + [rng.randrange(lo, hi) for _ in range(step)]
    return sess, tot


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build enhanced 3-axis drift workloads")
    ap.add_argument("--out", default="drift-enhance/data", help="Output dir (relative to Heter-Bench unless abs)")
    ap.add_argument("--phase-s", type=float, default=d3.PHASE_S)
    ap.add_argument("--struct-variants", type=int, default=150)
    ap.add_argument("--struct-prefix-tokens", type=int, default=2000)
    ap.add_argument("--struct-body-tokens", type=int, default=64)
    ap.add_argument("--struct-alpha", type=float, default=1.0)
    ap.add_argument("--warm-chat-ratio", type=float, default=0.5)
    ap.add_argument("--page-size", type=int, default=8)
    ap.add_argument("--synth-only", action="store_true", help="Synthesize trans/chat/agentic locally")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    slices = d3.make_slices(args.phase_s)
    total_s = slices[-1][2] + slices[-1][1]
    targets = _target_shares(args.warm_chat_ratio)
    active_classes = [c for c in ("struct", "chat", "warm_chat", "agentic", "trans") if any(c in targets[sl] for sl, _, _ in slices)]

    out_root = pathlib.Path(args.out)
    if not out_root.is_absolute():
        out_root = BENCH_DIR / out_root
    if out_root.exists() and not args.force and not args.dry_run:
        raise SystemExit(f"{out_root} already exists; pass --force to overwrite")

    # Token budgets per slice (at max bg=2x for trans)
    need: Dict[str, Dict[str, float]] = {c: {} for c in active_classes}
    for sl, secs, _ in slices:
        budget = d3.TOK_PER_S * secs
        for c in active_classes:
            share = targets[sl].get(c, 0.0) * (max(d3.BG_LEVELS.values()) if c == "trans" else 1.0)
            need[c][sl] = share * budget

    # Estimate tok/session
    real_pools: Dict[str, list] = {}
    tok_per_sess: Dict[str, float] = {}
    for c in active_classes:
        if c == "struct":
            tok_per_sess[c] = float(args.struct_prefix_tokens + args.struct_body_tokens)
        elif c == "warm_chat":
            # 8 turns: 1500 + 3000 + ... + 12000 = 54000
            tok_per_sess[c] = 54000.0
        elif args.synth_only:
            tok_per_sess[c] = {"trans": 512.0, "chat": 9800.0, "agentic": 56000.0}[c]
        else:
            sample = d3.load_class(c, 200)
            tok_per_sess[c] = sum(d3._prompt_tokens(s, n) for _l, s, n in sample) / max(1, len(sample))

    sess_need = {
        c: {sl: max(1, int(round(need[c][sl] * d3.MARGIN / max(1.0, tok_per_sess[c])))) for sl, _, _ in slices}
        for c in active_classes
    }
    total_need = {c: sum(v.values()) for c, v in sess_need.items()}

    print("[plan] tok/sess:", " ".join(f"{c}={v:.0f}" for c, v in tok_per_sess.items()))
    for sl, _, _ in slices:
        print(f"  {sl:9s} " + " ".join(f"{c}={sess_need[c][sl]}" for c in active_classes))
    if args.dry_run:
        return 0

    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # Load real pools where needed
    for c in active_classes:
        if c not in ("struct", "warm_chat") and not args.synth_only:
            real_pools[c] = d3.load_class(c, total_need[c])
    cursors = {c: 0 for c in active_classes}

    prefixes = _build_struct_prefixes(args.struct_variants, args.struct_prefix_tokens, args.page_size, d3.SEED)
    zipf = ZipfSampler(args.struct_variants, args.struct_alpha, d3.SEED + 101)
    body_rng = random.Random(d3.SEED + 202)
    warm_rng = random.Random(d3.SEED + 303)
    synth_rng = random.Random(d3.SEED + 404)
    top20_k = max(1, int(round(0.2 * args.struct_variants)))
    struct_total_reqs, struct_top20_reqs = 0, 0

    id_seen: Dict[str, str] = {}
    manifest: Dict[str, Any] = {
        "variants": args.struct_variants,
        "unique_prefix_headers": len({tuple(p[: args.page_size]) for p in prefixes}),
        "struct_prefix_tokens": args.struct_prefix_tokens,
        "struct_body_tokens": args.struct_body_tokens,
        "struct_alpha": args.struct_alpha,
        "warm_chat_ratio": args.warm_chat_ratio,
        "phase_s": args.phase_s,
        "slices": {},
        "sessions": {},
        "tokens": {},
        "tok_per_sess": tok_per_sess,
    }

    for sl, secs, start in slices:
        sdir = out_root / sl
        sdir.mkdir(parents=True, exist_ok=True)
        manifest["slices"][sl] = {"seconds": secs, "start_s": start}
        manifest["sessions"][sl] = {}
        manifest["tokens"][sl] = {}

        for c in active_classes:
            k = sess_need[c][sl]
            tok_sum = 0
            out_f = sdir / f"{c}.jsonl"
            with out_f.open("w", encoding="utf-8") as f:
                if c == "struct":
                    for i in range(k):
                        v = zipf.sample()
                        struct_total_reqs += 1
                        if v < top20_k:
                            struct_top20_reqs += 1
                        sid = f"struct-v{v:04d}-{sl}-{i:06d}"
                        body = [body_rng.randrange(1_000_000, 2_000_000) for _ in range(args.struct_body_tokens)]
                        inp = prefixes[v] + body
                        rec = {"id": sid, "num_turns": 1, "turn_1": {"input_ids": inp, "response_ids": [13, 271, 488]}}
                        f.write(json.dumps({sid: rec}, ensure_ascii=False) + "\n")
                        tok_sum += len(inp)
                elif c == "warm_chat":
                    for i in range(k):
                        sid = f"warmchat-{sl}-{i:05d}"
                        rec, pt = _make_warm_chat_session(sid, warm_rng)
                        f.write(json.dumps({sid: rec}, ensure_ascii=False) + "\n")
                        tok_sum += pt
                elif args.synth_only:
                    for i in range(k):
                        sid = f"{c}-synth-{sl}-{i:06d}"
                        rec, pt = _make_synth_row(c, sid, synth_rng)
                        f.write(json.dumps({sid: rec}, ensure_ascii=False) + "\n")
                        tok_sum += pt
                else:
                    rows = real_pools[c][cursors[c] : cursors[c] + k]
                    if len(rows) < k:
                        raise SystemExit(f"{c}/{sl}: need {k}, only {len(rows)} left")
                    cursors[c] += k
                    for line, sess, n_turns in rows:
                        sid = str(sess.get("id"))
                        if sid in id_seen:
                            raise SystemExit(f"Duplicate session_id {sid}: {id_seen[sid]} vs {c}/{sl}")
                        id_seen[sid] = f"{c}/{sl}"
                        f.write(line if line.endswith("\n") else line + "\n")
                        tok_sum += d3._prompt_tokens(sess, n_turns)
            manifest["sessions"][sl][c] = k
            manifest["tokens"][sl][c] = tok_sum

    manifest["top20_req_share"] = round(struct_top20_reqs / max(1, struct_total_reqs), 4)

    class_meta = {
        "struct": ("Struct", 0.0, 0.0),
        "chat": ("ShareGPT", 4.15, 0.971),
        "warm_chat": ("WarmChat", math.log(45.0), 0.05),
        "agentic": ("AgentBank_alfred", 1.81, 1.092),
        "trans": ("AgentBank_apps", 0.0, 0.0),
    }

    for tag, bg in d3.BG_LEVELS.items():
        plan: Dict[str, Any] = {
            "bg": bg,
            "total_s": total_s,
            "tok_per_s": d3.TOK_PER_S,
            "slices": [
                {"name": sl, "start_s": st, "end_s": st + sc, "seconds": sc}
                for sl, sc, st in slices
            ],
            "classes": {},
        }
        for c in active_classes:
            tname, mu, sigma = class_meta[c]
            per_slice = {}
            for sl, secs, _ in slices:
                budget = d3.TOK_PER_S * secs
                share = targets[sl].get(c, 0.0) * (bg if c == "trans" else 1.0)
                tokens = share * budget
                per_sess = max(1.0, manifest["tokens"][sl][c] / max(1, manifest["sessions"][sl][c]))
                lam = tokens / (secs * per_sess)
                per_slice[sl] = {
                    "file": _rel_or_abs(out_root / sl / f"{c}.jsonl", BENCH_DIR),
                    "lambda_rate": round(lam, 6),
                    "sessions": manifest["sessions"][sl][c],
                    "tokens": manifest["tokens"][sl][c],
                    "target_share": round(share, 4),
                }
            plan["classes"][c] = {"task": tname, "mu": mu, "sigma": sigma, "per_slice": per_slice}

        (out_root / f"{tag}.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[done] -> {out_root} (unique_headers={manifest['unique_prefix_headers']}/{args.struct_variants}, "
        f"top20_share={manifest['top20_req_share']:.1%})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
