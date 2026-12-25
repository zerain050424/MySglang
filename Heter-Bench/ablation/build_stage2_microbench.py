"""Deterministic generator for the Stage-2 pricing stress microbenchmark (`v3_rho65_c174k`).

Designed for A100-7B (`cap=174,304`, `f=0.30`, `win_s=600.0`, `out=16`) to route eviction
pressure into Stage 2 (`PricedFallback`) so Stage-2 pricing (`full` vs `wo_stage2_pricing`,
`wo_survival_priv`, `wo_depth_cost`) can be isolated cleanly from Stage 0 one-shot traffic.

Traffic mix (default `seed=42`, `win_s=600.0`, `block_size=16`, `out_len=16`):
- Class A (`deep_agent`): rate=0.05 sess/s, 10,240 base + up to 8 turns (+2,048 tok/turn),
  inter-turn gap ~ Uniform(18, 22) s.
- Class B (`short_churn`): rate=0.80 sess/s, 2,048 base + 2 turns (+1,024 tok),
  inter-turn gap ~ Uniform(3, 5) s.
- Class C (`shared_tmpl`): rate=0.45 req/s, 4 shared templates x 6,144 tok + 512 unique suffix.
- Class D (`one_shot`): rate=0.25 req/s, 2,048 tok single-turn noise.

Exposes `build_sessions(...)` for the CPU simulator and writes standard M2 JSONL when run
as a CLI (for live SGLang replay via `Heter-Bench/M2/run_live_gpu.py`).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
from array import array
from typing import Any, Dict, List, Tuple

DEFAULT_SEED = 42
DEFAULT_WINDOW_S = 600.0
DEFAULT_BLOCK_SIZE = 16
DEFAULT_OUT_LEN = 16


def build_raw_events(
    *,
    seed: int = DEFAULT_SEED,
    win_s: float = DEFAULT_WINDOW_S,
    block_size: int = DEFAULT_BLOCK_SIZE,
    out_len: int = DEFAULT_OUT_LEN,
    rate_deep: float = 0.05,
    rate_churn: float = 0.80,
    rate_tmpl: float = 0.45,
    rate_shot: float = 0.25,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build deterministic block-hashed events matching `v3_rho65_c174k`."""
    if block_size <= 0:
        raise ValueError(f"block_size must be > 0, got {block_size}")
    rng = random.Random(seed)
    next_hid = 1

    def _fresh_blocks(n_tokens: int) -> List[int]:
        nonlocal next_hid
        if n_tokens % block_size != 0:
            raise ValueError(f"n_tokens={n_tokens} not divisible by block_size={block_size}")
        n_blk = n_tokens // block_size
        out = list(range(next_hid, next_hid + n_blk))
        next_hid += n_blk
        return out

    templates = [_fresh_blocks(6144) for _ in range(4)]
    events: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {
        "deep_agent": 0,
        "short_churn": 0,
        "shared_tmpl": 0,
        "one_shot": 0,
    }
    sess_counts: Dict[str, int] = {k: 0 for k in counts}
    sid_idx = 0

    def _push(ts: float, sid: str, source: str, turn_idx: int, hash_ids: List[int]) -> None:
        events.append(
            {
                "timestamp_s": round(ts, 6),
                "session_id": sid,
                "source": source,
                "turn": turn_idx,
                "input_length": len(hash_ids) * block_size,
                "output_length": int(out_len),
                "block_size": int(block_size),
                "hash_ids": list(hash_ids),
            }
        )
        counts[source] += 1

    # Class A: Deep Agentic Chains (10k + 8 turns x 2048 -> up to 24.5k, gap 18-22s)
    t = 0.0
    while t < win_s:
        t += rng.expovariate(rate_deep)
        if t >= win_s:
            break
        sid_idx += 1
        sid = f"deep_{sid_idx}"
        prefix = _fresh_blocks(10240)
        cur_t = t
        added = 0
        for ti in range(8):
            if cur_t > win_s:
                break
            if ti > 0:
                prefix = prefix + _fresh_blocks(2048)
            _push(cur_t, sid, "deep_agent", ti, prefix)
            added += 1
            cur_t += rng.uniform(18.0, 22.0)
        if added:
            sess_counts["deep_agent"] += 1

    # Class B: Short-lived 2-turn QPRIVATE churners (2048 + 1024, gap 3-5s)
    t = 0.0
    while t < win_s:
        t += rng.expovariate(rate_churn)
        if t >= win_s:
            break
        sid_idx += 1
        sid = f"churn_{sid_idx}"
        prefix = _fresh_blocks(2048)
        cur_t = t
        added = 0
        for ti in range(2):
            if cur_t > win_s:
                break
            if ti > 0:
                prefix = prefix + _fresh_blocks(1024)
            _push(cur_t, sid, "short_churn", ti, prefix)
            added += 1
            cur_t += rng.uniform(3.0, 5.0)
        if added:
            sess_counts["short_churn"] += 1

    # Class C: Shared Templates (4 x 6144 + 512 unique suffix)
    t = 0.0
    while t < win_s:
        t += rng.expovariate(rate_tmpl)
        if t >= win_s:
            break
        sid_idx += 1
        sid = f"tmpl_{sid_idx}"
        hids = templates[rng.randrange(len(templates))] + _fresh_blocks(512)
        _push(t, sid, "shared_tmpl", 0, hids)
        sess_counts["shared_tmpl"] += 1

    # Class D: One-shot Noise (2048 tok single-turn)
    t = 0.0
    while t < win_s:
        t += rng.expovariate(rate_shot)
        if t >= win_s:
            break
        sid_idx += 1
        sid = f"shot_{sid_idx}"
        _push(t, sid, "one_shot", 0, _fresh_blocks(2048))
        sess_counts["one_shot"] += 1

    events.sort(key=lambda e: (e["timestamp_s"], e["session_id"], e["turn"]))
    total_prompt = sum(int(e["input_length"]) for e in events)
    stats = {
        "seed": seed,
        "win_s": win_s,
        "block_size": block_size,
        "out_len": out_len,
        "requests": len(events),
        "sessions": sum(sess_counts.values()),
        "requests_by_source": counts,
        "sessions_by_source": sess_counts,
        "total_prompt_tokens": total_prompt,
        "unique_blocks": next_hid - 1,
        "unique_tokens": (next_hid - 1) * block_size,
    }
    return events, stats


def build_sessions(
    *,
    seed: int = DEFAULT_SEED,
    win_s: float = DEFAULT_WINDOW_S,
    block_size: int = DEFAULT_BLOCK_SIZE,
    out_len: int = DEFAULT_OUT_LEN,
) -> Tuple[List[Any], Dict[str, Any]]:
    """Build `sim.workload.session_data.Session` objects for simulator runs."""
    from sim.workload.session_data import Session, Turn

    events, stats = build_raw_events(
        seed=seed,
        win_s=win_s,
        block_size=block_size,
        out_len=out_len,
    )
    grouped: Dict[str, Tuple[str, List[Turn]]] = {}
    for ev in events:
        sid = ev["session_id"]
        src = ev["source"]
        tokens: List[int] = []
        for hid in ev["hash_ids"]:
            tokens.extend([hid + 1] * block_size)
        turn = Turn(t=float(ev["timestamp_s"]), prompt=array("I", tokens), out=int(ev["output_length"]))
        if sid not in grouped:
            grouped[sid] = (src, [turn])
        else:
            grouped[sid][1].append(turn)

    sessions = [
        Session(session_id=sid, turns=turns, task_name=src)
        for sid, (src, turns) in grouped.items()
    ]
    return sessions, stats


def write_m2_jsonl(out_path: pathlib.Path, events: List[Dict[str, Any]]) -> None:
    """Write events as standard M2 JSONL compatible with `run_live_gpu.py`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fp:
        for ev in events:
            row = {
                "timestamp_s": ev["timestamp_s"],
                "session_id": ev["session_id"],
                "source": ev["source"],
                "input_length": ev["input_length"],
                "output_length": ev["output_length"],
                "block_size": ev["block_size"],
                "hash_ids": ev["hash_ids"],
            }
            fp.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stage-2 pricing stress microbenchmark (M2 JSONL).")
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent / "stage2_microbench_v3_rho65.jsonl",
        help="Output JSONL path.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--window-s", type=float, default=DEFAULT_WINDOW_S)
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    parser.add_argument("--out-len", type=int, default=DEFAULT_OUT_LEN)
    args = parser.parse_args()

    events, stats = build_raw_events(
        seed=args.seed,
        win_s=args.window_s,
        block_size=args.block_size,
        out_len=args.out_len,
    )
    write_m2_jsonl(args.out, events)
    print(json.dumps({"out": str(args.out), **stats}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
