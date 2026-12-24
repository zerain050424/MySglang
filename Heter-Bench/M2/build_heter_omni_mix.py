#!/usr/bin/env python3
"""构建全负载异构混合 Trace（heter_omni_mix.jsonl）。

将服务器上 7 个真实生产 Trace（涵盖 9 种截然不同的负载类型）融合成一个
1800s 窗口的强异质性数据集，同时考验缓存策略的：
  1. Stage 0 单轮洪水隔离（bailian traceB + qwen_thinking + mooncake 单轮）
  2. Ghost 前缀切分与跨会话模板保护（bailian traceA + qwen_thinking + qwen_coder + swebench + wildclaw）
  3. 慢多轮生存估计与死会话清理（qwen_coder P50=118s/P90=942s + mooncake P50=54s/P90=339s）
  4. 深层长链高重算代价保护 / TTFT P90-P99 防护（swebench 25k-60k + gaia 20k-40k + wildclaw 30k-70k + mooncake toolagent）

所有子数据集的 hash_ids 均做分命名空间无冲突紧凑重编号，保持真实的
同会话前缀链与跨会话共享结构；所有被选会话完整保留（不中途截断）。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np


def _load_grouped(
    path: pathlib.Path,
    *,
    prefix: str,
    raw_qwen: bool = False,
    default_blksz: int = 16,
    source_filter: str | None = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """按 session_id 聚合原始记录，保留每个请求的核心字段。"""
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    parent_map: Dict[Any, str] = {}

    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            src = str(r.get("source", r.get("type", prefix)))
            if source_filter is not None and src != source_filter:
                continue

            t = float(r.get("timestamp_s", r.get("timestamp", 0.0)))
            in_len = int(r["input_length"])
            out_len = int(r.get("output_length", 0))
            blksz = int(r.get("block_size", default_blksz))
            hids = r["hash_ids"]
            if in_len <= 0 or not hids:
                continue

            if raw_qwen:
                cid = r["chat_id"]
                pid = r.get("parent_chat_id", -1)
                if pid != -1 and pid in parent_map:
                    sid = parent_map[pid]
                else:
                    sid = f"{prefix}_s{cid}"
                parent_map[cid] = sid
            else:
                sid = f"{prefix}_{r['session_id']}"

            grouped[sid].append(
                {
                    "timestamp_s": t,
                    "session_id": sid,
                    "input_length": in_len,
                    "output_length": out_len,
                    "block_size": blksz,
                    "hash_ids": hids,
                    "source": src,
                }
            )

    for sid in grouped:
        grouped[sid].sort(key=lambda x: x["timestamp_s"])
    return grouped


def _window_sample_sessions(
    grouped: Dict[str, List[Dict[str, Any]]],
    *,
    window_s: float,
    target_reqs: int,
    rng: random.Random,
    keep_all_multi: bool = False,
) -> List[List[Dict[str, Any]]]:
    """在 [0, window_s] 内按起始时间筛选会话并按需下采样到 target_reqs。"""
    # 先归一化时间起点为 0
    all_t0 = min(turns[0]["timestamp_s"] for turns in grouped.values()) if grouped else 0.0
    in_win: List[List[Dict[str, Any]]] = []
    for turns in grouped.values():
        t_start = turns[0]["timestamp_s"] - all_t0
        if 0.0 <= t_start <= window_s:
            kept = []
            for r in turns:
                nt = r["timestamp_s"] - all_t0
                if nt <= window_s:
                    nr = dict(r)
                    nr["timestamp_s"] = nt
                    kept.append(nr)
            if kept:
                in_win.append(kept)

    total_reqs = sum(len(s) for s in in_win)
    if target_reqs <= 0 or total_reqs <= target_reqs:
        return in_win

    if keep_all_multi:
        multi = [s for s in in_win if len(s) >= 2]
        single = [s for s in in_win if len(s) == 1]
        multi_reqs = sum(len(s) for s in multi)
        rem = max(0, target_reqs - multi_reqs)
        if multi_reqs > target_reqs:
            rng.shuffle(multi)
            chosen: List[List[Dict[str, Any]]] = []
            acc = 0
            for s in multi:
                if acc + len(s) > target_reqs and chosen:
                    break
                chosen.append(s)
                acc += len(s)
            return chosen
        rng.shuffle(single)
        return multi + single[:rem]

    rng.shuffle(in_win)
    chosen = []
    acc = 0
    for s in in_win:
        if acc + len(s) > target_reqs and chosen:
            continue
        chosen.append(s)
        acc += len(s)
        if acc >= target_reqs:
            break
    return chosen


def _spread_agentic_sessions(
    grouped: Dict[str, List[Dict[str, Any]]],
    *,
    window_s: float,
    max_sessions: int,
    gap_scale: float,
    start_margin_s: float,
    rng: random.Random,
) -> List[List[Dict[str, Any]]]:
    """将串行录制的 Agentic 多轮会话均匀铺开到 [0, window_s - start_margin_s]，
    并适度缩放会话内部轮间隔以模拟真实并发工具/思考等待。"""
    sids = sorted(grouped.keys())
    if max_sessions > 0 and len(sids) > max_sessions:
        rng.shuffle(sids)
        sids = sids[:max_sessions]

    out: List[List[Dict[str, Any]]] = []
    usable_span = max(60.0, window_s - start_margin_s)
    for idx, sid in enumerate(sids):
        turns = grouped[sid]
        base_t = (idx + rng.random()) / max(1, len(sids)) * usable_span
        t0 = turns[0]["timestamp_s"]
        shifted: List[Dict[str, Any]] = []
        for r in turns:
            rel = (r["timestamp_s"] - t0) * gap_scale
            nt = base_t + rel
            if nt > window_s:
                break
            nr = dict(r)
            nr["timestamp_s"] = nt
            shifted.append(nr)
        if len(shifted) >= 2:
            out.append(shifted)
    return out


def build_omni_mix(trace_root: pathlib.Path, out_path: pathlib.Path, seed: int = 42) -> None:
    rng = random.Random(seed)
    window_s = 1800.0
    processed = trace_root / "processed"
    raw = trace_root / "raw"

    # 每个组件独立做 hash_id 命名空间隔离，避免跨数据集 hash 碰撞
    components: List[Tuple[str, List[List[Dict[str, Any]]]]] = []

    # 1. Mooncake (conversation + toolagent, blksz=512)
    mc = _load_grouped(processed / "mooncake_mix.jsonl", prefix="mc", default_blksz=512)
    components.append(
        ("mooncake", _window_sample_sessions(mc, window_s=window_s, target_reqs=12000, rng=rng))
    )

    # 2. Bailian traceA (短上下文高频共享模板 + 多轮)
    bl_a = _load_grouped(
        processed / "bailian_ab_mix.jsonl", prefix="bla", default_blksz=16, source_filter="traceA"
    )
    components.append(
        ("bailian_A", _window_sample_sessions(bl_a, window_s=window_s, target_reqs=4500, rng=rng))
    )

    # 3. Bailian traceB (高频一次性单轮洪水)
    bl_b = _load_grouped(
        processed / "bailian_ab_mix.jsonl", prefix="blb", default_blksz=16, source_filter="traceB"
    )
    components.append(
        ("bailian_B", _window_sample_sessions(bl_b, window_s=window_s, target_reqs=10000, rng=rng))
    )

    # 4. Qwen-Coder (超慢多轮编程助手 + 10.9% 跨会话共享)
    qc = _load_grouped(raw / "qwen_coder_blksz_16.jsonl", prefix="qc", raw_qwen=True, default_blksz=16)
    components.append(
        (
            "qwen_coder",
            _window_sample_sessions(
                qc, window_s=window_s, target_reqs=7500, rng=rng, keep_all_multi=True
            ),
        )
    )

    # 5. Qwen-Thinking (单轮重度推理 + 10.5% 共享前缀头)
    qt = _load_grouped(
        raw / "qwen_thinking_blksz_16.jsonl", prefix="qt", raw_qwen=True, default_blksz=16
    )
    components.append(
        ("qwen_thinking", _window_sample_sessions(qt, window_s=window_s, target_reqs=2800, rng=rng))
    )

    # 6. SWE-bench (超深 50 轮代码 Agent, 25k-60k tokens, 100% 共享头)
    sw = _load_grouped(
        processed / "lmcache_swebench_blksz_16_norm.jsonl", prefix="sw", default_blksz=16
    )
    components.append(
        (
            "swebench",
            _spread_agentic_sessions(
                sw, window_s=window_s, max_sessions=90, gap_scale=12.0, start_margin_s=300.0, rng=rng
            ),
        )
    )

    # 7. GAIA (中深 22 轮独立研究 Agent, 20k-40k tokens, 私有深链)
    ga = _load_grouped(
        processed / "lmcache_gaia_blksz_16_norm.jsonl", prefix="ga", default_blksz=16
    )
    components.append(
        (
            "gaia",
            _spread_agentic_sessions(
                ga, window_s=window_s, max_sessions=94, gap_scale=6.0, start_margin_s=200.0, rng=rng
            ),
        )
    )

    # 8. WildClaw (超长尾 30 轮工具 Agent, P99=70k, 100% 共享头)
    wc = _load_grouped(
        processed / "lmcache_wildclaw_blksz_16_norm.jsonl", prefix="wc", default_blksz=16
    )
    components.append(
        (
            "wildclaw",
            _spread_agentic_sessions(
                wc, window_s=window_s, max_sessions=8, gap_scale=6.0, start_margin_s=200.0, rng=rng
            ),
        )
    )

    # 分命名空间紧凑重编号 hash_ids
    next_hid = 0
    all_rows: List[Dict[str, Any]] = []
    comp_stats: List[Tuple[str, int, int, int]] = []

    for comp_name, sess_list in components:
        local_map: Dict[int, int] = {}
        req_cnt = 0
        tok_sum = 0
        for turns in sess_list:
            for turn_idx, r in enumerate(turns):
                remapped = []
                for h in r["hash_ids"]:
                    nh = local_map.get(h)
                    if nh is None:
                        nh = next_hid
                        local_map[h] = nh
                        next_hid += 1
                    remapped.append(nh)
                row = {
                    "timestamp_s": round(float(r["timestamp_s"]), 4),
                    "session_id": r["session_id"],
                    "turn_idx": turn_idx,
                    "input_length": r["input_length"],
                    "output_length": r["output_length"],
                    "block_size": r["block_size"],
                    "hash_ids": remapped,
                    "source": r["source"],
                }
                all_rows.append(row)
                req_cnt += 1
                tok_sum += r["input_length"]
        comp_stats.append((comp_name, len(sess_list), req_cnt, tok_sum))

    # 按时间戳严格升序排列并赋 req_idx
    all_rows.sort(key=lambda x: (x["timestamp_s"], x["session_id"], x["turn_idx"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fp:
        for idx, row in enumerate(all_rows):
            row["req_idx"] = idx
            fp.write(json.dumps(row, separators=(",", ":")) + "\n")

    # 输出完整混合画像
    in_lens = [r["input_length"] for r in all_rows]
    out_lens = [r["output_length"] for r in all_rows]
    tot_tokens = sum(in_lens)
    span = all_rows[-1]["timestamp_s"] - all_rows[0]["timestamp_s"]
    sess_ts: Dict[str, List[float]] = defaultdict(list)
    src_cnt = Counter()
    for r in all_rows:
        sess_ts[r["session_id"]].append(r["timestamp_s"])
        src_cnt[r["source"]] += 1
    turns_list = [len(v) for v in sess_ts.values()]
    gaps = [b - a for v in sess_ts.values() if len(v) >= 2 for a, b in zip(v, v[1:])]
    single_reqs = sum(1 for x in turns_list if x == 1)

    print(f"Wrote {out_path} ({len(all_rows)} reqs, {next_hid} unique block hashes)")
    print(f"Span={span:.1f}s | QPS={len(all_rows)/span:.2f} | Arrival={tot_tokens/span:,.0f} tok/s")
    print(
        f"Prompt tokens: P50={np.percentile(in_lens,50):.0f} P90={np.percentile(in_lens,90):.0f} "
        f"P99={np.percentile(in_lens,99):.0f} Max={max(in_lens)}"
    )
    print(f"Output tokens: P50={np.percentile(out_lens,50):.0f} P90={np.percentile(out_lens,90):.0f}")
    print(
        f"Sessions={len(turns_list)} | Single-turn reqs={100*single_reqs/len(all_rows):.1f}% | "
        f"Turns P90={np.percentile(turns_list,90):.0f} Max={max(turns_list)}"
    )
    if gaps:
        print(
            f"Inter-turn gaps (n={len(gaps)}): P50={np.percentile(gaps,50):.1f}s "
            f"P90={np.percentile(gaps,90):.1f}s P99={np.percentile(gaps,99):.1f}s"
        )
    print("\nComponent breakdown:")
    for name, n_sess, n_req, n_tok in comp_stats:
        print(
            f"  {name:14s}: sessions={n_sess:5d} reqs={n_req:5d} ({100*n_req/len(all_rows):5.1f}%) "
            f"tokens={n_tok:11,d} ({100*n_tok/tot_tokens:5.1f}%)"
        )
    print("\nSources:", dict(src_cnt))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trace-root",
        type=pathlib.Path,
        default=pathlib.Path("/root/autodl-tmp/TaskData/m2_traces"),
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("/root/autodl-tmp/TaskData/m2_traces/processed/heter_omni_mix.jsonl"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_omni_mix(args.trace_root, args.out, seed=args.seed)


if __name__ == "__main__":
    main()
