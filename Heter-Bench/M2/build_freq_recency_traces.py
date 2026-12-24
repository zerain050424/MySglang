#!/usr/bin/env python3
"""构建 Frequency 主导与 Recency 主导两套极端负载（M2 开环 JSONL 口径）。

1. freq_dominated.jsonl（频率主导 — LFU/S3-FIFO 大胜 LRU，HeterCache 紧咬最优）：
   - 热门高频跨会话共享模板（来自 Bailian traceA + Qwen-Thinking + Qwen-Coder 的高频共享头），
     紧凑工作集（~500k tokens），以独立单轮/短会话反复访问（~10,000 reqs）；
   - 高体积一次性冷扫描洪水（来自 Bailian traceB + Mooncake 纯单轮长请求，~10,000 reqs，
     总写入量 >40M tokens），持续洗刷 LRU 缓存。
   - 在 cap=1M 下：热模板工作集 < cap << 冷扫描冲刷量。

2. recency_dominated.jsonl（时间局部性主导 — LRU 大胜 LFU/S3-FIFO，HeterCache 紧咬 LRU）：
   - 纯多轮私有长链（来自 SWE-bench + GAIA + Qwen-Coder 多轮会话，按会话独立重编号
     消除跨会话共享，每条会话 8–50 轮，活跃持续 ~60–200s 后彻底结束、永不再访）；
   - 约 350 条会话在 1800s 内按顺序匀速滑动到达，任一时刻活跃工作集 ~600k tokens，
     但历史已结束死会话累计工作集 >10M tokens 且频次极高。
   - 在 cap=1.2M 下：当前活跃工作集 < cap << 历史死会话总量。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np


def _load_qwen_sessions(path: pathlib.Path, prefix: str) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    parent_map: Dict[Any, str] = {}
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            r = json.loads(line)
            hids = r.get("hash_ids")
            in_len = int(r["input_length"])
            if not hids or in_len <= 0:
                continue
            cid = r["chat_id"]
            pid = r.get("parent_chat_id", -1)
            sid = parent_map[pid] if (pid != -1 and pid in parent_map) else f"{prefix}_s{cid}"
            parent_map[cid] = sid
            grouped[sid].append(
                {
                    "timestamp_s": float(r["timestamp"]),
                    "session_id": sid,
                    "input_length": in_len,
                    "output_length": int(r.get("output_length", 0)),
                    "block_size": 16,
                    "hash_ids": hids,
                    "source": str(r.get("type", prefix)),
                }
            )
    for sid in grouped:
        grouped[sid].sort(key=lambda x: x["timestamp_s"])
    return grouped


def _load_m2_sessions(
    path: pathlib.Path, prefix: str, default_blksz: int = 16, source_filter: str | None = None
) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            r = json.loads(line)
            src = str(r.get("source", prefix))
            if source_filter is not None and src != source_filter:
                continue
            hids = r.get("hash_ids")
            in_len = int(r["input_length"])
            if not hids or in_len <= 0:
                continue
            sid = f"{prefix}_{r['session_id']}"
            grouped[sid].append(
                {
                    "timestamp_s": float(r.get("timestamp_s", 0.0)),
                    "session_id": sid,
                    "input_length": in_len,
                    "output_length": int(r.get("output_length", 0)),
                    "block_size": int(r.get("block_size", default_blksz)),
                    "hash_ids": hids,
                    "source": src,
                }
            )
    for sid in grouped:
        grouped[sid].sort(key=lambda x: x["timestamp_s"])
    return grouped


def _print_summary(name: str, out_path: pathlib.Path, rows: List[Dict[str, Any]], n_uniq: int) -> None:
    in_lens = [r["input_length"] for r in rows]
    span = max(1.0, rows[-1]["timestamp_s"] - rows[0]["timestamp_s"])
    sess_ts: Dict[str, List[float]] = defaultdict(list)
    src_cnt = Counter()
    for r in rows:
        sess_ts[r["session_id"]].append(r["timestamp_s"])
        src_cnt[r["source"]] += 1
    turns = [len(v) for v in sess_ts.values()]
    gaps = [b - a for v in sess_ts.values() if len(v) >= 2 for a, b in zip(v, v[1:])]
    single = sum(1 for x in turns if x == 1)
    print(f"=== {name} -> {out_path} ===")
    print(
        f"  reqs={len(rows)} uniq_blocks={n_uniq} span={span:.1f}s "
        f"qps={len(rows)/span:.2f} arrival={sum(in_lens)/span:,.0f} tok/s"
    )
    print(
        f"  prompt: P50={np.percentile(in_lens,50):.0f} P90={np.percentile(in_lens,90):.0f} "
        f"P99={np.percentile(in_lens,99):.0f} Max={max(in_lens)}"
    )
    print(
        f"  sessions={len(turns)} single_turn_reqs={100*single/len(rows):.1f}% "
        f"turns_P50={np.percentile(turns,50):.0f} P90={np.percentile(turns,90):.0f} Max={max(turns)}"
    )
    if gaps:
        print(
            f"  gaps(n={len(gaps)}): P50={np.percentile(gaps,50):.1f}s P90={np.percentile(gaps,90):.1f}s"
        )
    print(f"  sources={dict(src_cnt)}")


def build_freq_dominated(trace_root: pathlib.Path, out_path: pathlib.Path, seed: int = 42) -> None:
    rng = random.Random(seed)
    window_s = 1200.0
    processed = trace_root / "processed"
    raw = trace_root / "raw"

    # --- 1. 收集高频跨会话共享模板（Hot Shared Templates）---
    # 从真实 trace 中抽取高频跨会话共享前缀（要求共享前缀长度 >= 32 块 = 512 tokens），
    # 搭配真实短查询后缀（<= 16 块 = 256 tokens），形成紧凑的高热工作集（~350k tokens），
    # 以 Zipf 频次反复被不同独立会话访问（12,000 reqs）。
    hot_sources = [
        ("hot_traceA", _load_m2_sessions(processed / "bailian_ab_mix.jsonl", "ba", 16, "traceA"), 3500, 12),
        ("hot_thinking", _load_qwen_sessions(raw / "qwen_thinking_blksz_16.jsonl", "qt"), 2500, 10),
        ("hot_coder", _load_qwen_sessions(raw / "qwen_coder_blksz_16.jsonl", "qc"), 3500, 12),
        ("hot_agent_sys", _load_m2_sessions(processed / "lmcache_swebench_blksz_16_norm.jsonl", "sw", 16), 2500, 8),
    ]

    next_hid = 0
    rows: List[Dict[str, Any]] = []
    hot_shared_tokens = 0
    hot_req_id = 0

    for src_tag, grouped, target_reqs, top_k_templates in hot_sources:
        # 统计每个 block 在多少不同会话中出现
        blk_sids: Dict[int, set] = defaultdict(set)
        for sid, turns in grouped.items():
            seen = set()
            for r in turns:
                for h in r["hash_ids"][:256]:
                    if h not in seen:
                        seen.add(h)
                        if len(blk_sids[h]) < 10:
                            blk_sids[h].add(sid)

        # 提取每个请求的连续共享前缀（跨会话数 >= 3）
        tmpl_counts: Counter = Counter()
        tmpl_map: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
        for sid, turns in grouped.items():
            for r in turns:
                hids = r["hash_ids"]
                prefix = []
                for h in hids[:256]:
                    if len(blk_sids[h]) >= 3:
                        prefix.append(h)
                    else:
                        break
                if len(prefix) >= 32:
                    key = tuple(prefix[:16])
                    tmpl_counts[key] += 1
                    # 保留最长的真实共享前缀作为该模板本体（上限 256 块 = 4096 tokens）
                    if key not in tmpl_map or len(prefix) > len(tmpl_map[key]):
                        tmpl_map[key] = tuple(prefix[:256])

        ranked = [tmpl_map[k] for k, _ in tmpl_counts.most_common(top_k_templates)]
        if not ranked:
            continue

        # 映射模板块到全局无冲突 hash_id
        local_map: Dict[int, int] = {}
        mapped_tmpls: List[List[int]] = []
        for tmpl in ranked:
            m = []
            for h in tmpl:
                nh = local_map.get(h)
                if nh is None:
                    nh = next_hid
                    local_map[h] = nh
                    next_hid += 1
                m.append(nh)
            mapped_tmpls.append(m)
        hot_shared_tokens += len(local_map) * 16

        # Zipf(alpha=1.1) 权重抽样热门模板 + 4~12 块私有查询尾
        weights = [1.0 / ((i + 1) ** 1.1) for i in range(len(mapped_tmpls))]
        for _ in range(target_reqs):
            base_hids = rng.choices(mapped_tmpls, weights=weights, k=1)[0]
            tail_n = rng.randint(4, 12)
            tail_hids = list(range(next_hid, next_hid + tail_n))
            next_hid += tail_n
            full_hids = base_hids + tail_hids
            hot_req_id += 1
            rows.append(
                {
                    "timestamp_s": round(rng.uniform(0.0, window_s), 4),
                    "session_id": f"freq_hot_{hot_req_id}",
                    "turn_idx": 0,
                    "input_length": len(full_hids) * 16,
                    "output_length": rng.randint(64, 256),
                    "block_size": 16,
                    "hash_ids": full_hids,
                    "source": src_tag,
                }
            )

    # --- 2. 收集高体积一次性冷扫描洪水（Cold One-Shot Flood）---
    # 4,000 条 Mooncake 单轮长请求（3k–16k tokens）+ 4,000 条 Bailian traceB 单轮短请求
    mc = _load_m2_sessions(processed / "mooncake_mix.jsonl", "mc", 512)
    mc_singles = [
        turns[0]
        for turns in mc.values()
        if len(turns) == 1 and 2048 <= turns[0]["input_length"] <= 16384
    ]
    rng.shuffle(mc_singles)
    cold_req_id = 0
    for r in mc_singles[:4000]:
        n_blocks = len(r["hash_ids"])
        remapped = list(range(next_hid, next_hid + n_blocks))
        next_hid += n_blocks
        cold_req_id += 1
        rows.append(
            {
                "timestamp_s": round(rng.uniform(0.0, window_s), 4),
                "session_id": f"freq_cold_{cold_req_id}",
                "turn_idx": 0,
                "input_length": r["input_length"],
                "output_length": min(int(r["output_length"]), 256),
                "block_size": 512,
                "hash_ids": remapped,
                "source": "cold_mooncake",
            }
        )

    bl_b = _load_m2_sessions(processed / "bailian_ab_mix.jsonl", "bb", 16, "traceB")
    bl_singles = [turns[0] for turns in bl_b.values() if len(turns) == 1]
    rng.shuffle(bl_singles)
    for r in bl_singles[:4000]:
        n_blocks = len(r["hash_ids"])
        remapped = list(range(next_hid, next_hid + n_blocks))
        next_hid += n_blocks
        cold_req_id += 1
        rows.append(
            {
                "timestamp_s": round(rng.uniform(0.0, window_s), 4),
                "session_id": f"freq_cold_{cold_req_id}",
                "turn_idx": 0,
                "input_length": r["input_length"],
                "output_length": min(int(r["output_length"]), 256),
                "block_size": 16,
                "hash_ids": remapped,
                "source": "cold_traceB",
            }
        )

    rows.sort(key=lambda x: (x["timestamp_s"], x["session_id"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fp:
        for idx, row in enumerate(rows):
            row["req_idx"] = idx
            fp.write(json.dumps(row, separators=(",", ":")) + "\n")

    print(f"[freq_dominated] hot_shared_tokens={hot_shared_tokens:,d}")
    _print_summary("freq_dominated", out_path, rows, next_hid)


def build_recency_dominated(trace_root: pathlib.Path, out_path: pathlib.Path, seed: int = 42) -> None:
    rng = random.Random(seed)
    window_s = 1800.0
    processed = trace_root / "processed"
    raw = trace_root / "raw"

    # 精选纯多轮私链会话（轮次 >= 6，按会话独立重编号 hash_ids 消除跨会话共享，
    # 保证 100% 纯时间局部性：活跃期内高频复用，结束后永不再访）
    sessions_pool: List[Tuple[str, List[Dict[str, Any]]]] = []

    # 1. GAIA（全部 94 条多轮研究 Agent，15–28 轮）
    ga = _load_m2_sessions(processed / "lmcache_gaia_blksz_16_norm.jsonl", "ga", 16)
    for turns in ga.values():
        if len(turns) >= 6:
            sessions_pool.append(("gaia", turns))

    # 2. SWE-bench（抽 120 条深度代码 Agent，限制最多前 25 轮避免单会话过大）
    sw = _load_m2_sessions(processed / "lmcache_swebench_blksz_16_norm.jsonl", "sw", 16)
    sw_list = [turns[:25] for turns in sw.values() if len(turns) >= 10]
    rng.shuffle(sw_list)
    for turns in sw_list[:120]:
        sessions_pool.append(("swebench", turns))

    # 3. Qwen-Coder（筛轮次 >= 6 的多轮编程会话，取 180 条）
    qc = _load_qwen_sessions(raw / "qwen_coder_blksz_16.jsonl", "qc")
    qc_list = [turns[:25] for turns in qc.values() if len(turns) >= 6]
    rng.shuffle(qc_list)
    for turns in qc_list[:180]:
        sessions_pool.append(("coder", turns))

    rng.shuffle(sessions_pool)

    # 在 [0, window_s - 180] 内匀速铺开会话起点，每条会话内部轮间隔 3–8s
    # （活跃期 ~60–150s，同时活跃并发 ~20–25 条会话，活跃工作集 ~450k–700k tokens）
    next_hid = 0
    rows: List[Dict[str, Any]] = []
    usable_span = window_s - 180.0
    n_sess = len(sessions_pool)

    for idx, (src_tag, turns) in enumerate(sessions_pool):
        base_t = (idx + rng.uniform(0.0, 0.8)) / max(1, n_sess) * usable_span
        local_map: Dict[int, int] = {}
        cur_t = base_t
        sid = f"rec_{src_tag}_{idx}"
        for turn_idx, r in enumerate(turns):
            if turn_idx > 0:
                cur_t += rng.uniform(3.0, 8.0)
            if cur_t > window_s:
                break
            remapped = []
            for h in r["hash_ids"]:
                nh = local_map.get(h)
                if nh is None:
                    nh = next_hid
                    local_map[h] = nh
                    next_hid += 1
                remapped.append(nh)
            rows.append(
                {
                    "timestamp_s": round(cur_t, 4),
                    "session_id": sid,
                    "turn_idx": turn_idx,
                    "input_length": r["input_length"],
                    "output_length": min(int(r["output_length"]), 512),
                    "block_size": 16,
                    "hash_ids": remapped,
                    "source": src_tag,
                }
            )

    rows.sort(key=lambda x: (x["timestamp_s"], x["session_id"], x["turn_idx"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fp:
        for idx, row in enumerate(rows):
            row["req_idx"] = idx
            fp.write(json.dumps(row, separators=(",", ":")) + "\n")

    _print_summary("recency_dominated", out_path, rows, next_hid)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trace-root",
        type=pathlib.Path,
        default=pathlib.Path("/root/autodl-tmp/TaskData/m2_traces"),
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("/root/autodl-tmp/TaskData/m2_traces/processed"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_freq_dominated(args.trace_root, args.out_dir / "freq_dominated.jsonl", seed=args.seed)
    build_recency_dominated(args.trace_root, args.out_dir / "recency_dominated.jsonl", seed=args.seed)


if __name__ == "__main__":
    main()
