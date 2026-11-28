#!/usr/bin/env python3
"""Qwen-Bailian Coder 负载构成分析（两层拆分：块级共享度 × 会话形态）。

方法论（已与用户对齐）：
- 会话键：parent_chat_id 链式还原（chat_id 每请求唯一）。
- 块级共享度：share_sessions = 包含该块的独立 chain 数（按 chain 去重，
  不按 chat_id，避免同一条多轮链内部重读被误计为跨会话共享）。
- 第一层：share_sessions >= 2 的块 → struct 成分（跨会话模板）。
- 第二层：私有块按所在 chain 形态归类：
    单轮 chain → trans；多轮 chain 按链级中位 gap <10s → agentic，否则 → chat。
- 统计口径：block-events 与 tokens（events × block_size=16）双口径；
  f 桶复用 P(reuse|f) 与 Frequence.md §2.2 相同的方法（流式历史频次）。
输出：JSON（全量数字）+ 终端摘要。
"""
import json
import pathlib
import statistics
import sys
from collections import Counter, defaultdict

PATH = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/TaskData/m2_traces/raw/qwen_coder_blksz_16.jsonl"
OUT_JSON = sys.argv[2] if len(sys.argv) > 2 else "/root/autodl-tmp/TaskData/m2_traces/reports/qwen_coder_composition.json"
BLOCK_SIZE = 16
AGENTIC_GAP_S = 10.0
BUCKETS = [("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4-7", 4, 7),
           ("8-15", 8, 15), ("16-31", 16, 31), ("32+", 32, 10**9)]


def bucket_of(f):
    for name, lo, hi in BUCKETS:
        if lo <= f <= hi:
            return name
    raise ValueError(f)


def main():
    rows = {}
    with open(PATH) as fp:
        for line in fp:
            d = json.loads(line)
            rows[d["chat_id"]] = d
    n_rows = len(rows)

    # ---- chain reconstruction (parent_chat_id) ----
    root_of = {}
    for cid, d in rows.items():
        r, seen = cid, set()
        while True:
            p = rows[r]["parent_chat_id"]
            if p == -1 or p not in rows or r in seen:
                break
            seen.add(r)
            r = p
        root_of[cid] = r
    chains = defaultdict(list)
    for cid, d in rows.items():
        chains[root_of[cid]].append(d)
    for v in chains.values():
        v.sort(key=lambda d: d["timestamp"])

    # ---- chain morphology ----
    chain_gap = {}
    chain_class = {}
    for r, turns in chains.items():
        if len(turns) == 1:
            chain_class[r] = "trans"
            continue
        gaps = [b["timestamp"] - a["timestamp"] for a, b in zip(turns, turns[1:])]
        med = statistics.median(gaps)
        chain_gap[r] = med
        chain_class[r] = "agentic" if med < AGENTIC_GAP_S else "chat"

    # ---- block-level share (chain-dedup) ----
    # state[b] = [n_chains, last_chain]；同 chain 连续出现只计一次
    state = {}
    for d in sorted(rows.values(), key=lambda x: x["timestamp"]):
        r = root_of[d["chat_id"]]
        for b in set(d["hash_ids"]):
            st = state.get(b)
            if st is None:
                state[b] = [1, r]
            elif st[1] != r:
                st[0] += 1
                st[1] = r
    block_track = {}
    for b, (nch, last_r) in state.items():
        if nch >= 2:
            block_track[b] = "struct"
        else:
            block_track[b] = chain_class[last_r]

    # ---- streaming pass: historical freq + reuse ----
    hist = {}
    last_seen = {}   # b -> [f_at_last, timestamp]
    reused_events = []  # (track, f, dt)
    final_events = []   # (track, f) 未再被访问
    events_by_track = Counter()
    uniq_by_track = defaultdict(set)
    rows_sorted = sorted(rows.values(), key=lambda x: x["timestamp"])
    for d in rows_sorted:
        t = d["timestamp"]
        for b in d["hash_ids"]:
            f = hist.get(b, 0) + 1
            hist[b] = f
            if b in last_seen:
                lf, lt = last_seen[b]
                reused_events.append((block_track[b], lf, t - lt))
            last_seen[b] = [f, t]
    for b, (f, t) in last_seen.items():
        final_events.append((block_track[b], f))

    # ---- aggregate ----
    for d in rows_sorted:
        for b in d["hash_ids"]:
            tr = block_track[b]
            events_by_track[tr] += 1
            uniq_by_track[tr].add(b)

    # P(reuse|f) per track per bucket
    pr = {tr: {name: [0, 0] for name, _, _ in BUCKETS} for tr in ("struct", "chat", "agentic", "trans")}
    dt_stats = {tr: {name: [] for name, _, _ in BUCKETS} for tr in ("struct", "chat", "agentic", "trans")}
    for tr, f, dt in reused_events:
        pr[tr][bucket_of(f)][0] += 1
        pr[tr][bucket_of(f)][1] += 1
        dt_stats[tr][bucket_of(f)].append(dt)
    for tr, f in final_events:
        pr[tr][bucket_of(f)][1] += 1

    def pct_tbl(tr):
        out = {}
        for name, _, _ in BUCKETS:
            reused, tot = pr[tr][name]
            dts = sorted(dt_stats[tr][name])
            out[name] = {
                "events": tot,
                "reuse_pct": round(100.0 * reused / tot, 1) if tot else None,
                "dt_p50_s": round(dts[len(dts) // 2], 1) if dts else None,
            }
        return out

    result = {
        "dataset": PATH,
        "block_size": BLOCK_SIZE,
        "agentic_gap_threshold_s": AGENTIC_GAP_S,
        "rows": n_rows,
        "chains": {
            "total": len(chains),
            "single_turn": sum(1 for v in chains.values() if len(v) == 1),
            "multi_turn": sum(1 for v in chains.values() if len(v) >= 2),
            "turns_p50": sorted(len(v) for v in chains.values())[len(chains) // 2],
            "turns_max": max(len(v) for v in chains.values()),
            "class": {c: sum(1 for r in chains if chain_class[r] == c)
                      for c in ("trans", "chat", "agentic")},
        },
        "gap_bands": {
            "<10s": sum(1 for v in chain_gap.values() if v < 10),
            "10-60s": sum(1 for v in chain_gap.values() if 10 <= v < 60),
            ">=60s": sum(1 for v in chain_gap.values() if v >= 60),
        },
        "tracks": {},
        "reuse_by_freq": {tr: pct_tbl(tr) for tr in ("struct", "chat", "agentic", "trans")},
    }
    total_events = sum(events_by_track.values())
    for tr in ("struct", "chat", "agentic", "trans"):
        ev = events_by_track[tr]
        result["tracks"][tr] = {
            "block_events": ev,
            "events_pct": round(100.0 * ev / total_events, 1),
            "tokens_est": ev * BLOCK_SIZE,
            "unique_blocks": len(uniq_by_track[tr]),
        }

    pathlib.Path(OUT_JSON).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(OUT_JSON).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
