#!/usr/bin/env python3
"""M2 生产 Trace（Mooncake FAST'25 + Qwen-Bailian）预处理、因果会话还原与统计画像工具。

功能：
1. 跨源 hash_ids 命名空间偏移隔离（消除从 0 编号导致的跨源碰撞）。
2. 时间单位归一化为秒并按到达时刻稳定归并。
3. 零未来泄漏的因果前缀树（CausalSessionReconstructor）还原匿名虚拟 session_id。
4. 输出紧凑 block-hash JSONL（供 sim.workload.m2_trace 按需展开）与统计画像报告。
"""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import Counter, defaultdict, deque
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_MASK64 = 0xFFFFFFFFFFFFFFFF
_P1 = 0x9E3779B97F4A7C15
_P2 = 0xBF58476D1CE4E5B9
_P3 = 0x94D049BB133111EB


def _prefix_fingerprints(hash_ids: Sequence[int]) -> List[Tuple[int, int]]:
    """计算每个前缀位置 i 的双路 64-bit 滚动指纹，避免在字典中存储长元组。"""
    h1 = 0x243F6A8885A308D3
    h2 = 0x13198A2E03707344
    fps: List[Tuple[int, int]] = []
    for x in hash_ids:
        v = int(x) + 1
        h1 = ((h1 ^ (v + _P1)) * _P2) & _MASK64
        h1 = (h1 ^ (h1 >> 30)) & _MASK64
        h2 = ((h2 ^ (v + _P3)) * _P1) & _MASK64
        h2 = (h2 ^ (h2 >> 27)) & _MASK64
        fps.append((h1, h2))
    return fps


class CausalSessionReconstructor:
    """严格零未来泄漏的因果前缀会话还原器（1-to-1 接力槽，防公共模板合并）。"""

    def __init__(
        self,
        *,
        block_size: int,
        min_blocks: int,
        idle_ttl_s: float = 1800.0,
    ) -> None:
        self.block_size = int(block_size)
        self.min_blocks = int(min_blocks)
        self.idle_ttl_s = float(idle_ttl_s)
        self._slots: Dict[Tuple[int, int], List[Tuple[float, str]]] = {}
        self._sid_slots: Dict[str, List[Tuple[int, int]]] = {}
        self._sid_turns: Dict[str, int] = {}
        self._next_seq = 0

    def _pop_sid(self, sid: str) -> None:
        old_fps = self._sid_slots.pop(sid, ())
        for fp in old_fps:
            lst = self._slots.get(fp)
            if not lst:
                continue
            kept = [item for item in lst if item[1] != sid]
            if kept:
                self._slots[fp] = kept
            else:
                del self._slots[fp]

    def _register_sid(self, sid: str, t: float, fps: Sequence[Tuple[int, int]]) -> None:
        if len(fps) < self.min_blocks:
            return
        targets: List[Tuple[int, int]] = [fps[-1]]
        if len(fps) - 1 >= self.min_blocks and fps[-2] != fps[-1]:
            targets.append(fps[-2])
        self._sid_slots[sid] = targets
        for fp in targets:
            self._slots.setdefault(fp, []).append((t, sid))

    def assign(
        self,
        t: float,
        fps: Sequence[Tuple[int, int]],
    ) -> Tuple[str, int, bool, Optional[str]]:
        """为当前请求分配匿名 session_id，返回 (sid, turn_idx, continued, parent_sid)。"""
        matched_sid: Optional[str] = None
        if len(fps) >= self.min_blocks:
            for idx in range(len(fps) - 1, self.min_blocks - 2, -1):
                fp = fps[idx]
                candidates = self._slots.get(fp)
                if not candidates:
                    continue
                # 从最近活跃的候选开始检查 TTL
                for pos in range(len(candidates) - 1, -1, -1):
                    last_t, cand_sid = candidates[pos]
                    if t - last_t <= self.idle_ttl_s:
                        matched_sid = cand_sid
                        break
                if matched_sid is not None:
                    break

        if matched_sid is not None:
            self._pop_sid(matched_sid)
            turn_idx = self._sid_turns[matched_sid]
            self._sid_turns[matched_sid] = turn_idx + 1
            self._register_sid(matched_sid, t, fps)
            return matched_sid, turn_idx, True, matched_sid

        sid = f"m2_s{self._next_seq}"
        self._next_seq += 1
        self._sid_turns[sid] = 1
        self._register_sid(sid, t, fps)
        return sid, 0, False, None


def _percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(p / 100.0 * (len(sorted_vals) - 1)))))
    return float(sorted_vals[idx])


def _load_and_offset_sources(
    sources: Sequence[Tuple[str, pathlib.Path, float]],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """读取多个原始 JSONL 源，依次施加全局 hash_id 命名空间偏移并归一化 timestamp_s。"""
    records: List[Dict[str, Any]] = []
    dropped = 0
    max_hash_so_far = -1
    source_counts: Dict[str, int] = {}

    for rank, (src_name, path, ts_div) in enumerate(sources):
        offset = max_hash_so_far + 1
        src_max_hash = -1
        count = 0
        with path.open("r", encoding="utf-8") as fp:
            for orig_idx, line in enumerate(fp):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                in_len = int(row.get("input_length", 0))
                hids = row.get("hash_ids")
                if in_len <= 0 or not hids:
                    dropped += 1
                    continue
                shifted = [int(h) + offset for h in hids]
                local_max = max(hids)
                if local_max > src_max_hash:
                    src_max_hash = int(local_max)
                rec: Dict[str, Any] = {
                    "timestamp_s": float(row["timestamp"]) / ts_div,
                    "input_length": in_len,
                    "output_length": int(row.get("output_length", 0)),
                    "hash_ids": shifted,
                    "source": src_name,
                    "_rank": rank,
                    "_orig_idx": orig_idx,
                }
                if "chat_id" in row:
                    rec["orig_chat_id"] = int(row["chat_id"])
                    rec["orig_parent_chat_id"] = int(row.get("parent_chat_id", -1))
                    rec["orig_type"] = str(row.get("type", ""))
                records.append(rec)
                count += 1
        if src_max_hash >= 0:
            max_hash_so_far = src_max_hash + offset
        source_counts[src_name] = count

    records.sort(key=lambda r: (r["timestamp_s"], r["_rank"], r["_orig_idx"]))
    source_counts["_dropped"] = dropped
    return records, source_counts


def process_dataset(
    *,
    name: str,
    sources: Sequence[Tuple[str, pathlib.Path, float]],
    out_path: pathlib.Path,
    block_size: int,
    min_blocks: int,
    idle_ttl_s: float = 1800.0,
    has_bailian_gt: bool = False,
) -> Dict[str, Any]:
    """合并、还原 session_id、落盘紧凑 JSONL 并返回统计画像。"""
    records, source_counts = _load_and_offset_sources(sources)
    reconstructor = CausalSessionReconstructor(
        block_size=block_size,
        min_blocks=min_blocks,
        idle_ttl_s=idle_ttl_s,
    )

    seen_fps: set[Tuple[int, int]] = set()
    all_unique_blocks: set[int] = set()
    block_last_t: Dict[int, float] = {}

    total_prompt_tokens = 0
    total_matched_tokens = 0
    prompt_lens: List[int] = []
    output_lens: List[int] = []
    timestamps: List[float] = []

    sess_last_t: Dict[str, float] = {}
    sess_turns: Counter[str] = Counter()
    inter_turn_gaps: List[float] = []

    # 滑动窗口工作集采样（每 30s 采样一次 5m/15m 活跃 unique blocks）
    next_ws_sample_t = 30.0
    max_ws_5m_blocks = 0
    max_ws_15m_blocks = 0

    # Bailian 原生 parent_chat_id 真值对拍
    chat_to_pred_sid: Dict[Tuple[str, int], str] = {}
    gt_tp = 0
    gt_fp = 0
    gt_fn = 0
    gt_tn = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_fp:
        for req_idx, rec in enumerate(records):
            t = rec["timestamp_s"]
            hids = rec["hash_ids"]
            in_len = rec["input_length"]
            out_len = rec["output_length"]
            src = rec["source"]

            fps = _prefix_fingerprints(hids)
            sid, turn_idx, continued, _ = reconstructor.assign(t, fps)

            # 无限缓存前缀匹配上界
            matched_blocks = 0
            for fp in fps:
                if fp in seen_fps:
                    matched_blocks += 1
                else:
                    break
            matched_tokens = min(matched_blocks * block_size, in_len)
            total_prompt_tokens += in_len
            total_matched_tokens += matched_tokens
            seen_fps.update(fps)

            for b in hids:
                all_unique_blocks.add(b)
                block_last_t[b] = t

            if t >= next_ws_sample_t:
                c5 = sum(1 for lt in block_last_t.values() if t - lt <= 300.0)
                c15 = sum(1 for lt in block_last_t.values() if t - lt <= 900.0)
                if c5 > max_ws_5m_blocks:
                    max_ws_5m_blocks = c5
                if c15 > max_ws_15m_blocks:
                    max_ws_15m_blocks = c15
                next_ws_sample_t = t + 30.0

            if sid in sess_last_t:
                inter_turn_gaps.append(t - sess_last_t[sid])
            sess_last_t[sid] = t
            sess_turns[sid] += 1

            prompt_lens.append(in_len)
            output_lens.append(out_len)
            timestamps.append(t)

            if has_bailian_gt and "orig_chat_id" in rec:
                cid = rec["orig_chat_id"]
                pcid = rec["orig_parent_chat_id"]
                gt_has_parent = (pcid != -1) and ((src, pcid) in chat_to_pred_sid)
                if gt_has_parent:
                    parent_sid = chat_to_pred_sid[(src, pcid)]
                    if continued and sid == parent_sid:
                        gt_tp += 1
                    elif continued:
                        gt_fp += 1
                        gt_fn += 1
                    else:
                        gt_fn += 1
                else:
                    if continued:
                        gt_fp += 1
                    else:
                        gt_tn += 1
                chat_to_pred_sid[(src, cid)] = sid

            row_out: Dict[str, Any] = {
                "req_idx": req_idx,
                "timestamp_s": round(t, 6),
                "session_id": sid,
                "turn_idx": turn_idx,
                "input_length": in_len,
                "output_length": out_len,
                "block_size": block_size,
                "hash_ids": hids,
                "source": src,
            }
            if "orig_chat_id" in rec:
                row_out["orig_chat_id"] = rec["orig_chat_id"]
                row_out["orig_parent_chat_id"] = rec["orig_parent_chat_id"]
                row_out["orig_type"] = rec["orig_type"]
            out_fp.write(json.dumps(row_out, separators=(",", ":")) + "\n")

    # 末尾再采样一次工作集
    if timestamps:
        t_end = timestamps[-1]
        c5 = sum(1 for lt in block_last_t.values() if t_end - lt <= 300.0)
        c15 = sum(1 for lt in block_last_t.values() if t_end - lt <= 900.0)
        max_ws_5m_blocks = max(max_ws_5m_blocks, c5)
        max_ws_15m_blocks = max(max_ws_15m_blocks, c15)

    # 10s 滑窗峰值 QPS
    q: deque[float] = deque()
    peak_qps_10s = 0.0
    for t in timestamps:
        q.append(t)
        while q and t - q[0] > 10.0:
            q.popleft()
        rate = len(q) / 10.0
        if rate > peak_qps_10s:
            peak_qps_10s = rate

    prompt_lens.sort()
    output_lens.sort()
    inter_turn_gaps.sort()
    turn_counts = sorted(sess_turns.values())

    duration_s = (timestamps[-1] - timestamps[0]) if len(timestamps) >= 2 else 0.0
    n_req = len(records)
    n_sess = len(sess_turns)
    n_multi = sum(1 for c in turn_counts if c > 1)

    profile: Dict[str, Any] = {
        "name": name,
        "output_path": str(out_path),
        "block_size": block_size,
        "min_blocks_for_handoff": min_blocks,
        "idle_ttl_s": idle_ttl_s,
        "requests": n_req,
        "dropped_invalid": source_counts.pop("_dropped", 0),
        "sources": source_counts,
        "time_span_s": round(duration_s, 3),
        "avg_qps": round(n_req / duration_s, 3) if duration_s > 0 else 0.0,
        "peak_qps_10s": round(peak_qps_10s, 3),
        "total_prompt_tokens": total_prompt_tokens,
        "infinite_cache_matched_tokens": total_matched_tokens,
        "infinite_cache_hit_rate_pct": round(
            100.0 * total_matched_tokens / total_prompt_tokens, 3
        )
        if total_prompt_tokens > 0
        else 0.0,
        "working_set_total_unique_blocks": len(all_unique_blocks),
        "working_set_total_tokens": len(all_unique_blocks) * block_size,
        "working_set_5m_peak_tokens": max_ws_5m_blocks * block_size,
        "working_set_15m_peak_tokens": max_ws_15m_blocks * block_size,
        "prompt_len": {
            "p50": int(_percentile(prompt_lens, 50)),
            "p90": int(_percentile(prompt_lens, 90)),
            "p99": int(_percentile(prompt_lens, 99)),
            "max": int(prompt_lens[-1]) if prompt_lens else 0,
        },
        "output_len": {
            "p50": int(_percentile(output_lens, 50)),
            "p90": int(_percentile(output_lens, 90)),
            "p99": int(_percentile(output_lens, 99)),
            "max": int(output_lens[-1]) if output_lens else 0,
        },
        "causal_sessions": {
            "total_sessions": n_sess,
            "multi_turn_sessions": n_multi,
            "multi_turn_ratio_pct": round(100.0 * n_multi / n_sess, 2) if n_sess else 0.0,
            "turns_p50": int(_percentile(turn_counts, 50)),
            "turns_p90": int(_percentile(turn_counts, 90)),
            "turns_max": int(turn_counts[-1]) if turn_counts else 0,
            "gap_t50_s": round(_percentile(inter_turn_gaps, 50), 2),
            "gap_t90_s": round(_percentile(inter_turn_gaps, 90), 2),
        },
    }

    if has_bailian_gt:
        prec = gt_tp / (gt_tp + gt_fp) if (gt_tp + gt_fp) > 0 else 0.0
        rec_score = gt_tp / (gt_tp + gt_fn) if (gt_tp + gt_fn) > 0 else 0.0
        f1 = (
            2.0 * prec * rec_score / (prec + rec_score)
            if (prec + rec_score) > 0
            else 0.0
        )
        profile["bailian_gt_eval"] = {
            "tp": gt_tp,
            "fp": gt_fp,
            "fn": gt_fn,
            "tn": gt_tn,
            "precision_pct": round(100.0 * prec, 2),
            "recall_pct": round(100.0 * rec_score, 2),
            "f1_pct": round(100.0 * f1, 2),
        }

    return profile


def _render_markdown(profiles: Sequence[Dict[str, Any]]) -> str:
    lines = ["# M2 生产 Trace 数据集统计画像报告\n"]
    for p in profiles:
        lines.append(f"## {p['name']}\n")
        lines.append(f"- **输出文件**: `{p['output_path']}`")
        lines.append(f"- **总请求数**: {p['requests']:,}（过滤无效记录 {p['dropped_invalid']} 条）")
        src_str = ", ".join(f"{k}: {v:,}" for k, v in p["sources"].items())
        lines.append(f"- **来源分布**: {src_str}")
        lines.append(
            f"- **时间跨度 / QPS**: {p['time_span_s']:.1f}s | 均值 {p['avg_qps']:.2f} req/s | 10s 峰值 {p['peak_qps_10s']:.2f} req/s"
        )
        lines.append(
            f"- **Prompt 长度 (tokens)**: P50={p['prompt_len']['p50']:,}, P90={p['prompt_len']['p90']:,}, P99={p['prompt_len']['p99']:,}, Max={p['prompt_len']['max']:,}"
        )
        lines.append(
            f"- **Output 长度 (tokens)**: P50={p['output_len']['p50']:,}, P90={p['output_len']['p90']:,}, P99={p['output_len']['p99']:,}, Max={p['output_len']['max']:,}"
        )
        lines.append(
            f"- **无限缓存理论前缀命中率上界**: **{p['infinite_cache_hit_rate_pct']:.2f}%** ({p['infinite_cache_matched_tokens']:,} / {p['total_prompt_tokens']:,} tokens)"
        )
        lines.append(
            f"- **工作集估算 (block_size={p['block_size']})**: 全量唯一块 {p['working_set_total_unique_blocks']:,} ({p['working_set_total_tokens'] / 1e6:.2f}M tokens) | 5min 峰值 {p['working_set_5m_peak_tokens'] / 1e6:.2f}M tokens | 15min 峰值 {p['working_set_15m_peak_tokens'] / 1e6:.2f}M tokens"
        )
        cs = p["causal_sessions"]
        lines.append(
            f"- **因果还原会话画像**: 共 {cs['total_sessions']:,} 条会话（多轮 {cs['multi_turn_sessions']:,} 条, 占比 {cs['multi_turn_ratio_pct']:.2f}%），轮次 P50={cs['turns_p50']} / P90={cs['turns_p90']} / Max={cs['turns_max']}，同会话到达间隔 T50={cs['gap_t50_s']}s / T90={cs['gap_t90_s']}s"
        )
        if "bailian_gt_eval" in p:
            gt = p["bailian_gt_eval"]
            lines.append(
                f"- **Bailian `parent_chat_id` 真值对拍**: Precision={gt['precision_pct']:.2f}%, Recall={gt['recall_pct']:.2f}%, F1={gt['f1_pct']:.2f}% (TP={gt['tp']:,}, FP={gt['fp']:,}, FN={gt['fn']:,}, TN={gt['tn']:,})"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build M2 Mooncake & Qwen-Bailian mixed traces.")
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=pathlib.Path("/root/autodl-tmp/TaskData/m2_traces"),
    )
    parser.add_argument("--idle-ttl-s", type=float, default=1800.0)
    args = parser.parse_args()

    raw_dir = args.data_dir / "raw"
    proc_dir = args.data_dir / "processed"
    report_dir = args.data_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    profiles: List[Dict[str, Any]] = []

    mc_conv = raw_dir / "mooncake_conversation.jsonl"
    mc_tool = raw_dir / "mooncake_toolagent.jsonl"
    if mc_conv.is_file() and mc_tool.is_file():
        profiles.append(
            process_dataset(
                name="Mooncake FAST'25 (conversation + toolagent)",
                sources=[
                    ("conversation", mc_conv, 1000.0),
                    ("toolagent", mc_tool, 1000.0),
                ],
                out_path=proc_dir / "mooncake_mix.jsonl",
                block_size=512,
                min_blocks=2,
                idle_ttl_s=args.idle_ttl_s,
                has_bailian_gt=False,
            )
        )

    bl_a = raw_dir / "qwen_traceA_blksz_16.jsonl"
    bl_b = raw_dir / "qwen_traceB_blksz_16.jsonl"
    if bl_a.is_file() and bl_b.is_file():
        profiles.append(
            process_dataset(
                name="Qwen-Bailian (traceA + traceB)",
                sources=[
                    ("traceA", bl_a, 1.0),
                    ("traceB", bl_b, 1.0),
                ],
                out_path=proc_dir / "bailian_ab_mix.jsonl",
                block_size=16,
                min_blocks=4,
                idle_ttl_s=args.idle_ttl_s,
                has_bailian_gt=True,
            )
        )

    if not profiles:
        raise FileNotFoundError(f"未在 {raw_dir} 找到任何完整的原始 trace 文件。")

    json_path = report_dir / "m2_data_profile.json"
    md_path = report_dir / "m2_data_profile.md"
    json_path.write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(_render_markdown(profiles), encoding="utf-8")
    print(f"[build_m2_traces] Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
