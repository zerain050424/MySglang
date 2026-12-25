#!/usr/bin/env python3
"""M2（生产 Trace 外推验证）结果分析与报告生成工具。

计算口径：
- 全局 Token 命中率（%）与距 OPT Gap（pp）
- 端到端 TTFT P50 / P90 / P99（ms）：((dispatch_t - arrival_t) + (prompt_len - hit) / prefill_rate) * 1000
- 整链丢失率（Whole-Chain Loss Rate）：多轮后续轮次 (turn >= 1) 中 hit == 0 的占比（%）
- SLO Goodput（%）：TTFT <= slo_ms 的服务请求占比，扫描 [200, 500, 1000, 2000, 5000] ms
- 轮次深度分桶（1 / 2-3 / 4-7 / 8+）与同会话到达间隔分桶（<10s / 10-60s / 60-300s / >300s）
- 按来源（task_name）与 SessionRegistry 盲测 session_type 分布明细
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ARM_ORDER = ("lru", "fifo", "slru", "lfu", "s3_fifo", "tlru", "opt", "heter_cache")
SLO_THRESHOLDS_MS = (200, 500, 1000, 2000, 5000)
TURN_BUCKETS = ("1", "2-3", "4-7", "8+")
DEEP_TURN_BUCKETS = ("1", "2-3", "4-7", "8-15", "16+")
GAP_BUCKETS = ("<10s", "10-60s", "60-300s", ">300s")


def _pct(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(p / 100.0 * (len(sorted_vals) - 1)))))
    return float(sorted_vals[idx])


def _turn_bucket(turn_0based: int) -> str:
    t1 = int(turn_0based) + 1
    if t1 <= 1:
        return "1"
    if t1 <= 3:
        return "2-3"
    if t1 <= 7:
        return "4-7"
    return "8+"


def _deep_turn_bucket(turn_0based: int) -> str:
    t1 = int(turn_0based) + 1
    if t1 <= 1:
        return "1"
    if t1 <= 3:
        return "2-3"
    if t1 <= 7:
        return "4-7"
    if t1 <= 15:
        return "8-15"
    return "16+"


def _gap_bucket(gap_s: float) -> str:
    if gap_s < 10.0:
        return "<10s"
    if gap_s < 60.0:
        return "10-60s"
    if gap_s < 300.0:
        return "60-300s"
    return ">300s"


def analyze_arm_records(
    records_path: pathlib.Path,
    *,
    prefill_tokens_per_s: float,
    attn_cross_tokens: Optional[float] = None,
    warmup_s: float = 0.0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """分析单个实验臂的 records.jsonl，返回 (summary_metrics, bucket_metrics)。"""
    total_reqs = 0
    served_reqs = 0
    skipped_reqs = 0
    warmup_reqs = 0
    prompt_tokens = 0
    hit_tokens = 0
    recompute_tokens = 0
    total_prefill_cost = 0.0
    saved_prefill_cost = 0.0

    followup_reqs = 0
    followup_zero_hit = 0

    ttfts_ms: List[float] = []
    waits_ms: List[float] = []
    recomps_ms: List[float] = []
    recomp_toks_list: List[int] = []
    goodput_counts = {slo: 0 for slo in SLO_THRESHOLDS_MS}

    turn_stats: Dict[str, List[int]] = {b: [0, 0, 0] for b in TURN_BUCKETS}
    deep_turn_stats: Dict[str, List[int]] = {b: [0, 0, 0] for b in DEEP_TURN_BUCKETS}
    gap_stats: Dict[str, List[int]] = {b: [0, 0, 0] for b in GAP_BUCKETS}
    source_stats: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0])
    session_types: Counter[str] = Counter()

    # 按 session_id 追踪上一轮 arrival_t，计算同会话到达间隔
    last_arrival_by_sid: Dict[str, float] = {}

    with records_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            total_reqs += 1
            if r.get("skipped"):
                skipped_reqs += 1
                continue

            arr_t = r.get("arrival_t")
            sid = str(r["session_id"])
            turn = int(r.get("turn", 0))
            prev_t = last_arrival_by_sid.get(sid)
            if arr_t is not None:
                arr_f = float(arr_t)
                last_arrival_by_sid[sid] = arr_f
                if warmup_s > 0.0 and arr_f < warmup_s:
                    warmup_reqs += 1
                    continue

            served_reqs += 1
            plen = int(r["prompt_len"])
            hit = int(r["hit"])
            src = str(r.get("task_name") or "")
            stype = str(r.get("session_type") or "none")
            disp_t = r.get("dispatch_t")

            prompt_tokens += plen
            hit_tokens += hit
            h_eff = min(max(0, hit), max(0, plen))
            if attn_cross_tokens is not None and attn_cross_tokens > 0:
                lc = float(attn_cross_tokens)
                total_prefill_cost += plen * (1.0 + 0.5 * plen / lc)
                saved_prefill_cost += h_eff * (1.0 + 0.5 * h_eff / lc)
            else:
                total_prefill_cost += float(plen)
                saved_prefill_cost += float(h_eff)
            u_tok = max(0, plen - hit)
            recompute_tokens += u_tok
            recomp_toks_list.append(u_tok)
            session_types[stype] += 1

            if turn >= 1:
                followup_reqs += 1
                if hit == 0:
                    followup_zero_hit += 1

            first_tok_t = r.get("first_token_t")
            if arr_t is not None and disp_t is not None:
                wait_s = max(0.0, float(disp_t) - float(arr_t))
                if first_tok_t is not None:
                    recomp_s = max(0.0, float(first_tok_t) - float(disp_t))
                    ttft = max(0.0, float(first_tok_t) - float(arr_t)) * 1000.0
                else:
                    recomp_s = u_tok / float(prefill_tokens_per_s)
                    if attn_cross_tokens is not None and attn_cross_tokens > 0:
                        recomp_s *= 1.0 + (hit + 0.5 * u_tok) / float(attn_cross_tokens)
                    ttft = (wait_s + recomp_s) * 1000.0
                ttfts_ms.append(ttft)
                waits_ms.append(wait_s * 1000.0)
                recomps_ms.append(recomp_s * 1000.0)
                for slo in SLO_THRESHOLDS_MS:
                    if ttft <= slo:
                        goodput_counts[slo] += 1

            tb = _turn_bucket(turn)
            turn_stats[tb][0] += 1
            turn_stats[tb][1] += plen
            turn_stats[tb][2] += hit

            dtb = _deep_turn_bucket(turn)
            deep_turn_stats[dtb][0] += 1
            deep_turn_stats[dtb][1] += plen
            deep_turn_stats[dtb][2] += hit

            if arr_t is not None:
                arr_f = float(arr_t)
                if prev_t is not None and turn >= 1:
                    gb = _gap_bucket(max(0.0, arr_f - prev_t))
                    gap_stats[gb][0] += 1
                    gap_stats[gb][1] += plen
                    gap_stats[gb][2] += hit

            if src:
                source_stats[src][0] += 1
                source_stats[src][1] += plen
                source_stats[src][2] += hit

    ttfts_ms.sort()
    waits_ms.sort()
    recomps_ms.sort()
    recomp_toks_list.sort()
    n_ttft = len(ttfts_ms)
    n_rtok = len(recomp_toks_list)
    hit_rate_pct = (100.0 * hit_tokens / prompt_tokens) if prompt_tokens > 0 else 0.0
    csr_pct = (100.0 * saved_prefill_cost / total_prefill_cost) if total_prefill_cost > 0 else 0.0
    wcl_pct = (100.0 * followup_zero_hit / followup_reqs) if followup_reqs > 0 else 0.0
    goodput_pct = {
        str(slo): round(100.0 * goodput_counts[slo] / n_ttft, 2) if n_ttft > 0 else 0.0
        for slo in SLO_THRESHOLDS_MS
    }

    summary = {
        "total_requests": total_reqs,
        "served_requests": served_reqs,
        "skipped_requests": skipped_reqs,
        "warmup_requests": warmup_reqs,
        "warmup_s": float(warmup_s),
        "prompt_tokens": prompt_tokens,
        "hit_tokens": hit_tokens,
        "recompute_tokens": recompute_tokens,
        "hit_rate_pct": round(hit_rate_pct, 4),
        "total_prefill_cost": round(total_prefill_cost, 2),
        "saved_prefill_cost": round(saved_prefill_cost, 2),
        "compute_savings_ratio_pct": round(csr_pct, 4),
        "ttft_p50_ms": round(_pct(ttfts_ms, 50), 2),
        "ttft_p90_ms": round(_pct(ttfts_ms, 90), 2),
        "ttft_p99_ms": round(_pct(ttfts_ms, 99), 2),
        "wait_p50_ms": round(_pct(waits_ms, 50), 2),
        "wait_p90_ms": round(_pct(waits_ms, 90), 2),
        "recomp_p50_ms": round(_pct(recomps_ms, 50), 2),
        "recomp_p90_ms": round(_pct(recomps_ms, 90), 2),
        "recomp_tokens_mean": round(recompute_tokens / n_rtok, 2) if n_rtok > 0 else 0.0,
        "recomp_tokens_p90": int(_pct(recomp_toks_list, 90)) if n_rtok > 0 else 0,
        "recomp_tokens_p99": int(_pct(recomp_toks_list, 99)) if n_rtok > 0 else 0,
        "followup_requests": followup_reqs,
        "followup_zero_hit": followup_zero_hit,
        "whole_chain_loss_pct": round(wcl_pct, 2),
        "goodput_pct": goodput_pct,
        "session_types": dict(session_types),
    }

    def _fmt_bucket(raw: Dict[str, List[int]]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for k, (cnt, p_tok, h_tok) in raw.items():
            out[k] = {
                "requests": cnt,
                "prompt_tokens": p_tok,
                "hit_tokens": h_tok,
                "hit_rate_pct": round(100.0 * h_tok / p_tok, 2) if p_tok > 0 else 0.0,
            }
        return out

    buckets = {
        "by_turn": _fmt_bucket(turn_stats),
        "by_deep_turn": _fmt_bucket(deep_turn_stats),
        "by_gap": _fmt_bucket(gap_stats),
        "by_source": _fmt_bucket(dict(source_stats)),
    }
    return summary, buckets


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
    return m, math.sqrt(var)


def aggregate_shard_metrics(
    shard_summaries: Sequence[Dict[str, Any]],
    shard_buckets: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Pool raw counts across shards and attach across-shard mean/std statistics."""
    if not shard_summaries:
        raise ValueError("shard_summaries must be non-empty")

    n = len(shard_summaries)
    total_reqs = sum(int(s.get("total_requests", 0)) for s in shard_summaries)
    served_reqs = sum(int(s.get("served_requests", 0)) for s in shard_summaries)
    skipped_reqs = sum(int(s.get("skipped_requests", 0)) for s in shard_summaries)
    prompt_tokens = sum(int(s.get("prompt_tokens", 0)) for s in shard_summaries)
    hit_tokens = sum(int(s.get("hit_tokens", 0)) for s in shard_summaries)
    recompute_tokens = sum(int(s.get("recompute_tokens", 0)) for s in shard_summaries)
    total_cost = sum(float(s.get("total_prefill_cost", s.get("prompt_tokens", 0))) for s in shard_summaries)
    saved_cost = sum(float(s.get("saved_prefill_cost", s.get("hit_tokens", 0))) for s in shard_summaries)
    followup_reqs = sum(int(s.get("followup_requests", 0)) for s in shard_summaries)
    followup_zero_hit = sum(int(s.get("followup_zero_hit", 0)) for s in shard_summaries)

    hit_rate_pct = (100.0 * hit_tokens / prompt_tokens) if prompt_tokens > 0 else 0.0
    csr_pct = (100.0 * saved_cost / total_cost) if total_cost > 0 else 0.0
    wcl_pct = (100.0 * followup_zero_hit / followup_reqs) if followup_reqs > 0 else 0.0

    scalar_keys = (
        "hit_rate_pct",
        "compute_savings_ratio_pct",
        "ttft_p50_ms",
        "ttft_p90_ms",
        "ttft_p99_ms",
        "wait_p50_ms",
        "wait_p90_ms",
        "recomp_p50_ms",
        "recomp_p90_ms",
        "whole_chain_loss_pct",
    )
    means: Dict[str, Any] = {}
    stds: Dict[str, Any] = {}
    for k in scalar_keys:
        vals = [float(s.get(k, 0.0)) for s in shard_summaries]
        m, sd = _mean_std(vals)
        means[k] = round(m, 4 if k.endswith(("hit_rate_pct", "ratio_pct")) else 2)
        stds[k] = round(sd, 4 if k.endswith(("hit_rate_pct", "ratio_pct")) else 2)

    gp_mean: Dict[str, float] = {}
    gp_std: Dict[str, float] = {}
    for slo in SLO_THRESHOLDS_MS:
        sk = str(slo)
        vals = [float(s.get("goodput_pct", {}).get(sk, 0.0)) for s in shard_summaries]
        m, sd = _mean_std(vals)
        gp_mean[sk] = round(m, 2)
        gp_std[sk] = round(sd, 2)
    means["goodput_pct"] = gp_mean
    stds["goodput_pct"] = gp_std

    st_counter: Counter[str] = Counter()
    for s in shard_summaries:
        for st_k, st_v in s.get("session_types", {}).items():
            st_counter[st_k] += int(st_v)

    rt_mean_vals = [float(s.get("recomp_tokens_mean", 0.0)) for s in shard_summaries]
    rt_p90_vals = [float(s.get("recomp_tokens_p90", 0.0)) for s in shard_summaries]
    rt_p99_vals = [float(s.get("recomp_tokens_p99", 0.0)) for s in shard_summaries]

    pooled_summary: Dict[str, Any] = {
        "total_requests": total_reqs,
        "served_requests": served_reqs,
        "skipped_requests": skipped_reqs,
        "prompt_tokens": prompt_tokens,
        "hit_tokens": hit_tokens,
        "recompute_tokens": recompute_tokens,
        "hit_rate_pct": round(hit_rate_pct, 4),
        "total_prefill_cost": round(total_cost, 2),
        "saved_prefill_cost": round(saved_cost, 2),
        "compute_savings_ratio_pct": round(csr_pct, 4),
        "ttft_p50_ms": means["ttft_p50_ms"],
        "ttft_p90_ms": means["ttft_p90_ms"],
        "ttft_p99_ms": means["ttft_p99_ms"],
        "wait_p50_ms": means["wait_p50_ms"],
        "wait_p90_ms": means["wait_p90_ms"],
        "recomp_p50_ms": means["recomp_p50_ms"],
        "recomp_p90_ms": means["recomp_p90_ms"],
        "recomp_tokens_mean": round(sum(rt_mean_vals) / n, 2),
        "recomp_tokens_p90": int(round(sum(rt_p90_vals) / n)),
        "recomp_tokens_p99": int(round(sum(rt_p99_vals) / n)),
        "followup_requests": followup_reqs,
        "followup_zero_hit": followup_zero_hit,
        "whole_chain_loss_pct": round(wcl_pct, 2),
        "goodput_pct": gp_mean,
        "session_types": dict(st_counter),
        "shard_stats": {
            "n_shards": n,
            "mean": means,
            "std": stds,
        },
    }

    pooled_buckets: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for group_key in ("by_turn", "by_deep_turn", "by_gap", "by_source"):
        keys_seen: List[str] = []
        for b in shard_buckets:
            for k in b.get(group_key, {}).keys():
                if k not in keys_seen:
                    keys_seen.append(k)
        out_group: Dict[str, Dict[str, Any]] = {}
        for k in keys_seen:
            cnt = sum(int(b.get(group_key, {}).get(k, {}).get("requests", 0)) for b in shard_buckets)
            p_tok = sum(int(b.get(group_key, {}).get(k, {}).get("prompt_tokens", 0)) for b in shard_buckets)
            h_tok = sum(int(b.get(group_key, {}).get(k, {}).get("hit_tokens", 0)) for b in shard_buckets)
            out_group[k] = {
                "requests": cnt,
                "prompt_tokens": p_tok,
                "hit_tokens": h_tok,
                "hit_rate_pct": round(100.0 * h_tok / p_tok, 2) if p_tok > 0 else 0.0,
            }
        pooled_buckets[group_key] = out_group

    return pooled_summary, pooled_buckets


CDF_QUANTILE_GRID: Tuple[float, ...] = tuple(
    [float(p) for p in range(0, 90, 2)]
    + [90.0 + 0.5 * i for i in range(0, 19)]
    + [99.5, 99.9, 100.0]
)


def extract_cdf_samples(
    records_path: pathlib.Path,
    *,
    prefill_tokens_per_s: float,
    attn_cross_tokens: Optional[float] = None,
    warmup_s: float = 0.0,
) -> Dict[str, Any]:
    """提取用于 Fig 7 (TTFT CDF) 与 Fig 9 (重算量尾部 CDF) 的紧凑分位数网格。"""
    ttfts_ms: List[float] = []
    recomp_toks: List[float] = []

    with records_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("skipped"):
                continue
            arr_t = r.get("arrival_t")
            if warmup_s > 0.0 and arr_t is not None and float(arr_t) < warmup_s:
                continue
            plen = int(r["prompt_len"])
            hit = int(r["hit"])
            u_tok = max(0, plen - hit)
            recomp_toks.append(float(u_tok))

            disp_t = r.get("dispatch_t")
            first_tok_t = r.get("first_token_t")
            if arr_t is not None and first_tok_t is not None:
                ttfts_ms.append(max(0.0, float(first_tok_t) - float(arr_t)) * 1000.0)
            elif arr_t is not None and disp_t is not None:
                wait_s = max(0.0, float(disp_t) - float(arr_t))
                recomp_s = u_tok / float(prefill_tokens_per_s)
                if attn_cross_tokens is not None and attn_cross_tokens > 0:
                    recomp_s *= 1.0 + (hit + 0.5 * u_tok) / float(attn_cross_tokens)
                ttfts_ms.append((wait_s + recomp_s) * 1000.0)

    ttfts_ms.sort()
    recomp_toks.sort()
    return {
        "quantiles": list(CDF_QUANTILE_GRID),
        "ttft_ms": [round(_pct(ttfts_ms, q), 2) for q in CDF_QUANTILE_GRID],
        "recomp_tokens": [round(_pct(recomp_toks, q), 1) for q in CDF_QUANTILE_GRID],
    }


def analyze_dataset(
    dataset_name: str,
    records_dir: pathlib.Path,
    *,
    prefill_tokens_per_s: float,
    attn_cross_tokens: Optional[float] = None,
    arms: Iterable[str] = ARM_ORDER,
    warmup_s: float = 0.0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """汇总单个数据集下所有已完成实验臂的指标，并计算 OPT Gap。"""
    summaries: Dict[str, Dict[str, Any]] = {}
    buckets: Dict[str, Dict[str, Any]] = {}

    for arm in arms:
        rec_path = records_dir / f"{arm}.records.jsonl"
        if not rec_path.is_file():
            continue
        s, b = analyze_arm_records(
            rec_path,
            prefill_tokens_per_s=prefill_tokens_per_s,
            attn_cross_tokens=attn_cross_tokens,
            warmup_s=warmup_s,
        )
        summaries[arm] = s
        buckets[arm] = b

    opt_hit = summaries.get("opt", {}).get("hit_rate_pct")
    for arm, s in summaries.items():
        if opt_hit is not None:
            s["opt_gap_pp"] = round(float(opt_hit) - float(s["hit_rate_pct"]), 2)
        else:
            s["opt_gap_pp"] = None

    return summaries, buckets


def render_report(
    all_summaries: Dict[str, Dict[str, Any]],
    all_buckets: Dict[str, Dict[str, Any]],
    dataset_meta: Dict[str, Dict[str, Any]],
) -> str:
    """生成可直接纳入论文 M2 分析的 Markdown 报告。"""
    lines = ["# M2 双工业生产 Trace 外推验证报告\n"]
    for ds_name, summaries in all_summaries.items():
        meta = dataset_meta.get(ds_name, {})
        lines.append(f"## {ds_name}\n")
        if meta:
            lines.append(
                f"- **配置**: `capacity={meta.get('cap', 0):,}`, `page_size={meta.get('page_size')}`, "
                f"`prefill={meta.get('prefill_tokens_per_s', 0):,.0f} tok/s`, "
                f"`max_prefill_tokens={meta.get('max_prefill_tokens', 0):,}`\n"
            )
        lines.append(
            "| Arm | Hit% | CSR% | OPT Gap (pp) | TTFT P50 (ms) | TTFT P90 (ms) | TTFT P99 (ms) | Whole-Chain Loss% | Goodput@1000ms (%) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        ordered = [a for a in ARM_ORDER if a in summaries] + [
            a for a in summaries if a not in ARM_ORDER
        ]
        for arm in ordered:
            s = summaries[arm]
            gap = f"{s['opt_gap_pp']:.2f}" if s.get("opt_gap_pp") is not None else "-"
            gp1000 = s["goodput_pct"].get("1000", 0.0)
            csr = s.get("compute_savings_ratio_pct", 0.0)
            lines.append(
                f"| `{arm}` | {s['hit_rate_pct']:.2f}% | {csr:.2f}% | {gap} | "
                f"{s['ttft_p50_ms']:.1f} | {s['ttft_p90_ms']:.1f} | {s['ttft_p99_ms']:.1f} | "
                f"{s['whole_chain_loss_pct']:.2f}% | {gp1000:.2f}% |"
            )
        lines.append("")

        # 分桶对比（重点展示 lru / s3_fifo / tlru / heter_cache / opt）
        ds_buckets = all_buckets.get(ds_name, {})
        focus_arms = [a for a in ("lru", "s3_fifo", "tlru", "heter_cache", "opt") if a in ds_buckets]
        if focus_arms:
            lines.append("### 分桶命中率明细（Token Hit%）\n")
            lines.append("| Arm | Turn=1 | Turn=2-3 | Turn=4-7 | Turn=8+ | Gap<10s | Gap 10-60s | Gap 60-300s | Gap>300s |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for arm in focus_arms:
                bt = ds_buckets[arm]["by_turn"]
                bg = ds_buckets[arm]["by_gap"]
                lines.append(
                    f"| `{arm}` | {bt['1']['hit_rate_pct']:.2f}% | {bt['2-3']['hit_rate_pct']:.2f}% | "
                    f"{bt['4-7']['hit_rate_pct']:.2f}% | {bt['8+']['hit_rate_pct']:.2f}% | "
                    f"{bg['<10s']['hit_rate_pct']:.2f}% | {bg['10-60s']['hit_rate_pct']:.2f}% | "
                    f"{bg['60-300s']['hit_rate_pct']:.2f}% | {bg['>300s']['hit_rate_pct']:.2f}% |"
                )
            lines.append("")

        # SLO Goodput 扫描
        lines.append("### SLO Goodput 扫描（TTFT <= 阈值 %）\n")
        lines.append("| Arm | 200ms | 500ms | 1000ms | 2000ms | 5000ms |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for arm in ordered:
            gp = summaries[arm]["goodput_pct"]
            lines.append(
                f"| `{arm}` | {gp['200']:.2f}% | {gp['500']:.2f}% | {gp['1000']:.2f}% | "
                f"{gp['2000']:.2f}% | {gp['5000']:.2f}% |"
            )
        lines.append("")

        if "heter_cache" in summaries:
            st = summaries["heter_cache"].get("session_types", {})
            lines.append(f"- **`heter_cache` 盲测 `SessionRegistry` 分类分布**: `{st}`\n")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze M2 records and write REPORT.md.")
    parser.add_argument("--records-dir", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--datasets", default="mooncake,bailian")
    parser.add_argument("--warmup-s", type=float, default=0.0)
    args = parser.parse_args()

    defaults = {
        "mooncake": {
            "cap": 4_000_000,
            "page_size": 512,
            "prefill_tokens_per_s": 250_000.0,
            "attn_cross_tokens": 16_384.0,
            "max_prefill_tokens": 131_072,
        },
        "bailian": {
            "cap": 1_500_000,
            "page_size": 16,
            "prefill_tokens_per_s": 100_000.0,
            "attn_cross_tokens": 16_384.0,
            "max_prefill_tokens": 131_072,
        },
    }
    all_summaries: Dict[str, Any] = {}
    all_buckets: Dict[str, Any] = {}
    meta_used: Dict[str, Any] = {}

    for ds in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        ds_rec_dir = args.records_dir / ds
        if not ds_rec_dir.is_dir():
            continue
        cfg = defaults[ds]
        meta_used[ds] = cfg
        s, b = analyze_dataset(
            ds,
            ds_rec_dir,
            prefill_tokens_per_s=cfg["prefill_tokens_per_s"],
            attn_cross_tokens=cfg.get("attn_cross_tokens"),
            warmup_s=args.warmup_s,
        )
        all_summaries[ds] = s
        all_buckets[ds] = b

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "m2_summary.json").write_text(
        json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.out_dir / "m2_buckets.json").write_text(
        json.dumps(all_buckets, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.out_dir / "REPORT.md").write_text(
        render_report(all_summaries, all_buckets, meta_used), encoding="utf-8"
    )
    print(f"[analyze_m2] Wrote reports to {args.out_dir}")


if __name__ == "__main__":
    main()
