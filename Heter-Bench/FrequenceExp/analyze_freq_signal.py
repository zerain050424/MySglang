#!/usr/bin/env python3
"""纯 Trace 级（策略无关）微观频率信号预测力剖析工具。

在单一前向流中统计每个块前缀在历史访问频次 f 下的：
1. 条件未来重用概率 P(future reuse | f) —— 验证 f=1->2 准入阶跃与 f>=2 饱和/反转；
2. 给定未来会复用时的下次访问间隔 dt_next (P50 / P90)；
3. f >= 2 内部历史频次 f 与未来重用 / 下次访问间隔的 Spearman 秩相关系数。

支持三组数据源并排：
- FrequenceExp-B（按 struct / chat / agentic / trans 四轨拆解）
- M2 Mooncake FAST'25（conversation + toolagent）
- M2 Qwen-Bailian（traceA + traceB）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import random
import sys
from array import array
from collections import defaultdict
from typing import Any, Dict, Hashable, Iterable, List, Optional, Sequence, Tuple

_HERE = pathlib.Path(__file__).resolve()
_REPO = pathlib.Path(os.environ.get("SIM_REPO", _HERE.parents[2]))
for _p in (str(_REPO), str(_REPO / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_MASK64 = 0xFFFFFFFFFFFFFFFF
_P1 = 0x9E3779B97F4A7C15
_P2 = 0xBF58476D1CE4E5B9
_P3 = 0x94D049BB133111EB

FREQ_BUCKETS = ("1", "2", "3", "4-7", "8-15", "16-31", "32+")


def _freq_bucket(f: int) -> str:
    if f <= 1:
        return "1"
    if f == 2:
        return "2"
    if f == 3:
        return "3"
    if f <= 7:
        return "4-7"
    if f <= 15:
        return "8-15"
    if f <= 31:
        return "16-31"
    return "32+"


def _prefix_fps_from_blocks(blocks: Sequence[int]) -> List[Tuple[int, int]]:
    h1 = 0x243F6A8885A308D3
    h2 = 0x13198A2E03707344
    fps: List[Tuple[int, int]] = []
    for x in blocks:
        v = int(x) + 1
        h1 = ((h1 ^ (v + _P1)) * _P2) & _MASK64
        h1 = (h1 ^ (h1 >> 30)) & _MASK64
        h2 = ((h2 ^ (v + _P3)) * _P1) & _MASK64
        h2 = (h2 ^ (h2 >> 27)) & _MASK64
        fps.append((h1, h2))
    return fps


def _prefix_fps_from_tokens(tokens: Sequence[int], page_size: int) -> List[bytes]:
    usable = len(tokens) - (len(tokens) % page_size)
    if usable <= 0:
        return []
    arr = tokens if isinstance(tokens, array) and tokens.typecode == "q" else array("q", tokens)
    mv = memoryview(arr).cast("B")
    step = page_size * arr.itemsize
    end_bytes = usable * arr.itemsize
    h = hashlib.blake2b(digest_size=16)
    fps: List[bytes] = []
    for start in range(0, end_bytes, step):
        h.update(mv[start : start + step])
        fps.append(h.digest())
    return fps


class _Reservoir:
    """有界水库采样器，避免千万级事件撑爆内存。"""

    def __init__(self, cap: int, seed: int = 42) -> None:
        self.cap = cap
        self.rng = random.Random(seed)
        self.n = 0
        self.items: List[Any] = []

    def add(self, item: Any) -> None:
        self.n += 1
        if len(self.items) < self.cap:
            self.items.append(item)
        else:
            j = self.rng.randint(0, self.n - 1)
            if j < self.cap:
                self.items[j] = item


def _average_ranks(vals: Sequence[float]) -> List[float]:
    n = len(vals)
    indexed = sorted(range(n), key=vals.__getitem__)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        vi = vals[indexed[i]]
        while j < n and vals[indexed[j]] == vi:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[indexed[k]] = avg_rank
        i = j
    return ranks


def spearman_corr(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """纯 Python 计算 Spearman 秩相关系数（含并列平均秩处理）。"""
    n = len(xs)
    if n < 3 or len(ys) != n:
        return None
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx)
    dy = sum((b - my) ** 2 for b in ry)
    denom = math.sqrt(dx * dy)
    if denom <= 0.0:
        return 0.0
    return num / denom


def _pct(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(p / 100.0 * (len(sorted_vals) - 1)))))
    return float(sorted_vals[idx])


class _BucketStats:
    def __init__(self, dt_cap: int = 40_000) -> None:
        self.counts: Dict[str, List[int]] = {b: [0, 0] for b in FREQ_BUCKETS}  # [total, reused]
        self.dts: Dict[str, _Reservoir] = {b: _Reservoir(dt_cap, seed=100 + i) for i, b in enumerate(FREQ_BUCKETS)}

    def record(self, freq: int, reused: bool, dt: Optional[float]) -> None:
        b = _freq_bucket(freq)
        row = self.counts[b]
        row[0] += 1
        if reused:
            row[1] += 1
            if dt is not None:
                self.dts[b].add(dt)

    def summarize(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for b in FREQ_BUCKETS:
            tot, reused = self.counts[b]
            sdts = sorted(self.dts[b].items)
            out[b] = {
                "count": tot,
                "reused": reused,
                "reuse_prob_pct": round(100.0 * reused / tot, 2) if tot > 0 else 0.0,
                "dt_next_p50_s": round(_pct(sdts, 50), 2) if sdts else None,
                "dt_next_p90_s": round(_pct(sdts, 90), 2) if sdts else None,
            }
        return out


def analyze_event_stream(
    events: Iterable[Tuple[float, str, Sequence[Hashable]]],
    *,
    name: str,
    corr_sample_cap: int = 200_000,
) -> Dict[str, Any]:
    """单遍扫描按时间递增的事件流 (timestamp_s, queue_label, prefix_fps)。"""
    last_seen: Dict[Hashable, Tuple[float, int, str]] = {}
    overall = _BucketStats()
    by_queue: Dict[str, _BucketStats] = defaultdict(lambda: _BucketStats(dt_cap=20_000))

    samp_all = _Reservoir(corr_sample_cap, seed=7)
    samp_ge2 = _Reservoir(corr_sample_cap, seed=11)
    samp_dt_ge2 = _Reservoir(corr_sample_cap, seed=13)

    n_reqs = 0
    n_block_events = 0

    def _emit(freq: int, reused: bool, dt: Optional[float], q: str) -> None:
        overall.record(freq, reused, dt)
        by_queue[q].record(freq, reused, dt)
        r_flag = 1.0 if reused else 0.0
        samp_all.add((float(freq), r_flag))
        if freq >= 2:
            samp_ge2.add((float(freq), r_flag))
            if reused and dt is not None:
                samp_dt_ge2.add((float(freq), float(dt)))

    for t, q, fps in events:
        n_reqs += 1
        for fp in fps:
            n_block_events += 1
            prev = last_seen.get(fp)
            if prev is not None:
                prev_t, prev_f, prev_q = prev
                dt = max(0.0, float(t) - prev_t)
                _emit(prev_f, True, dt, prev_q)
                last_seen[fp] = (float(t), prev_f + 1, q)
            else:
                last_seen[fp] = (float(t), 1, q)

    for _prev_t, prev_f, prev_q in last_seen.values():
        _emit(prev_f, False, None, prev_q)

    ov_sum = overall.summarize()
    f1_tot, f1_re = overall.counts["1"]
    ge2_tot = sum(overall.counts[b][0] for b in FREQ_BUCKETS if b != "1")
    ge2_re = sum(overall.counts[b][1] for b in FREQ_BUCKETS if b != "1")
    ge16_tot = sum(overall.counts[b][0] for b in ("16-31", "32+"))
    ge16_re = sum(overall.counts[b][1] for b in ("16-31", "32+"))

    rho_all = spearman_corr([x for x, _ in samp_all.items], [y for _, y in samp_all.items])
    rho_ge2 = spearman_corr([x for x, _ in samp_ge2.items], [y for _, y in samp_ge2.items])
    rho_dt_ge2 = spearman_corr([x for x, _ in samp_dt_ge2.items], [y for _, y in samp_dt_ge2.items])

    return {
        "name": name,
        "requests": n_reqs,
        "block_events": n_block_events,
        "unique_prefix_blocks": len(last_seen),
        "admission_vs_eviction": {
            "p_reuse_f1_pct": round(100.0 * f1_re / f1_tot, 2) if f1_tot else 0.0,
            "p_reuse_ge2_pct": round(100.0 * ge2_re / ge2_tot, 2) if ge2_tot else 0.0,
            "p_reuse_f2_pct": ov_sum["2"]["reuse_prob_pct"],
            "p_reuse_ge16_pct": round(100.0 * ge16_re / ge16_tot, 2) if ge16_tot else 0.0,
            "spearman_f_vs_reuse_all": round(rho_all, 4) if rho_all is not None else None,
            "spearman_f_vs_reuse_ge2": round(rho_ge2, 4) if rho_ge2 is not None else None,
            "spearman_f_vs_dt_ge2": round(rho_dt_ge2, 4) if rho_dt_ge2 is not None else None,
        },
        "overall": ov_sum,
        "by_queue": {q: bs.summarize() for q, bs in sorted(by_queue.items())},
    }


def _map_freq_exp_queue(task_name: str) -> str:
    low = task_name.lower()
    if "struct" in low or "code" in low:
        return "struct"
    if "chat" in low or "sharegpt" in low:
        return "chat"
    if "agentic" in low or "alfred" in low:
        return "agentic"
    return "trans"


def iter_frequence_exp_b(bench_dir: pathlib.Path) -> List[Tuple[float, str, List[Tuple[int, int]]]]:
    """按 ArrivalPlan 时间序展开 FrequenceExp-B 事件流（纯 Python，无需 torch）。"""
    import yaml
    from sim.workload.arrival import ArrivalPlan, TaskSpec, first_turn_offsets
    from sim.workload.session_data import load_tasks

    tasks_yaml = bench_dir / "FrequenceExp" / "data" / "B" / "tasks.yaml"
    plan_tasks = yaml.safe_load(tasks_yaml.read_text(encoding="utf-8"))["tasks"]
    sessions = load_tasks(plan_tasks, base_dir=str(bench_dir))
    specs = [TaskSpec.from_config(t) for t in plan_tasks]
    plan = ArrivalPlan(sessions, specs)

    events: List[Tuple[float, int, str, List[Tuple[int, int]]]] = []
    seq = 0
    for spec in plan.specs.values():
        group = [s for s in plan.sessions if s.task_name == spec.name]
        q_label = _map_freq_exp_queue(spec.name)
        for sess, t0 in zip(group, first_turn_offsets(spec, len(group))):
            t = t0
            for idx, turn in enumerate(sess.turns):
                fps = _prefix_fps_from_tokens(turn.prompt, page_size=8)
                events.append((t, seq, q_label, fps))
                seq += 1
                if idx + 1 < sess.n_turns:
                    svc_est = len(turn.prompt) / 8319.6 + turn.out / 40.0
                    t += svc_est + plan.inter_turn_wait(spec, sess.session_id, 1.0)
    events.sort(key=lambda x: (x[0], x[1]))
    return [(t, q, fps) for t, _seq, q, fps in events]


def iter_m2_jsonl(path: pathlib.Path) -> Iterable[Tuple[float, str, List[Tuple[int, int]]]]:
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            yield float(row["timestamp_s"]), str(row.get("source", "all")), _prefix_fps_from_blocks(
                row["hash_ids"]
            )


def render_markdown(results: Sequence[Dict[str, Any]]) -> str:
    lines = ["# 微观频率信号预测力剖析报告（策略无关 Trace 分析）\n"]
    for res in results:
        av = res["admission_vs_eviction"]
        lines.append(f"## {res['name']}\n")
        lines.append(
            f"- **规模**: {res['requests']:,} 请求 | {res['block_events']:,} 块访问 | {res['unique_prefix_blocks']:,} 唯一前缀块"
        )
        lines.append(
            f"- **准入阶跃 (`f=1` → `f>=2`)**: `P(reuse | f=1)` = **{av['p_reuse_f1_pct']:.2f}%** → `P(reuse | f>=2)` = **{av['p_reuse_ge2_pct']:.2f}%**"
        )
        lines.append(
            f"- **高 $f$ 饱和/反转 (`f=2` → `f>=16`)**: `P(reuse | f=2)` = **{av['p_reuse_f2_pct']:.2f}%** → `P(reuse | f>=16)` = **{av['p_reuse_ge16_pct']:.2f}%**"
        )
        lines.append(
            f"- **Spearman 相关系数**: `ρ(f, reuse | all)` = `{av['spearman_f_vs_reuse_all']}` | "
            f"`ρ(f, reuse | f>=2)` = **{av['spearman_f_vs_reuse_ge2']}** | "
            f"`ρ(f, dt_next | f>=2)` = `{av['spearman_f_vs_dt_ge2']}`\n"
        )

        lines.append("### 总体分频次未来重用概率与下次访问间隔\n")
        lines.append("| 历史频次 $f$ | 样本数 | 未来重用率 $P(\\text{reuse}\\mid f)$ | $\\Delta t_{\\text{next}}$ P50 (s) | $\\Delta t_{\\text{next}}$ P90 (s) |")
        lines.append("|---|---:|---:|---:|---:|")
        for b in FREQ_BUCKETS:
            row = res["overall"][b]
            p50 = f"{row['dt_next_p50_s']:.1f}" if row["dt_next_p50_s"] is not None else "-"
            p90 = f"{row['dt_next_p90_s']:.1f}" if row["dt_next_p90_s"] is not None else "-"
            lines.append(
                f"| `{b}` | {row['count']:,} | {row['reuse_prob_pct']:.2f}% | {p50} | {p90} |"
            )
        lines.append("")

        if len(res["by_queue"]) > 1:
            lines.append("### 分队列 / 分来源 $P(\\text{reuse}\\mid f)$ 拆解\n")
            qs = list(res["by_queue"].keys())
            lines.append("| 历史频次 $f$ | " + " | ".join(f"`{q}`" for q in qs) + " |")
            lines.append("|---|" + "|".join("---:" for _ in qs) + "|")
            for b in FREQ_BUCKETS:
                vals = [
                    f"{res['by_queue'][q][b]['reuse_prob_pct']:.1f}% ({res['by_queue'][q][b]['count']:,})"
                    for q in qs
                ]
                lines.append(f"| `{b}` | " + " | ".join(vals) + " |")
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze policy-agnostic frequency signal predictability.")
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=_REPO / "Heter-Bench" / "FrequenceExp" / "result",
    )
    args = parser.parse_args()

    bench_dir = _REPO / "Heter-Bench"
    results: List[Dict[str, Any]] = []

    b_yaml = bench_dir / "FrequenceExp" / "data" / "B" / "tasks.yaml"
    if b_yaml.is_file():
        print("[analyze_freq_signal] Running FrequenceExp-B ...", flush=True)
        results.append(
            analyze_event_stream(iter_frequence_exp_b(bench_dir), name="FrequenceExp-B (Mixed)")
        )

    for ds_name, rel in (
        ("M2 Mooncake FAST'25", "TaskData/m2/processed/mooncake_mix.jsonl"),
        ("M2 Qwen-Bailian (traceA + traceB)", "TaskData/m2/processed/bailian_ab_mix.jsonl"),
    ):
        p = bench_dir / rel
        if p.is_file():
            print(f"[analyze_freq_signal] Running {ds_name} ...", flush=True)
            results.append(analyze_event_stream(iter_m2_jsonl(p), name=ds_name))

    if not results:
        raise FileNotFoundError("未找到 FrequenceExp-B 或 M2 数据文件。")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "freq_signal_analysis.json"
    md_path = args.out_dir / "freq_signal_analysis.md"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown(results), encoding="utf-8")
    print(f"[analyze_freq_signal] Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
