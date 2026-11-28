#!/usr/bin/env python3
"""W1-NEW-OPT 4 组高信号回归消融脚本（v1 / v1_p0 / v2）。

覆盖矩阵：
1. M2 工业 Trace：mooncake + bailian（复用 /root/autodl-tmp/m2_results 的 lru/s3_fifo/heter_cache/opt 基线）
2. 模板抗冲刷：FrequenceExp A2 + B
3. 多轮与长尾护栏：exp3/chat + tail-stress
"""
from __future__ import annotations

import os

for _env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env, "1")

import argparse
import json
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

_HERE = pathlib.Path(__file__).resolve()
REPO = pathlib.Path(os.environ.get("SIM_REPO", _HERE.parents[2]))
BENCH_DIR = REPO / "Heter-Bench"
os.chdir(REPO)
for _p in (
    str(REPO),
    str(REPO / "python"),
    str(_HERE.parent),
    str(BENCH_DIR / "mixexp" / "scripts" / "sim"),
    str(BENCH_DIR / "mixexp" / "tools"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import yaml  # noqa: E402
from analyze_m2 import analyze_arm_records  # noqa: E402
from run_m2 import DATASET_CONFIGS, _dump_records  # noqa: E402
from sim.core.config import SimConfig  # noqa: E402
from sim.drivers.engine import EngineConfig  # noqa: E402
from sim.simulator import Simulator  # noqa: E402
from sim.workload.arrival import TaskSpec  # noqa: E402
from sim.workload.m2_trace import load_m2_sessions  # noqa: E402
from sim.workload.service import ServiceModel  # noqa: E402
from sim.workload.session_data import load_tasks  # noqa: E402

VARIANTS: Dict[str, Dict[str, Any]] = {
    "v1": {"share": {"one_shot_include_struct": True}},
    "v1_p0": {"share": {"one_shot_include_struct": True, "one_shot_idle_pressure_s": 0.0}},
    "v2": {
        "share": {"one_shot_include_struct": True, "one_shot_idle_pressure_s": 0.0},
        "regret_gate": {"struct_share_scale_max": 4.0},
    },
}


def _pct(xs: List[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return float(s[min(len(s) - 1, max(0, int(round(p / 100.0 * (len(s) - 1)))))])


def _set_single_thread() -> None:
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _run_m2_variant(
    ds_name: str, variant: str, out_root: pathlib.Path, resume: bool
) -> Dict[str, Any]:
    _set_single_thread()
    ds_cfg = DATASET_CONFIGS[ds_name]
    rec_path = out_root / "m2" / ds_name / f"{variant}.records.jsonl"
    done_path = out_root / "m2" / ds_name / f"{variant}.done.json"
    if resume and rec_path.is_file() and done_path.is_file():
        return json.loads(done_path.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    sessions = load_m2_sessions(str(ds_cfg["trace_path"]), use_source_as_task=True)
    total_reqs = sum(s.n_turns for s in sessions)
    cfg = SimConfig(
        capacity=int(ds_cfg["cap"]),
        page_size=int(ds_cfg["page_size"]),
        eviction_policy="heter_cache",
        policy_config=VARIANTS[variant],
        seed=0,
        oversize="skip",
    )
    svc = ServiceModel(
        prefill_base_s=0.0,
        prefill_tokens_per_s=float(ds_cfg["prefill_tokens_per_s"]),
        decode_tokens_per_s=float(ds_cfg["decode_tokens_per_s"]),
    )
    eng = EngineConfig(
        schedule_policy="fcfs",
        max_prefill_tokens=int(ds_cfg["max_prefill_tokens"]),
    )
    sim = Simulator(cfg)
    orig_finish = sim.lifecycle.finish
    cnt = [0]

    def _prog(pending, *a, **kw):
        res = orig_finish(pending, *a, **kw)
        cnt[0] += 1
        if cnt[0] % 10000 == 0 or cnt[0] == total_reqs:
            el = time.monotonic() - t0
            eta = (el / cnt[0]) * (total_reqs - cnt[0]) if cnt[0] else 0.0
            print(f"[ablation] m2/{ds_name}/{variant} {cnt[0]}/{total_reqs} elapsed={el:.0f}s eta={eta:.0f}s", flush=True)
        return res

    sim.lifecycle.finish = _prog
    res = sim.run_engine_open_loop(sessions, scheduler=eng, service=svc)
    _dump_records(res, rec_path)
    summary, buckets = analyze_arm_records(
        rec_path, prefill_tokens_per_s=float(ds_cfg["prefill_tokens_per_s"])
    )
    payload = {
        "group": f"m2_{ds_name}",
        "variant": variant,
        "hit_rate_pct": summary["hit_rate_pct"],
        "ttft_p50_ms": summary["ttft_p50_ms"],
        "ttft_p90_ms": summary["ttft_p90_ms"],
        "whole_chain_loss_pct": summary["whole_chain_loss_pct"],
        "goodput_1000_pct": summary["goodput_pct"]["1000"],
        "turn1_hit_pct": buckets["by_turn"]["1"]["hit_rate_pct"],
        "turn8p_hit_pct": buckets["by_turn"]["8+"]["hit_rate_pct"],
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    done_path.parent.mkdir(parents=True, exist_ok=True)
    done_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _run_freq_variant(
    scenario: str, variant: str, out_root: pathlib.Path, resume: bool
) -> Dict[str, Any]:
    _set_single_thread()
    done_path = out_root / "freq" / scenario / f"{variant}.done.json"
    if resume and done_path.is_file():
        return json.loads(done_path.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    tasks_yaml = BENCH_DIR / "FrequenceExp" / "data" / scenario / "tasks.yaml"
    plan_tasks = yaml.safe_load(tasks_yaml.read_text(encoding="utf-8"))["tasks"]
    sessions = load_tasks(plan_tasks, base_dir=str(BENCH_DIR))
    specs = [TaskSpec.from_config(t) for t in plan_tasks]
    svc = ServiceModel(prefill_base_s=0.0, prefill_tokens_per_s=8319.6, decode_tokens_per_s=40.0)
    cfg = SimConfig(
        capacity=198000,
        page_size=8,
        eviction_policy="heter_cache",
        policy_config=VARIANTS[variant],
        seed=0,
        oversize="skip",
    )
    res = Simulator(cfg).run_engine(
        sessions,
        specs,
        scheduler=EngineConfig(schedule_policy="fcfs", max_prefill_tokens=16384),
        service=svc,
    )
    ttfts = []
    by_q: Dict[str, List[int]] = {}
    for r in res.records:
        if r.skipped:
            continue
        disp = res.dispatched.get((r.session_id, r.turn))
        if r.arrival_t is not None and disp is not None:
            ttfts.append((disp - r.arrival_t + (r.prompt_len - r.hit) / 8319.6) * 1000.0)
        q = "struct" if "struct" in r.task_name else ("chat" if "chat" in r.task_name else ("agentic" if "agentic" in r.task_name else "trans"))
        row = by_q.setdefault(q, [0, 0])
        row[0] += r.prompt_len
        row[1] += r.hit

    payload = {
        "group": f"freq_{scenario}",
        "variant": variant,
        "hit_rate_pct": round(res.hit_rate * 100.0, 2),
        "ttft_p90_ms": round(_pct(ttfts, 90), 1),
        "by_queue_hit_pct": {q: round(100.0 * h / p, 2) if p else 0.0 for q, (p, h) in by_q.items()},
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    done_path.parent.mkdir(parents=True, exist_ok=True)
    done_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _run_exp3_chat_variant(
    variant: str, out_root: pathlib.Path, resume: bool
) -> Dict[str, Any]:
    _set_single_thread()
    done_path = out_root / "exp3_chat" / f"{variant}.done.json"
    if resume and done_path.is_file():
        return json.loads(done_path.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    tasks_yaml = BENCH_DIR / "TaskData" / "exp3" / "chat" / "tasks.yaml"
    plan_tasks = yaml.safe_load(tasks_yaml.read_text(encoding="utf-8"))["tasks"]
    sessions = load_tasks(plan_tasks, base_dir=str(BENCH_DIR))
    specs = [TaskSpec.from_config(t) for t in plan_tasks]
    svc = ServiceModel(prefill_base_s=0.0, prefill_tokens_per_s=8319.6, decode_tokens_per_s=40.0)
    cfg = SimConfig(
        capacity=198000,
        page_size=8,
        eviction_policy="heter_cache",
        policy_config=VARIANTS[variant],
        seed=0,
        oversize="skip",
    )
    res = Simulator(cfg).run_engine(
        sessions,
        specs,
        scheduler=EngineConfig(schedule_policy="fcfs", max_prefill_tokens=16384),
        service=svc,
    )
    ttfts = [
        (res.dispatched[(r.session_id, r.turn)] - r.arrival_t + (r.prompt_len - r.hit) / 8319.6) * 1000.0
        for r in res.records
        if not r.skipped and r.arrival_t is not None and (r.session_id, r.turn) in res.dispatched
    ]
    payload = {
        "group": "exp3_chat",
        "variant": variant,
        "hit_rate_pct": round(res.hit_rate * 100.0, 2),
        "ttft_p90_ms": round(_pct(ttfts, 90), 1),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    done_path.parent.mkdir(parents=True, exist_ok=True)
    done_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _run_tail_stress_variant(
    variant: str, out_root: pathlib.Path, resume: bool
) -> Dict[str, Any]:
    _set_single_thread()
    done_path = out_root / "tail_stress" / f"{variant}.done.json"
    if resume and done_path.is_file():
        return json.loads(done_path.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    import build_tail_stress as bts

    sessions = bts.build_sessions(60, 40, 900, 7000, 1000)
    specs = [
        TaskSpec(name="hot", lambda_rate=60 / 600.0, mu=bts.math.log(3.0), sigma=0.05, seed=42, task_id=0),
        TaskSpec(name="warm", lambda_rate=40 / 600.0, mu=bts.math.log(45.0), sigma=0.05, seed=43, task_id=1),
        TaskSpec(name="cold", lambda_rate=900 / 1200.0, mu=0.0, sigma=0.0, seed=44, task_id=2),
    ]
    res, rows = bts.run_arm(sessions, specs, "heter_cache", 198000, policy_config=VARIANTS[variant])
    tt = [x["ttft"] * 1000.0 for x in rows]
    warm = [x for x in rows if x["task"] == "warm"]
    warm_hit = 100.0 * sum(x["hit"] for x in warm) / max(1, sum(x["plen"] for x in warm))
    warm_wcl = 100.0 * sum(1 for x in warm if x["whole"]) / max(1, len(warm))
    payload = {
        "group": "tail_stress",
        "variant": variant,
        "hit_rate_pct": round(res.hit_rate * 100.0, 2),
        "ttft_p90_ms": round(_pct(tt, 90), 1),
        "warm_hit_pct": round(warm_hit, 2),
        "warm_whole_loss_pct": round(warm_wcl, 2),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    done_path.parent.mkdir(parents=True, exist_ok=True)
    done_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _worker_dispatch(job: Tuple[str, str], out_root: str, resume: bool) -> Dict[str, Any]:
    kind, variant = job
    root = pathlib.Path(out_root)
    if kind == "m2_mooncake":
        return _run_m2_variant("mooncake", variant, root, resume)
    if kind == "m2_bailian":
        return _run_m2_variant("bailian", variant, root, resume)
    if kind == "freq_A2":
        return _run_freq_variant("A2", variant, root, resume)
    if kind == "freq_B":
        return _run_freq_variant("B", variant, root, resume)
    if kind == "exp3_chat":
        return _run_exp3_chat_variant(variant, root, resume)
    if kind == "tail_stress":
        return _run_tail_stress_variant(variant, root, resume)
    raise ValueError(f"Unknown job: {job}")


def _load_m2_baselines(m2_dir: pathlib.Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for ds, rate in (("mooncake", 100_000.0), ("bailian", 35_000.0)):
        ds_out: Dict[str, Any] = {}
        for arm in ("lru", "s3_fifo", "heter_cache", "opt"):
            p = m2_dir / ds / f"{arm}.records.jsonl"
            if not p.is_file():
                continue
            s, b = analyze_arm_records(p, prefill_tokens_per_s=rate)
            ds_out[arm] = {
                "hit_rate_pct": s["hit_rate_pct"],
                "ttft_p90_ms": s["ttft_p90_ms"],
                "whole_chain_loss_pct": s["whole_chain_loss_pct"],
                "goodput_1000_pct": s["goodput_pct"]["1000"],
                "turn1_hit_pct": b["by_turn"]["1"]["hit_rate_pct"],
                "turn8p_hit_pct": b["by_turn"]["8+"]["hit_rate_pct"],
            }
        out[ds] = ds_out
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run W1-NEW-OPT 4-group regression ablation.")
    ap.add_argument(
        "--groups",
        default="freq_A2,freq_B,exp3_chat,tail_stress,m2_mooncake,m2_bailian",
    )
    ap.add_argument("--variants", default="v1,v1_p0,v2")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-root", type=pathlib.Path, default=pathlib.Path("/root/autodl-tmp/m2_opt_ablation"))
    ap.add_argument("--m2-baseline-dir", type=pathlib.Path, default=pathlib.Path("/root/autodl-tmp/m2_results"))
    ap.add_argument("--report-dir", type=pathlib.Path, default=BENCH_DIR / "M2" / "result")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    jobs = [(g, v) for g in groups for v in variants]
    print(f"[ablation] Launching {len(jobs)} jobs with workers={args.workers}", flush=True)

    results: Dict[str, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(_worker_dispatch, job, str(args.out_root), args.resume): job for job in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            g, v = res["group"], res["variant"]
            results.setdefault(g, {})[v] = res
            print(
                f"[ablation] DONE {g:12s} | {v:6s} | hit={res['hit_rate_pct']:6.2f}% | "
                f"p90={res['ttft_p90_ms']:8.1f}ms | {res['elapsed_s']}s",
                flush=True,
            )

    baselines = _load_m2_baselines(args.m2_baseline_dir)
    payload = {"variants": results, "m2_baselines": baselines}
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "opt_ablation_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = ["# W1-NEW-OPT 渐进消融对比报告\n"]
    for g in groups:
        if g not in results:
            continue
        lines.append(f"## {g}\n")
        if g.startswith("m2_"):
            ds = g[3:]
            lines.append("| Arm | Hit% | Turn=1 Hit% | Turn=8+ Hit% | TTFT P90 (ms) | Whole-Chain Loss% | Goodput@1000ms |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for arm, row in baselines.get(ds, {}).items():
                lines.append(
                    f"| `{arm}` (base) | {row['hit_rate_pct']:.2f}% | {row['turn1_hit_pct']:.2f}% | "
                    f"{row['turn8p_hit_pct']:.2f}% | {row['ttft_p90_ms']:.1f} | "
                    f"{row['whole_chain_loss_pct']:.2f}% | {row['goodput_1000_pct']:.2f}% |"
                )
            for v in variants:
                if v not in results[g]:
                    continue
                row = results[g][v]
                lines.append(
                    f"| **`{v}`** | {row['hit_rate_pct']:.2f}% | {row['turn1_hit_pct']:.2f}% | "
                    f"{row['turn8p_hit_pct']:.2f}% | {row['ttft_p90_ms']:.1f} | "
                    f"{row['whole_chain_loss_pct']:.2f}% | {row['goodput_1000_pct']:.2f}% |"
                )
        elif g == "tail_stress":
            lines.append("| Variant | Hit% | TTFT P90 (ms) | warm Hit% | warm Whole-Chain Loss% |")
            lines.append("|---|---:|---:|---:|---:|")
            for v in variants:
                if v not in results[g]:
                    continue
                row = results[g][v]
                lines.append(
                    f"| **`{v}`** | {row['hit_rate_pct']:.2f}% | {row['ttft_p90_ms']:.1f} | "
                    f"{row['warm_hit_pct']:.2f}% | {row['warm_whole_loss_pct']:.2f}% |"
                )
        else:
            lines.append("| Variant | Hit% | TTFT P90 (ms) | Extra |")
            lines.append("|---|---:|---:|---|")
            for v in variants:
                if v not in results[g]:
                    continue
                row = results[g][v]
                extra = row.get("by_queue_hit_pct", "")
                lines.append(
                    f"| **`{v}`** | {row['hit_rate_pct']:.2f}% | {row['ttft_p90_ms']:.1f} | `{extra}` |"
                )
        lines.append("")

    (args.report_dir / "opt_ablation_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[ablation] Saved report to {args.report_dir / 'opt_ablation_report.md'}")


if __name__ == "__main__":
    main()
