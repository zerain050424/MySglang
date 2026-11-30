"""ShareGPT 三臂（lru/lfu/s3_fifo）闭环仿真驱动。

口径为 ShareGPT 基线 sharegpt_p8k3_d40：quad 深度加权代价模型（attn_cross_tokens=16384）、
prefill=8319.6 tok/s、decode=40 tok/s、FCFS、max_prefill_tokens=16384、seed=0、
oversize="skip"。（prefill=100k/decode=160/max_prefill=131072 的 d160 档因 wait
无臂间分叉、TTFT 区分度不足已废弃。）

到达模型按 chat 类型历史口径（恢复自 b19d1e7^ 的 build_exp3_data.py / tasks.yaml）：
- 首轮到达：Poisson 过程（指数间隔 expovariate(lambda_rate)），
  lambda_rate = 会话数 / duration_s（历史默认 duration_s=12000）；
- 轮间空窗：lognormal(mu=4.15, sigma=0.971)，闭环 due = finish + gap；
- spec seed=42、task_id=2（shuffle 种子 = seed + task_id = 44），min_turns=5。

产物格式对齐 M2/run_m2.py：
  {records_dir}/sharegpt/{arm}.records.jsonl + {arm}.done.json
  {out_dir}/m2_summary.json + m2_buckets.json + REPORT.md

正式运行（远端，铁律环境变量不可省）：
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 \
  /root/miniconda3/bin/python3 Heter-Bench/Recency/run_sharegpt.py --workers 3 --resume

smoke 验证：--max-record 500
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
for _p in (str(REPO), str(REPO / "python"), str(_HERE.parent), str(BENCH_DIR / "M2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyze_m2 import analyze_dataset, render_report

DATASET = "sharegpt"

TASK_CONFIG: Dict[str, Any] = {
    "trace": "Heter-Bench/TaskData/SharedGPT-multi-turn/Qwen2.5-7B-Instruct/ShareGPT_cleaned_valid_deduplicated_session_data.jsonl",
    "task_name": "ShareGPT",
    "task_id": 2,
    "mu": 4.15,
    "sigma": 0.971,
    "spec_seed": 42,
}

# TaskGuide §二.2 写入基线的 heter_cache 最优配置（run10_quad / f05_ever_g2）
ARM_EXTRA_CONFIG: Dict[str, Dict[str, Any]] = {
    "heter_cache": {
        "policy_config": {"share": {"ghost_ratio": 2.0}},
        # Stage 1 定价已是 recost-density（λ×重算代价密度），无需历史口径的
        # regret_gate 定价参数；p0/eps_s/l_cross_tokens/gamma 走默认值。
    },
    # TLRU 阈值口径与 run_m2 对齐（月cake/bailian 基线同值）。
    "tlru": {
        "policy_config": {"threshold": 2048, "next_prompt_estimate": 256},
    },
}

DEFAULT_RECORDS_DIR = "Heter-Bench/recency/result/sharegpt_p8k3_d40"
DEFAULT_OUT_DIR = "Heter-Bench/recency/result/sharegpt_p8k3_d40_report"


def _dump_records(res, out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as fp:
        for r in res.records:
            fp.write(
                json.dumps(
                    {
                        "t": r.t,
                        "arrival_t": r.arrival_t,
                        "dispatch_t": res.dispatched.get((r.session_id, r.turn)),
                        "session_id": r.session_id,
                        "turn": r.turn,
                        "session_type": r.session_type,
                        "task_name": r.task_name,
                        "prompt_len": r.prompt_len,
                        "hit": r.hit,
                        "need": r.need,
                        "out_len": r.out_len,
                        "skipped": r.skipped,
                    },
                    separators=(",", ":"), ensure_ascii=False,
                ) + "\n"
            )
    tmp_path.replace(out_path)


def _run_arm(arm: str, records_dir: str, p: Dict[str, Any]) -> Tuple[str, float, float]:
    ds_rec_dir = pathlib.Path(records_dir) / DATASET
    rec_path = ds_rec_dir / f"{arm}.records.jsonl"
    done_path = ds_rec_dir / f"{arm}.done.json"

    if p["resume"] and rec_path.is_file() and done_path.is_file():
        meta = json.loads(done_path.read_text(encoding="utf-8"))
        return arm, float(meta.get("hit_rate_pct", 0.0)), 0.0

    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    from sim import SimConfig, Simulator
    from sim.drivers.engine import EngineConfig
    from sim.workload.arrival import TaskSpec
    from sim.workload.service import ServiceModel
    from sim.workload.session_data import load_task

    sessions = load_task(
        TASK_CONFIG["trace"],
        task_name=TASK_CONFIG["task_name"],
        max_record=p["max_record"],
        shuffle=True,
        seed=TASK_CONFIG["spec_seed"] + TASK_CONFIG["task_id"],
        min_turns=p["min_turns"],
    )
    lambda_rate = p["lambda_rate"] or len(sessions) / p["duration_s"]
    spec = TaskSpec(
        name=TASK_CONFIG["task_name"],
        lambda_rate=lambda_rate,
        mu=TASK_CONFIG["mu"],
        sigma=TASK_CONFIG["sigma"],
        seed=TASK_CONFIG["spec_seed"],
        task_id=TASK_CONFIG["task_id"],
    )
    svc = ServiceModel(
        prefill_base_s=0.0,
        prefill_tokens_per_s=p["prefill_tokens_per_s"],
        decode_tokens_per_s=p["decode_tokens_per_s"],
        attn_cross_tokens=p["attn_cross_tokens"],
    )
    extra = ARM_EXTRA_CONFIG.get(arm, {})

    def make_cfg(eviction_policy: str, policy_config=None, opt_use_map=None) -> "SimConfig":
        return SimConfig(
            capacity=p["capacity"],
            page_size=p["page_size"],
            eviction_policy=eviction_policy,
            policy_config=policy_config,
            regret_gate=extra.get("regret_gate"),
            opt_use_map=opt_use_map,
            seed=p["seed"],
            oversize="skip",
        )

    def run_once(cfg: "SimConfig") -> "SimResult":
        return Simulator(cfg).run_engine(
            sessions,
            [spec],
            scheduler=EngineConfig(schedule_policy="fcfs", max_prefill_tokens=p["max_prefill_tokens"]),
            service=svc,
        )

    t0 = time.monotonic()
    if arm == "opt":
        # 离线 Belady 上界：LRU 种子时间轴 + use_map 固定点迭代（与 run_m2 同流程）。
        import tempfile

        from sim.analysis.opt_map import use_map_from_run, write_use_map

        res = run_once(make_cfg("lru"))
        with tempfile.TemporaryDirectory() as tmpdir:
            map_path = str(pathlib.Path(tmpdir) / "use_map.json")
            for it in range(p["opt_iters"]):
                umap = use_map_from_run(res, sessions, page_size=p["page_size"])
                write_use_map(map_path, umap)
                res = run_once(make_cfg("opt", opt_use_map=map_path))
    else:
        policy_config = extra.get("policy_config")
        res = run_once(make_cfg(arm, policy_config=policy_config))
    elapsed = time.monotonic() - t0

    _dump_records(res, rec_path)
    hit_pct = round(res.hit_rate * 100.0, 4)
    done_path.write_text(
        json.dumps(
            {"dataset": DATASET, "arm": arm, "hit_rate_pct": hit_pct,
             "requests": len(res.records), "elapsed_s": round(elapsed, 2)},
            indent=2,
        ),
        encoding="utf-8",
    )
    return arm, hit_pct, elapsed


def _write_report(records_dir: pathlib.Path, out_dir: pathlib.Path, arms: List[str], p: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries, buckets = analyze_dataset(
        DATASET,
        records_dir / DATASET,
        prefill_tokens_per_s=p["prefill_tokens_per_s"],
        attn_cross_tokens=p["attn_cross_tokens"],
        arms=arms,
    )
    meta = {
        DATASET: {
            "cap": p["capacity"],
            "page_size": p["page_size"],
            "prefill_tokens_per_s": p["prefill_tokens_per_s"],
            "max_prefill_tokens": p["max_prefill_tokens"],
        }
    }
    all_summaries = {DATASET: summaries}
    all_buckets = {DATASET: buckets}
    (out_dir / "m2_summary.json").write_text(
        json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "m2_buckets.json").write_text(
        json.dumps(all_buckets, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "REPORT.md").write_text(
        render_report(all_summaries, all_buckets, meta), encoding="utf-8"
    )
    print(f"[run_sharegpt] Updated {out_dir}/REPORT.md", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", type=str, default="lru,lfu,s3_fifo")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-record", type=int, default=-1, help="会话数子采样，-1 为全量（smoke 用 500）")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--capacity", type=int, default=1_000_000)
    parser.add_argument("--page-size", type=int, default=8)
    parser.add_argument("--min-turns", type=int, default=5)
    parser.add_argument("--duration-s", type=float, default=12_000.0, help="lambda_rate = 会话数 / 该值")
    parser.add_argument("--lambda-rate", type=float, default=0.0, help="显式指定首轮到达率，0 = 按 duration_s 自动")
    parser.add_argument("--prefill-tokens-per-s", type=float, default=8_319.6)
    parser.add_argument("--decode-tokens-per-s", type=float, default=40.0)
    parser.add_argument("--attn-cross-tokens", type=float, default=16_384.0)
    parser.add_argument("--max-prefill-tokens", type=int, default=16_384)
    parser.add_argument("--opt-iters", type=int, default=3,
                        help="OPT 固定点迭代轮数（仅 --arms opt 生效）")
    parser.add_argument("--records-dir", type=pathlib.Path, default=pathlib.Path(DEFAULT_RECORDS_DIR))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path(DEFAULT_OUT_DIR))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--analyze-only", action="store_true", help="不跑仿真，只从已有 records 重建报告")
    args = parser.parse_args()

    if os.environ.get("PYTHONHASHSEED") != "0":
        print("[run_sharegpt] WARNING: PYTHONHASHSEED != 0，集合 tie-breaking 会引入 ~1pp 随机波动", flush=True)

    arms: List[str] = [a.strip() for a in args.arms.split(",") if a.strip()]
    p: Dict[str, Any] = {
        "max_record": args.max_record,
        "seed": args.seed,
        "capacity": args.capacity,
        "page_size": args.page_size,
        "min_turns": args.min_turns,
        "duration_s": args.duration_s,
        "lambda_rate": args.lambda_rate,
        "prefill_tokens_per_s": args.prefill_tokens_per_s,
        "decode_tokens_per_s": args.decode_tokens_per_s,
        "attn_cross_tokens": args.attn_cross_tokens,
        "max_prefill_tokens": args.max_prefill_tokens,
        "opt_iters": args.opt_iters,
        "resume": args.resume,
    }

    if not args.analyze_only:
        print(f"[run_sharegpt] Launching {DATASET} ({len(arms)} arms) with workers={args.workers} (max_record={args.max_record})", flush=True)
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {
                pool.submit(_run_arm, arm, str(args.records_dir), p): arm
                for arm in arms
            }
            for fut in as_completed(futs):
                arm, hit_pct, elapsed = fut.result()
                tag = "CACHED" if elapsed == 0.0 else f"{elapsed:.1f}s"
                print(f"[run_sharegpt] DONE {DATASET:8s} | {arm:8s} | hit={hit_pct:6.2f}% | {tag}", flush=True)

    _write_report(args.records_dir, args.out_dir, arms, p)


if __name__ == "__main__":
    main()
