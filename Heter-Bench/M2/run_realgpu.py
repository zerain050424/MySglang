#!/usr/bin/env python3
"""真实 GPU × 真实模型（RTX 5090+Qwen2.5-7B / H100+Qwen2.5-32B, FP8）仿真主控脚本。

对齐 Heter-Bench/RealGPU_Experiments_Plan.md 口径：
- 调度：SGLang 默认 LPM + chunked_prefill_size=8192 + max_prefill_tokens=131072
- 7 臂：lru, fifo, slru, lfu, tlru, heter_cache, opt（不含 s3_fifo）
- 双映射：affinity (session_id 路由抽样 1/K，保留 100% 原始 gap) 与 timescale (t' = alpha * t)
- 实验组：e1_main, e2_cap_sweep, e3_rho_sweep, e4_ablation
- 产物：大体积 records/overhead/telemetry 落盘至 --records-dir；轻量图表 JSON/CSV 落盘至 --out-dir
"""
from __future__ import annotations

import os

for _env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env, "1")

import argparse
import csv
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Sequence, Tuple

_HERE = pathlib.Path(__file__).resolve()
REPO = pathlib.Path(os.environ.get("SIM_REPO", _HERE.parents[2]))
BENCH_DIR = REPO / "Heter-Bench"
os.chdir(REPO)
for _p in (str(REPO), str(REPO / "python"), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyze_m2 import aggregate_shard_metrics, analyze_arm_records, extract_cdf_samples  # noqa: E402
from hw_profiles import (  # noqa: E402
    DEFAULT_V2_PROFILES,
    HW_PROFILES,
    HardwareModelProfile,
    ablation_variants,
    audit_table_dict,
    capacity_for_mem_fraction,
)
from realgpu_telemetry import RuntimeInstrumentor  # noqa: E402
from sim.analysis.opt_map import use_map_from_run, write_use_map  # noqa: E402
from sim.core.config import SimConfig  # noqa: E402
from sim.drivers.engine import EngineConfig  # noqa: E402
from sim.simulator import Simulator  # noqa: E402
from sim.workload.arrival import TaskSpec  # noqa: E402
from sim.workload.m2_trace import load_m2_sessions  # noqa: E402
from sim.workload.service import ServiceModel  # noqa: E402
from sim.workload.session_data import load_task  # noqa: E402

REALGPU_ARMS: Tuple[str, ...] = ("lru", "fifo", "slru", "lfu", "tlru", "heter_cache", "opt")
DEFAULT_ABLATION_ARMS: Tuple[str, ...] = (
    "full",
    "wo_stage0_gate",
    "wo_ghost_split",
    "wo_survival_priv",
    "wo_depth_cost",
)
DEFAULT_PROFILES: Tuple[str, ...] = DEFAULT_V2_PROFILES
DEFAULT_DATASETS: Tuple[str, ...] = ("sharegpt", "bailian", "heter_omni_mix")
DEFAULT_MAPPINGS: Tuple[str, ...] = ("affinity",)

DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "mooncake": {
        "rel_path": "m2/processed/mooncake_mix.jsonl",
        "page_size": 512,
        "mode": "open_loop",
        "raw_tok_per_s": 97_600.0,
    },
    "bailian": {
        "rel_path": "m2/processed/bailian_ab_mix.jsonl",
        "page_size": 16,
        "mode": "open_loop",
        "raw_tok_per_s": 35_900.0,
    },
    "heter_omni_mix": {
        "rel_path": "m2/processed/heter_omni_mix.jsonl",
        "page_size": 16,
        "mode": "open_loop",
        "raw_tok_per_s": None,  # 运行时自动按 trace 时长计算
    },
    "sharegpt": {
        "rel_path": "SharedGPT-multi-turn/Qwen2.5-7B-Instruct/ShareGPT_cleaned_valid_deduplicated_session_data.jsonl",
        "page_size": 16,
        "mode": "closed_loop",
        "min_turns": 1,
        "mu": 4.15,
        "sigma": 0.971,
        "spec_seed": 42,
        "task_id": 2,
    },
}


def _resolve_trace_path(trace_root: pathlib.Path, rel_path: str) -> pathlib.Path:
    p1 = trace_root / rel_path
    if p1.is_file():
        return p1
    p2 = BENCH_DIR / "TaskData" / rel_path
    if p2.is_file():
        return p2
    raise FileNotFoundError(f"Trace file not found: {p1} or {p2}")


def _get_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _compute_mapping_params(
    ds_name: str,
    profile: HardwareModelProfile,
    mapping: str,
    target_rho: float,
    raw_tok_per_s: float,
    anchor_rho: float = 0.65,
) -> Tuple[int, float]:
    """根据目标稳态利用率 target_rho 计算 (session_downsample_k, time_scale)。"""
    desired_rate = max(1.0, target_rho * profile.prefill_tokens_per_s)
    ratio = max(1.0, raw_tok_per_s / desired_rate)
    if mapping == "affinity":
        k = max(1, int(math.ceil(ratio)))
        return k, 1.0
    if mapping == "timescale":
        return 1, round(ratio, 4)
    if mapping == "fixed_k_rho":
        base_ratio = max(1.0, raw_tok_per_s / max(1.0, anchor_rho * profile.prefill_tokens_per_s))
        k_base = max(1, int(math.ceil(base_ratio)))
        alpha = round(anchor_rho / max(1e-6, target_rho), 4)
        return k_base, alpha
    raise ValueError(f"未知映射模式: {mapping}")


SHAREGPT_BASE_LAMBDA: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    # profile_id: {mapping: (base_lambda_sess_per_s, target_t_res_s, base_rho)}
    "rtx5090_qwen25_7b_fp8": {
        "affinity": (3.00, 60.0, 0.75),
        "timescale": (1.45, 120.0, 0.75),
    },
    "h100_qwen25_14b_fp8": {
        "affinity": (2.13, 60.0, 0.65),
        "timescale": (1.07, 120.0, 0.65),
    },
    "h100_qwen25_32b_fp8": {
        "affinity": (1.05, 60.0, 0.65),
        "timescale": (0.53, 120.0, 0.65),
    },
}


def _compute_sharegpt_lambda(
    profile: HardwareModelProfile,
    mapping: str,
    target_rho: float,
    cap: int,
) -> Tuple[float, float]:
    """根据单卡 KV 容量与目标驻留时间推导 ShareGPT 闭环首轮到达率 (sess/s) 与估计驻留时间 (s)。"""
    if mapping not in ("affinity", "timescale"):
        raise ValueError(f"未知映射模式: {mapping}")
    prof_table = SHAREGPT_BASE_LAMBDA.get(profile.profile_id)
    if prof_table is not None:
        base_lambda, target_t_res, base_rho = prof_table[mapping]
    else:
        target_t_res = 95.0 if mapping == "affinity" else 120.0
        base_lambda = profile.capacity / (target_t_res * 4550.0)
        base_rho = 0.65

    rho_scale = target_rho / max(1e-6, base_rho)
    lambda_rate = base_lambda * rho_scale
    est_t_res_s = target_t_res * (base_rho / max(1e-6, target_rho)) * (cap / max(1, profile.capacity))
    return round(lambda_rate, 4), round(est_t_res_s, 2)


def _compute_raw_quad_rate(
    trace_path: pathlib.Path,
    max_requests: int,
    attn_cross_tokens: float,
) -> float:
    """计算 Trace 在无缓存基准下的有效二次算力等效吞吐需求（tok/s）。"""
    all_sess = load_m2_sessions(str(trace_path), max_requests=max_requests, use_source_as_task=True)
    tot_quad = 0.0
    t_min = float("inf")
    t_max = float("-inf")
    for s in all_sess:
        for turn in s.turns:
            plen = len(turn.prompt)
            t = float(turn.t)
            t_min = min(t_min, t)
            t_max = max(t_max, t)
            tot_quad += plen * (1.0 + 0.5 * plen / attn_cross_tokens)
    raw_span = max(1.0, t_max - t_min) if t_max >= t_min else 1.0
    return tot_quad / raw_span


def _audit_sessions(
    sessions: Sequence[Any],
    *,
    page_size: int,
    prefill_tokens_per_s: float,
    attn_cross_tokens: Optional[float] = None,
    span_override_s: Optional[float] = None,
) -> Dict[str, Any]:
    """计算抽样/缩放后数据集的请求数、唯一工作集、无限缓存上界与实际 rho。"""
    n_reqs = 0
    total_prompt = 0
    total_quad_equiv = 0.0
    t_min = float("inf")
    t_max = float("-inf")
    seen_blocks = set()
    hit_tokens_inf = 0

    for s in sessions:
        for turn in s.turns:
            n_reqs += 1
            plen = len(turn.prompt)
            total_prompt += plen
            if attn_cross_tokens is not None and attn_cross_tokens > 0:
                total_quad_equiv += plen * (1.0 + 0.5 * plen / float(attn_cross_tokens))
            else:
                total_quad_equiv += float(plen)
            t_min = min(t_min, float(turn.t))
            t_max = max(t_max, float(turn.t))

            # 按 page_size 块滚动哈希估算前缀树唯一块工作集与无限缓存命中上界
            h = 0
            matched_all = True
            for off in range(0, plen, page_size):
                seg = tuple(turn.prompt[off : off + page_size])
                h = hash((h, seg))
                if h in seen_blocks:
                    if matched_all:
                        hit_tokens_inf += len(seg)
                else:
                    matched_all = False
                    seen_blocks.add(h)

    span_s = span_override_s if span_override_s is not None else max(1.0, t_max - t_min)
    arr_rate = total_prompt / span_s if span_s > 0 else 0.0
    actual_rho = arr_rate / prefill_tokens_per_s if prefill_tokens_per_s > 0 else 0.0
    quad_rate = total_quad_equiv / span_s if span_s > 0 else 0.0
    quad_rho = quad_rate / prefill_tokens_per_s if prefill_tokens_per_s > 0 else 0.0
    return {
        "sessions": len(sessions),
        "requests": n_reqs,
        "total_prompt_tokens": total_prompt,
        "unique_tokens": len(seen_blocks) * page_size,
        "inf_cache_hit_pct": round(100.0 * hit_tokens_inf / total_prompt, 2) if total_prompt > 0 else 0.0,
        "span_s": round(span_s, 2),
        "arrival_tok_per_s": round(arr_rate, 1),
        "actual_rho": round(actual_rho, 4),
        "effective_quad_tok_per_s": round(quad_rate, 1),
        "effective_quad_rho": round(quad_rho, 4),
    }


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
                        "first_token_t": r.first_token_t,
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
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
                + "\n"
            )
    tmp_path.replace(out_path)


def _run_single_cell_arm(job: Dict[str, Any]) -> Dict[str, Any]:
    """在独立工作进程内执行单个 (cell, arm/variant) 仿真与数据落盘。"""
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    t0 = time.monotonic()
    cell_id = job["cell_id"]
    arm_key = job["arm_key"]
    arm = job["arm"]
    profile: HardwareModelProfile = HW_PROFILES[job["profile_id"]]
    ds_name = job["dataset"]
    ds_spec = DATASET_SPECS[ds_name]
    mapping = job["mapping"]
    target_rho = float(job["target_rho"])
    cap = int(job["capacity"])
    page_size = int(ds_spec["page_size"])
    seed = int(job["seed"])
    max_requests = int(job["max_requests"])
    opt_iters = int(job["opt_iters"])
    resume = bool(job["resume"])
    trace_root = pathlib.Path(job["trace_root"])
    rec_dir = pathlib.Path(job["records_dir"]) / cell_id
    rec_dir.mkdir(parents=True, exist_ok=True)

    rec_path = rec_dir / f"{arm_key}.records.jsonl"
    done_path = rec_dir / f"{arm_key}.done.json"
    ov_path = rec_dir / f"{arm_key}.overhead.json"
    tel_path = rec_dir / f"{arm_key}.telemetry.json"

    if resume and rec_path.is_file() and done_path.is_file() and ov_path.is_file() and tel_path.is_file():
        meta = json.loads(done_path.read_text(encoding="utf-8"))
        return {
            "cell_id": cell_id,
            "arm_key": arm_key,
            "hit_rate_pct": float(meta.get("hit_rate_pct", 0.0)),
            "elapsed_s": 0.0,
            "audit": meta.get("audit"),
        }

    trace_path = _resolve_trace_path(trace_root, ds_spec["rel_path"])
    specs: List[TaskSpec] = []
    span_override: Optional[float] = None
    k_used = 1
    alpha_used = 1.0
    sharegpt_lambda: Optional[float] = None
    est_t_res_s: Optional[float] = None

    rho_mode = str(job.get("rho_mode", "quad"))
    anchor_rho = float(job.get("anchor_rho", 0.65))
    mod_idx = int(job.get("mod", 0))
    git_sha = str(job.get("git_sha") or _get_git_sha())
    if ds_spec["mode"] == "open_loop":
        if rho_mode == "quad":
            raw_rate = _compute_raw_quad_rate(trace_path, max_requests, profile.attn_cross_tokens)
        else:
            raw_rate = ds_spec["raw_tok_per_s"]
            if raw_rate is None:
                # 扫描一次得到原始总 token 数与跨度
                all_sess = load_m2_sessions(str(trace_path), max_requests=max_requests, use_source_as_task=True)
                tot_p = sum(len(t.prompt) for s in all_sess for t in s.turns)
                ts = [float(t.t) for s in all_sess for t in s.turns]
                raw_span = max(1.0, max(ts) - min(ts)) if ts else 1.0
                raw_rate = tot_p / raw_span

        k_used, alpha_used = _compute_mapping_params(
            ds_name, profile, mapping, target_rho, raw_rate, anchor_rho=anchor_rho
        )
        sessions = load_m2_sessions(
            str(trace_path),
            max_requests=max_requests,
            time_scale=alpha_used,
            use_source_as_task=True,
            session_downsample_k=k_used,
            session_downsample_mod=mod_idx % k_used if k_used > 1 else 0,
        )
    else:
        sessions = load_task(
            str(trace_path),
            task_name="ShareGPT",
            max_record=max_requests if max_requests > 0 else -1,
            shuffle=True,
            seed=ds_spec["spec_seed"] + ds_spec["task_id"],
            min_turns=ds_spec["min_turns"],
        )
        lambda_rate, est_t_res_s = _compute_sharegpt_lambda(profile, mapping, target_rho, cap)
        sharegpt_lambda = lambda_rate
        span_override = len(sessions) / max(1e-6, lambda_rate)
        specs = [
            TaskSpec(
                name="ShareGPT",
                lambda_rate=lambda_rate,
                mu=ds_spec["mu"],
                sigma=ds_spec["sigma"],
                seed=ds_spec["spec_seed"],
                task_id=ds_spec["task_id"],
            )
        ]

    audit = _audit_sessions(
        sessions,
        page_size=page_size,
        prefill_tokens_per_s=profile.prefill_tokens_per_s,
        attn_cross_tokens=profile.attn_cross_tokens,
        span_override_s=span_override,
    )
    audit["session_downsample_k"] = k_used
    audit["session_downsample_mod"] = mod_idx % k_used if k_used > 1 else 0
    audit["time_scale_alpha"] = alpha_used
    audit["target_rho"] = target_rho
    audit["anchor_rho"] = anchor_rho
    audit["rho_mode"] = rho_mode
    audit["capacity_tokens"] = cap
    audit["git_sha"] = git_sha
    if sharegpt_lambda is not None:
        audit["sharegpt_lambda_sess_per_s"] = sharegpt_lambda
        audit["estimated_t_res_s"] = est_t_res_s

    svc = ServiceModel(
        prefill_base_s=profile.prefill_base_s,
        prefill_tokens_per_s=profile.prefill_tokens_per_s,
        decode_tokens_per_s=profile.decode_tokens_per_s,
        attn_cross_tokens=profile.attn_cross_tokens,
    )
    eng = EngineConfig(
        schedule_policy="lpm",
        max_prefill_tokens=131_072,
        chunked_prefill_size=8192,
    )

    def _run_once(eviction_policy: str, policy_config: Optional[dict], opt_use_map: Optional[str], instrument: bool):
        cfg = SimConfig(
            capacity=cap,
            page_size=page_size,
            eviction_policy=eviction_policy,
            ageing_mode="session_life",
            session_ttl_k=4.0,
            session_ttl_min_s=180.0,
            session_ttl_max_s=1800.0,
            session_ttl_min_gaps=3,
            policy_config=policy_config,
            opt_use_map=opt_use_map,
            seed=seed,
            verify=False,
            oversize="skip",
        )
        sim = Simulator(cfg)
        inst_box: List[Optional[RuntimeInstrumentor]] = [None]
        if instrument:
            orig_prepare = sim.lifecycle.prepare

            def _wrapped_prepare(width: int) -> None:
                orig_prepare(width)
                inst_box[0] = RuntimeInstrumentor(
                    sim.lifecycle.cache,
                    arm=eviction_policy,
                    kv_hbm_bytes=profile.kv_hbm_bytes,
                    seed=seed,
                )

            sim.lifecycle.prepare = _wrapped_prepare

        if ds_spec["mode"] == "open_loop":
            res = sim.run_engine_open_loop(sessions, scheduler=eng, service=svc)
        else:
            res = sim.run_engine(sessions, specs, scheduler=eng, service=svc)
        return res, inst_box[0]

    inst: Optional[RuntimeInstrumentor] = None
    if arm == "opt":
        prev_res, _ = _run_once("lru", None, None, instrument=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            map_path = str(pathlib.Path(tmpdir) / "use_map.json")
            for it in range(opt_iters):
                umap = use_map_from_run(prev_res, sessions, page_size=page_size)
                write_use_map(map_path, umap)
                prev_res, inst = _run_once(
                    "opt",
                    None,
                    map_path,
                    instrument=(it == opt_iters - 1),
                )
        res = prev_res
    elif arm == "tlru":
        res, inst = _run_once(
            "tlru",
            {"threshold": 2048, "next_prompt_estimate": 256},
            None,
            instrument=True,
        )
    elif arm == "heter_cache":
        pc = job.get("policy_config") or {
            "share": {"ghost_ratio": 1.0, "ageing_mode": "session_life"},
            "regret_gate": {"l_cross_tokens": profile.attn_cross_tokens, "gamma": 1.0},
        }
        res, inst = _run_once("heter_cache", pc, None, instrument=True)
    else:
        res, inst = _run_once(arm, None, None, instrument=True)

    _dump_records(res, rec_path)

    total_prefill_ms = 0.0
    for r in res.records:
        if not r.skipped and r.first_token_t is not None:
            disp_t = res.dispatched.get((r.session_id, r.turn))
            if disp_t is not None:
                total_prefill_ms += max(0.0, float(r.first_token_t) - float(disp_t)) * 1000.0

    ov_data = inst.export_overhead(total_prefill_ms=total_prefill_ms) if inst is not None else {}
    tel_data = inst.export_telemetry() if inst is not None else {}
    ov_path.write_text(json.dumps(ov_data, indent=2, ensure_ascii=False), encoding="utf-8")
    tel_path.write_text(json.dumps(tel_data, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed = time.monotonic() - t0
    hit_pct = round(res.hit_rate * 100.0, 4)
    done_path.write_text(
        json.dumps(
            {
                "cell_id": cell_id,
                "base_cell_id": job.get("base_cell_id", cell_id),
                "mod": mod_idx,
                "arm_key": arm_key,
                "arm": arm,
                "hit_rate_pct": hit_pct,
                "requests": len(res.records),
                "elapsed_s": round(elapsed, 2),
                "git_sha": git_sha,
                "audit": audit,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {
        "cell_id": cell_id,
        "arm_key": arm_key,
        "hit_rate_pct": hit_pct,
        "elapsed_s": round(elapsed, 2),
        "audit": audit,
    }


def _parse_int_list(raw: str) -> List[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    return vals if vals else [0]


def _parse_float_list(raw: str) -> List[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _build_jobs(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    mappings = [m.strip() for m in args.mappings.split(",") if m.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    mods_global = _parse_int_list(getattr(args, "mods", "0"))
    heter_mods_raw = getattr(args, "heter_mods", "")
    heter_mods = _parse_int_list(heter_mods_raw) if heter_mods_raw.strip() else mods_global
    opt_datasets_raw = getattr(args, "opt_datasets", "heter_omni_mix")
    opt_datasets = {d.strip() for d in opt_datasets_raw.split(",") if d.strip()}
    target_rho = float(getattr(args, "target_rho", 0.65))
    anchor_rho = float(getattr(args, "anchor_rho", 0.65))
    rho_mode = str(getattr(args, "rho_mode", "quad"))
    mem_fractions = _parse_float_list(getattr(args, "mem_fractions", "0.5,0.6,0.7,0.8,0.9"))
    rho_grid = _parse_float_list(getattr(args, "rho_grid", "0.40,0.55,0.65,0.80,0.90"))
    git_sha = _get_git_sha()

    jobs: List[Dict[str, Any]] = []
    cells_meta: Dict[str, Dict[str, Any]] = {}

    def _mods_for(ds: str, mp: str) -> List[int]:
        if DATASET_SPECS[ds]["mode"] != "open_loop" or mp == "timescale":
            return [0]
        if ds == "heter_omni_mix":
            return heter_mods
        return mods_global

    def _add_cell(
        base_cell_id: str,
        profile_id: str,
        ds: str,
        mapping: str,
        cap: int,
        rho: float,
        arm_list: List[Tuple[str, str, Optional[dict]]],
        rho_mode_val: str = "quad",
        mod: int = 0,
        multi_shard: bool = False,
        mem_fraction: Optional[float] = None,
    ):
        cell_id = f"{base_cell_id}__m{mod}" if multi_shard or mod != 0 else base_cell_id
        p = HW_PROFILES[profile_id]
        cells_meta[cell_id] = {
            "cell_id": cell_id,
            "base_cell_id": base_cell_id,
            "mod": mod,
            "profile_id": profile_id,
            "dataset": ds,
            "mapping": mapping,
            "capacity": cap,
            "mem_fraction_static": mem_fraction if mem_fraction is not None else p.mem_fraction_static,
            "target_rho": rho,
            "anchor_rho": anchor_rho,
            "rho_mode": rho_mode_val,
            "page_size": DATASET_SPECS[ds]["page_size"],
            "prefill_tokens_per_s": p.prefill_tokens_per_s,
            "attn_cross_tokens": p.attn_cross_tokens,
            "decode_tokens_per_s": p.decode_tokens_per_s,
            "kv_hbm_bytes": p.kv_hbm_bytes,
            "arms": [ak for ak, _, _ in arm_list],
        }
        for arm_key, arm, pc in arm_list:
            jobs.append(
                {
                    "cell_id": cell_id,
                    "base_cell_id": base_cell_id,
                    "mod": mod,
                    "arm_key": arm_key,
                    "arm": arm,
                    "policy_config": pc,
                    "profile_id": profile_id,
                    "dataset": ds,
                    "mapping": mapping,
                    "capacity": cap,
                    "target_rho": rho,
                    "anchor_rho": anchor_rho,
                    "rho_mode": rho_mode_val,
                    "seed": args.seed,
                    "max_requests": args.max_requests,
                    "opt_iters": args.opt_iters,
                    "resume": args.resume,
                    "git_sha": git_sha,
                    "trace_root": str(args.trace_root),
                    "records_dir": str(args.records_dir),
                }
            )

    if args.group == "e1_main":
        for pid in profiles:
            prof = HW_PROFILES[pid]
            cap = args.cap_override if getattr(args, "cap_override", 0) > 0 else prof.capacity
            for ds in datasets:
                ds_arms = [a for a in arms if a != "opt" or ds in opt_datasets]
                for mp in mappings:
                    base_id = f"{pid}__{ds}__{mp}"
                    ds_mods = _mods_for(ds, mp)
                    multi = len(ds_mods) > 1
                    for mod in ds_mods:
                        _add_cell(
                            base_id,
                            pid,
                            ds,
                            mp,
                            cap,
                            target_rho,
                            [(a, a, None) for a in ds_arms],
                            rho_mode_val=rho_mode,
                            mod=mod,
                            multi_shard=multi,
                            mem_fraction=prof.mem_fraction_static,
                        )
    elif args.group == "e2_cap_sweep":
        sweep_arms = [a for a in arms if a != "opt"]
        for pid in profiles:
            prof = HW_PROFILES[pid]
            for ds in [d for d in datasets if d in ("mooncake", "heter_omni_mix")]:
                ds_mods = _mods_for(ds, "affinity")
                multi = len(ds_mods) > 1
                for frac in mem_fractions:
                    cap = capacity_for_mem_fraction(prof, frac)
                    base_id = f"{pid}__{ds}__f{frac:.2f}"
                    for mod in ds_mods:
                        _add_cell(
                            base_id,
                            pid,
                            ds,
                            "affinity",
                            cap,
                            target_rho,
                            [(a, a, None) for a in sweep_arms],
                            rho_mode_val=rho_mode,
                            mod=mod,
                            multi_shard=multi,
                            mem_fraction=frac,
                        )
    elif args.group == "e3_rho_sweep":
        sweep_arms = [a for a in arms if a != "opt"]
        for pid in profiles:
            prof = HW_PROFILES[pid]
            cap = args.cap_override if getattr(args, "cap_override", 0) > 0 else prof.capacity
            for ds in [d for d in datasets if d in ("mooncake", "heter_omni_mix")]:
                ds_mods = _mods_for(ds, "fixed_k_rho")
                multi = len(ds_mods) > 1
                for rho in rho_grid:
                    base_id = f"{pid}__{ds}__rho{rho:.2f}"
                    for mod in ds_mods:
                        _add_cell(
                            base_id,
                            pid,
                            ds,
                            "fixed_k_rho",
                            cap,
                            rho,
                            [(a, a, None) for a in sweep_arms],
                            rho_mode_val=rho_mode,
                            mod=mod,
                            multi_shard=multi,
                            mem_fraction=prof.mem_fraction_static,
                        )
    elif args.group == "e4_ablation":
        use_default_abl = set(arms) == set(REALGPU_ARMS)
        for pid in profiles:
            prof = HW_PROFILES[pid]
            cap = args.cap_override if getattr(args, "cap_override", 0) > 0 else prof.capacity
            variants = ablation_variants(prof.attn_cross_tokens)
            wanted = DEFAULT_ABLATION_ARMS if use_default_abl else tuple(arms)
            arm_list = [
                (vname, "heter_cache", variants[vname])
                for vname in wanted
                if vname in variants
            ]
            for ds in datasets:
                for mp in mappings:
                    base_id = f"{pid}__{ds}__{mp}__ablation"
                    ds_mods = _mods_for(ds, mp)
                    multi = len(ds_mods) > 1
                    for mod in ds_mods:
                        _add_cell(
                            base_id,
                            pid,
                            ds,
                            mp,
                            cap,
                            target_rho,
                            arm_list,
                            rho_mode_val=rho_mode,
                            mod=mod,
                            multi_shard=multi,
                            mem_fraction=prof.mem_fraction_static,
                        )
    elif args.group == "e5_quad_rho":
        for pid in profiles:
            prof = HW_PROFILES[pid]
            cap = args.cap_override if getattr(args, "cap_override", 0) > 0 else prof.capacity
            for ds in [d for d in datasets if d in ("mooncake", "heter_omni_mix")]:
                for mp in mappings:
                    base_id = f"{pid}__{ds}__{mp}__quad"
                    ds_mods = _mods_for(ds, mp)
                    multi = len(ds_mods) > 1
                    for mod in ds_mods:
                        _add_cell(
                            base_id,
                            pid,
                            ds,
                            mp,
                            cap,
                            target_rho,
                            [(a, a, None) for a in arms],
                            rho_mode_val="quad",
                            mod=mod,
                            multi_shard=multi,
                            mem_fraction=prof.mem_fraction_static,
                        )
    else:
        raise ValueError(f"未知实验组: {args.group}")

    return jobs, cells_meta


def _aggregate_outputs(
    cells_meta: Dict[str, Dict[str, Any]],
    audits: Dict[str, Dict[str, Any]],
    records_dir: pathlib.Path,
    out_dir: pathlib.Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hw_profiles.json").write_text(
        json.dumps(audit_table_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "dataset_audit.json").write_text(
        json.dumps(audits, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    all_summaries: Dict[str, Any] = {}
    all_buckets: Dict[str, Any] = {}
    all_cdfs: Dict[str, Any] = {}
    all_overheads: Dict[str, Any] = {}
    all_telemetries: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []

    for cell_id, meta in cells_meta.items():
        cdir = records_dir / cell_id
        s_map: Dict[str, Any] = {}
        b_map: Dict[str, Any] = {}
        cdf_map: Dict[str, Any] = {}
        ov_map: Dict[str, Any] = {}
        tel_map: Dict[str, Any] = {}

        for arm_key in meta["arms"]:
            rec_path = cdir / f"{arm_key}.records.jsonl"
            if rec_path.is_file():
                s, b = analyze_arm_records(
                    rec_path,
                    prefill_tokens_per_s=float(meta["prefill_tokens_per_s"]),
                    attn_cross_tokens=meta["attn_cross_tokens"],
                )
                s_map[arm_key] = s
                b_map[arm_key] = b
                cdf_map[arm_key] = extract_cdf_samples(
                    rec_path,
                    prefill_tokens_per_s=float(meta["prefill_tokens_per_s"]),
                    attn_cross_tokens=meta["attn_cross_tokens"],
                )
            ov_path = cdir / f"{arm_key}.overhead.json"
            if ov_path.is_file():
                ov_map[arm_key] = json.loads(ov_path.read_text(encoding="utf-8"))
            tel_path = cdir / f"{arm_key}.telemetry.json"
            if tel_path.is_file():
                tel_map[arm_key] = json.loads(tel_path.read_text(encoding="utf-8"))

        opt_hit = s_map.get("opt", {}).get("hit_rate_pct")
        for arm_key, s in s_map.items():
            s["opt_gap_pp"] = round(float(opt_hit) - float(s["hit_rate_pct"]), 2) if opt_hit is not None else None
            gp = s.get("goodput_pct", {})
            csv_rows.append(
                {
                    "cell_id": cell_id,
                    "base_cell_id": meta.get("base_cell_id", cell_id),
                    "mod": meta.get("mod", 0),
                    "profile": meta["profile_id"],
                    "dataset": meta["dataset"],
                    "mapping": meta["mapping"],
                    "capacity": meta["capacity"],
                    "mem_fraction_static": meta.get("mem_fraction_static"),
                    "target_rho": meta["target_rho"],
                    "arm": arm_key,
                    "hit_rate_pct": s["hit_rate_pct"],
                    "compute_savings_ratio_pct": s.get("compute_savings_ratio_pct", 0.0),
                    "opt_gap_pp": s["opt_gap_pp"],
                    "ttft_p50_ms": s["ttft_p50_ms"],
                    "ttft_p90_ms": s["ttft_p90_ms"],
                    "ttft_p99_ms": s["ttft_p99_ms"],
                    "wait_p50_ms": s["wait_p50_ms"],
                    "wait_p90_ms": s["wait_p90_ms"],
                    "recomp_p50_ms": s["recomp_p50_ms"],
                    "recomp_p90_ms": s["recomp_p90_ms"],
                    "wcl_pct": s["whole_chain_loss_pct"],
                    "goodput_200ms_pct": gp.get("200", 0.0),
                    "goodput_500ms_pct": gp.get("500", 0.0),
                    "goodput_1000ms_pct": gp.get("1000", 0.0),
                    "goodput_2000ms_pct": gp.get("2000", 0.0),
                    "goodput_5000ms_pct": gp.get("5000", 0.0),
                }
            )

        all_summaries[cell_id] = s_map
        all_buckets[cell_id] = b_map
        all_cdfs[cell_id] = cdf_map
        all_overheads[cell_id] = ov_map
        all_telemetries[cell_id] = tel_map

    # Group shards by base_cell_id for pooled & mean/std outputs
    by_base: Dict[str, List[str]] = {}
    for cell_id, meta in cells_meta.items():
        base_id = meta.get("base_cell_id", cell_id)
        by_base.setdefault(base_id, []).append(cell_id)

    pooled_summaries: Dict[str, Any] = {}
    pooled_buckets: Dict[str, Any] = {}
    for base_id, shard_ids in by_base.items():
        arms_seen: List[str] = []
        for cid in shard_ids:
            for ak in all_summaries.get(cid, {}).keys():
                if ak not in arms_seen:
                    arms_seen.append(ak)
        ps_map: Dict[str, Any] = {}
        pb_map: Dict[str, Any] = {}
        for ak in arms_seen:
            ss = [all_summaries[cid][ak] for cid in shard_ids if ak in all_summaries.get(cid, {})]
            bb = [all_buckets[cid][ak] for cid in shard_ids if ak in all_buckets.get(cid, {})]
            if ss:
                p_s, p_b = aggregate_shard_metrics(ss, bb)
                ps_map[ak] = p_s
                pb_map[ak] = p_b
        opt_hit = ps_map.get("opt", {}).get("hit_rate_pct")
        for ak, s in ps_map.items():
            s["opt_gap_pp"] = round(float(opt_hit) - float(s["hit_rate_pct"]), 2) if opt_hit is not None else None
        pooled_summaries[base_id] = ps_map
        pooled_buckets[base_id] = pb_map

    (out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "buckets.json").write_text(json.dumps(all_buckets, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "summary_pooled.json").write_text(json.dumps(pooled_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "buckets_pooled.json").write_text(json.dumps(pooled_buckets, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "cdf_samples.json").write_text(json.dumps(all_cdfs, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "overhead_summary.json").write_text(json.dumps(all_overheads, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "telemetry_summary.json").write_text(json.dumps(all_telemetries, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "git_sha": _get_git_sha(),
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "n_cells": len(cells_meta),
                "n_base_cells": len(by_base),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    if csv_rows:
        with (out_dir / "tables.csv").open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    md_lines = [f"# RealGPU Simulation Results ({out_dir.name})\n"]
    md_lines.append(f"- `git_sha`: `{_get_git_sha()}`\n")
    for base_id, s_map in pooled_summaries.items():
        md_lines.append(f"## {base_id}\n")
        n_sh = next(iter(s_map.values())).get("shard_stats", {}).get("n_shards", 1) if s_map else 1
        if n_sh > 1:
            md_lines.append(f"> Pooled across {n_sh} disjoint shards (latency/goodput reported as shard mean).\n")
        md_lines.append("| Arm | Hit% | CSR% | OPT Gap | TTFT P50 | TTFT P90 | TTFT P99 | Wait P90 | Recomp P90 | WCL% | Goodput@1s |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm_key, s in s_map.items():
            gap = f"{s['opt_gap_pp']:.2f}" if s.get("opt_gap_pp") is not None else "-"
            md_lines.append(
                f"| `{arm_key}` | {s['hit_rate_pct']:.2f}% | {s.get('compute_savings_ratio_pct', 0.0):.2f}% | {gap} | "
                f"{s['ttft_p50_ms']:.1f}ms | {s['ttft_p90_ms']:.1f}ms | {s['ttft_p99_ms']:.1f}ms | "
                f"{s['wait_p90_ms']:.1f}ms | {s['recomp_p90_ms']:.1f}ms | "
                f"{s['whole_chain_loss_pct']:.2f}% | {s['goodput_pct'].get('1000', 0.0):.2f}% |"
            )
        md_lines.append("")

    # Runtime overhead summary table
    has_ov = any(bool(v) for v in all_overheads.values())
    if has_ov:
        md_lines.append("## Runtime Overhead Summary\n")
        md_lines.append("| Cell | Arm | Evict P50/P99 (µs) | Insert P50/P99 (µs) | Match P50/P99 (µs) | Policy CPU / Prefill | Metadata / KV HBM |")
        md_lines.append("|---|---|---:|---:|---:|---:|---:|")
        for cell_id, ov_map in all_overheads.items():
            for arm_key, ov in ov_map.items():
                ops = ov.get("ops", ov)
                ev = ops.get("evict", {})
                ins = ops.get("insert", {})
                ma = ops.get("match_prefix", {})
                cpu_pct = ov.get("policy_cpu_pct_of_prefill", ov.get("pct_of_prefill_time", 0.0))
                mem_pct = ov.get("metadata_pct_of_kv_hbm", 0.0)
                md_lines.append(
                    f"| `{cell_id}` | `{arm_key}` | "
                    f"{ev.get('p50_us', 0.0):.1f}/{ev.get('p99_us', 0.0):.1f} | "
                    f"{ins.get('p50_us', 0.0):.1f}/{ins.get('p99_us', 0.0):.1f} | "
                    f"{ma.get('p50_us', 0.0):.1f}/{ma.get('p99_us', 0.0):.1f} | "
                    f"{cpu_pct:.3f}% | {mem_pct:.5f}% |"
                )
        md_lines.append("")
    (out_dir / "REPORT.md").write_text("\n".join(md_lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Real GPU x Real Model unified evaluation runner.")
    parser.add_argument(
        "--group",
        default="e1_main",
        choices=("e1_main", "e2_cap_sweep", "e3_rho_sweep", "e4_ablation", "e5_quad_rho"),
    )
    parser.add_argument("--profiles", default=",".join(DEFAULT_PROFILES))
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--mappings", default=",".join(DEFAULT_MAPPINGS))
    parser.add_argument("--arms", default=",".join(REALGPU_ARMS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-requests", type=int, default=-1)
    parser.add_argument("--opt-iters", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cap-override", type=int, default=0)
    parser.add_argument("--rho-mode", default="quad", choices=("linear", "quad"))
    parser.add_argument("--target-rho", type=float, default=0.65)
    parser.add_argument("--anchor-rho", type=float, default=0.65)
    parser.add_argument("--mods", default="0")
    parser.add_argument("--heter-mods", default="")
    parser.add_argument("--opt-datasets", default="heter_omni_mix")
    parser.add_argument("--mem-fractions", default="0.5,0.6,0.7,0.8,0.9")
    parser.add_argument("--rho-grid", default="0.40,0.55,0.65,0.80,0.90")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--trace-root", type=pathlib.Path, default=BENCH_DIR / "TaskData")
    parser.add_argument("--records-dir", type=pathlib.Path, default=None)
    parser.add_argument("--out-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()

    if args.records_dir is None:
        args.records_dir = pathlib.Path(f"/root/eval_data/realgpu_eval/{args.group}")
    if args.out_dir is None:
        args.out_dir = BENCH_DIR / "RealGPU_Results" / args.group

    jobs, cells_meta = _build_jobs(args)
    print(f"[run_realgpu] group={args.group} | cells={len(cells_meta)} | jobs={len(jobs)} | workers={args.workers}", flush=True)

    audits: Dict[str, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(_run_single_cell_arm, j): j for j in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            if res.get("audit") and res["cell_id"] not in audits:
                audits[res["cell_id"]] = res["audit"]
            tag = "CACHED" if res["elapsed_s"] == 0.0 else f"{res['elapsed_s']:.1f}s"
            print(f"[run_realgpu] DONE {res['cell_id']} | {res['arm_key']:20s} | hit={res['hit_rate_pct']:6.2f}% | {tag}", flush=True)

    _aggregate_outputs(cells_meta, audits, args.records_dir, args.out_dir)
    print(f"[run_realgpu] Aggregated outputs written to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
