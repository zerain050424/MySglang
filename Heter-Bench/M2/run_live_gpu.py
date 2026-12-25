#!/usr/bin/env python3
"""Real-GPU SGLang experiment runner & async trace replay client (A100/A800 BF16).

Reuses Heter-Bench/M2 analysis (analyze_m2.py) and plotting (plot_*.py) pipelines.
Features:
- Deterministic zero-collision vocab input_ids encoding (live_token_codec.py)
- Real time axis (time_scale=1.0 for main runs) with [0, window_s] sub-windows
- Server process grouping by (profile, mem_fraction_static, policy, config) with
  /flush_cache isolation between runs in the same group
- Full E1-E4 live matrix (106 runs) with anchor reuse from e1_main
- Seamless --resume support and --server-url mode (no spawning; great for tests)
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import pathlib
import random
import subprocess
import sys
import time
import urllib.request
import zlib
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_HERE = pathlib.Path(__file__).resolve()
REPO = _HERE.parents[2]
BENCH_DIR = REPO / "Heter-Bench"
for _p in (str(REPO), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyze_m2 import aggregate_shard_metrics, analyze_arm_records, extract_cdf_samples  # noqa: E402
from calibrate_gpu import DEFAULT_WINDOW_SPECS, compute_single_gpu_calibration  # noqa: E402
from hw_profiles import (  # noqa: E402
    DEFAULT_LIVE_A100_PROFILES,
    HW_PROFILES,
    HardwareModelProfile,
    ablation_variants,
    audit_table_dict,
    capacity_for_mem_fraction,
    load_calibrated_profiles,
)
from live_token_codec import expand_hash_ids_to_vocab, sanitize_token_ids_to_vocab  # noqa: E402

LIVE_ARMS: Tuple[str, ...] = ("lru", "tlru", "slru", "lfu", "heter_cache")
NON_FULL_ABLATION_ARMS: Tuple[str, ...] = (
    "wo_stage0_gate",
    "wo_ghost_split",
    "wo_stage2_pricing",
    "wo_survival_priv",
    "wo_depth_cost",
)
DATASET_REL_PATHS: Dict[str, str] = {
    "bailian": "m2/processed/bailian_ab_mix.jsonl",
    "heter_omni_mix": "m2/processed/heter_omni_mix.jsonl",
    "sharegpt": "SharedGPT-multi-turn/Qwen2.5-7B-Instruct/ShareGPT_cleaned_valid_deduplicated_session_data.jsonl",
    "stage2_microbench": "m2/processed/stage2_microbench_v3_rho65.jsonl",
}
DEFAULT_MAX_PROMPT_TOKENS = 32_752
DEFAULT_CHUNKED_PREFILL_SIZE = 8192
DEFAULT_PAGE_SIZE = 16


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


def _resolve_trace_path(trace_root: pathlib.Path, rel_path: str) -> pathlib.Path:
    p1 = trace_root / rel_path
    if p1.is_file():
        return p1
    p2 = BENCH_DIR / "TaskData" / rel_path
    if p2.is_file():
        return p2
    raise FileNotFoundError(f"Trace file not found: {p1} or {p2}")


def _parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_float_list(raw: str) -> List[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _policy_config_for_arm(arm: str, profile: HardwareModelProfile, explicit_cfg: Optional[dict] = None) -> Optional[dict]:
    if explicit_cfg is not None:
        return explicit_cfg
    if arm == "heter_cache":
        return {"regret_gate": {"l_cross_tokens": float(profile.attn_cross_tokens)}}
    if arm == "tlru":
        return {"threshold": 2048, "next_prompt_estimate": 256}
    return None


def _load_calibration_entry(
    calibration_path: Optional[pathlib.Path],
    profile: HardwareModelProfile,
    *,
    target_rho: float,
) -> Dict[str, Any]:
    if calibration_path is not None and calibration_path.is_file():
        payload = json.loads(calibration_path.read_text(encoding="utf-8"))
        profiles_map = payload.get("profiles", payload)
        if isinstance(profiles_map, dict) and isinstance(profiles_map.get(profile.profile_id), dict):
            return profiles_map[profile.profile_id]
    return compute_single_gpu_calibration(profile, trace_root=None, target_rho=target_rho)


def _build_live_jobs(
    args: argparse.Namespace,
    profiles_map: Dict[str, HardwareModelProfile],
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Build job list and cell metadata for e1_main, e2_cap_sweep, e3_rho_sweep, e4_ablation."""
    git_sha = _get_git_sha()
    target_rho = float(args.target_rho)
    anchor_rho = float(args.anchor_rho)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    warmup_s = float(args.warmup_s)
    max_new_tokens = int(args.max_new_tokens)

    window_map = dict(DEFAULT_WINDOW_SPECS)
    if args.window_s > 0:
        for k in list(window_map.keys()):
            window_map[k] = float(args.window_s)

    jobs: List[Dict[str, Any]] = []
    cells_meta: Dict[str, Dict[str, Any]] = {}

    def _add_cell(
        *,
        base_cell_id: str,
        profile_id: str,
        ds: str,
        mapping: str,
        mem_fraction: float,
        cap: int,
        rho: float,
        arm_list: List[Tuple[str, str, Optional[dict]]],
        mod: int = 0,
        multi_shard: bool = False,
        time_scale: float = 1.0,
        k_override: int = 0,
    ) -> None:
        cell_id = f"{base_cell_id}__m{mod}" if (multi_shard or mod != 0) else base_cell_id
        prof = profiles_map[profile_id]
        cal = _load_calibration_entry(args.calibration, prof, target_rho=anchor_rho)
        if k_override > 0:
            aff_k = int(k_override)
        else:
            aff_k = int(cal.get("affinity_k", {}).get(ds, 1))
        sg_lambda = float(cal.get("sharegpt_lambda", 0.5))
        if ds == "sharegpt" and rho != anchor_rho:
            sg_lambda = round(sg_lambda * (rho / max(1e-6, anchor_rho)), 4)

        win_s = float(window_map.get(ds, 600.0))
        cells_meta[cell_id] = {
            "cell_id": cell_id,
            "base_cell_id": base_cell_id,
            "mod": mod,
            "profile_id": profile_id,
            "dataset": ds,
            "mapping": mapping,
            "capacity": cap,
            "mem_fraction_static": round(float(mem_fraction), 4),
            "target_rho": rho,
            "anchor_rho": anchor_rho,
            "page_size": DEFAULT_PAGE_SIZE,
            "window_s": win_s,
            "warmup_s": warmup_s,
            "max_new_tokens": max_new_tokens,
            "affinity_k": aff_k,
            "time_scale": round(float(time_scale), 6),
            "sharegpt_lambda": sg_lambda,
            "prefill_tokens_per_s": prof.prefill_tokens_per_s,
            "attn_cross_tokens": prof.attn_cross_tokens,
            "decode_tokens_per_s": prof.decode_tokens_per_s,
            "arms": [ak for ak, _, _ in arm_list],
        }
        for arm_key, arm, explicit_cfg in arm_list:
            pc = _policy_config_for_arm(arm, prof, explicit_cfg)
            jobs.append(
                {
                    "group": args.group,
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
                    "mem_fraction_static": round(float(mem_fraction), 4),
                    "target_rho": rho,
                    "anchor_rho": anchor_rho,
                    "affinity_k": aff_k,
                    "time_scale": round(float(time_scale), 6),
                    "sharegpt_lambda": sg_lambda,
                    "window_s": win_s,
                    "warmup_s": warmup_s,
                    "max_new_tokens": max_new_tokens,
                    "max_prompt_tokens": int(args.max_prompt_tokens),
                    "max_requests": int(args.max_requests),
                    "seed": int(args.seed),
                    "git_sha": git_sha,
                    "trace_root": str(args.trace_root),
                    "records_dir": str(args.records_dir),
                }
            )

    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    heter_mods = _parse_int_list(args.heter_mods) if args.heter_mods.strip() else [0]
    mem_frac_override = float(getattr(args, "mem_fraction", 0.0) or 0.0)

    def _effective_mem_cap(prof: HardwareModelProfile) -> Tuple[float, int]:
        if mem_frac_override > 0.0:
            return mem_frac_override, capacity_for_mem_fraction(prof, mem_frac_override)
        return prof.mem_fraction_static, prof.capacity

    if args.group == "e1_main":
        for pid in profiles:
            prof = profiles_map[pid]
            eff_mf, eff_cap = _effective_mem_cap(prof)
            for ds in datasets:
                base_id = f"{pid}__{ds}__affinity"
                mods = heter_mods if ds == "heter_omni_mix" else [0]
                multi = len(mods) > 1
                for mod in mods:
                    _add_cell(
                        base_cell_id=base_id,
                        profile_id=pid,
                        ds=ds,
                        mapping="affinity",
                        mem_fraction=eff_mf,
                        cap=eff_cap,
                        rho=target_rho,
                        arm_list=[(a, a, None) for a in arms],
                        mod=mod,
                        multi_shard=multi,
                    )
    elif args.group == "e2_cap_sweep":
        fracs = _parse_float_list(args.mem_fractions)
        for pid in profiles:
            prof = profiles_map[pid]
            for ds in datasets:
                mods = heter_mods if ds == "heter_omni_mix" else [0]
                multi = len(mods) > 1
                for frac in fracs:
                    cap = capacity_for_mem_fraction(prof, frac)
                    base_id = f"{pid}__{ds}__f{frac:.2f}"
                    for mod in mods:
                        _add_cell(
                            base_cell_id=base_id,
                            profile_id=pid,
                            ds=ds,
                            mapping="affinity",
                            mem_fraction=frac,
                            cap=cap,
                            rho=target_rho,
                            arm_list=[(a, a, None) for a in arms],
                            mod=mod,
                            multi_shard=multi,
                        )
    elif args.group == "e3_rho_sweep":
        rhos = _parse_float_list(args.rho_grid)
        for pid in profiles:
            prof = profiles_map[pid]
            eff_mf, eff_cap = _effective_mem_cap(prof)
            for ds in datasets:
                mods = heter_mods if ds == "heter_omni_mix" else [0]
                multi = len(mods) > 1
                for rho in rhos:
                    alpha = round(anchor_rho / max(1e-6, rho), 4)
                    base_id = f"{pid}__{ds}__rho{rho:.2f}"
                    for mod in mods:
                        _add_cell(
                            base_cell_id=base_id,
                            profile_id=pid,
                            ds=ds,
                            mapping="fixed_k_rho",
                            mem_fraction=eff_mf,
                            cap=eff_cap,
                            rho=rho,
                            arm_list=[(a, a, None) for a in arms],
                            mod=mod,
                            multi_shard=multi,
                            time_scale=alpha,
                        )
    elif args.group == "e4_ablation":
        variants = [v.strip() for v in args.ablation_arms.split(",") if v.strip()]
        for pid in profiles:
            prof = profiles_map[pid]
            eff_mf, eff_cap = _effective_mem_cap(prof)
            all_vars = ablation_variants(prof.attn_cross_tokens)
            arm_list = [(v, "heter_cache", all_vars[v]) for v in variants]
            for ds in datasets:
                base_id = f"{pid}__{ds}__affinity__ablation"
                mods = heter_mods if ds == "heter_omni_mix" else [0]
                multi = len(mods) > 1
                for mod in mods:
                    _add_cell(
                        base_cell_id=base_id,
                        profile_id=pid,
                        ds=ds,
                        mapping="affinity",
                        mem_fraction=eff_mf,
                        cap=eff_cap,
                        rho=target_rho,
                        arm_list=arm_list,
                        mod=mod,
                        multi_shard=multi,
                    )
    else:
        raise ValueError(f"Unknown group: {args.group}")

    return jobs, cells_meta


def group_jobs_for_server(
    jobs: Sequence[Dict[str, Any]],
) -> List[Tuple[Tuple[str, float, str, str], List[Dict[str, Any]]]]:
    """Group jobs sharing identical SGLang server configuration to minimize restarts."""
    grouped: Dict[Tuple[str, float, str, str], List[Dict[str, Any]]] = {}
    for job in jobs:
        cfg_json = json.dumps(job["policy_config"], sort_keys=True) if job.get("policy_config") else ""
        key = (
            str(job["profile_id"]),
            round(float(job["mem_fraction_static"]), 4),
            str(job["arm"]),
            cfg_json,
        )
        grouped.setdefault(key, []).append(job)
    return list(grouped.items())


def _is_job_done(job: Dict[str, Any]) -> bool:
    cdir = pathlib.Path(job["records_dir"]) / job["cell_id"]
    return (cdir / f"{job['arm_key']}.done.json").is_file() and (
        cdir / f"{job['arm_key']}.records.jsonl"
    ).is_file()


def _load_open_loop_events(
    trace_path: pathlib.Path,
    *,
    window_s: float,
    affinity_k: int,
    mod: int,
    time_scale: float,
    max_requests: int = -1,
) -> List[Dict[str, Any]]:
    """Stream M2 JSONL within [0, window_s] and return time-sorted replay events."""
    events: List[Dict[str, Any]] = []
    turn_counts: Dict[str, int] = defaultdict(int)
    ts_scale = float(time_scale)
    k = max(1, int(affinity_k))
    m = int(mod) % k

    with trace_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            arr_t = float(row["timestamp_s"]) * ts_scale
            if arr_t > window_s:
                break
            sid = str(row["session_id"])
            if k > 1 and (zlib.crc32(sid.encode("utf-8")) % k) != m:
                continue
            turn_idx = turn_counts[sid]
            turn_counts[sid] = turn_idx + 1
            in_len = int(row["input_length"])
            blk_sz = int(row.get("block_size", DEFAULT_PAGE_SIZE))
            input_ids = expand_hash_ids_to_vocab(row["hash_ids"], in_len, blk_sz)
            events.append(
                {
                    "arrival_t": arr_t,
                    "session_id": sid,
                    "turn": turn_idx,
                    "task_name": str(row.get("source", "")),
                    "input_ids": input_ids,
                    "prompt_len": len(input_ids),
                    "out_len": int(row.get("output_length", 0)),
                }
            )
            if max_requests > 0 and len(events) >= max_requests:
                break

    events.sort(key=lambda e: (e["arrival_t"], e["session_id"], e["turn"]))
    return events


def _load_sharegpt_sessions(
    trace_path: pathlib.Path,
    *,
    seed: int = 42,
    max_sessions: int = 2000,
) -> List[Dict[str, Any]]:
    """Load ShareGPT sessions without importing torch/sim."""
    raw_sessions: List[Dict[str, Any]] = []
    with trace_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            sess = next(iter(payload.values()))
            raw_sessions.append(sess)
    random.Random(seed).shuffle(raw_sessions)
    if max_sessions > 0:
        raw_sessions = raw_sessions[:max_sessions]

    parsed: List[Dict[str, Any]] = []
    for sess in raw_sessions:
        sid = str(sess.get("id", ""))
        if not sid:
            continue
        n_turns = int(sess.get("num_turns") or sum(1 for k in sess if k.startswith("turn_")))
        turns: List[List[int]] = []
        ok = True
        for idx in range(1, n_turns + 1):
            trow = sess.get(f"turn_{idx}")
            if not isinstance(trow, dict):
                ok = False
                break
            ids = sanitize_token_ids_to_vocab(trow.get("input_ids") or [])
            turns.append(ids)
        if ok and turns:
            parsed.append({"session_id": sid, "turns": turns})
    return parsed


def _wait_health(base_url: str, timeout_s: float = 300.0, proc: Optional[subprocess.Popen] = None) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"{base_url.rstrip('/')}/health"
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server exited early with code {proc.returncode} before becoming healthy")
        try:
            with urllib.request.urlopen(url, timeout=5.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Server {base_url} not healthy after {timeout_s}s")


def _flush_cache(base_url: str) -> None:
    url = f"{base_url.rstrip('/')}/flush_cache"
    req = urllib.request.Request(url, data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        if resp.status != 200:
            raise RuntimeError(f"/flush_cache failed with HTTP {resp.status}")


async def _send_sse_generate(
    session,
    url: str,
    *,
    input_ids: List[int],
    max_new_tokens: int,
    run_t0: float,
    meta_event: Dict[str, Any],
) -> Dict[str, Any]:
    """Send streaming /generate request and record exact client + server timings."""
    arrival_t = time.monotonic() - run_t0
    payload = {
        "input_ids": input_ids,
        "sampling_params": {
            "max_new_tokens": int(max_new_tokens),
            "ignore_eos": True,
            "temperature": 0.0,
        },
        "stream": True,
    }
    first_token_t: Optional[float] = None
    last_meta: Dict[str, Any] = {}
    last_exc: Optional[Exception] = None

    for attempt in range(2):
        first_token_t = None
        last_meta = {}
        try:
            async with session.post(url, json=payload) as resp:
                resp.raise_for_status()
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if body == "[DONE]":
                        break
                    try:
                        chunk = json.loads(body)
                    except json.JSONDecodeError:
                        continue
                    meta = chunk.get("meta_info") or {}
                    if meta:
                        last_meta = meta
                    if first_token_t is None:
                        comp_toks = int(meta.get("completion_tokens", 0) or 0)
                        has_text = bool(chunk.get("text"))
                        has_out_ids = bool(chunk.get("output_ids"))
                        if comp_toks >= 1 or has_text or has_out_ids:
                            first_token_t = time.monotonic() - run_t0
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            if attempt == 0 and exc.__class__.__name__ == "ServerDisconnectedError":
                await asyncio.sleep(0.1)
                continue
            raise
    if last_exc is not None:
        raise last_exc

    end_t = time.monotonic() - run_t0
    if first_token_t is None:
        first_token_t = end_t

    prompt_len = int(last_meta.get("prompt_tokens", meta_event["prompt_len"]))
    hit = int(last_meta.get("cached_tokens", 0) or 0)
    req_rx_ts = last_meta.get("request_received_ts")
    disp_ts = last_meta.get("api_server_dispatch_finish_ts")
    if req_rx_ts is not None and disp_ts is not None:
        wait_s = max(0.0, float(disp_ts) - float(req_rx_ts))
    else:
        wait_s = 0.0
    dispatch_t = min(first_token_t, arrival_t + wait_s)
    srv_ttft = last_meta.get("first_token_latency")

    return {
        "t": round(end_t, 6),
        "arrival_t": round(arrival_t, 6),
        "dispatch_t": round(dispatch_t, 6),
        "first_token_t": round(first_token_t, 6),
        "server_ttft_ms": round(float(srv_ttft) * 1000.0, 2) if srv_ttft is not None else None,
        "session_id": meta_event["session_id"],
        "turn": int(meta_event["turn"]),
        "session_type": "live",
        "task_name": meta_event.get("task_name", ""),
        "prompt_len": prompt_len,
        "hit": hit,
        "need": max(0, prompt_len - hit),
        "out_len": int(max_new_tokens),
        "skipped": False,
    }


async def _replay_open_loop(
    base_url: str,
    events: Sequence[Dict[str, Any]],
    *,
    max_new_tokens: int,
    max_prompt_tokens: int,
) -> List[Dict[str, Any]]:
    import aiohttp

    url = f"{base_url.rstrip('/')}/generate"
    timeout = aiohttp.ClientTimeout(total=600)
    connector = aiohttp.TCPConnector(limit=0, force_close=True)
    records: List[Dict[str, Any]] = []
    tasks: List[asyncio.Task] = []

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        run_t0 = time.monotonic()
        for ev in events:
            delay = ev["arrival_t"] - (time.monotonic() - run_t0)
            if delay > 0:
                await asyncio.sleep(delay)
            if ev["prompt_len"] > max_prompt_tokens or ev["prompt_len"] <= 0:
                now_t = time.monotonic() - run_t0
                records.append(
                    {
                        "t": round(now_t, 6),
                        "arrival_t": round(now_t, 6),
                        "dispatch_t": round(now_t, 6),
                        "first_token_t": round(now_t, 6),
                        "session_id": ev["session_id"],
                        "turn": int(ev["turn"]),
                        "session_type": "live",
                        "task_name": ev.get("task_name", ""),
                        "prompt_len": ev["prompt_len"],
                        "hit": 0,
                        "need": ev["prompt_len"],
                        "out_len": int(max_new_tokens),
                        "skipped": True,
                    }
                )
                continue
            tasks.append(
                asyncio.create_task(
                    _send_sse_generate(
                        session,
                        url,
                        input_ids=ev["input_ids"],
                        max_new_tokens=max_new_tokens,
                        run_t0=run_t0,
                        meta_event=ev,
                    )
                )
            )
        if tasks:
            records.extend(await asyncio.gather(*tasks))

    records.sort(key=lambda r: (r["arrival_t"], r["session_id"], r["turn"]))
    return records


async def _replay_closed_loop_sharegpt(
    base_url: str,
    sessions: Sequence[Dict[str, Any]],
    *,
    lam: float,
    window_s: float,
    max_new_tokens: int,
    max_prompt_tokens: int,
    seed: int = 42,
    mu: float = 4.15,
    sigma: float = 0.971,
) -> List[Dict[str, Any]]:
    import aiohttp

    url = f"{base_url.rstrip('/')}/generate"
    rng = random.Random(seed)
    timeout = aiohttp.ClientTimeout(total=600)
    connector = aiohttp.TCPConnector(limit=0, force_close=True)
    records: List[Dict[str, Any]] = []
    sess_tasks: List[asyncio.Task] = []

    async def _run_session(session, sess: Dict[str, Any], run_t0: float, idx_rng_seed: int) -> None:
        local_rng = random.Random(idx_rng_seed)
        sid = sess["session_id"]
        for turn_idx, input_ids in enumerate(sess["turns"]):
            if (time.monotonic() - run_t0) > window_s:
                break
            plen = len(input_ids)
            if plen > max_prompt_tokens or plen <= 0:
                now_t = time.monotonic() - run_t0
                records.append(
                    {
                        "t": round(now_t, 6),
                        "arrival_t": round(now_t, 6),
                        "dispatch_t": round(now_t, 6),
                        "first_token_t": round(now_t, 6),
                        "session_id": sid,
                        "turn": turn_idx,
                        "session_type": "live",
                        "task_name": "sharegpt",
                        "prompt_len": plen,
                        "hit": 0,
                        "need": plen,
                        "out_len": int(max_new_tokens),
                        "skipped": True,
                    }
                )
                break
            rec = await _send_sse_generate(
                session,
                url,
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                run_t0=run_t0,
                meta_event={
                    "session_id": sid,
                    "turn": turn_idx,
                    "task_name": "sharegpt",
                    "prompt_len": plen,
                },
            )
            records.append(rec)
            if turn_idx + 1 < len(sess["turns"]):
                think_s = min(600.0, local_rng.lognormvariate(mu, sigma))
                if (time.monotonic() - run_t0) + think_s > window_s:
                    break
                await asyncio.sleep(think_s)

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        run_t0 = time.monotonic()
        t_cursor = 0.0
        idx = 0
        while t_cursor < window_s and idx < len(sessions):
            t_cursor += rng.expovariate(max(1e-6, lam))
            if t_cursor >= window_s:
                break
            delay = t_cursor - (time.monotonic() - run_t0)
            if delay > 0:
                await asyncio.sleep(delay)
            sess_tasks.append(
                asyncio.create_task(_run_session(session, sessions[idx], run_t0, seed + idx + 1))
            )
            idx += 1
        if sess_tasks:
            await asyncio.gather(*sess_tasks)

    records.sort(key=lambda r: (r["arrival_t"], r["session_id"], r["turn"]))
    return records


def _write_job_outputs(job: Dict[str, Any], records: Sequence[Dict[str, Any]], elapsed_s: float) -> None:
    cdir = pathlib.Path(job["records_dir"]) / job["cell_id"]
    cdir.mkdir(parents=True, exist_ok=True)
    rec_path = cdir / f"{job['arm_key']}.records.jsonl"
    tmp_path = rec_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as fp:
        for r in records:
            fp.write(json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n")
    tmp_path.replace(rec_path)

    done_path = cdir / f"{job['arm_key']}.done.json"
    done_payload = {
        "cell_id": job["cell_id"],
        "arm_key": job["arm_key"],
        "arm": job["arm"],
        "policy_config": job["policy_config"],
        "profile_id": job["profile_id"],
        "dataset": job["dataset"],
        "mapping": job["mapping"],
        "mem_fraction_static": job["mem_fraction_static"],
        "capacity": job["capacity"],
        "affinity_k": job["affinity_k"],
        "time_scale": job["time_scale"],
        "sharegpt_lambda": job["sharegpt_lambda"],
        "window_s": job["window_s"],
        "warmup_s": job["warmup_s"],
        "max_new_tokens": job["max_new_tokens"],
        "num_records": len(records),
        "elapsed_s": round(elapsed_s, 2),
        "git_sha": job["git_sha"],
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    done_tmp = done_path.with_suffix(".json.tmp")
    done_tmp.write_text(json.dumps(done_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    done_tmp.replace(done_path)


def _execute_job_on_server(job: Dict[str, Any], base_url: str) -> None:
    _flush_cache(base_url)
    trace_root = pathlib.Path(job["trace_root"])
    ds = job["dataset"]
    tpath = _resolve_trace_path(trace_root, DATASET_REL_PATHS[ds])
    t0 = time.monotonic()

    if ds == "sharegpt":
        sessions = _load_sharegpt_sessions(tpath, seed=int(job["seed"]) + 42)
        records = asyncio.run(
            _replay_closed_loop_sharegpt(
                base_url,
                sessions,
                lam=float(job["sharegpt_lambda"]),
                window_s=float(job["window_s"]),
                max_new_tokens=int(job["max_new_tokens"]),
                max_prompt_tokens=int(job["max_prompt_tokens"]),
                seed=int(job["seed"]) + 42,
            )
        )
    else:
        events = _load_open_loop_events(
            tpath,
            window_s=float(job["window_s"]),
            affinity_k=int(job["affinity_k"]),
            mod=int(job["mod"]),
            time_scale=float(job["time_scale"]),
            max_requests=int(job["max_requests"]),
        )
        records = asyncio.run(
            _replay_open_loop(
                base_url,
                events,
                max_new_tokens=int(job["max_new_tokens"]),
                max_prompt_tokens=int(job["max_prompt_tokens"]),
            )
        )

    elapsed_s = time.monotonic() - t0
    _write_job_outputs(job, records, elapsed_s)
    print(
        f"[live_gpu] DONE {job['cell_id']} / {job['arm_key']}: "
        f"{len(records)} reqs in {elapsed_s:.1f}s"
    )


def _launch_sglang_server(
    model_path: str,
    mem_fraction_static: float,
    arm: str,
    policy_config: Optional[dict],
    port: int,
    dtype: str = "bfloat16",
    log_path: Optional[pathlib.Path] = None,
) -> Tuple[subprocess.Popen, Optional[Any]]:
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--dtype",
        dtype,
        "--mem-fraction-static",
        str(mem_fraction_static),
        "--schedule-policy",
        "lpm",
        "--chunked-prefill-size",
        str(DEFAULT_CHUNKED_PREFILL_SIZE),
        "--page-size",
        str(DEFAULT_PAGE_SIZE),
        "--enable-metrics",
        "--radix-eviction-policy",
        arm,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if arm == "heter_cache":
        cmd.append("--enable-heter-cache")
    if policy_config:
        cmd.extend(["--radix-eviction-policy-config", json.dumps(policy_config)])
    print(f"[live_gpu] Launching server: {' '.join(cmd)}")
    log_fp = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fp = log_path.open("w", encoding="utf-8")
        print(f"[live_gpu] Server log -> {log_path}")
        proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT)
    else:
        proc = subprocess.Popen(cmd)
    return proc, log_fp


def _find_record_file(
    records_dir: pathlib.Path,
    anchor_e1_dir: Optional[pathlib.Path],
    group: str,
    cell_id: str,
    arm_key: str,
    meta: Dict[str, Any],
) -> Optional[pathlib.Path]:
    direct = records_dir / cell_id / f"{arm_key}.records.jsonl"
    if direct.is_file():
        return direct
    if anchor_e1_dir is None or not anchor_e1_dir.is_dir():
        return None

    pid = meta["profile_id"]
    ds = meta["dataset"]
    mod = int(meta.get("mod", 0))
    # Map anchor points back to e1_main cell naming.
    if group == "e4_ablation" and arm_key == "full":
        mf = float(meta["mem_fraction_static"])
        cands = [
            f"{pid}__{ds}__affinity__m{mod}",
            f"{pid}__{ds}__affinity",
            f"{pid}__{ds}__f{mf:.2f}__m{mod}",
            f"{pid}__{ds}__f{mf:.2f}",
        ]
        for cid in cands:
            p = anchor_e1_dir / cid / "heter_cache.records.jsonl"
            if p.is_file():
                return p
    elif group == "e2_cap_sweep" and abs(float(meta["mem_fraction_static"]) - 0.80) < 1e-3:
        cands = [f"{pid}__{ds}__affinity__m{mod}", f"{pid}__{ds}__affinity"]
        for cid in cands:
            p = anchor_e1_dir / cid / f"{arm_key}.records.jsonl"
            if p.is_file():
                return p
    elif group == "e3_rho_sweep" and abs(float(meta["target_rho"]) - float(meta["anchor_rho"])) < 1e-3:
        cands = [f"{pid}__{ds}__affinity__m{mod}", f"{pid}__{ds}__affinity"]
        for cid in cands:
            p = anchor_e1_dir / cid / f"{arm_key}.records.jsonl"
            if p.is_file():
                return p
    return None


def _aggregate_live_outputs(
    group: str,
    cells_meta: Dict[str, Dict[str, Any]],
    records_dir: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    warmup_s: float,
    anchor_e1_dir: Optional[pathlib.Path] = None,
    profiles_map: Optional[Dict[str, HardwareModelProfile]] = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    prof_dump = (
        {k: v.to_dict() for k, v in profiles_map.items()}
        if profiles_map is not None
        else audit_table_dict()
    )
    (out_dir / "hw_profiles.json").write_text(
        json.dumps(prof_dump, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    all_summaries: Dict[str, Any] = {}
    all_buckets: Dict[str, Any] = {}
    all_cdfs: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []

    for cell_id, meta in cells_meta.items():
        s_map: Dict[str, Any] = {}
        b_map: Dict[str, Any] = {}
        cdf_map: Dict[str, Any] = {}
        for arm_key in meta["arms"]:
            rec_path = _find_record_file(records_dir, anchor_e1_dir, group, cell_id, arm_key, meta)
            if rec_path is None:
                continue
            s, b = analyze_arm_records(
                rec_path,
                prefill_tokens_per_s=float(meta["prefill_tokens_per_s"]),
                attn_cross_tokens=meta["attn_cross_tokens"],
                warmup_s=warmup_s,
            )
            s_map[arm_key] = s
            b_map[arm_key] = b
            cdf_map[arm_key] = extract_cdf_samples(
                rec_path,
                prefill_tokens_per_s=float(meta["prefill_tokens_per_s"]),
                attn_cross_tokens=meta["attn_cross_tokens"],
                warmup_s=warmup_s,
            )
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
                    "mem_fraction_static": meta["mem_fraction_static"],
                    "target_rho": meta["target_rho"],
                    "warmup_s": warmup_s,
                    "arm": arm_key,
                    "hit_rate_pct": s["hit_rate_pct"],
                    "compute_savings_ratio_pct": s.get("compute_savings_ratio_pct", 0.0),
                    "ttft_p50_ms": s["ttft_p50_ms"],
                    "ttft_p90_ms": s["ttft_p90_ms"],
                    "ttft_p99_ms": s["ttft_p99_ms"],
                    "wait_p90_ms": s["wait_p90_ms"],
                    "recomp_p90_ms": s["recomp_p90_ms"],
                    "wcl_pct": s["whole_chain_loss_pct"],
                    "goodput_1000ms_pct": gp.get("1000", 0.0),
                }
            )
        all_summaries[cell_id] = s_map
        all_buckets[cell_id] = b_map
        all_cdfs[cell_id] = cdf_map

    # Pool multi-shard cells by base_cell_id
    by_base: Dict[str, List[str]] = defaultdict(list)
    for cell_id, meta in cells_meta.items():
        by_base[meta.get("base_cell_id", cell_id)].append(cell_id)

    pooled_summaries: Dict[str, Any] = {}
    pooled_buckets: Dict[str, Any] = {}
    for base_id, cids in by_base.items():
        arms_union: List[str] = []
        for cid in cids:
            for ak in all_summaries.get(cid, {}):
                if ak not in arms_union:
                    arms_union.append(ak)
        ps_map: Dict[str, Any] = {}
        pb_map: Dict[str, Any] = {}
        for ak in arms_union:
            ss = [all_summaries[cid][ak] for cid in cids if ak in all_summaries.get(cid, {})]
            bs = [all_buckets[cid][ak] for cid in cids if ak in all_buckets.get(cid, {})]
            if ss:
                ps, pb = aggregate_shard_metrics(ss, bs)
                ps_map[ak] = ps
                pb_map[ak] = pb
        if ps_map:
            pooled_summaries[base_id] = ps_map
            pooled_buckets[base_id] = pb_map

    (out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "buckets.json").write_text(json.dumps(all_buckets, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "summary_pooled.json").write_text(
        json.dumps(pooled_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "buckets_pooled.json").write_text(
        json.dumps(pooled_buckets, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "cdf_samples.json").write_text(json.dumps(all_cdfs, indent=2, ensure_ascii=False), encoding="utf-8")

    if csv_rows:
        with (out_dir / "tables.csv").open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    run_meta = {
        "group": group,
        "git_sha": _get_git_sha(),
        "warmup_s": warmup_s,
        "records_dir": str(records_dir),
        "anchor_e1_dir": str(anchor_e1_dir) if anchor_e1_dir else None,
        "cells": list(cells_meta.keys()),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [f"# Live GPU Evaluation Report — `{group}`\n", f"- `warmup_s={warmup_s}`, `git_sha={run_meta['git_sha']}`\n"]
    for base_id, s_map in pooled_summaries.items():
        lines.append(f"## `{base_id}`\n")
        lines.append("| Arm | Hit% | CSR% | TTFT P50 (ms) | TTFT P90 (ms) | TTFT P99 (ms) | WCL% | Reqs |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for ak, s in s_map.items():
            lines.append(
                f"| `{ak}` | {s['hit_rate_pct']:.2f}% | {s.get('compute_savings_ratio_pct', 0.0):.2f}% | "
                f"{s['ttft_p50_ms']:.1f} | {s['ttft_p90_ms']:.1f} | {s['ttft_p99_ms']:.1f} | "
                f"{s['whole_chain_loss_pct']:.2f}% | {s['served_requests']} |"
            )
        lines.append("")
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live SGLang real-GPU experiment runner.")
    parser.add_argument(
        "--group",
        required=True,
        choices=("e1_main", "e2_cap_sweep", "e3_rho_sweep", "e4_ablation"),
    )
    parser.add_argument("--profiles", default=",".join(DEFAULT_LIVE_A100_PROFILES))
    parser.add_argument("--datasets", default="sharegpt,bailian,heter_omni_mix")
    parser.add_argument("--arms", default=",".join(LIVE_ARMS))
    parser.add_argument("--ablation-arms", default=",".join(NON_FULL_ABLATION_ARMS))
    parser.add_argument("--heter-mods", default="0,1,2")
    parser.add_argument("--mem-fraction", type=float, default=0.0, help="Override mem_fraction_static for e1_main/e3_rho_sweep/e4_ablation when > 0.")
    parser.add_argument("--mem-fractions", default="0.5,0.6,0.7,0.9")
    parser.add_argument("--rho-grid", default="0.40,0.55,0.80,0.90")
    parser.add_argument("--target-rho", type=float, default=0.65)
    parser.add_argument("--anchor-rho", type=float, default=0.65)
    parser.add_argument("--warmup-s", type=float, default=180.0)
    parser.add_argument("--window-s", type=float, default=0.0, help="Override dataset default window_s if > 0.")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--max-prompt-tokens", type=int, default=DEFAULT_MAX_PROMPT_TOKENS)
    parser.add_argument("--max-requests", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--calibration", type=pathlib.Path, default=None)
    parser.add_argument("--trace-root", type=pathlib.Path, default=BENCH_DIR / "TaskData")
    parser.add_argument("--records-dir", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--anchor-e1-dir", type=pathlib.Path, default=None)
    parser.add_argument("--server-url", default="", help="Use an already-running server URL (skip launch).")
    parser.add_argument("--model-7b", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--model-14b", default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    profiles_map = load_calibrated_profiles(args.calibration)
    jobs, cells_meta = _build_live_jobs(args, profiles_map)
    pending = [j for j in jobs if not (args.resume and _is_job_done(j))]
    groups = group_jobs_for_server(pending)

    print(
        f"[live_gpu] group={args.group} total_jobs={len(jobs)} "
        f"pending={len(pending)} server_groups={len(groups)}"
    )
    if args.dry_run:
        for key, gjobs in groups:
            print(f"  SERVER {key}: {len(gjobs)} job(s)")
        return

    model_paths = {
        "a100_qwen25_7b_bf16": args.model_7b,
        "a100_qwen25_14b_bf16": args.model_14b,
    }

    if args.server_url:
        _wait_health(args.server_url, timeout_s=60.0)
        for job in pending:
            _execute_job_on_server(job, args.server_url)
    else:
        for (pid, mem_frac, arm, cfg_json), gjobs in groups:
            if pid not in model_paths:
                raise ValueError(f"No model path configured for profile {pid}")
            pc = json.loads(cfg_json) if cfg_json else None
            log_path = args.records_dir / f"server_{pid}_f{mem_frac:.2f}_{arm}.log"
            proc, log_fp = _launch_sglang_server(
                model_paths[pid],
                mem_frac,
                arm,
                pc,
                args.port,
                dtype=args.dtype,
                log_path=log_path,
            )
            base_url = f"http://127.0.0.1:{args.port}"
            try:
                _wait_health(base_url, timeout_s=300.0, proc=proc)
                for job in gjobs:
                    _execute_job_on_server(job, base_url)
            except Exception:
                if log_path.is_file():
                    tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
                    print(f"[live_gpu] === Last 40 lines of {log_path} ===")
                    print("\n".join(tail))
                raise
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                if log_fp is not None:
                    log_fp.close()

    anchor_dir = args.anchor_e1_dir
    if anchor_dir is None:
        cand = args.records_dir.parent / "e1_main"
        if cand.is_dir():
            anchor_dir = cand

    # Include anchor cells from e1_main during aggregation (no duplicate GPU runs).
    agg_cells_meta = dict(cells_meta)
    if anchor_dir is not None and anchor_dir.is_dir():
        profiles_present = sorted({m["profile_id"] for m in cells_meta.values()})
        for pid in profiles_present:
            prof = profiles_map[pid]
            if args.group == "e2_cap_sweep":
                for ds in sorted({m["dataset"] for m in cells_meta.values() if m["profile_id"] == pid}):
                    mods = sorted({int(m["mod"]) for m in cells_meta.values() if m["profile_id"] == pid and m["dataset"] == ds})
                    base_id = f"{pid}__{ds}__f0.80"
                    if any(m.get("base_cell_id") == base_id for m in agg_cells_meta.values()):
                        continue
                    arms_anchor = list(next(m["arms"] for m in cells_meta.values() if m["profile_id"] == pid and m["dataset"] == ds))
                    for mod in mods:
                        cid = f"{base_id}__m{mod}" if len(mods) > 1 or mod != 0 else base_id
                        agg_cells_meta[cid] = {
                            "cell_id": cid,
                            "base_cell_id": base_id,
                            "mod": mod,
                            "profile_id": pid,
                            "dataset": ds,
                            "mapping": "affinity",
                            "capacity": prof.capacity,
                            "mem_fraction_static": 0.80,
                            "target_rho": 0.65,
                            "anchor_rho": 0.65,
                            "prefill_tokens_per_s": prof.prefill_tokens_per_s,
                            "attn_cross_tokens": prof.attn_cross_tokens,
                            "arms": arms_anchor,
                        }
            elif args.group == "e3_rho_sweep":
                for ds in sorted({m["dataset"] for m in cells_meta.values() if m["profile_id"] == pid}):
                    mods = sorted({int(m["mod"]) for m in cells_meta.values() if m["profile_id"] == pid and m["dataset"] == ds})
                    anchor_rho_val = float(next(m["anchor_rho"] for m in cells_meta.values() if m["profile_id"] == pid and m["dataset"] == ds))
                    base_id = f"{pid}__{ds}__rho{anchor_rho_val:.2f}"
                    if any(m.get("base_cell_id") == base_id for m in agg_cells_meta.values()):
                        continue
                    arms_anchor = list(next(m["arms"] for m in cells_meta.values() if m["profile_id"] == pid and m["dataset"] == ds))
                    for mod in mods:
                        cid = f"{base_id}__m{mod}" if len(mods) > 1 or mod != 0 else base_id
                        agg_cells_meta[cid] = {
                            "cell_id": cid,
                            "base_cell_id": base_id,
                            "mod": mod,
                            "profile_id": pid,
                            "dataset": ds,
                            "mapping": "fixed_k_rho",
                            "capacity": prof.capacity,
                            "mem_fraction_static": prof.mem_fraction_static,
                            "target_rho": anchor_rho_val,
                            "anchor_rho": anchor_rho_val,
                            "prefill_tokens_per_s": prof.prefill_tokens_per_s,
                            "attn_cross_tokens": prof.attn_cross_tokens,
                            "arms": arms_anchor,
                        }
            elif args.group == "e4_ablation":
                for cid, meta in list(agg_cells_meta.items()):
                    if meta["profile_id"] == pid and "full" not in meta["arms"]:
                        agg_cells_meta[cid] = {**meta, "arms": ["full", *meta["arms"]]}

    _aggregate_live_outputs(
        args.group,
        agg_cells_meta,
        args.records_dir,
        args.out_dir,
        warmup_s=float(args.warmup_s),
        anchor_e1_dir=anchor_dir,
        profiles_map=profiles_map,
    )
    print(f"[live_gpu] Aggregated outputs -> {args.out_dir}")


if __name__ == "__main__":
    main()
