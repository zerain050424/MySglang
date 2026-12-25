"""Standalone CPU simulator runner for the A100-7B Stage-2 pricing ablation.

Uses the native `ablation_variants(LC)["wo_stage2_pricing"]` switch
(`RegretGateParams.use_priced_fallback=False`) — no runtime monkey-patching.

Runs `v3_rho65_c174k` (`cap=174,304`, `f=0.30`, `win_s=600`, `warmup_s=120`, `out=16`)
across all 7 arms (`lru`, `wo_stage0_gate`, `wo_ghost_split`, `wo_stage2_pricing`,
`wo_survival_priv`, `wo_depth_cost`, `full`), and optionally includes `hm_K8_c75k`
via `--include-hm-k8-c75k`.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

_ABLATION_DIR = pathlib.Path(__file__).resolve().parent
_BENCH_DIR = _ABLATION_DIR.parent
_REPO = _BENCH_DIR.parent
for _p in (str(_REPO), str(_REPO / "python"), str(_BENCH_DIR / "M2"), str(_ABLATION_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_stage2_microbench import build_sessions  # noqa: E402
from hw_profiles import ablation_variants  # noqa: E402

# Calibrated A100-SXM4-80GB Qwen2.5-7B-Instruct (BF16) physical parameters.
V0 = 18_467.58
LC = 24_472.9
PREFILL_BASE_S = 0.015734
DECODE_TOK_PER_S = 100.0
OUT_LEN = 16
PAGE_SIZE = 16

ARMS: Tuple[str, ...] = (
    "lru",
    "wo_stage0_gate",
    "wo_ghost_split",
    "wo_stage2_pricing",
    "wo_survival_priv",
    "wo_depth_cost",
    "full",
)


def _pct(arr: List[float], q: float) -> float:
    if not arr:
        return 0.0
    s = sorted(arr)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return round(s[idx], 2)


def _eval_and_dump(res: Any, t_warm: float, out_path: pathlib.Path, priced_picks: int) -> Dict[str, Any]:
    pt = ht = fup = f0 = 0
    tot_c = sav_c = 0.0
    ttfts: List[float] = []
    waits: List[float] = []
    recomps: List[float] = []
    d_pt = d_ht = d_fup = d_f0 = 0
    d_ttfts: List[float] = []
    len8k_ttfts: List[float] = []

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fp:
        for r in res.records:
            disp_t = res.dispatched.get((r.session_id, r.turn))
            fp.write(
                json.dumps(
                    {
                        "t": r.t,
                        "arrival_t": r.arrival_t,
                        "dispatch_t": disp_t,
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
            if r.skipped or float(r.arrival_t) < t_warm:
                continue
            pl = int(r.prompt_len)
            h = int(r.hit)
            pt += pl
            ht += h
            c_tot = pl * (1.0 + 0.5 * pl / LC)
            c_rec = (pl - h) * (1.0 + 0.5 * (pl + h) / LC)
            tot_c += c_tot
            sav_c += c_tot - c_rec
            if r.turn > 0:
                fup += 1
                if h == 0:
                    f0 += 1
            ttft_ms = None
            if r.first_token_t is not None:
                ttft_ms = (float(r.first_token_t) - float(r.arrival_t)) * 1000.0
                ttfts.append(ttft_ms)
                if disp_t is not None:
                    waits.append(max(0.0, (float(disp_t) - float(r.arrival_t)) * 1000.0))
                    recomps.append(max(0.0, (float(r.first_token_t) - float(disp_t)) * 1000.0))
                if pl >= 8192:
                    len8k_ttfts.append(ttft_ms)
            if pl >= 8192 and (r.turn >= 2 or r.task_name == "deep_agent"):
                d_pt += pl
                d_ht += h
                if r.turn > 0:
                    d_fup += 1
                    if h == 0:
                        d_f0 += 1
                if ttft_ms is not None:
                    d_ttfts.append(ttft_ms)

    return {
        "served_requests": len(ttfts),
        "prompt_tokens": pt,
        "hit_tokens": ht,
        "hit_rate_pct": round(100.0 * ht / max(1, pt), 4),
        "csr_pct": round(100.0 * sav_c / max(1e-9, tot_c), 4),
        "ttft_p50_ms": _pct(ttfts, 0.50),
        "ttft_p90_ms": _pct(ttfts, 0.90),
        "ttft_p99_ms": _pct(ttfts, 0.99),
        "wait_p90_ms": _pct(waits, 0.90),
        "recomp_p90_ms": _pct(recomps, 0.90),
        "followup_requests": fup,
        "followup_zero_hit": f0,
        "wcl_pct": round(100.0 * f0 / max(1, fup), 2),
        "len8k_p90_ms": _pct(len8k_ttfts, 0.90),
        "deep_n": len(d_ttfts),
        "deep_hit_pct": round(100.0 * d_ht / max(1, d_pt), 2),
        "deep_p50_ms": _pct(d_ttfts, 0.50),
        "deep_p90_ms": _pct(d_ttfts, 0.90),
        "deep_p99_ms": _pct(d_ttfts, 0.99),
        "deep_followup_requests": d_fup,
        "deep_followup_zero_hit": d_f0,
        "deep_wcl_pct": round(100.0 * d_f0 / max(1, d_fup), 2),
        "priced_picks": int(priced_picks),
    }


def _load_hm_k8(trace_path: pathlib.Path) -> Tuple[List[Any], float]:
    from sim.workload.m2_trace import load_m2_sessions
    from sim.workload.session_data import Session, Turn

    sessions = load_m2_sessions(
        str(trace_path),
        max_requests=-1,
        use_source_as_task=True,
        session_downsample_k=8,
        session_downsample_mod=0,
    )
    t0 = min((float(t.t) for s in sessions for t in s.turns), default=0.0)
    trimmed = []
    for s in sessions:
        ts = [
            Turn(t=float(t.t), prompt=t.prompt, out=OUT_LEN)
            for t in s.turns
            if (float(t.t) - t0) <= 600.0 and len(t.prompt) <= 32752
        ]
        if ts:
            trimmed.append(Session(session_id=s.session_id, turns=ts, task_name=getattr(s, "task_name", "")))
    return trimmed, t0 + 180.0


def _run_job(job: Tuple[str, str, str, str, int]) -> Tuple[str, str, Dict[str, Any]]:
    logging.disable(logging.CRITICAL)
    track, arm, out_dir_str, trace_path_str, seed = job

    from sim.core.config import SimConfig
    from sim.drivers.engine import EngineConfig
    from sim.simulator import Simulator
    from sim.workload.service import ServiceModel

    if track == "hm_K8_c75k":
        sessions, t_warm = _load_hm_k8(pathlib.Path(trace_path_str))
        cap = 75_000
    else:
        sessions, _ = build_sessions(seed=seed, win_s=600.0, block_size=PAGE_SIZE, out_len=OUT_LEN)
        t_warm = 120.0
        cap = 174_304

    av = ablation_variants(LC)
    pol = "lru" if arm == "lru" else "heter_cache"
    pcfg = None if pol == "lru" else av[arm]

    svc = ServiceModel(
        prefill_base_s=PREFILL_BASE_S,
        prefill_tokens_per_s=V0,
        decode_tokens_per_s=DECODE_TOK_PER_S,
        attn_cross_tokens=LC,
    )
    eng = EngineConfig(schedule_policy="lpm", max_prefill_tokens=16_384, chunked_prefill_size=8192)
    cfg = SimConfig(
        capacity=cap,
        page_size=PAGE_SIZE,
        eviction_policy=pol,
        ageing_mode="session_life",
        session_ttl_k=4.0,
        session_ttl_min_s=180.0,
        session_ttl_max_s=1800.0,
        session_ttl_min_gaps=3,
        policy_config=pcfg,
        seed=0,
        verify=False,
        oversize="skip",
    )
    sim = Simulator(cfg)
    res = sim.run_engine_open_loop(sessions, scheduler=eng, service=svc)
    priced_picks = 0
    if pol == "heter_cache":
        pf = getattr(sim.lifecycle.cache.eviction_strategy, "priced_fallback", None)
        if pf is not None:
            priced_picks = int(getattr(pf, "picks", 0))
    out_path = pathlib.Path(out_dir_str) / track / f"{arm}.records.jsonl"
    metrics = _eval_and_dump(res, t_warm, out_path, priced_picks)
    return track, arm, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run A100-7B Stage-2 pricing ablation in the CPU simulator.")
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=_ABLATION_DIR / "results" / "part_b_stage2_microbench_sim",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--include-hm-k8-c75k", action="store_true")
    parser.add_argument(
        "--hm-trace",
        type=pathlib.Path,
        default=pathlib.Path("/root/eval_data/traces/m2/processed/heter_omni_mix.jsonl"),
    )
    args = parser.parse_args()

    tracks = ["v3_rho65_c174k"]
    if args.include_hm_k8_c75k:
        tracks.append("hm_K8_c75k")

    jobs = [(tr, a, str(args.out_dir), str(args.hm_trace), int(args.seed)) for tr in tracks for a in ARMS]
    summary: Dict[str, Any] = {
        "meta": {
            "hw": "a100_qwen25_7b_bf16",
            "v0": V0,
            "l_cross": LC,
            "prefill_base_s": PREFILL_BASE_S,
            "decode_tokens_per_s": DECODE_TOK_PER_S,
            "out": OUT_LEN,
            "seed": int(args.seed),
        }
    }
    for tr in tracks:
        summary[tr] = {}

    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(jobs)))) as ex:
        for track, arm, metrics in ex.map(_run_job, jobs):
            summary[track][arm] = metrics

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for tr in tracks:
        print(f"\n=== {tr} ===")
        print(
            f"{'Arm':18s} | {'Hit%':>6s} {'CSR%':>6s} | {'P50':>6s} {'P90':>7s} {'P99':>7s} {'Wait90':>7s} | "
            f"{'DeepP90':>7s} {'DeepP99':>7s} {'DeepWCL':>7s} | {'WCL%':>6s} | {'Picks':>6s}"
        )
        for a in ARMS:
            m = summary[tr][a]
            print(
                f"{a:18s} | {m['hit_rate_pct']:5.2f}% {m['csr_pct']:5.2f}% | "
                f"{m['ttft_p50_ms']:6.1f} {m['ttft_p90_ms']:7.1f} {m['ttft_p99_ms']:7.1f} {m['wait_p90_ms']:7.1f} | "
                f"{m['deep_p90_ms']:7.1f} {m['deep_p99_ms']:7.1f} {m['deep_wcl_pct']:6.2f}% | "
                f"{m['wcl_pct']:5.2f}% | {m['priced_picks']:6d}"
            )


if __name__ == "__main__":
    main()
