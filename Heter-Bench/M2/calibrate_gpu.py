#!/usr/bin/env python3
"""3-minute live-GPU roofline calibrator for A100/A800 single-GPU experiments.

Measures actual SGLang prefill throughput (v0, L_cross, prefill_base_s) and
true KV pool capacity (max_total_num_tokens) on the target GPU, then derives
exact single-GPU affinity K (Bailian, Heter-Mix) and ShareGPT lambda so that
effective quadratic prefill utilization hits target_rho (default 0.65).

Offline math helpers are importable without torch/GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

_HERE = pathlib.Path(__file__).resolve()
REPO = _HERE.parents[2]
BENCH_DIR = REPO / "Heter-Bench"
for _p in (str(REPO), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hw_profiles import HW_PROFILES, HardwareModelProfile  # noqa: E402
from live_token_codec import SAFE_TOKEN_START, VOCAB_SPAN  # noqa: E402

DEFAULT_WINDOW_SPECS: Dict[str, float] = {
    "sharegpt": 600.0,
    "bailian": 900.0,
    "heter_omni_mix": 600.0,
}

DEFAULT_PROBE_LENGTHS: Tuple[int, ...] = (512, 2048, 4096, 8192, 16384, 30720)

DATASET_REL_PATHS: Dict[str, str] = {
    "bailian": "m2/processed/bailian_ab_mix.jsonl",
    "heter_omni_mix": "m2/processed/heter_omni_mix.jsonl",
}


def fit_quadratic_roofline(
    lengths: Sequence[int],
    latencies_s: Sequence[float],
    *,
    fallback_l_cross: float = 16_384.0,
    min_l_cross: float = 2_048.0,
    max_l_cross: float = 131_072.0,
) -> Dict[str, float]:
    """Fit t(L) = c0 + c1*L + c2*L^2 and return (prefill_base_s, v0, l_cross).

    Uses scaled feature x = L / 10000 for numerical stability. Falls back to
    a 2-parameter linear fit with ``fallback_l_cross`` when c2 <= 0.
    """
    import numpy as np

    if len(lengths) != len(latencies_s) or len(lengths) < 3:
        raise ValueError("Need at least 3 matched (length, latency) points to fit roofline")

    scale = 10_000.0
    xs = np.array([float(L) / scale for L in lengths], dtype=np.float64)
    ys = np.array([float(t) for t in latencies_s], dtype=np.float64)

    A = np.column_stack([np.ones_like(xs), xs, xs * xs])
    coeffs, _, _, _ = np.linalg.lstsq(A, ys, rcond=None)
    a0, a1, a2 = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])

    c0 = max(0.0, a0)
    c1 = a1 / scale
    c2 = a2 / (scale * scale)

    if c1 <= 0.0 or c2 <= 0.0:
        A_lin = np.column_stack([np.ones_like(xs), xs])
        lin_coeffs, _, _, _ = np.linalg.lstsq(A_lin, ys, rcond=None)
        c0 = max(0.0, float(lin_coeffs[0]))
        c1_lin = max(1e-9, float(lin_coeffs[1]) / scale)
        v0 = 1.0 / c1_lin
        l_cross = float(fallback_l_cross)
        fit_mode = "linear_fallback"
        preds = c0 + c1_lin * (xs * scale)
    else:
        v0 = 1.0 / c1
        l_cross_raw = c1 / (2.0 * c2)
        l_cross = max(min_l_cross, min(max_l_cross, l_cross_raw))
        fit_mode = "quadratic"
        preds = a0 + a1 * xs + a2 * (xs * xs)

    ss_res = float(np.sum((ys - preds) ** 2))
    ss_tot = float(np.sum((ys - float(np.mean(ys))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 1.0

    return {
        "prefill_base_s": round(c0, 6),
        "prefill_tokens_per_s": round(v0, 2),
        "attn_cross_tokens": round(l_cross, 1),
        "fit_mode": fit_mode,
        "r2": round(r2, 6),
    }


def _resolve_trace_path(trace_root: pathlib.Path, rel_path: str) -> pathlib.Path:
    p1 = trace_root / rel_path
    if p1.is_file():
        return p1
    p2 = BENCH_DIR / "TaskData" / rel_path
    if p2.is_file():
        return p2
    raise FileNotFoundError(f"Trace file not found: {p1} or {p2}")


def _compute_window_quad_rate(
    trace_path: pathlib.Path,
    *,
    window_s: float,
    l_cross_tokens: float,
) -> Tuple[float, float, int]:
    """Return (raw_quad_tok_per_s, raw_lin_tok_per_s, num_reqs) in [0, window_s]."""
    lin_tok = 0.0
    quad_tok = 0.0
    n_reqs = 0
    lc = float(l_cross_tokens)
    with trace_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            t = float(row["timestamp_s"])
            if t > window_s:
                break
            L = float(row["input_length"])
            lin_tok += L
            quad_tok += L * (1.0 + 0.5 * L / lc)
            n_reqs += 1
    span = max(1e-6, float(window_s))
    return quad_tok / span, lin_tok / span, n_reqs


def compute_single_gpu_calibration(
    profile: HardwareModelProfile,
    *,
    trace_root: Optional[pathlib.Path] = None,
    target_rho: float = 0.65,
    window_specs: Optional[Dict[str, float]] = None,
    measured_prefill_tokens_per_s: Optional[float] = None,
    measured_l_cross_tokens: Optional[float] = None,
    measured_capacity: Optional[int] = None,
    measured_prefill_base_s: Optional[float] = None,
    raw_quad_rates_override: Optional[Dict[str, float]] = None,
    sharegpt_t_res_s: float = 60.0,
) -> Dict[str, Any]:
    """Derive exact single-GPU affinity K and ShareGPT lambda from roofline params."""
    windows = dict(DEFAULT_WINDOW_SPECS)
    if window_specs:
        windows.update(window_specs)

    v0 = float(measured_prefill_tokens_per_s or profile.prefill_tokens_per_s)
    l_cross = float(measured_l_cross_tokens or profile.attn_cross_tokens)
    cap = int(measured_capacity if measured_capacity is not None else profile.capacity)
    base_s = float(measured_prefill_base_s if measured_prefill_base_s is not None else profile.prefill_base_s)

    desired_rate = max(1.0, float(target_rho) * v0)
    dataset_k: Dict[str, int] = {}
    dataset_stats: Dict[str, Dict[str, Any]] = {}

    for ds_name, rel_path in DATASET_REL_PATHS.items():
        win_s = float(windows.get(ds_name, 600.0))
        if raw_quad_rates_override and ds_name in raw_quad_rates_override:
            q_rate = float(raw_quad_rates_override[ds_name])
            l_rate = q_rate
            n_reqs = -1
        elif trace_root is not None:
            tpath = _resolve_trace_path(trace_root, rel_path)
            q_rate, l_rate, n_reqs = _compute_window_quad_rate(
                tpath, window_s=win_s, l_cross_tokens=l_cross
            )
        else:
            continue
        k = max(1, int(math.ceil(q_rate / desired_rate)))
        est_rho = (q_rate / k) / v0
        dataset_k[ds_name] = k
        dataset_stats[ds_name] = {
            "window_s": win_s,
            "raw_requests_in_window": n_reqs,
            "raw_lin_tok_per_s": round(l_rate, 2),
            "raw_quad_tok_per_s": round(q_rate, 2),
            "affinity_k": k,
            "estimated_rho_eff": round(est_rho, 4),
        }

    # Little's Law ShareGPT lambda scaled from reference H100-14B (v0=37453, lambda=2.13, T_res=60s)
    # Using mean effective prefill cost proportionality so single-GPU rho matches target_rho.
    ref_v0 = 37_453.0
    ref_lambda = 2.13
    ref_rho = 0.65
    sharegpt_lambda = round(ref_lambda * (v0 / ref_v0) * (float(target_rho) / ref_rho), 4)
    sharegpt_lambda = max(0.05, sharegpt_lambda)

    return {
        "profile_id": profile.profile_id,
        "capacity": cap,
        "prefill_tokens_per_s": round(v0, 2),
        "attn_cross_tokens": round(l_cross, 1),
        "prefill_base_s": round(base_s, 6),
        "decode_tokens_per_s": profile.decode_tokens_per_s,
        "target_rho": float(target_rho),
        "window_specs": windows,
        "affinity_k": dataset_k,
        "dataset_stats": dataset_stats,
        "sharegpt_lambda": sharegpt_lambda,
        "sharegpt_t_res_s": float(sharegpt_t_res_s),
    }


def _http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout_s: float = 120.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else ""
        raise RuntimeError(f"HTTP {exc.code} {exc.reason} from {url}: {body[:500]}") from exc


def _wait_health(base_url: str, timeout_s: float = 300.0) -> None:
    deadline = time.monotonic() + timeout_s
    health_url = f"{base_url.rstrip('/')}/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=5.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"SGLang server at {base_url} did not become healthy within {timeout_s}s")


def _probe_server_info(base_url: str) -> Tuple[Optional[int], Optional[int]]:
    """Return (max_total_num_tokens, context_len) probed from the running SGLang server."""
    cap: Optional[int] = None
    ctx_len: Optional[int] = None
    for endpoint in ("/get_server_info", "/server_info"):
        try:
            info = _http_json(f"{base_url.rstrip('/')}{endpoint}", timeout_s=15.0)
            if cap is None:
                for key in ("max_total_num_tokens", "kv_cache_tokens"):
                    if key in info and info[key] is not None:
                        cap = int(info[key])
                        break
            if ctx_len is None and info.get("context_length") is not None:
                ctx_len = int(info["context_length"])
            if ctx_len is None and info.get("context_len") is not None:
                ctx_len = int(info["context_len"])
            internal = info.get("internal_states")
            if isinstance(internal, list) and internal and isinstance(internal[0], dict):
                st = internal[0]
                if cap is None and st.get("max_total_num_tokens") is not None:
                    cap = int(st["max_total_num_tokens"])
                if ctx_len is None and st.get("context_len") is not None:
                    ctx_len = int(st["context_len"])
            if cap is not None and ctx_len is not None:
                break
        except Exception:
            continue
    return cap, ctx_len


def _probe_server_capacity(base_url: str) -> Optional[int]:
    cap, _ = _probe_server_info(base_url)
    return cap


def _flush_cache(base_url: str) -> None:
    url = f"{base_url.rstrip('/')}/flush_cache"
    req = urllib.request.Request(url, data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        if resp.status != 200:
            raise RuntimeError(f"/flush_cache returned HTTP {resp.status}")


def _measure_prefill_latency_s(base_url: str, length: int, seed_offset: int) -> float:
    """Send a unique input_ids prompt of exact ``length`` with max_new_tokens=1."""
    # Unique prefix prevents accidental cross-repeat caching even if flush is deferred.
    step = (seed_offset * 997 + 1) % VOCAB_SPAN
    ids = [SAFE_TOKEN_START + ((step + i * 31) % VOCAB_SPAN) for i in range(length)]
    payload = {
        "input_ids": ids,
        "sampling_params": {
            "max_new_tokens": 1,
            "ignore_eos": True,
            "temperature": 0.0,
        },
        "stream": False,
    }
    t0 = time.monotonic()
    resp = _http_json(f"{base_url.rstrip('/')}/generate", payload=payload, timeout_s=180.0)
    elapsed_s = time.monotonic() - t0
    meta = resp.get("meta_info", {})
    cached = int(meta.get("cached_tokens", 0))
    if cached > 0:
        raise RuntimeError(f"Expected 0 cached_tokens during calibration, got {cached}")
    srv_ttft = meta.get("first_token_latency")
    if srv_ttft is not None and float(srv_ttft) > 0:
        return float(srv_ttft)
    e2e = meta.get("e2e_latency")
    if e2e is not None and float(e2e) > 0:
        return float(e2e)
    return elapsed_s


def run_live_calibration(
    base_url: str,
    profile: HardwareModelProfile,
    *,
    trace_root: Optional[pathlib.Path],
    target_rho: float = 0.65,
    probe_lengths: Sequence[int] = DEFAULT_PROBE_LENGTHS,
    repeats: int = 3,
) -> Dict[str, Any]:
    _wait_health(base_url, timeout_s=180.0)
    cap, ctx_len = _probe_server_info(base_url)
    max_probe_len = (ctx_len - 16) if ctx_len is not None and ctx_len > 64 else None
    if max_probe_len is not None:
        print(f"[calibrate] Server capacity={cap}, context_len={ctx_len} -> max_probe_len={max_probe_len}")

    # Warmup (CUDA kernels / graphs)
    _flush_cache(base_url)
    _measure_prefill_latency_s(base_url, 1024, seed_offset=9999)

    valid_lengths: List[int] = []
    median_lats: List[float] = []
    raw_points: Dict[str, List[float]] = {}

    for li, length in enumerate(probe_lengths):
        if cap is not None and length >= int(cap * 0.85):
            continue
        if max_probe_len is not None and length > max_probe_len:
            print(f"[calibrate] Skip L={length} (> max_probe_len={max_probe_len})")
            continue
        samples: List[float] = []
        for r in range(repeats):
            _flush_cache(base_url)
            lat = _measure_prefill_latency_s(base_url, length, seed_offset=li * 100 + r + 1)
            samples.append(round(lat, 6))
        samples.sort()
        med = samples[len(samples) // 2]
        valid_lengths.append(int(length))
        median_lats.append(med)
        raw_points[str(length)] = samples
        print(f"[calibrate] {profile.profile_id} L={length:6d}: median={med*1000:.2f} ms samples={samples}")

    fit = fit_quadratic_roofline(
        valid_lengths,
        median_lats,
        fallback_l_cross=profile.attn_cross_tokens,
    )
    cal = compute_single_gpu_calibration(
        profile,
        trace_root=trace_root,
        target_rho=target_rho,
        measured_prefill_tokens_per_s=fit["prefill_tokens_per_s"],
        measured_l_cross_tokens=fit["attn_cross_tokens"],
        measured_capacity=cap,
        measured_prefill_base_s=fit["prefill_base_s"],
    )
    cal["fit"] = fit
    cal["raw_points_s"] = raw_points
    return cal


def _launch_server_for_calib(
    model_path: str,
    profile: HardwareModelProfile,
    port: int,
    dtype: str = "bfloat16",
) -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--dtype",
        dtype,
        "--mem-fraction-static",
        str(profile.mem_fraction_static),
        "--schedule-policy",
        "lpm",
        "--chunked-prefill-size",
        "8192",
        "--page-size",
        "16",
        "--enable-metrics",
        "--radix-eviction-policy",
        "lru",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    print(f"[calibrate] Launching: {' '.join(cmd)}")
    return subprocess.Popen(cmd)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate single-GPU A100/A800 roofline & K.")
    parser.add_argument("--profile", required=True, choices=sorted(HW_PROFILES.keys()))
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--trace-root", type=pathlib.Path, default=BENCH_DIR / "TaskData")
    parser.add_argument("--target-rho", type=float, default=0.65)
    parser.add_argument("--server-url", default="", help="Attach to running SGLang server URL.")
    parser.add_argument("--launch-server", action="store_true", help="Launch SGLang server locally.")
    parser.add_argument("--model-path", default="", help="Model path for --launch-server.")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip live GPU probing and derive calibration from theoretical profile.",
    )
    args = parser.parse_args()

    profile = HW_PROFILES[args.profile]
    proc: Optional[subprocess.Popen] = None
    try:
        if args.offline:
            cal = compute_single_gpu_calibration(
                profile,
                trace_root=args.trace_root,
                target_rho=args.target_rho,
            )
            cal["fit"] = {"fit_mode": "offline_theoretical"}
        elif args.launch_server:
            if not args.model_path:
                raise SystemExit("--model-path is required with --launch-server")
            proc = _launch_server_for_calib(args.model_path, profile, args.port, dtype=args.dtype)
            cal = run_live_calibration(
                f"http://127.0.0.1:{args.port}",
                profile,
                trace_root=args.trace_root,
                target_rho=args.target_rho,
                repeats=args.repeats,
            )
        elif args.server_url:
            cal = run_live_calibration(
                args.server_url,
                profile,
                trace_root=args.trace_root,
                target_rho=args.target_rho,
                repeats=args.repeats,
            )
        else:
            raise SystemExit("Specify one of --server-url, --launch-server, or --offline")
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()

    # Merge into existing calibration JSON if present (supports 7B then 14B sequentially).
    existing: Dict[str, Any] = {"profiles": {}}
    if args.out.is_file():
        try:
            loaded = json.loads(args.out.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("profiles"), dict):
                existing = loaded
        except Exception:
            pass
    existing["profiles"][profile.profile_id] = cal
    existing["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[calibrate] Saved calibration for {profile.profile_id} -> {args.out}")


if __name__ == "__main__":
    main()
