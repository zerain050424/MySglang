"""Offline unit & mock-server integration tests for live-GPU A100/A800 framework.

Runs cleanly without torch or GPU per AGENTS.md §5.1-5.2.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import subprocess
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

_REPO = pathlib.Path(__file__).resolve().parents[3]
_M2_DIR = _REPO / "Heter-Bench" / "M2"
for _p in (str(_REPO), str(_M2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyze_m2 import analyze_arm_records  # noqa: E402
from calibrate_gpu import compute_single_gpu_calibration, fit_quadratic_roofline  # noqa: E402
from hw_profiles import (  # noqa: E402
    DEFAULT_LIVE_A100_PROFILES,
    HW_PROFILES,
    load_calibrated_profiles,
)
from live_token_codec import (  # noqa: E402
    SAFE_TOKEN_END,
    SAFE_TOKEN_START,
    encode_block_hash,
    expand_hash_ids_to_vocab,
    sanitize_token_ids_to_vocab,
)
from run_live_gpu import (  # noqa: E402
    LIVE_ARMS,
    NON_FULL_ABLATION_ARMS,
    _build_live_jobs,
    _find_record_file,
    _policy_config_for_arm,
    group_jobs_for_server,
)


def test_live_token_codec_collision_free_and_isomorphic():
    block_size = 16
    test_ids: List[int] = list(range(0, 5000))
    test_ids.extend([10**9 + i for i in range(2500)])
    test_ids.extend([-(i + 1) for i in range(1500)])
    test_ids.extend([10**14 + i * 7919 for i in range(1000)])
    assert len(test_ids) == 10_000

    seen = set()
    for hid in test_ids:
        blk = encode_block_hash(hid, block_size)
        assert len(blk) == block_size
        assert all(SAFE_TOKEN_START <= t < SAFE_TOKEN_END for t in blk)
        key = tuple(blk)
        assert key not in seen, f"Collision on hash_id={hid}"
        seen.add(key)

    # Prefix isomorphism & exact length (both aligned and unaligned)
    a = expand_hash_ids_to_vocab([11, 22, 33, 44], 57, block_size)
    b = expand_hash_ids_to_vocab([11, 22, 99, 100], 64, block_size)
    assert len(a) == 57
    assert len(b) == 64
    assert a[:32] == b[:32]
    assert a[32:48] != b[32:48]

    # Sanitizer keeps normal vocab tokens and remaps special/negative tokens
    san = sanitize_token_ids_to_vocab([1, 500, 151643, 151645, -7])
    assert san[0] == 1 and san[1] == 500
    assert all(SAFE_TOKEN_START <= t < SAFE_TOKEN_END for t in san[2:])


def test_calibrate_gpu_roofline_fit_and_k(tmp_path: pathlib.Path):
    t_base_true = 0.003
    v0_true = 6000.0
    lc_true = 13_438.0
    lengths = [512, 2048, 4096, 8192, 16384, 32768]
    lats = [
        t_base_true + (L / v0_true) * (1.0 + 0.5 * L / lc_true)
        for L in lengths
    ]
    fit = fit_quadratic_roofline(lengths, lats)
    assert fit["fit_mode"] == "quadratic"
    assert abs(fit["prefill_base_s"] - t_base_true) / t_base_true < 0.01
    assert abs(fit["prefill_tokens_per_s"] - v0_true) / v0_true < 0.01
    assert abs(fit["attn_cross_tokens"] - lc_true) / lc_true < 0.01

    prof = HW_PROFILES["a100_qwen25_14b_bf16"]
    cal = compute_single_gpu_calibration(
        prof,
        target_rho=0.65,
        measured_prefill_tokens_per_s=fit["prefill_tokens_per_s"],
        measured_l_cross_tokens=fit["attn_cross_tokens"],
        measured_capacity=195_000,
        measured_prefill_base_s=fit["prefill_base_s"],
        raw_quad_rates_override={"bailian": 39_000.0, "heter_omni_mix": 78_000.0},
    )
    assert cal["affinity_k"]["bailian"] == 10
    assert cal["affinity_k"]["heter_omni_mix"] == 20
    assert cal["capacity"] == 195_000

    # Verify load_calibrated_profiles merges overrides cleanly
    cal_file = tmp_path / "cal.json"
    cal_file.write_text(json.dumps({"profiles": {prof.profile_id: cal}}), encoding="utf-8")
    merged = load_calibrated_profiles(cal_file)
    assert merged[prof.profile_id].capacity == 195_000
    assert abs(merged[prof.profile_id].prefill_tokens_per_s - v0_true) / v0_true < 0.01


def test_analyze_m2_warmup_filtering_preserves_cross_boundary_gaps(tmp_path: pathlib.Path):
    # Session s1: turn 0 at t=50s (in warmup), turn 1 at t=200s (gap=150s -> 60-300s bucket!)
    # Session s2: turn 0 at t=210s, turn 1 at t=215s (gap=5s -> <10s bucket)
    rows = [
        {"t": 50.2, "arrival_t": 50.0, "dispatch_t": 50.0, "first_token_t": 50.2, "session_id": "s1", "turn": 0, "prompt_len": 1000, "hit": 0, "need": 1000, "out_len": 16, "skipped": False},
        {"t": 200.1, "arrival_t": 200.0, "dispatch_t": 200.0, "first_token_t": 200.1, "session_id": "s1", "turn": 1, "prompt_len": 1000, "hit": 800, "need": 200, "out_len": 16, "skipped": False},
        {"t": 210.2, "arrival_t": 210.0, "dispatch_t": 210.0, "first_token_t": 210.2, "session_id": "s2", "turn": 0, "prompt_len": 1000, "hit": 0, "need": 1000, "out_len": 16, "skipped": False},
        {"t": 215.1, "arrival_t": 215.0, "dispatch_t": 215.0, "first_token_t": 215.1, "session_id": "s2", "turn": 1, "prompt_len": 1000, "hit": 500, "need": 500, "out_len": 16, "skipped": False},
    ]
    rec_path = tmp_path / "rec.jsonl"
    rec_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    s_all, _ = analyze_arm_records(rec_path, prefill_tokens_per_s=6000.0, attn_cross_tokens=13438.0, warmup_s=0.0)
    assert s_all["served_requests"] == 4
    assert s_all["warmup_requests"] == 0
    assert abs(s_all["hit_rate_pct"] - (100.0 * 1300 / 4000)) < 1e-3

    s_warm, b_warm = analyze_arm_records(rec_path, prefill_tokens_per_s=6000.0, attn_cross_tokens=13438.0, warmup_s=180.0)
    assert s_warm["warmup_requests"] == 1
    assert s_warm["served_requests"] == 3
    assert abs(s_warm["hit_rate_pct"] - (100.0 * 1300 / 3000)) < 1e-3
    # Cross-boundary turn (s1 turn 1 at t=200s after t=50s) must land in 60-300s bucket!
    assert b_warm["by_gap"]["60-300s"]["requests"] == 1
    assert b_warm["by_gap"]["60-300s"]["hit_rate_pct"] == 80.0
    assert b_warm["by_gap"]["<10s"]["requests"] == 1
    assert b_warm["by_gap"]["<10s"]["hit_rate_pct"] == 50.0


def _make_live_args(group: str, **kw: Any) -> argparse.Namespace:
    defaults: Dict[str, Any] = dict(
        group=group,
        profiles=",".join(DEFAULT_LIVE_A100_PROFILES),
        datasets="sharegpt,bailian,heter_omni_mix",
        arms=",".join(LIVE_ARMS),
        ablation_arms=",".join(NON_FULL_ABLATION_ARMS),
        heter_mods="0,1,2",
        mem_fractions="0.5,0.6,0.7,0.9",
        rho_grid="0.40,0.55,0.80,0.90",
        target_rho=0.65,
        anchor_rho=0.65,
        warmup_s=180.0,
        window_s=0.0,
        max_new_tokens=16,
        max_prompt_tokens=131072,
        max_requests=-1,
        seed=0,
        calibration=None,
        trace_root=pathlib.Path("/tmp"),
        records_dir=pathlib.Path("/tmp/rec"),
        out_dir=pathlib.Path("/tmp/out"),
    )
    defaults.update(kw)
    return argparse.Namespace(**defaults)


def test_live_gpu_job_matrix_counts_and_grouping():
    j1, _ = _build_live_jobs(_make_live_args("e1_main"), HW_PROFILES)
    j2, _ = _build_live_jobs(
        _make_live_args("e2_cap_sweep", profiles="a100_qwen25_14b_bf16", datasets="heter_omni_mix", heter_mods="0"),
        HW_PROFILES,
    )
    j3, _ = _build_live_jobs(
        _make_live_args("e3_rho_sweep", profiles="a100_qwen25_14b_bf16", datasets="heter_omni_mix", heter_mods="0"),
        HW_PROFILES,
    )
    j4, _ = _build_live_jobs(
        _make_live_args("e4_ablation", profiles="a100_qwen25_14b_bf16", datasets="heter_omni_mix,bailian", heter_mods="0,1,2"),
        HW_PROFILES,
    )
    assert len(j1) == 50
    assert len(j2) == 20
    assert len(j3) == 20
    assert len(j4) == 16
    assert len(j1) + len(j2) + len(j3) + len(j4) == 106

    # e1_main: 2 models x 5 arms = 10 server launches (instead of 50!)
    assert len(group_jobs_for_server(j1)) == 10
    # e4_ablation: 1 model x 4 configs = 4 server launches (instead of 16!)
    assert len(group_jobs_for_server(j4)) == 4


def test_mem_fraction_override_tlru_config_and_f_anchor_lookup(tmp_path: pathlib.Path):
    # tlru config must always satisfy threshold > next_prompt_estimate
    tlru_cfg = _policy_config_for_arm("tlru", HW_PROFILES["a100_qwen25_7b_bf16"])
    assert tlru_cfg == {"threshold": 2048, "next_prompt_estimate": 256}

    # --mem-fraction overrides e1_main / e4_ablation capacity cleanly
    j_e4, m_e4 = _build_live_jobs(
        _make_live_args(
            "e4_ablation",
            profiles="a100_qwen25_7b_bf16",
            datasets="heter_omni_mix",
            heter_mods="0",
            mem_fraction=0.30,
        ),
        HW_PROFILES,
    )
    assert all(j["mem_fraction_static"] == 0.30 for j in j_e4)
    cell_meta = next(iter(m_e4.values()))
    assert cell_meta["capacity"] < HW_PROFILES["a100_qwen25_7b_bf16"].capacity

    # _find_record_file must locate pilot_7b_tight's __f0.30/heter_cache.records.jsonl as full anchor
    anchor_dir = tmp_path / "pilot_7b_tight"
    f30_file = anchor_dir / "a100_qwen25_7b_bf16__heter_omni_mix__f0.30" / "heter_cache.records.jsonl"
    f30_file.parent.mkdir(parents=True)
    f30_file.write_text("", encoding="utf-8")
    found = _find_record_file(
        tmp_path / "e4",
        anchor_dir,
        "e4_ablation",
        "a100_qwen25_7b_bf16__heter_omni_mix__affinity__ablation",
        "full",
        cell_meta,
    )
    assert found == f30_file


def test_live_gpu_end_to_end_mock_server_and_resume(tmp_path: pathlib.Path):
    stats = {"flush": 0, "generate": 0}
    lock = threading.Lock()

    class MockSGLangHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            elif self.path in ("/get_server_info", "/server_info"):
                body = json.dumps({"max_total_num_tokens": 199000}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b""
            if self.path == "/flush_cache":
                with lock:
                    stats["flush"] += 1
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")
                return
            if self.path == "/generate":
                payload = json.loads(raw.decode("utf-8"))
                ids = payload["input_ids"]
                with lock:
                    stats["generate"] += 1
                    cached = 16 if stats["generate"] % 2 == 0 else 0
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                c1 = {
                    "text": "hi",
                    "output_ids": [123],
                    "meta_info": {"completion_tokens": 1, "prompt_tokens": len(ids), "cached_tokens": cached},
                }
                c2 = {
                    "text": "hi there",
                    "output_ids": [123, 456],
                    "meta_info": {
                        "completion_tokens": 16,
                        "prompt_tokens": len(ids),
                        "cached_tokens": cached,
                        "e2e_latency": 0.02,
                        "first_token_latency": 0.005,
                        "request_received_ts": 100.0,
                        "api_server_dispatch_finish_ts": 100.002,
                    },
                }
                self.wfile.write(f"data: {json.dumps(c1)}\n\n".encode("utf-8"))
                self.wfile.write(f"data: {json.dumps(c2)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockSGLangHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        trace_dir = tmp_path / "traces" / "m2" / "processed"
        trace_dir.mkdir(parents=True)
        trace_file = trace_dir / "heter_omni_mix.jsonl"
        sample_rows = [
            {"session_id": "s1", "timestamp_s": 0.0, "input_length": 32, "output_length": 16, "block_size": 16, "hash_ids": [1, 2], "source": "demo"},
            {"session_id": "s1", "timestamp_s": 0.05, "input_length": 48, "output_length": 16, "block_size": 16, "hash_ids": [1, 2, 3], "source": "demo"},
        ]
        trace_file.write_text("\n".join(json.dumps(r) for r in sample_rows) + "\n", encoding="utf-8")

        rec_dir = tmp_path / "rec" / "e1_main"
        out_dir = tmp_path / "out" / "e1_main"
        cmd = [
            sys.executable,
            str(_M2_DIR / "run_live_gpu.py"),
            "--group", "e1_main",
            "--profiles", "a100_qwen25_14b_bf16",
            "--datasets", "heter_omni_mix",
            "--arms", "lru,heter_cache",
            "--heter-mods", "0",
            "--warmup-s", "0",
            "--window-s", "5",
            "--trace-root", str(tmp_path / "traces"),
            "--records-dir", str(rec_dir),
            "--out-dir", str(out_dir),
            "--server-url", f"http://127.0.0.1:{port}",
            "--resume",
        ]
        subprocess.run(cmd, check=True)
        assert stats["flush"] == 2
        assert stats["generate"] == 4
        for f in ("summary.json", "summary_pooled.json", "buckets.json", "REPORT.md", "tables.csv"):
            assert (out_dir / f).is_file(), f"Missing {f}"

        cell_dir = rec_dir / "a100_qwen25_14b_bf16__heter_omni_mix__affinity"
        assert (cell_dir / "lru.done.json").is_file()
        assert (cell_dir / "heter_cache.done.json").is_file()

        # Second run with --resume must skip both jobs cleanly.
        subprocess.run(cmd, check=True)
        assert stats["flush"] == 2
        assert stats["generate"] == 4
    finally:
        server.shutdown()
        server.server_close()


def test_heter_cache_reset_clears_overrides():
    # Minimal stubs per AGENTS.md §5.2 so we never import torch/full sglang.
    saved = {}
    stub_names = [
        "sglang",
        "sglang.srt",
        "sglang.srt.mem_cache",
        "sglang.srt.mem_cache.base_prefix_cache",
        "sglang.srt.mem_cache.evict_policy",
        "sglang.srt.mem_cache.heter_cache",
        "sglang.srt.mem_cache.heter_cache.bench_bridge",
        "sglang.srt.mem_cache.heter_cache.selector",
        "sglang.srt.mem_cache.radix_cache",
        "sglang.srt.mem_cache.registry",
    ]
    for name in stub_names:
        if name in sys.modules:
            saved[name] = sys.modules[name]
        m = types.ModuleType(name)
        m.__path__ = []  # type: ignore[attr-defined]
        sys.modules[name] = m

    super_reset_called = []

    class DummyBase:
        def reset(self):
            super_reset_called.append(True)

    sys.modules["sglang.srt.mem_cache.base_prefix_cache"].EvictParams = object
    sys.modules["sglang.srt.mem_cache.base_prefix_cache"].EvictResult = object
    sys.modules["sglang.srt.mem_cache.evict_policy"].HeterCacheStrategy = object
    bb = sys.modules["sglang.srt.mem_cache.heter_cache.bench_bridge"]
    bb.content_key = lambda *a, **kw: None
    bb.heterlog = lambda *a, **kw: None
    bb.namespace_key = lambda *a, **kw: None
    sys.modules["sglang.srt.mem_cache.radix_cache"].RadixCache = DummyBase
    sys.modules["sglang.srt.mem_cache.registry"].register_radix_cache_backend = lambda *a, **kw: (lambda cls: cls)

    mod_path = _REPO / "python" / "sglang" / "srt" / "mem_cache" / "heter_cache" / "radix_cache.py"
    spec = importlib.util.spec_from_file_location("_test_hc_radix_cache", mod_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        override_calls = []

        class StatefulOverride:
            def reset(self):
                override_calls.append("reset")

        class NoResetOverride:
            pass

        inst = mod.HeterCacheRadixCache.__new__(mod.HeterCacheRadixCache)
        inst._regret = None
        inst._rgate = None
        inst.eviction_strategy = types.SimpleNamespace(
            victim_overrides=(StatefulOverride(), NoResetOverride())
        )
        inst.reset()
        assert super_reset_called == [True]
        assert override_calls == ["reset"]
    finally:
        for name in stub_names:
            if name in saved:
                sys.modules[name] = saved[name]
            else:
                sys.modules.pop(name, None)
