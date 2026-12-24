"""Unit tests for v2 H100 14B/32B experiment suite, CSR, sharding, and raw plotting."""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

_REPO = pathlib.Path(__file__).resolve().parents[3]
_M2_DIR = _REPO / "Heter-Bench" / "M2"
for _p in (str(_REPO), str(_M2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyze_m2 import aggregate_shard_metrics, analyze_arm_records  # noqa: E402
from hw_profiles import HW_PROFILES, capacity_for_mem_fraction  # noqa: E402
from run_realgpu import _build_jobs, _compute_mapping_params, _compute_sharegpt_lambda  # noqa: E402


def test_h100_v2_roofline_profiles_and_capacities():
    p14 = HW_PROFILES["h100_qwen25_14b_fp8"]
    p32 = HW_PROFILES["h100_qwen25_32b_fp8"]

    assert p14.mem_fraction_static == 0.80
    assert p32.mem_fraction_static == 0.80
    assert p14.capacity == 533_026
    assert p32.capacity == 262_635
    assert p14.prefill_tokens_per_s == 37_453.0
    assert p32.prefill_tokens_per_s == 15_857.0
    assert p14.attn_cross_tokens == 13_438.0
    assert p32.attn_cross_tokens == 23_804.0

    # Sweep exact capacities
    assert capacity_for_mem_fraction(p14, 0.80) == p14.capacity
    assert capacity_for_mem_fraction(p32, 0.80) == p32.capacity
    assert capacity_for_mem_fraction(p14, 0.50) == 270_882
    assert capacity_for_mem_fraction(p32, 0.50) == 66_027
    assert capacity_for_mem_fraction(p14, 0.90) == 620_407
    assert capacity_for_mem_fraction(p32, 0.90) == 328_171


def test_sharegpt_lambda_and_fixed_k_rho_anchor():
    p14 = HW_PROFILES["h100_qwen25_14b_fp8"]
    p32 = HW_PROFILES["h100_qwen25_32b_fp8"]
    assert _compute_sharegpt_lambda(p14, "affinity", 0.65, p14.capacity) == (2.13, 60.0)
    assert _compute_sharegpt_lambda(p32, "affinity", 0.65, p32.capacity) == (1.05, 60.0)

    k_aff, a_aff = _compute_mapping_params("heter_omni_mix", p32, "affinity", 0.65, 242_658.0, anchor_rho=0.65)
    k_fix, a_fix = _compute_mapping_params("heter_omni_mix", p32, "fixed_k_rho", 0.65, 242_658.0, anchor_rho=0.65)
    assert (k_aff, a_aff) == (k_fix, a_fix) == (24, 1.0)


def test_csr_algebra_and_deep_turn_and_shard_aggregation(tmp_path: pathlib.Path):
    lc = 10_000.0
    rows_m0 = [
        {"t": 0.1, "arrival_t": 0.0, "dispatch_t": 0.0, "session_id": "a", "turn": 0, "prompt_len": 2000, "hit": 0, "need": 2000, "out_len": 1, "skipped": False},
        {"t": 1.1, "arrival_t": 1.0, "dispatch_t": 1.0, "session_id": "a", "turn": 16, "prompt_len": 10000, "hit": 8000, "need": 2000, "out_len": 1, "skipped": False},
    ]
    rows_m1 = [
        {"t": 0.1, "arrival_t": 0.0, "dispatch_t": 0.0, "session_id": "b", "turn": 0, "prompt_len": 2000, "hit": 0, "need": 2000, "out_len": 1, "skipped": False},
        {"t": 1.1, "arrival_t": 1.0, "dispatch_t": 1.0, "session_id": "b", "turn": 10, "prompt_len": 10000, "hit": 0, "need": 10000, "out_len": 1, "skipped": False},
    ]
    p0 = tmp_path / "m0.jsonl"
    p1 = tmp_path / "m1.jsonl"
    p0.write_text("\n".join(json.dumps(r) for r in rows_m0) + "\n", encoding="utf-8")
    p1.write_text("\n".join(json.dumps(r) for r in rows_m1) + "\n", encoding="utf-8")

    s0, b0 = analyze_arm_records(p0, prefill_tokens_per_s=10_000.0, attn_cross_tokens=lc)
    s1, b1 = analyze_arm_records(p1, prefill_tokens_per_s=10_000.0, attn_cross_tokens=lc)

    # Exact CSR check on m0:
    # total = 2000*(1+0.1) + 10000*(1+0.5) = 2200 + 15000 = 17200
    # saved = 0 + 8000*(1+0.4) = 11200
    assert abs(s0["compute_savings_ratio_pct"] - (100.0 * 11200.0 / 17200.0)) < 1e-3
    assert b0["by_deep_turn"]["16+"]["requests"] == 1
    assert b1["by_deep_turn"]["8-15"]["requests"] == 1

    ps, pb = aggregate_shard_metrics([s0, s1], [b0, b1])
    assert ps["shard_stats"]["n_shards"] == 2
    assert ps["total_requests"] == 4
    assert abs(ps["hit_rate_pct"] - (100.0 * 8000 / 24000)) < 1e-3
    assert abs(ps["whole_chain_loss_pct"] - 50.0) < 1e-3
    assert ps["shard_stats"]["std"]["hit_rate_pct"] > 0.0
    assert pb["by_deep_turn"]["16+"]["hit_rate_pct"] == 80.0
    assert pb["by_deep_turn"]["8-15"]["hit_rate_pct"] == 0.0


def _make_args(group: str, **kw) -> argparse.Namespace:
    defaults = dict(
        group=group,
        profiles="h100_qwen25_14b_fp8,h100_qwen25_32b_fp8",
        datasets="sharegpt,bailian,heter_omni_mix",
        mappings="affinity",
        arms="lru,fifo,tlru,slru,lfu,heter_cache,opt",
        mods="0",
        heter_mods="0,1,2,3,4",
        opt_datasets="heter_omni_mix",
        mem_fractions="0.5,0.6,0.7,0.8,0.9",
        rho_grid="0.40,0.55,0.65,0.80,0.90",
        target_rho=0.65,
        anchor_rho=0.65,
        rho_mode="quad",
        cap_override=0,
        seed=0,
        max_requests=-1,
        opt_iters=3,
        resume=True,
        trace_root=pathlib.Path("/tmp/traces"),
        records_dir=pathlib.Path("/tmp/rec"),
    )
    defaults.update(kw)
    return argparse.Namespace(**defaults)


def test_build_jobs_anchoring_and_sharding():
    e1_jobs, e1_cells = _build_jobs(_make_args("e1_main"))
    # sharegpt/bailian single shard without opt; heter_omni_mix 5 shards with opt
    assert "h100_qwen25_32b_fp8__sharegpt__affinity" in e1_cells
    assert "opt" not in e1_cells["h100_qwen25_32b_fp8__sharegpt__affinity"]["arms"]
    assert "opt" not in e1_cells["h100_qwen25_32b_fp8__bailian__affinity"]["arms"]
    assert "h100_qwen25_32b_fp8__heter_omni_mix__affinity__m4" in e1_cells
    assert "opt" in e1_cells["h100_qwen25_32b_fp8__heter_omni_mix__affinity__m4"]["arms"]
    assert len(e1_jobs) == 2 * (6 + 6 + 5 * 7)

    # E2 anchors f=0.80 to exact E1 capacity
    _, e2_cells = _build_jobs(_make_args("e2_cap_sweep", datasets="heter_omni_mix", heter_mods="0,1,2"))
    e2_anchor = e2_cells["h100_qwen25_32b_fp8__heter_omni_mix__f0.80__m0"]
    e1_anchor = e1_cells["h100_qwen25_32b_fp8__heter_omni_mix__affinity__m0"]
    assert e2_anchor["capacity"] == e1_anchor["capacity"]
    assert e2_anchor["target_rho"] == e1_anchor["target_rho"]
    assert "opt" not in e2_anchor["arms"]

    # E3 anchors rho=0.65 to exact E1 capacity & anchor_rho
    _, e3_cells = _build_jobs(_make_args("e3_rho_sweep", datasets="heter_omni_mix", heter_mods="0,1,2"))
    e3_anchor = e3_cells["h100_qwen25_32b_fp8__heter_omni_mix__rho0.65__m0"]
    assert e3_anchor["capacity"] == e1_anchor["capacity"]
    assert e3_anchor["anchor_rho"] == 0.65

    # E4 anchors 32B ablation to exact E1 capacity & 5 approved variants
    _, e4_cells = _build_jobs(
        _make_args("e4_ablation", profiles="h100_qwen25_32b_fp8", datasets="heter_omni_mix,bailian")
    )
    assert e4_cells["h100_qwen25_32b_fp8__heter_omni_mix__affinity__ablation__m0"]["capacity"] == e1_anchor["capacity"]
    assert e4_cells["h100_qwen25_32b_fp8__bailian__affinity__ablation"]["arms"] == [
        "full",
        "wo_stage0_gate",
        "wo_ghost_split",
        "wo_survival_priv",
        "wo_depth_cost",
    ]


def _fake_arm_entry(hit: float, csr: float, p90_ms: float, p99_ms: float, wcl: float, std: float = 0.0) -> dict:
    gp = {"200": 40.0 + hit * 0.2, "500": 55.0 + hit * 0.2, "1000": 70.0 + hit * 0.2, "2000": 82.0 + hit * 0.1, "5000": 92.0 + hit * 0.05}
    return {
        "hit_rate_pct": hit,
        "compute_savings_ratio_pct": csr,
        "ttft_p50_ms": p90_ms * 0.2,
        "ttft_p90_ms": p90_ms,
        "ttft_p99_ms": p99_ms,
        "whole_chain_loss_pct": wcl,
        "goodput_pct": gp,
        "shard_stats": {
            "n_shards": 2 if std > 0 else 1,
            "mean": {"hit_rate_pct": hit, "ttft_p90_ms": p90_ms, "compute_savings_ratio_pct": csr},
            "std": {"hit_rate_pct": std, "ttft_p90_ms": p90_ms * 0.05 if std > 0 else 0.0, "compute_savings_ratio_pct": std},
        },
    }


def test_all_v2_plot_scripts_smoke(tmp_path: pathlib.Path):
    root = tmp_path / "RealGPU_Results_v2"
    arms = ("lru", "fifo", "tlru", "slru", "lfu", "heter_cache", "opt")
    abls = ("full", "wo_stage0_gate", "wo_ghost_split", "wo_survival_priv", "wo_depth_cost")
    profiles = ("h100_qwen25_14b_fp8", "h100_qwen25_32b_fp8")

    # e1_main
    e1_dir = root / "e1_main"
    e1_dir.mkdir(parents=True)
    e1_sum, e1_buck = {}, {}
    for pid in profiles:
        e1_sum[f"{pid}__sharegpt__affinity"] = {a: _fake_arm_entry(30.0 + i * 3, 32.0 + i * 3, 80.0, 180.0, 0.0) for i, a in enumerate(arms[:6])}
        e1_sum[f"{pid}__bailian__affinity"] = {a: _fake_arm_entry(25.0 + i * 2, 28.0 + i * 2, 420.0 - i * 15, 1100.0, 10.0 - i) for i, a in enumerate(arms[:6])}
        e1_sum[f"{pid}__heter_omni_mix__affinity"] = {a: _fake_arm_entry(38.0 + i * 2, 40.0 + i * 2, 6500.0 - i * 300, 18000.0, 9.0 - i * 0.5, std=0.8) for i, a in enumerate(arms)}
        e1_buck[f"{pid}__heter_omni_mix__affinity"] = {
            a: {"by_deep_turn": {b: {"hit_rate_pct": 20.0 + j * 15 + i} for j, b in enumerate(("1", "2-3", "4-7", "8-15", "16+"))}}
            for i, a in enumerate(arms)
        }
    (e1_dir / "summary_pooled.json").write_text(json.dumps(e1_sum), encoding="utf-8")
    (e1_dir / "buckets_pooled.json").write_text(json.dumps(e1_buck), encoding="utf-8")

    # e2_cap_sweep
    e2_dir = root / "e2_cap_sweep"
    e2_dir.mkdir(parents=True)
    e2_sum = {
        f"{pid}__heter_omni_mix__f{f}": {a: _fake_arm_entry(28.0 + float(f) * 20 + i, 30.0, 5000.0, 12000.0, 5.0, std=0.6) for i, a in enumerate(arms[:6])}
        for pid in profiles
        for f in ("0.50", "0.60", "0.70", "0.80", "0.90")
    }
    (e2_dir / "summary_pooled.json").write_text(json.dumps(e2_sum), encoding="utf-8")

    # e3_rho_sweep
    e3_dir = root / "e3_rho_sweep"
    e3_dir.mkdir(parents=True)
    e3_sum = {
        f"{pid}__heter_omni_mix__rho{r}": {a: _fake_arm_entry(50.0 - float(r) * 15 + i, 35.0, 5000.0, 12000.0, 5.0, std=0.6) for i, a in enumerate(arms[:6])}
        for pid in profiles
        for r in ("0.40", "0.55", "0.65", "0.80", "0.90")
    }
    (e3_dir / "summary_pooled.json").write_text(json.dumps(e3_sum), encoding="utf-8")

    # e4_ablation
    e4_dir = root / "e4_ablation"
    e4_dir.mkdir(parents=True)
    e4_sum = {
        "h100_qwen25_32b_fp8__heter_omni_mix__affinity__ablation": {v: _fake_arm_entry(45.0 - i * 2, 48.0 - i * 2, 5000.0 + i * 500, 15000.0 + i * 1000, 4.0 + i) for i, v in enumerate(abls)},
        "h100_qwen25_32b_fp8__bailian__affinity__ablation": {v: _fake_arm_entry(39.0 - i * 1.5, 41.0 - i * 1.5, 400.0 + i * 30, 1200.0, 3.0 + i) for i, v in enumerate(abls)},
    }
    e4_buck = {
        "h100_qwen25_32b_fp8__heter_omni_mix__affinity__ablation": {v: {"by_gap": {"60-300s": {"hit_rate_pct": 40.0 - i * 4}}} for i, v in enumerate(abls)},
        "h100_qwen25_32b_fp8__bailian__affinity__ablation": {v: {"by_turn": {"8+": {"hit_rate_pct": 55.0 - i * 6}}} for i, v in enumerate(abls)},
    }
    (e4_dir / "summary_pooled.json").write_text(json.dumps(e4_sum), encoding="utf-8")
    (e4_dir / "buckets_pooled.json").write_text(json.dumps(e4_buck), encoding="utf-8")

    for script in (
        "plot_sharegpt_hit.py",
        "plot_bailian_affinity.py",
        "plot_omni_affinity.py",
        "plot_sensitivity.py",
        "plot_ablation.py",
    ):
        subprocess.run(
            [sys.executable, str(_M2_DIR / script), "--results-root", str(root)],
            check=True,
        )

    fig_dir = root / "figures"
    for expected in (
        "fig_eval_sharegpt_hit.pdf",
        "fig_eval_bailian_14b.pdf",
        "fig_eval_bailian_32b.pdf",
        "fig_eval_omni_14b.pdf",
        "fig_eval_omni_32b.pdf",
        "fig_eval_omni_csr.pdf",
        "fig_eval_sensitivity.pdf",
        "fig_eval_ablation.pdf",
    ):
        p = fig_dir / expected
        assert p.is_file() and p.stat().st_size > 1000, f"Missing or empty figure: {p}"
