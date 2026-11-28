"""M2 实验分析与开环引擎调度单元测试。"""
from __future__ import annotations

import json
import pathlib
import sys

_REPO = pathlib.Path(__file__).resolve().parents[3]
_M2_DIR = _REPO / "Heter-Bench" / "M2"
for _p in (str(_REPO), str(_M2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyze_m2 import analyze_dataset, render_report  # noqa: E402


def test_analyze_dataset_metrics_and_buckets(tmp_path: pathlib.Path):
    """验证 TTFT、整链丢失率、Goodput 扫描、轮次/间隔分桶与 OPT Gap 计算。"""
    ds_dir = tmp_path / "mooncake"
    ds_dir.mkdir()

    # 构造 2 条会话（1 条单轮，1 条 3 轮；turn 1 hit=0，turn 2 hit=800）
    lru_rows = [
        {
            "t": 0.01,
            "arrival_t": 0.0,
            "dispatch_t": 0.0,
            "session_id": "s0",
            "turn": 0,
            "session_type": "trans",
            "task_name": "conversation",
            "prompt_len": 1000,
            "hit": 0,
            "need": 1000,
            "out_len": 10,
            "skipped": False,
        },
        {
            "t": 5.01,
            "arrival_t": 5.0,
            "dispatch_t": 5.0,
            "session_id": "s1",
            "turn": 0,
            "session_type": "chat",
            "task_name": "conversation",
            "prompt_len": 1000,
            "hit": 0,
            "need": 1000,
            "out_len": 10,
            "skipped": False,
        },
        {
            "t": 10.01,
            "arrival_t": 10.0,  # gap = 5s (<10s)
            "dispatch_t": 10.0,
            "session_id": "s1",
            "turn": 1,
            "session_type": "chat",
            "task_name": "conversation",
            "prompt_len": 1000,
            "hit": 0,  # whole-chain loss
            "need": 1000,
            "out_len": 10,
            "skipped": False,
        },
        {
            "t": 30.01,
            "arrival_t": 30.0,  # gap = 20s (10-60s)
            "dispatch_t": 30.1,  # wait = 100ms
            "session_id": "s1",
            "turn": 2,
            "session_type": "chat",
            "task_name": "conversation",
            "prompt_len": 1000,
            "hit": 800,
            "need": 200,
            "out_len": 10,
            "skipped": False,
        },
    ]
    opt_rows = [dict(r, hit=900) if r["turn"] >= 1 else dict(r) for r in lru_rows]

    (ds_dir / "lru.records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in lru_rows) + "\n", encoding="utf-8"
    )
    (ds_dir / "opt.records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in opt_rows) + "\n", encoding="utf-8"
    )

    summaries, buckets = analyze_dataset(
        "mooncake",
        ds_dir,
        prefill_tokens_per_s=10_000.0,  # 1000 tok => 100ms
        arms=("lru", "opt"),
    )

    lru_s = summaries["lru"]
    assert lru_s["hit_rate_pct"] == 20.0  # 800 / 4000
    assert lru_s["whole_chain_loss_pct"] == 50.0  # 1 / 2 follow-up turns
    assert lru_s["ttft_p50_ms"] == 100.0
    assert lru_s["ttft_p99_ms"] == 120.0  # 100ms wait + 200/10000*1000 = 120ms
    assert lru_s["goodput_pct"]["200"] == 100.0
    assert lru_s["opt_gap_pp"] == 25.0  # opt=45.0% - lru=20.0%

    assert buckets["lru"]["by_turn"]["1"]["requests"] == 2
    assert buckets["lru"]["by_turn"]["2-3"]["hit_rate_pct"] == 40.0
    assert buckets["lru"]["by_gap"]["<10s"]["hit_rate_pct"] == 0.0
    assert buckets["lru"]["by_gap"]["10-60s"]["hit_rate_pct"] == 80.0

    md = render_report({"mooncake": summaries}, {"mooncake": buckets}, {})
    assert "## mooncake" in md
    assert "Whole-Chain Loss%" in md
