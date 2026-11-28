"""M2 生产 Trace 预处理、因果 session_id 还原与紧凑加载器单元测试。"""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

_REPO = pathlib.Path(__file__).resolve().parents[4]
_TOOLS_DIR = _REPO / "Heter-Bench" / "mixexp" / "tools"
for _p in (str(_REPO), str(_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_m2_traces import (  # noqa: E402
    CausalSessionReconstructor,
    _prefix_fingerprints,
    process_dataset,
)
from sim.core.request import OUTPUT_SENTINEL_BASE  # noqa: E402
from sim.workload.m2_trace import expand_hash_ids, load_m2_sessions  # noqa: E402


def test_causal_reconstructor_ignores_single_block_shared_prompt():
    """单块公共 system prompt [0] 不应将不同用户的独立请求合并为同一 session。"""
    rec = CausalSessionReconstructor(block_size=512, min_blocks=2, idle_ttl_s=1800.0)
    s1, t1, c1, _ = rec.assign(1.0, _prefix_fingerprints([0]))
    s2, t2, c2, _ = rec.assign(2.0, _prefix_fingerprints([0]))
    assert s1 != s2
    assert (t1, c1) == (0, False)
    assert (t2, c2) == (0, False)


def test_causal_reconstructor_handoff_and_h_minus_1_tolerance():
    """多轮会话在最后一块因追加回复发生 hash 变化时，仍可通过 H[:-1] 准确接力。"""
    rec = CausalSessionReconstructor(block_size=512, min_blocks=2, idle_ttl_s=1800.0)
    s1, t1, c1, _ = rec.assign(10.0, _prefix_fingerprints([0, 10, 11]))
    s2, t2, c2, _ = rec.assign(25.0, _prefix_fingerprints([0, 10, 99, 100]))
    assert s2 == s1
    assert (t1, c1) == (0, False)
    assert (t2, c2) == (1, True)


def test_causal_reconstructor_branching_and_ttl_expiry():
    """同一前缀被消费并推进后分叉请求应开新 session；超过 idle_ttl_s 后也应断开。"""
    rec = CausalSessionReconstructor(block_size=16, min_blocks=4, idle_ttl_s=60.0)
    s1, _, _, _ = rec.assign(0.0, _prefix_fingerprints([1, 2, 3, 4]))
    s2, _, c2, _ = rec.assign(10.0, _prefix_fingerprints([1, 2, 3, 4, 5, 6]))
    assert s2 == s1 and c2 is True

    # s1 已被消费并推进到 [1..6]（H[:-1] 为 [1..5]），另一个仍从 [1..4] 分叉的请求应独立开新 session
    s3, _, c3, _ = rec.assign(12.0, _prefix_fingerprints([1, 2, 3, 4, 7, 8]))
    assert s3 != s1 and c3 is False

    # 超过 TTL=60s 后，即使前缀命中 [1..6] 也应断链开新 session
    s4, _, c4, _ = rec.assign(100.0, _prefix_fingerprints([1, 2, 3, 4, 5, 6, 9]))
    assert s4 != s1 and c4 is False


def test_process_dataset_namespace_isolation_and_bailian_gt(tmp_path: pathlib.Path):
    """验证跨源 hash_ids 命名空间隔离与 Bailian parent_chat_id 真值对拍。"""
    src_a = tmp_path / "traceA.jsonl"
    src_b = tmp_path / "traceB.jsonl"
    # traceA 与 traceB 都使用了 hash_ids [0, 1, 2, 3]
    src_a.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "chat_id": 0,
                        "parent_chat_id": -1,
                        "timestamp": 1.0,
                        "input_length": 60,
                        "output_length": 10,
                        "type": "text",
                        "hash_ids": [0, 1, 2, 3],
                    }
                ),
                json.dumps(
                    {
                        "chat_id": 1,
                        "parent_chat_id": 0,
                        "timestamp": 5.0,
                        "input_length": 80,
                        "output_length": 10,
                        "type": "text",
                        "hash_ids": [0, 1, 2, 3, 4],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    src_b.write_text(
        json.dumps(
            {
                "chat_id": 0,
                "parent_chat_id": -1,
                "timestamp": 2.0,
                "input_length": 60,
                "output_length": 10,
                "type": "api",
                "hash_ids": [0, 1, 2, 3],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    out_path = tmp_path / "mix.jsonl"
    profile = process_dataset(
        name="test-bailian",
        sources=[("traceA", src_a, 1.0), ("traceB", src_b, 1.0)],
        out_path=out_path,
        block_size=16,
        min_blocks=4,
        idle_ttl_s=1800.0,
        has_bailian_gt=True,
    )

    assert profile["requests"] == 3
    assert profile["bailian_gt_eval"]["precision_pct"] == 100.0
    assert profile["bailian_gt_eval"]["recall_pct"] == 100.0

    sessions = load_m2_sessions(str(out_path))
    assert len(sessions) == 2
    by_sid = {s.session_id: s for s in sessions}
    turn_counts = sorted(s.n_turns for s in by_sid.values())
    assert turn_counts == [1, 2]
    # 确认 traceB 的 hash_ids 被偏移（>= 5）
    single = [s for s in sessions if s.n_turns == 1][0]
    assert single.turns[0].prompt[0] >= 6


def test_expand_hash_ids_exact_length_and_sentinel_guard():
    arr = expand_hash_ids([0, 5, 9], input_length=1200, block_size=512)
    assert len(arr) == 1200
    assert arr[0] == 1
    assert arr[512] == 6
    assert arr[1024] == 10
    assert max(arr) < OUTPUT_SENTINEL_BASE

    with pytest.raises(ValueError, match="OUTPUT_SENTINEL_BASE"):
        expand_hash_ids([OUTPUT_SENTINEL_BASE], input_length=16, block_size=16)
