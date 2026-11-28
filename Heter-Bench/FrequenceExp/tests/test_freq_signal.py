"""微观频率信号预测力剖析脚本单元测试。"""
from __future__ import annotations

import pathlib
import sys

_REPO = pathlib.Path(__file__).resolve().parents[3]
_FREQ_DIR = _REPO / "Heter-Bench" / "FrequenceExp"
for _p in (str(_REPO), str(_FREQ_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyze_freq_signal import (  # noqa: E402
    _prefix_fps_from_blocks,
    analyze_event_stream,
    render_markdown,
    spearman_corr,
)


def test_analyze_event_stream_admission_vs_tail_reversal():
    """验证 f=1 一次性过滤有效，且多轮会话终结后高 f 块未来重用率归零（生命周期悖论）。"""
    # 10 条一次性块（f=1 后再不出现）
    # 1 条多轮会话块（出现 4 次：f=1, 2, 3, 4，之后会话结束不再出现）
    events = []
    t = 0.0
    for i in range(10):
        events.append((t, "trans", _prefix_fps_from_blocks([100 + i])))
        t += 1.0
    for _turn in range(4):
        events.append((t, "chat", _prefix_fps_from_blocks([999])))
        t += 5.0

    res = analyze_event_stream(events, name="unit-test")
    ov = res["overall"]
    # f=1 共 11 次（10 个 trans + 第 1 次 chat），仅 1 次被重用 -> 1/11 = 9.09%
    assert ov["1"]["count"] == 11
    assert ov["1"]["reused"] == 1
    assert abs(ov["1"]["reuse_prob_pct"] - 9.09) < 0.05
    # f=2 和 f=3 各 1 次，均被重用 -> 100%
    assert ov["2"]["reuse_prob_pct"] == 100.0
    assert ov["3"]["reuse_prob_pct"] == 100.0
    # f=4 落在 4-7 桶，会话结束不再重用 -> 0%
    assert ov["4-7"]["count"] == 1
    assert ov["4-7"]["reuse_prob_pct"] == 0.0
    assert ov["2"]["dt_next_p50_s"] == 5.0

    md = render_markdown([res])
    assert "准入阶跃" in md
    assert "`chat`" in md


def test_spearman_corr_monotonic():
    assert abs(spearman_corr([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) - 1.0) < 1e-9
    assert abs(spearman_corr([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]) + 1.0) < 1e-9
