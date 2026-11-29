"""SessionRegistry 会话账本行为测试（promote_private / touch / gaps / sweep / charge）。

语义分类器（TRANS/CHAT/AGENTIC + tool_call 元数据）已随 S3-heter 重构整体删除，
本文件只钉账本的新口径：

* 会话分类只剩 TRANS / PRIVATE，晋升只由同会话复用（promote_private）驱动；
* gaps 是实测轮间隔滑窗：touch 按请求流采样，promote_private 只从 Ghost 路径
  补记 gap（缓存内命中不重复记）；
* charge 在 d 截断到 L 之前回调探针（不变量，见 utils.py）；
* sweep 按 idle_ttl / empty_grace 惰性回收僵尸会话。

Run:
    PYTHONPATH=$PWD/python python -m pytest -q test/manual/test_session_type_classifier.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "python"))

from sglang.srt.mem_cache.heter_cache.utils import (
    SessionProbe,
    SessionRegistry,
    SessionType,
)


def test_touch_registers_and_resets_ledger():
    registry = SessionRegistry()
    state = registry.touch("s1", rid="r1", prompt_len=600, now=2.0)
    assert state.L == 600
    assert state.d == 0
    assert state.last_active == 2.0
    assert state.session_type is SessionType.TRANS, "出生必须是 TRANS"
    assert len(registry) == 1


def test_touch_none_session_is_noop():
    registry = SessionRegistry()
    assert registry.touch(None, rid="r1", prompt_len=10, now=1.0) is None
    assert len(registry) == 0


def test_touch_samples_gap_between_turns():
    """不同 rid 的相邻两次 touch 记一个轮间隔；同 rid 重入（chunked prefill）不记。"""
    registry = SessionRegistry()
    registry.touch("s1", rid="turn-1", prompt_len=600, now=2.0)
    state = registry.touch("s1", rid="turn-2", prompt_len=700, now=5.5)
    assert state.gaps == [3.5]

    # 同一 rid 重入是 chunked prefill 的重复触达，不算新的一轮
    state = registry.touch("s1", rid="turn-2", prompt_len=700, now=6.0)
    assert state.gaps == [3.5], "同 rid 重入不得重复记 gap"
    # 但活跃时钟照常推进
    assert state.last_active == 6.0


def test_gap_window_is_bounded():
    registry = SessionRegistry()
    for turn in range(1, SessionRegistry.GAP_WINDOW + 5):
        registry.touch("s1", rid=f"turn-{turn}", prompt_len=100, now=float(turn))
    state = registry.get("s1")
    assert len(state.gaps) == SessionRegistry.GAP_WINDOW
    # 滑窗保留最近的间隔（每轮间隔恒为 1.0，重点是数量被夹住）
    assert state.gaps == [1.0] * SessionRegistry.GAP_WINDOW


def test_promote_private_marks_session():
    registry = SessionRegistry()
    state = registry.promote_private("s1")
    assert state.session_type is SessionType.PRIVATE
    # 幂等：重复晋升不出错、不重复建状态
    again = registry.promote_private("s1")
    assert again is state
    assert len(registry) == 1


def test_promote_private_none_session_is_noop():
    registry = SessionRegistry()
    assert registry.promote_private(None) is None
    assert len(registry) == 0


def test_promote_private_gap_only_from_ghost_path():
    """gap_s 只从 Ghost 路径传入：给了就记（非负），不给不记。"""
    registry = SessionRegistry()
    state = registry.promote_private("s1", gap_s=12.5, now=100.0)
    assert state.gaps == [12.5]
    assert state.last_active == 100.0

    # 缓存内命中不传 gap：轮间隔由 touch 按请求流采样，不重复记
    state = registry.promote_private("s1", gap_s=None, now=101.0)
    assert state.gaps == [12.5]

    # 负 gap 是脏数据，不进滑窗
    state = registry.promote_private("s1", gap_s=-1.0)
    assert state.gaps == [12.5]


def test_promote_private_gap_window_is_bounded():
    registry = SessionRegistry()
    for i in range(SessionRegistry.GAP_WINDOW + 3):
        registry.promote_private("s1", gap_s=float(i))
    assert len(registry.get("s1").gaps) == SessionRegistry.GAP_WINDOW


def test_promote_private_never_moves_last_active_backwards():
    registry = SessionRegistry()
    registry.touch("s1", rid="r1", prompt_len=10, now=50.0)
    state = registry.promote_private("s1", now=10.0)
    assert state.last_active == 50.0, "last_active 只前进不后退"


def test_attach_and_charge_track_gap():
    registry = SessionRegistry()
    registry.touch("s1", rid="r1", prompt_len=100, now=1.0)
    registry.attach("s1", 150)

    class Node:
        session_id = "s1"
        value = [0] * 150

    registry.charge(Node())
    state = registry.get("s1")
    # d 截断到 L=100；node_count 递减
    assert state.d == 100
    assert state.node_count == 0
    assert state.charged == 150


def test_probe_on_charge_sees_untruncated_gap():
    """探针必须在 d 截断到 L 之前回调（截断后 d > L + slack 的告警将不可达）。"""
    seen = []

    class Probe(SessionProbe):
        def on_charge(self, node, state, num_tokens):
            seen.append((state.d, state.L, num_tokens))

    registry = SessionRegistry(probe=Probe())
    registry.touch("s1", rid="r1", prompt_len=100, now=1.0)
    registry.attach("s1", 150)

    class Node:
        session_id = "s1"
        value = [0] * 150

    registry.charge(Node())
    assert seen == [(150, 100, 150)], "on_charge 必须看到截断前的原始 d"
    assert registry.get("s1").d == 100


def test_charge_without_session_id_is_noop():
    registry = SessionRegistry()

    class Node:
        session_id = None
        value = [0] * 10

    registry.charge(Node())
    assert len(registry) == 0


def test_sweep_reaps_idle_sessions():
    registry = SessionRegistry(idle_ttl=100.0, empty_grace=30.0)
    # 两条会话都有节点驻留：只可能被 idle_ttl 回收，隔离掉 empty_grace 分支
    registry.touch("old", rid="r1", prompt_len=10, now=0.0)
    registry.attach("old", 10)
    registry.touch("fresh", rid="r2", prompt_len=10, now=150.0)
    registry.attach("fresh", 10)
    dead = registry.sweep(now=200.0)
    assert dead == 1
    assert registry.get("old") is None
    assert registry.get("fresh") is not None


def test_sweep_reaps_empty_sessions_after_grace():
    """节点全被逐出且过了 empty_grace 宽限期的会话被回收；有节点的免死。"""
    registry = SessionRegistry(idle_ttl=10_000.0, empty_grace=30.0)
    registry.touch("empty", rid="r1", prompt_len=10, now=0.0)
    registry.touch("loaded", rid="r2", prompt_len=10, now=0.0)
    registry.attach("loaded", 10)

    dead = registry.sweep(now=100.0)
    assert dead == 1
    assert registry.get("empty") is None
    assert registry.get("loaded") is not None, "仍有节点驻留的会话不受宽限期回收"


def test_clear_empties_the_ledger():
    registry = SessionRegistry()
    registry.touch("s1", rid="r1", prompt_len=10, now=1.0)
    registry.clear()
    assert len(registry) == 0
    assert registry.summary()["sessions"] == 0
