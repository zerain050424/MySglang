"""one-shot 判定与共享账本的 characterization tests（Batch 2-4 新口径）。

钉住五件事：

1. **无豁免期**：未复用的 QTRANS 节点创建即进 one-shot 带，与节点年龄、归属
   会话是否活跃、会话类型（TRANS/PRIVATE）全部无关——判定只读节点字段，
   不再查会话分类账。
2. **三类证据各自独立地把 QTRANS 节点捞出带**：
   ``reuse_count > 0``（admission match 才 +1；不用 ``hit_count``——那个计数器
   把写路径与匹配路径混在一起数，一次请求自己就能加 1）、``reuse_cross > 0``
   （跨会话命中）、``share_of(node) >= share_min``（跨会话共享数达标）。
3. **节点标签是判据本身**：非 QTRANS（QSTRUCT / QPRIVATE，含未知标签经
   ``coerce`` 回落的 QPRIVATE）节点永不因「未被复用」进带，只剩老化一条路。
4. **老化恒进带**：``is_aged`` 为真的节点无论复用证据如何都判 one-shot；
   struct 的固定 TTL 还要求共享数先达标，未共享的 struct 节点不老化。
5. **阈值同源**：``is_one_shot`` 与共享账本用同一个 ``share_min``，
   默认值来自 ``DEFAULT_SHARE_MIN``，非法值由 ShareParams 拦住。

    python test/manual/test_share_one_shot.py
"""

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "python")
)

from sglang.srt.mem_cache.evict_policy import HeterCacheStrategy  # noqa: E402
from sglang.srt.mem_cache.heter_cache.utils import (  # noqa: E402
    DEFAULT_SHARE_MIN,
    SessionRegistry,
    SessionState,
    SessionType,
    HeterCacheNodeTag,
)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    return True


class FakeNode:
    """TreeNode 的最小替身：只带 one-shot / 老化判定读的字段。"""

    def __init__(self, session_id=None, tag=HeterCacheNodeTag.QTRANS, decode=False,
                 reuse_count=0, reuse_cross=0):
        self.value = [0] * 16
        self.key = [0] * 16
        self.session_id = session_id
        self.queue_tag = tag
        self.is_decode = decode
        self.abs_start = 0
        self.last_access_time = 0.0
        self.reuse_count = reuse_count
        self.reuse_cross = reuse_cross


def make_strategy(session_types=None, *, now=None, registry=None, **share):
    """构造策略 + 私有会话账（不污染进程级单例）。

    session_types: {sid: SessionType}，预注册进账本；新口径下 one-shot 判定
    不读会话账，只有老化判定（session_life 模式）会查它。
    now: 时间源注入（老化 TTL / 会话寿命用假时钟控制）；registry 可整体替换
    策略自带的账本。
    """
    st = HeterCacheStrategy(share=share or None, now=now)
    reg = registry if registry is not None else SessionRegistry(now=now)
    for sid, stype in (session_types or {}).items():
        reg._sessions[sid] = SessionState(session_id=sid, session_type=stype)
    # one-shot 与老化判据都从策略持有的会话账读证据
    st.session_registry = reg
    return st, reg


def test_unreused_qtrans_is_one_shot_immediately():
    """未复用的 QTRANS 节点立即 one-shot：无豁免期，不看会话类型与活跃度。"""
    print("[1] unreused QTRANS is one-shot immediately (no grace window)")
    clock = {"t": 1000.0}
    st, reg = make_strategy(
        {"t1": SessionType.TRANS, "p1": SessionType.PRIVATE}, now=lambda: clock["t"]
    )
    # 会话刚刚活跃过：last_active == now
    reg._sessions["t1"].last_active = clock["t"]
    reg._sessions["p1"].last_active = clock["t"]

    n = FakeNode(session_id="t1")
    n.last_access_time = clock["t"]  # 节点也是刚创建的
    check(st.is_one_shot(n) is True,
          "fresh QTRANS node of a live TRANS session must be one-shot immediately")

    # 会话已晋升 PRIVATE 也救不了出生标签为 QTRANS 的节点：判定不读会话分类
    p = FakeNode(session_id="p1")
    p.last_access_time = clock["t"]
    check(st.is_one_shot(p) is True,
          "QTRANS node of a PRIVATE session is still one-shot (session type is not consulted)")

    # 无会话证据同样立即进带：判定只读节点字段 + 共享账本
    orphan = FakeNode(session_id=None)
    check(st.is_one_shot(orphan) is True, "QTRANS node without session is one-shot")
    ghost = FakeNode(session_id="never-registered")
    check(st.is_one_shot(ghost) is True, "QTRANS node of a swept session is one-shot")


def test_qtrans_leaves_band_on_any_reuse_evidence():
    """reuse_count / reuse_cross / share 三类证据各自独立地把 QTRANS 捞出带。"""
    print("[2] QTRANS leaves the band on reuse_count / reuse_cross / share")
    st, _ = make_strategy()

    fresh = FakeNode(reuse_count=0, reuse_cross=0)
    check(st.is_one_shot(fresh) is True, "sanity: no evidence -> one-shot")

    for count in (1, 3):
        node = FakeNode(reuse_count=count)
        check(st.is_one_shot(node) is False,
              f"reuse_count={count} means re-read -> out of the band")

    for count in (1, 2):
        node = FakeNode(reuse_cross=count)
        check(st.is_one_shot(node) is False,
              f"reuse_cross={count} means cross-session hit -> out of the band")

    shared = FakeNode()
    for i in range(st.node_share.share_min):
        st.node_share.on_hit(shared, f"other-{i}")
    check(st.node_share.share_of(shared) == st.node_share.share_min,
          f"share_of, got {st.node_share.share_of(shared)}")
    check(st.is_one_shot(shared) is False,
          "share >= share_min must rescue a QTRANS node from the band")

    # 差一票不够：share = share_min - 1 仍在带内
    almost = FakeNode()
    for i in range(st.node_share.share_min - 1):
        st.node_share.on_hit(almost, f"near-{i}")
    check(st.is_one_shot(almost) is True,
          "share = share_min - 1 must stay in the band")


def test_non_qtrans_never_one_shot_unless_aged():
    """QSTRUCT / QPRIVATE（含 coerce 回落）不因「未被复用」进带，只有老化能。"""
    print("[3] non-QTRANS tags never enter the band via the reuse rule")
    st, _ = make_strategy()

    for tag in (HeterCacheNodeTag.QSTRUCT, HeterCacheNodeTag.QPRIVATE):
        n = FakeNode(tag=tag, reuse_count=0, reuse_cross=0)
        check(st.is_one_shot(n) is False,
              f"{tag.name} without any reuse evidence must not be one-shot")

    # coerce：未知 / 缺失标签回落 QPRIVATE，同样不进带
    legacy = FakeNode(tag="legacy-unknown-tag")
    check(st.node_tag(legacy) is HeterCacheNodeTag.QPRIVATE,
          "unknown tag must coerce to QPRIVATE")
    check(st.is_one_shot(legacy) is False, "coerced-QPRIVATE node is not one-shot")
    missing = FakeNode(tag=None)
    check(st.node_tag(missing) is HeterCacheNodeTag.QPRIVATE,
          "missing tag must coerce to QPRIVATE")
    check(st.is_one_shot(missing) is False, "tagless node is not one-shot")


def test_aged_always_in_band():
    """老化恒进带：复用证据翻不了案；struct 的 TTL 还要求共享数先达标。"""
    print("[4] aged nodes are always one-shot")

    # 路径 A：session_life 模式下的私有残链老化。
    # gaps=[10]*3 -> life = clip(4.0 * p90, 180, 1800) = 180s；now=200 > 180。
    # 注意：share >= share_min 或 reuse_cross > 0 的节点不受单会话终结影响，
    # 所以这条只能带 reuse_count 证据。
    clock = {"t": 200.0}
    st, reg = make_strategy({"p1": SessionType.PRIVATE}, now=lambda: clock["t"])
    state = reg._sessions["p1"]
    state.gaps = [10.0, 10.0, 10.0]
    state.last_active = 0.0

    aged = FakeNode(session_id="p1", tag=HeterCacheNodeTag.QPRIVATE, reuse_count=5)
    check(st.is_aged(aged) is True, "sanity: private residue past session life is aged")
    check(st.is_one_shot(aged) is True,
          "aged node stays one-shot even with reuse_count evidence (aged wins)")

    # 会话仍活跃时不老化、不进带
    clock["t"] = 100.0
    live = FakeNode(session_id="p1", tag=HeterCacheNodeTag.QPRIVATE)
    check(st.is_aged(live) is False, "live session -> not aged")
    check(st.is_one_shot(live) is False, "live QPRIVATE node is not one-shot")

    # 路径 B：struct 的固定 TTL（默认 3600s），且要求 share >= share_min。
    clock2 = {"t": 3600.0}
    st2, _ = make_strategy(now=lambda: clock2["t"])
    tmpl = FakeNode(tag=HeterCacheNodeTag.QSTRUCT, reuse_count=7)
    for i in range(st2.node_share.share_min):
        st2.node_share.on_hit(tmpl, f"reader-{i}")
    check(st2.is_aged(tmpl) is True,
          "shared struct template past 3600s TTL is aged")
    check(st2.is_one_shot(tmpl) is True,
          "aged struct template is one-shot despite reuse_count/share")

    clock2["t"] = 3599.0
    check(st2.is_aged(tmpl) is False, "inside the TTL the template is not aged")
    check(st2.is_one_shot(tmpl) is False, "inside the TTL the template is protected")

    # 跨会话命中的节点不受单会话终结影响：session_life 路径对 reuse_cross>0
    # 恒不老化（它只能走 struct TTL 或 queue_ttl 的老化通道）。
    clock4 = {"t": 10_000.0}
    st4, reg4 = make_strategy({"p9": SessionType.PRIVATE}, now=lambda: clock4["t"])
    st9 = reg4._sessions["p9"]
    st9.gaps = [10.0, 10.0, 10.0]
    st9.last_active = 0.0
    cross = FakeNode(session_id="p9", tag=HeterCacheNodeTag.QPRIVATE, reuse_cross=1)
    check(st4.is_aged(cross) is False,
          "reuse_cross>0 exempts the node from session-life ageing")
    check(st4.is_one_shot(cross) is False, "cross-session-hit private node survives")

    # struct TTL 的门槛：共享数不达标时 TTL 不生效（活到 3600s 之后也不算老化）
    clock3 = {"t": 7200.0}
    st3, _ = make_strategy(now=lambda: clock3["t"])
    lonely = FakeNode(tag=HeterCacheNodeTag.QSTRUCT)
    check(st3.node_share.share_of(lonely) == 0, "sanity: unshared")
    check(st3.is_aged(lonely) is False,
          "struct TTL must not fire below the share threshold")
    check(st3.is_one_shot(lonely) is False,
          "unshared struct node is not one-shot no matter how old")


def test_ledger_semantics():
    """账本语义：计数只来自「命中」；自读去重，外部命中累计到阈值即出带。"""
    print("[5] ledger: self-hit counts 1, self re-reads dedup, foreign hits accumulate")
    st, _ = make_strategy({"s1": SessionType.TRANS})
    node = FakeNode(session_id="s1")

    check(st.node_share.share_of(node) == 0, "a fresh node has no counted session")
    check(st.is_one_shot(node) is True, "share=0 QTRANS is one-shot")

    # 创建者第一次重读：计入 1
    st.node_share.on_hit(node, "s1")
    check(st.node_share.share_of(node) == 1,
          f"first self-hit must count, got {st.node_share.share_of(node)}")
    check(st.is_one_shot(node) is True, "share=1 is still one-shot")

    # 创建者后续轮次重读：去重
    for _ in range(3):
        st.node_share.on_hit(node, "s1")
    check(st.node_share.share_of(node) == 1,
          f"self re-reads must dedup, got {st.node_share.share_of(node)}")

    # 1 次外部命中即达阈值（默认 share_min=2）
    st.node_share.on_hit(node, "s2")
    check(st.node_share.share_of(node) == 2,
          f"one foreign hit must reach min, got {st.node_share.share_of(node)}")
    check(st.is_one_shot(node) is False, "shared template leaves the band")

    # 无 session 的命中不记
    orphan = FakeNode(session_id=None)
    st.node_share.on_hit(orphan, None)
    check(st.node_share.share_of(orphan) == 0,
          "hit without session must not be counted")


def test_share_min_is_single_knob():
    """share_min 是唯一旋钮：配置 / one-shot / 账本三处同值。"""
    print("[6] share_min drives config, ledger and one-shot together")
    st, _ = make_strategy(share_min=3)
    check(st.node_share.share_min == 3,
          f"share threshold must follow config, got {st.node_share.share_min}")
    check(st.share.share_min == 3, "ShareParams must carry the configured value")

    node = FakeNode()
    for k in (0, 1):
        check(st.is_one_shot(node) is True, f"share={k} < 3 must be one-shot")
        st.node_share.on_hit(node, f"o{k}")
    check(st.node_share.share_of(node) == 2,
          f"share_of, got {st.node_share.share_of(node)}")
    check(st.is_one_shot(node) is True, "share=2 is still one-shot when min=3")

    st.node_share.on_hit(node, "o2")
    check(st.node_share.share_of(node) == 3,
          f"share_of, got {st.node_share.share_of(node)}")
    check(st.is_one_shot(node) is False, "share=3 leaves the one-shot band")

    # 默认值：配置不写时回落到 DEFAULT_SHARE_MIN
    d, _ = make_strategy()
    check(d.node_share.share_min == DEFAULT_SHARE_MIN,
          "default threshold must come from DEFAULT_SHARE_MIN")
    check(DEFAULT_SHARE_MIN == 2, "documented default is 2 (sessions <= 2)")

    # 配置非法值由 ShareParams 拦住（<2 没有意义）
    try:
        HeterCacheStrategy(share={"share_min": 1})
    except ValueError as exc:
        check("share_min" in str(exc), f"unexpected message: {exc}")
    else:
        check(False, "share_min=1 must be rejected")


def main():
    tests = [
        test_unreused_qtrans_is_one_shot_immediately,
        test_qtrans_leaves_band_on_any_reuse_evidence,
        test_non_qtrans_never_one_shot_unless_aged,
        test_aged_always_in_band,
        test_ledger_semantics,
        test_share_min_is_single_knob,
    ]
    fails = []
    for t in tests:
        try:
            t()
        except Exception as exc:  # noqa: BLE001
            fails.append(f"{t.__name__}: {type(exc).__name__}: {exc}")
            print(f"  FAIL  {t.__name__}: {type(exc).__name__}: {exc}")
    print()
    if fails:
        print(f"FAILED ({len(fails)} problems)")
        for f in fails:
            print("  -", f)
        return 1
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
