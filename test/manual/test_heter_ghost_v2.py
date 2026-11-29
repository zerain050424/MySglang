"""S3-heter 核心语义契约测试（不需要 GPU / 完整 sglang 导入链）。

钉住六件事（对应 DESIGN_PLAN Batch 5 的六条核心断言）：

1. Stage 0 非老化 QTRANS 淘汰写入 Ghost；老化死链淘汰**不**写入 Ghost；
2. 跨会话 Ghost 命中：前缀切分升 QSTRUCT + reuse_cross=1 + share_of>=2，
   后缀留 QTRANS，且会话不晋升；
3. 同会话 Ghost 命中：前缀升 QPRIVATE + reuse_count=1 + 会话晋升 PRIVATE
   + gaps 写入 now - ghost.ts；
4. 已晋升 PRIVATE 会话的 Turn 2+ 新尾块直通 Stage 1（is_one_shot == False）；
5. PricedFallback._effective_lat：QPRIVATE 按 clip(median(gaps), 7.5, 360)
   连续缩放（|gaps| >= 1 即生效），QSTRUCT 按 min(4.0, 1+ln(1+share)) 缩放；
6. Ghost 超过 ratio × capacity 后 FIFO 淘汰最老条目。

装载手法同 test_reuse_count.py：重依赖 stub 顶掉，`python/` 下模块按路径装载。
跑法：
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD/python python3 test/manual/test_heter_ghost_v2.py
"""

import importlib.util
import os
import sys
import types
from array import array
from types import SimpleNamespace

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
_PY = os.path.join(_ROOT, "python")
_CACHE_DIR = os.path.join(_PY, "sglang", "srt", "mem_cache")
_HC_DIR = os.path.join(_CACHE_DIR, "heter_cache")

FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print(f"  FAIL  {msg}")
    else:
        print(f"  ok    {msg}")
    return cond


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _stub_package(name):
    module = types.ModuleType(name)
    module.__path__ = []
    sys.modules[name] = module
    return module


def _stub_module(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


for _pkg in (
    "sglang",
    "sglang.srt",
    "sglang.srt.mem_cache",
    "sglang.srt.mem_cache.heter_cache",
    "sglang.srt.observability",
    "sglang.srt.mem_cache.unified_cache",
):
    _stub_package(_pkg)

_stub_module("sglang.srt.mem_cache.allocator", BaseTokenToKVPoolAllocator=object)
_stub_module("sglang.srt.mem_cache.memory_pool", ReqToTokenPool=object)
_stub_module("sglang.srt.mem_cache.unified_cache.component_type", ComponentType=object)
_stub_module(
    "sglang.srt.observability.metrics_collector",
    SchedulerMetricsCollector=object,
    STAT_LOGGER_ROLE_RADIX_CACHE="radix_cache",
    RadixCacheMetricsCollector=object,
    radix_cache_metric_labels=lambda *a, **k: {},
    resolve_collector_class=lambda *a, **k: object,
)
_stub_module(
    "sglang.srt.runtime_context",
    get_observability=lambda: None,
    get_parallel=lambda: None,
)
_stub_module(
    "sglang.srt.mem_cache.registry",
    register_radix_cache_backend=lambda *a, **k: None,
)
_stub_module("sglang.srt.mem_cache.events", KVCacheEventRecorder=object)

hu = _load("sglang.srt.mem_cache.heter_cache.utils", os.path.join(_HC_DIR, "utils.py"))
ghost_mod = _load(
    "sglang.srt.mem_cache.heter_cache.ghost", os.path.join(_HC_DIR, "ghost.py")
)
_load("sglang.srt.mem_cache.heter_cache.selector", os.path.join(_HC_DIR, "selector.py"))
_load(
    "sglang.srt.mem_cache.heter_cache.node_share", os.path.join(_HC_DIR, "node_share.py")
)
_load("sglang.srt.mem_cache.heter_cache.override", os.path.join(_HC_DIR, "override.py"))
_load(
    "sglang.srt.mem_cache.heter_cache.regret_gate",
    os.path.join(_HC_DIR, "regret_gate.py"),
)
_load(
    "sglang.srt.mem_cache.heter_cache.bench_bridge",
    os.path.join(_HC_DIR, "bench_bridge.py"),
)
ep = _load(
    "sglang.srt.mem_cache.evict_policy", os.path.join(_CACHE_DIR, "evict_policy.py")
)

_stub_module(
    "sglang.srt.mem_cache.utils",
    get_eviction_strategy=lambda policy, config=None: ep.HeterCacheStrategy(
        **(config or {})
    ),
    split_node_hash_value=lambda h, n, p: (None, None),
)
_stub_module("sglang.srt.mem_cache.cache_init_params", CacheInitParams=object)
bpc = _load(
    "sglang.srt.mem_cache.base_prefix_cache",
    os.path.join(_CACHE_DIR, "base_prefix_cache.py"),
)
rc = _load("sglang.srt.mem_cache.radix_cache", os.path.join(_CACHE_DIR, "radix_cache.py"))

import torch  # stub 装配完之后再引，避免提前拉起无关模块


def _make_cache(clock, *, ghost_capacity=100000, share_config=None):
    """最小可用 RadixCache + 真 HeterCacheStrategy（共享虚拟时钟）。"""
    hu.SessionRegistry.reset_global()
    strategy = ep.HeterCacheStrategy(
        share=share_config or {}, now=lambda: clock["t"]
    )
    strategy.use_clock(lambda: clock["t"])

    cache = rc.RadixCache.__new__(rc.RadixCache)
    cache._now = lambda: clock["t"]
    cache.page_size = 1
    cache.is_eagle = False
    cache.disable = False
    cache._heter = strategy
    cache._hit_recorder = None
    cache._s3_fifo = None
    cache._tlru_bookkeeping = False
    cache.share_on_hit = strategy.node_share.on_hit
    cache.share_on_split = strategy.node_share.on_inserted
    cache.session_registry = strategy.session_registry
    cache.evictable_leaves = set()
    cache.evictable_size_ = 0
    cache.protected_size_ = 0
    cache.kv_events = SimpleNamespace(
        record_store=lambda *a, **k: None,
        record_remove=lambda *a, **k: None,
        record_all_cleared=lambda *a, **k: None,
    )
    cache.root_node = rc.TreeNode()
    cache.root_node.key = rc.RadixKey(array("q"), None)
    cache.root_node.value = []
    cache.root_node.lock_ref = 1
    strategy.ghost.bind_capacity(ghost_capacity, 1)
    return cache, strategy


def _insert(cache, tokens, session_id):
    return cache.insert(
        bpc.InsertParams(
            key=rc.RadixKey(array("q", tokens), None),
            value=torch.arange(len(tokens), dtype=torch.int64),
            session_id=session_id,
        )
    )


def _find_leaf(cache, tokens):
    """按内容走树找到叶子（断言用）。"""
    node = cache.root_node
    key = rc.RadixKey(array("q", tokens), None)
    while len(key) > 0:
        ck = key.child_key(cache.page_size)
        if ck not in node.children:
            return None
        child = node.children[ck]
        prefix_len = child.key.match(key, page_size=cache.page_size)
        key = key[prefix_len:]
        node = child
    return node


# ---------------------------------------------------------------------------
# 1. Stage 0 淘汰写 Ghost：非老化写入、老化死链不写
# ---------------------------------------------------------------------------
def test_evict_writes_ghost():
    print("[1] Stage 0 淘汰的 Ghost 写入规则")
    clock = {"t": 1000.0}
    cache, st = _make_cache(
        clock, share_config={"ageing_mode": "queue_ttl"}
    )

    # 非老化 QTRANS 未复用节点 → one_shot 且非老化 → 写 Ghost
    _insert(cache, list(range(64)), "s1")
    node = _find_leaf(cache, list(range(64)))
    check(st.is_one_shot(node), "未复用 QTRANS 立即进 one-shot 带（无豁免期）")
    before = st.ghost.stats()["ghost_entries"]
    st.record_evict(node)
    check(
        st.ghost.stats()["ghost_entries"] > before,
        "非老化 Stage 0 淘汰写入 Ghost",
    )

    # 老化死链（queue_ttl 口径下 private 超 TTL）→ 不写 Ghost
    clock["t"] = 5000.0
    _insert(cache, list(range(1000, 1064)), "s2")
    aged = _find_leaf(cache, list(range(1000, 1064)))
    aged.queue_tag = hu.HeterCacheNodeTag.QPRIVATE
    aged.last_access_time = 1000.0  # 4000s 前，远超 private ttl 1800s
    check(st.is_aged(aged) and st.is_one_shot(aged), "构造的老化死链确为 aged one-shot")
    before = st.ghost.stats()["ghost_entries"]
    st.record_evict(aged)
    check(
        st.ghost.stats()["ghost_entries"] == before,
        "老化死链淘汰不写入 Ghost",
    )


# ---------------------------------------------------------------------------
# 2. 跨会话 Ghost 命中：切分 + QSTRUCT + 共享回填，会话不晋升
# ---------------------------------------------------------------------------
def test_cross_session_ghost_hit():
    print("[2] 跨会话 Ghost 命中")
    clock = {"t": 1000.0}
    cache, st = _make_cache(clock)

    # s1 的 64 token 前缀被淘汰进 Ghost
    _insert(cache, list(range(64)), "s1")
    victim = _find_leaf(cache, list(range(64)))
    st.record_evict(victim)
    cache._delete_leaf(victim)
    clock["t"] = 1100.0

    # s2 写入同前缀的 192 token → 命中前 64，切分
    _insert(cache, list(range(192)), "s2")
    prefix = _find_leaf(cache, list(range(64)))
    suffix = _find_leaf(cache, list(range(192)))
    check(prefix is not None and suffix is not None and prefix is not suffix,
          "Ghost 命中处发生就地切分")
    check(prefix.queue_tag is hu.HeterCacheNodeTag.QSTRUCT, "前缀升 QSTRUCT")
    check(prefix.reuse_cross == 1, "前缀回填 reuse_cross=1")
    check(st.node_share.share_of(prefix) >= 2, "共享账本回填 share>=2")
    check(suffix.queue_tag is hu.HeterCacheNodeTag.QTRANS, "后缀留 QTRANS")
    reg = st.session_registry
    s2 = reg.get("s2")
    check(
        s2 is None or s2.session_type is hu.SessionType.TRANS,
        "跨会话复用不晋升会话",
    )
    # 切分账目：总 token 不变，前缀不在可驱逐叶子里
    check(cache.evictable_size_ == 192, "evictable_size_ 账目精确（192）")
    check(prefix not in cache.evictable_leaves, "前缀不是叶子")
    check(suffix in cache.evictable_leaves, "后缀是叶子")
    # 已晋升的前缀不再是 one-shot
    check(not st.is_one_shot(prefix), "QSTRUCT 前缀不进 one-shot 带")


# ---------------------------------------------------------------------------
# 3. 同会话 Ghost 命中：QPRIVATE + reuse_count + 会话晋升 + gap 回填
# ---------------------------------------------------------------------------
def test_same_session_ghost_hit():
    print("[3] 同会话 Ghost 命中")
    clock = {"t": 1000.0}
    cache, st = _make_cache(clock)

    _insert(cache, list(range(128)), "s1")
    victim = _find_leaf(cache, list(range(128)))
    st.record_evict(victim)  # ghost ts = 1000
    cache._delete_leaf(victim)

    clock["t"] = 1130.0  # 130s 后同会话回来
    _insert(cache, list(range(128)), "s1")
    node = _find_leaf(cache, list(range(128)))
    check(node.queue_tag is hu.HeterCacheNodeTag.QPRIVATE, "同会话命中升 QPRIVATE")
    check(node.reuse_count == 1, "回填 reuse_count=1")
    s1 = st.session_registry.get("s1")
    check(s1 is not None and s1.session_type is hu.SessionType.PRIVATE,
          "会话晋升 PRIVATE")
    check(s1.gaps and abs(s1.gaps[-1] - 130.0) < 1e-9,
          f"gaps 写入 now-ghost.ts=130，实际 {s1.gaps}")

    # ------------------------------------------------------------------
    # 4. Turn 2+ 新尾块直通 Stage 1
    # ------------------------------------------------------------------
    print("[4] PRIVATE 会话新尾块直通 Stage 1")
    clock["t"] = 1200.0
    _insert(cache, list(range(128)) + [7] * 64, "s1")
    tail = _find_leaf(cache, list(range(128)) + [7] * 64)
    check(tail.queue_tag is hu.HeterCacheNodeTag.QPRIVATE,
          "Turn 2+ 新尾块出生即 QPRIVATE")
    check(not st.is_one_shot(tail), "直通 Stage 1：不进 one-shot 带")


# ---------------------------------------------------------------------------
# 5. Stage 1 连续时间尺度公式
# ---------------------------------------------------------------------------
def test_effective_lat():
    print("[5] _effective_lat 连续时间尺度")
    clock = {"t": 10000.0}
    cache, st = _make_cache(clock)
    fb = st.priced_fallback

    # private：gaps=[100] → tau=clip(100, 7.5, 360)=100；闲置 50s →
    # eff = now - (120/100)*50 = now - 60
    st.session_registry.promote_private("sp", gap_s=100.0, now=clock["t"])
    node = rc.TreeNode()
    node.session_id = "sp"
    node.last_access_time = clock["t"] - 50.0
    eff = fb._effective_lat(node, "private", clock["t"])
    check(abs(eff - (clock["t"] - 60.0)) < 1e-9, f"private tau=100 缩放，got {eff}")

    # private：clip 下界 7.5
    st.session_registry.promote_private("sq", gap_s=1.0, now=clock["t"])
    node2 = rc.TreeNode()
    node2.session_id = "sq"
    node2.last_access_time = clock["t"] - 50.0
    eff2 = fb._effective_lat(node2, "private", clock["t"])
    check(abs(eff2 - (clock["t"] - (120.0 / 7.5) * 50.0)) < 1e-9,
          f"private tau clip 到 7.5，got {eff2}")

    # struct：share=2 → tau=120*min(4, 1+ln(3))
    import math

    node3 = rc.TreeNode()
    node3.session_id = "owner"
    node3.last_access_time = clock["t"] - 50.0
    st.node_share.on_hit(node3, "x1")
    st.node_share.on_hit(node3, "x2")
    tau = 120.0 * min(4.0, 1.0 + math.log1p(2))
    eff3 = fb._effective_lat(node3, "struct", clock["t"])
    check(abs(eff3 - (clock["t"] - (120.0 / tau) * 50.0)) < 1e-9,
          f"struct 共享度对数加成 tau={tau:.2f}，got {eff3}")

    # 无样本 private 回退 tau_ref（不缩放）
    node4 = rc.TreeNode()
    node4.session_id = "no-such-session"
    node4.last_access_time = clock["t"] - 50.0
    eff4 = fb._effective_lat(node4, "private", clock["t"])
    check(abs(eff4 - node4.last_access_time) < 1e-9, "无 gaps 样本回退 tau_ref")


# ---------------------------------------------------------------------------
# 6. Ghost FIFO 容量淘汰
# ---------------------------------------------------------------------------
def test_ghost_fifo_bound():
    print("[6] Ghost FIFO 容量界限")
    clock = {"t": 1000.0}
    cache, st = _make_cache(clock, ghost_capacity=200)
    check(st.ghost.capacity_tokens == 200, "ghost 容量绑定 200")

    _insert(cache, [1] * 128, "old")
    st.record_evict(_find_leaf(cache, [1] * 128))
    _insert(cache, [2] * 128, "new")
    clock["t"] = 1001.0
    st.record_evict(_find_leaf(cache, [2] * 128))
    stats = st.ghost.stats()
    check(stats["ghost_tokens"] <= 200, f"总量被容量压住，got {stats['ghost_tokens']}")
    check(stats["ghost_fifo_drops"] >= 1, "最老条目被 FIFO 淘汰")

    # old 内容不再命中；new 内容可命中
    m, _, _ = st.ghost.match_prefix(_find_leaf(cache, [1] * 128))
    check(m == 0, "被淘汰的 old 指纹不再命中")
    m, sid, _ = st.ghost.match_prefix(_find_leaf(cache, [2] * 128))
    check(m > 0 and sid == "new", "new 指纹可命中")


# ---------------------------------------------------------------------------
# 7. 回归：完整请求周期 match_prefix -> touch -> insert 不污染 gaps；
#    Ghost bind_capacity 重算步长；消费后重写不被旧 FIFO 误删
# ---------------------------------------------------------------------------
def test_regressions():
    print("[7] 回归：gaps 采样 / bind_capacity 步长 / Ghost seq 防误删")
    # 7a. 缓存内同会话命中：promote_private 不得提前覆写 st.last_active
    clock = {"t": 100.0}
    cache, st = _make_cache(clock)
    cache.session_registry.touch("slow", rid="r1", prompt_len=64)
    _insert(cache, list(range(64)), "slow")

    # Turn 2 在 120s 后到达，match_prefix 命中，2s 后落盘 touch
    clock["t"] = 220.0
    req2 = SimpleNamespace(rid="r2", session_id="slow")
    cache.match_prefix(
        bpc.MatchPrefixParams(
            key=rc.RadixKey(array("q", list(range(64))), None),
            req=req2,
        )
    )
    clock["t"] = 222.0
    cache.session_registry.touch("slow", rid="r2", prompt_len=128)
    s_slow = cache.session_registry.get("slow")
    check(
        s_slow is not None
        and s_slow.session_type is hu.SessionType.PRIVATE
        and len(s_slow.gaps) == 1
        and abs(s_slow.gaps[0] - 122.0) < 1e-9,
        f"缓存内命中后 touch 仍记录真实轮间隔 122s，实际 {getattr(s_slow, 'gaps', None)}",
    )

    # 7b. 同会话 Ghost 命中（会话尚在 empty_grace 内未被 sweep）：touch + insert 不双记 gap
    clock["t"] = 500.0
    cache2, st2 = _make_cache(clock)
    cache2.session_registry.touch("s_grace", rid="g1", prompt_len=64)
    _insert(cache2, list(range(64)), "s_grace")
    v = _find_leaf(cache2, list(range(64)))
    st2.record_evict(v)
    cache2._delete_leaf(v)

    clock["t"] = 530.0  # 30s < empty_grace(60s)，st 仍在注册表
    cache2.session_registry.touch("s_grace", rid="g2", prompt_len=64)
    _insert(cache2, list(range(64)), "s_grace")
    sg = cache2.session_registry.get("s_grace")
    check(
        sg is not None
        and sg.session_type is hu.SessionType.PRIVATE
        and len(sg.gaps) == 1
        and abs(sg.gaps[0] - 30.0) < 1e-9,
        f"宽限期内 Ghost 命中不双记 gap，实际 {getattr(sg, 'gaps', None)}",
    )

    # 7c. bind_capacity 更新 page_size 后重算 _step（非 64 约数/倍数如 48/96）
    g = ghost_mod.HeterGhostQueue(ratio=1.0, page_size=1, max_chunk_tokens=64)
    g.bind_capacity(1000, page_size=48)
    check(g._step == 48, f"page_size=48 时 _step 重算为 48，实际 {g._step}")
    g.bind_capacity(1000, page_size=96)
    check(g._step == 96, f"page_size=96 时 _step 重算为 96，实际 {g._step}")

    # 7d. 消费后同键重写：旧 FIFO 弹出不得误删新写入的 GhostEntry
    clock["t"] = 1000.0
    cache3, st3 = _make_cache(clock, ghost_capacity=192)
    _insert(cache3, [9] * 64, "a")
    na = _find_leaf(cache3, [9] * 64)
    st3.record_evict(na)  # seq=1, tokens=64
    m, _, _ = st3.ghost.match_prefix(na)  # 消费 seq=1
    check(m == 64, "首次 Ghost 命中并消费")

    clock["t"] = 1010.0
    st3.record_evict(na)  # seq=2 重写同键, tokens=128
    _insert(cache3, [8] * 128, "b")
    nb = _find_leaf(cache3, [8] * 128)
    st3.record_evict(nb)  # seq=3, tokens=256 > 192 -> 弹出 seq=1
    m2, sid2, ts2 = st3.ghost.match_prefix(na)
    check(
        m2 == 64 and sid2 == "a" and abs(ts2 - 1000.0) < 1e-9,
        f"旧 seq=1 FIFO 弹出后 seq=2 仍可命中，got {(m2, sid2, ts2)}",
    )


def main():
    test_evict_writes_ghost()
    test_cross_session_ghost_hit()
    test_same_session_ghost_hit()
    test_effective_lat()
    test_ghost_fifo_bound()
    test_regressions()
    test_unbounded_ghost_and_cap_floor()
    test_hazard_and_weakpromo()
    if FAILS:
        print(f"\n{len(FAILS)} FAILED")
        return 1
    print("\nALL PASSED")
    return 0


# ---------------------------------------------------------------------------
# 8. 无界 Ghost（ratio=inf）与 cap_floor_by_session_L
# ---------------------------------------------------------------------------
def test_unbounded_ghost_and_cap_floor():
    print("[8] 无界 Ghost 与 private 锚按会话 L 封顶")
    # 8a. ratio=inf：capacity_tokens=None，写入永不 FIFO 淘汰
    clock = {"t": 1000.0}
    cache, st = _make_cache(clock, ghost_capacity=0)  # 先不绑
    st.ghost.ratio = float("inf")
    st.ghost.bind_capacity(200, 1)
    check(st.ghost.capacity_tokens is None, "ratio=inf 进入无界模式（limit=None）")
    _insert(cache, [1] * 128, "old")
    st.record_evict(_find_leaf(cache, [1] * 128))
    clock["t"] = 1001.0
    _insert(cache, [2] * 128, "new")
    st.record_evict(_find_leaf(cache, [2] * 128))
    stats = st.ghost.stats()
    check(stats["ghost_tokens"] == 256 and stats["ghost_fifo_drops"] == 0,
          f"无界模式零 FIFO 淘汰，got {stats}")
    m, _, _ = st.ghost.match_prefix(_find_leaf(cache, [1] * 128))
    check(m > 0, "无界模式下最老指纹仍可命中")

    # 8b. cap_floor_by_session_L=True：private 锚深按会话 L 封顶
    from sglang.srt.mem_cache.heter_cache.override import chain_leaf_key

    reg = hu.SessionRegistry(now=lambda: clock["t"])
    reg.touch("sl", rid="r1", prompt_len=4000)
    parent = rc.TreeNode()
    parent.key = rc.RadixKey(array("q", [1] * 1000), None)
    parent.value = torch.arange(1000, dtype=torch.int64)
    parent.reuse_count = 1  # 提供重读证据，罚项不被证据门清零
    parent.session_id = "sl"
    leaf = rc.TreeNode()
    leaf.key = rc.RadixKey(array("q", [2] * 500), None)
    leaf.value = torch.arange(500, dtype=torch.int64)
    leaf.session_id = "sl"
    leaf.parent = parent
    parent.children = {leaf.key.child_key(1): leaf}
    parent.parent = cache.root_node

    kw = dict(floor_tokens=8192, weight=0.02, tail_first=True, registry=reg,
              min_gaps=1, queue="private")
    k_cap = chain_leaf_key(leaf, cap_floor_by_session_L=True, **kw)
    k_uncap = chain_leaf_key(leaf, cap_floor_by_session_L=False, **kw)
    # remain=1000；capped anchor=min(8192, 4000)=4000 → penalty=0.02*3000=60
    # uncapped anchor=8192 → penalty=0.02*7192=143.84
    expect = 0.02 * (8192 - 4000)
    diff = k_uncap[0] - k_cap[0]
    check(abs(diff - expect) < 1e-9,
          f"锚深按 L 封顶后罚项差={diff:.2f}（期望 {expect:.2f}）")




# ---------------------------------------------------------------------------
# 9. hazard 罚项放大 与 weak ghost promotion
# ---------------------------------------------------------------------------
def test_hazard_and_weakpromo():
    print("[9] hazard_kappa 罚项放大 与 ghost_promo_backfill 弱晋升")
    from sglang.srt.mem_cache.heter_cache.override import chain_leaf_key

    # 9a. hazard：gaps=[50]，el=10 → S=1 → φ=1+κ；el=60（超最大间隔）→ φ=1
    clock = {"t": 1000.0}
    _, st_on = _make_cache(
        clock, share_config={}, 
    )
    # 用带 hazard 的策略重建（_make_cache 不传 regret_gate，这里手造）
    hu.SessionRegistry.reset_global()
    st_hz = ep.HeterCacheStrategy(
        share={}, regret_gate={"hazard_kappa": 2.0}, now=lambda: clock["t"]
    )
    st_hz.use_clock(lambda: clock["t"])
    fb = st_hz.priced_fallback
    reg = st_hz.session_registry
    reg.promote_private("sh", gap_s=50.0, now=990.0)
    node = rc.TreeNode()
    node.session_id = "sh"
    check(abs(fb._hazard_scale(node, "private") - 3.0) < 1e-9,
          "el=10 < min gap → 满放大 φ=3")
    clock["t"] = 1060.0
    check(abs(fb._hazard_scale(node, "private") - 1.0) < 1e-9,
          "el=70 > max gap → 回落 φ=1")
    # 9a-2. hazard_release：φ=S(el)，释放模式
    clock["t"] = 1000.0  # 复位时钟（上一段已推到 1060）
    hu.SessionRegistry.reset_global()
    st_rel = ep.HeterCacheStrategy(
        share={}, regret_gate={"hazard_release": True}, now=lambda: clock["t"]
    )
    st_rel.use_clock(lambda: clock["t"])
    fbr = st_rel.priced_fallback
    reg2 = st_rel.session_registry
    reg2.promote_private("sr", gap_s=50.0, now=990.0)
    reg2.promote_private("sr", gap_s=20.0, now=995.0)  # gaps=[50,20]，last_active=995
    noder = rc.TreeNode()
    noder.session_id = "sr"
    check(abs(fbr._hazard_scale(noder, "private") - 1.0) < 1e-9,
          "release: el=10 < min gap → φ=1 全额保护")
    clock["t"] = 1025.0  # el=35，半个间隔样本
    check(abs(fbr._hazard_scale(noder, "private") - 0.5) < 1e-9,
          "release: el=35 → φ=0.5 半释放")
    clock["t"] = 1060.0
    check(abs(fbr._hazard_scale(noder, "private") - 0.0) < 1e-9,
          "release: el=70 > max gap → φ=0 罚项归零")
    # floor 模式：过期会话保留 floor 比例的罚项
    hu.SessionRegistry.reset_global()
    st_f = ep.HeterCacheStrategy(
        share={}, regret_gate={"hazard_release": True, "hazard_release_floor": 0.5},
        now=lambda: clock["t"],
    )
    st_f.use_clock(lambda: clock["t"])
    fbf = st_f.priced_fallback
    reg3 = st_f.session_registry
    reg3.promote_private("sf", gap_s=50.0, now=990.0)
    nodef = rc.TreeNode()
    nodef.session_id = "sf"
    clock["t"] = 1060.0
    check(abs(fbf._hazard_scale(nodef, "private") - 0.5) < 1e-9,
          "release+floor: el=70 > max gap → φ=floor=0.5")
    # trust 模式：floor 随样本量从 1 线性过渡到 floor（gaps=1 → floor≈0.9375）
    hu.SessionRegistry.reset_global()
    st_t = ep.HeterCacheStrategy(
        share={}, regret_gate={"hazard_release": True, "hazard_release_floor": 0.5,
                               "hazard_release_trust": True},
        now=lambda: clock["t"],
    )
    st_t.use_clock(lambda: clock["t"])
    fbt = st_t.priced_fallback
    reg4 = st_t.session_registry
    reg4.promote_private("st", gap_s=50.0, now=990.0)  # 1 个样本
    nodet = rc.TreeNode()
    nodet.session_id = "st"
    clock["t"] = 1060.0
    expect = 1.0 - (1.0 - 0.5) * (1.0 / 8.0)
    check(abs(fbt._hazard_scale(nodet, "private") - expect) < 1e-9,
          f"release+trust: 单样本 floor 抬升到 {expect:.4f}")
    # ever 视界：闲置未超过历史最大间隔 → 全额保护；超过 → 正常释放
    hu.SessionRegistry.reset_global()
    st_e = ep.HeterCacheStrategy(
        share={}, regret_gate={"hazard_release": True, "hazard_release_floor": 0.5,
                               "hazard_release_ever": True},
        now=lambda: clock["t"],
    )
    st_e.use_clock(lambda: clock["t"])
    fbe = st_e.priced_fallback
    reg5 = st_e.session_registry
    reg5.promote_private("se", gap_s=50.0, now=990.0)   # 历史最大间隔 50s
    reg5.promote_private("se", gap_s=20.0, now=995.0)  # 滑窗=[50,20]，gap_max=50
    nodee = rc.TreeNode()
    nodee.session_id = "se"
    clock["t"] = 1035.0  # el=40 < gap_max=50（滑窗 S=0 但 ever 视界不释放）
    check(abs(fbe._hazard_scale(nodee, "private") - 1.0) < 1e-9,
          "release+ever: el=40 < 历史最大间隔 50 → 全额保护")
    clock["t"] = 1060.0  # el=65 > gap_max=50 → 正常释放
    check(abs(fbe._hazard_scale(nodee, "private") - 0.5) < 1e-9,
          "release+ever: el=65 > 历史最大间隔 50 → φ=floor=0.5")
    check(abs(fb._hazard_scale(node, "struct") - 1.0) < 1e-9,
          "struct 队列不参与 hazard")
    # κ=0（默认）恒 1
    fb0 = st_on.priced_fallback
    check(abs(fb0._hazard_scale(node, "private") - 1.0) < 1e-9,
          "hazard_kappa=0 恒 φ=1（基线行为不变）")

    # 9b. weakpromo：backfill 关闭时跨会话 Ghost 命中不回填 share_of
    clock["t"] = 2000.0
    cache_wp, st_wp = _make_cache(
        clock, share_config={"ghost_promo_backfill": False}
    )
    _insert(cache_wp, list(range(64)), "s1")
    victim = _find_leaf(cache_wp, list(range(64)))
    st_wp.record_evict(victim)
    cache_wp._delete_leaf(victim)
    clock["t"] = 2100.0
    _insert(cache_wp, list(range(192)), "s2")
    prefix = _find_leaf(cache_wp, list(range(64)))
    check(prefix.queue_tag is hu.HeterCacheNodeTag.QSTRUCT and prefix.reuse_cross == 1,
          "弱晋升仍升 QSTRUCT + reuse_cross=1")
    check(st_wp.node_share.share_of(prefix) == 0,
          "backfill=False 时 share_of 不回填")
    # 对照：默认 backfill=True 回填 share>=2
    clock["t"] = 3000.0
    cache_bf, st_bf = _make_cache(clock)
    _insert(cache_bf, list(range(64)), "s1")
    victim2 = _find_leaf(cache_bf, list(range(64)))
    st_bf.record_evict(victim2)
    cache_bf._delete_leaf(victim2)
    clock["t"] = 3100.0
    _insert(cache_bf, list(range(192)), "s2")
    prefix2 = _find_leaf(cache_bf, list(range(64)))
    check(st_bf.node_share.share_of(prefix2) >= 2,
          "backfill=True（默认）share_of>=2")


if __name__ == "__main__":
    sys.exit(main())
