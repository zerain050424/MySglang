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


def main():
    test_evict_writes_ghost()
    test_cross_session_ghost_hit()
    test_same_session_ghost_hit()
    test_effective_lat()
    test_ghost_fifo_bound()
    if FAILS:
        print(f"\n{len(FAILS)} FAILED")
        return 1
    print("\nALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
