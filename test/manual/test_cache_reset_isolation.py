"""缓存 reset / flush 的跨 run 隔离性。

实验加速的关键是**复用同一个 server 跑多个 seed**，每次之间调 `/flush_cache`。
`/flush_cache` 会走 `scheduler.flush_cache()` → `tree_cache.reset()`，因此
reset 必须把「上一次 run 的状态」全部清掉，否则会串味：

  SessionRegistry 的 d/L/gaps        ->  会话寿命判定与缺口观测直接读它们
  策略的 profiler / telemetry 账本   ->  [HeterCache profile] 会打印混合值
  Ghost Queue / 共享数账本            ->  上一 run 的复用证据会污染下一 run 的标签

不需要 GPU / 完整 sglang 导入链：`python/` 下模块按路径装载，重依赖用 stub
顶掉（同 test_reuse_count.py / test_heter_ghost_v2.py，见 AGENTS.md 5.2）。

Run:  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD/python python test/manual/test_cache_reset_isolation.py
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

# --- 重依赖用 stub 顶掉：这些模块的真实实现在 import 期会拉起 torch 模型栈 ---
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

hu = _load(
    "sglang.srt.mem_cache.heter_cache.utils", os.path.join(_HC_DIR, "utils.py")
)
_load("sglang.srt.mem_cache.heter_cache.ghost", os.path.join(_HC_DIR, "ghost.py"))
_load(
    "sglang.srt.mem_cache.heter_cache.selector", os.path.join(_HC_DIR, "selector.py")
)
_load(
    "sglang.srt.mem_cache.heter_cache.node_share", os.path.join(_HC_DIR, "node_share.py")
)
_load(
    "sglang.srt.mem_cache.heter_cache.override", os.path.join(_HC_DIR, "override.py")
)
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

# `mem_cache.utils` 会拉起 sglang 的 server 栈；这里只需要两个符号。
_stub_module(
    "sglang.srt.mem_cache.utils",
    get_eviction_strategy=lambda policy, config=None: ep.HeterCacheStrategy(
        **(config or {})
    ),
    split_node_hash_value=lambda h, n, p: (None, None),
)
# cache_init_params 只被 radix_cache 的构造路径用；本测试走 __new__，用空壳顶掉。
_stub_module("sglang.srt.mem_cache.cache_init_params", CacheInitParams=object)
bpc = _load(
    "sglang.srt.mem_cache.base_prefix_cache",
    os.path.join(_CACHE_DIR, "base_prefix_cache.py"),
)
rc = _load("sglang.srt.mem_cache.radix_cache", os.path.join(_CACHE_DIR, "radix_cache.py"))
hrc = _load(
    "sglang.srt.mem_cache.heter_cache.radix_cache",
    os.path.join(_HC_DIR, "radix_cache.py"),
)

import torch  # stub 装配完之后再引，避免提前拉起无关模块

HeterCacheNodeTag = hu.HeterCacheNodeTag


class FakeAllocator:
    """容量恒定的替身分配器：heter evict() 需要 size/available_size 来定 Ghost 容量。"""

    device = torch.device("cpu")

    def __init__(self, size=100000, available=None):
        self.size = size
        self._available = size if available is None else available
        self.freed = []

    def free_segment(self, indices=None, start_pos=0):
        self.freed.append(indices)

    def available_size(self):
        return self._available


def build(capacity=100000):
    """最小可用的真 HeterCacheRadixCache + 真 HeterCacheStrategy。

    会话账本每次重建（reset_global）：进程级单例是生产语义，但本测试要
    并排构造多个 cache，必须先切开，否则「fresh run」会被上一个 cache 污染。
    """
    hu.SessionRegistry.reset_global()
    strategy = ep.HeterCacheStrategy()
    alloc = FakeAllocator(size=capacity)
    cache = hrc.HeterCacheRadixCache.__new__(hrc.HeterCacheRadixCache)
    cache._now = strategy._now
    cache.page_size = 1
    cache.is_eagle = False
    cache.disable = False
    cache.device = torch.device("cpu")
    cache.eviction_strategy = strategy
    cache._heter = strategy
    cache._hit_recorder = strategy.record_hit
    cache.telemetry = strategy.telemetry
    cache._s3_fifo = None
    cache._tlru_bookkeeping = False
    cache.node_share = strategy.node_share
    cache.share_on_hit = strategy.node_share.on_hit
    cache.share_on_split = strategy.node_share.on_inserted
    cache.session_registry = strategy.session_registry
    cache._needs_capacity = True
    cache.token_to_kv_pool_allocator = alloc
    cache.evictable_leaves = set()
    cache.evictable_size_ = 0
    cache.protected_size_ = 0
    cache.metrics_collector = None
    cache.kv_events = SimpleNamespace(
        record_store=lambda *a, **k: None,
        record_remove=lambda *a, **k: None,
        record_all_cleared=lambda *a, **k: None,
    )
    strategy.ghost.bind_capacity(capacity, 1)
    cache.reset()
    return cache


def insert(cache, tokens, sid=None):
    return cache.insert(
        bpc.InsertParams(
            key=rc.RadixKey(array("q", tokens)),
            value=torch.tensor(tokens, dtype=torch.int64),
            session_id=sid,
        )
    )


def match(cache, tokens, sid=None, rid=None):
    req = SimpleNamespace(rid=rid, session_id=sid)
    return cache.match_prefix(
        bpc.MatchPrefixParams(key=rc.RadixKey(array("q", tokens)), req=req)
    )


def all_nodes(cache):
    out, stack = [], [cache.root_node]
    while stack:
        n = stack.pop()
        if n is not cache.root_node:
            out.append(n)
        stack.extend(n.children.values())
    return out


def dirty(cache):
    """模拟一次完整 run：命中 + 淘汰记账 + 插件计数。"""
    insert(cache, list(range(0, 200)), sid="sessA")
    match(cache, list(range(0, 120)), sid="sessA", rid="rid-1")
    insert(cache, list(range(0, 150)) + list(range(200, 260)), sid="sessB")
    # 真淘汰一轮：Stage 0 清未复用的 QTRANS，给 Ghost / 淘汰账本留下真实记录
    cache.evict(bpc.EvictParams(num_tokens=50))

    strategy = cache.eviction_strategy
    # 人为把记账/计数打脏（等价于一轮真实 run 之后的状态）
    strategy.profiler._total_hit_tokens["private"] = 5678.0
    strategy.profiler._total_evicted_tokens["private"] = 4321.0
    strategy.profiler._total_evicted_one_shot = 99.0
    strategy.profiler._victim_sources["priced:private"] = 777.0
    strategy.telemetry._seen_rids.add("rid-1")
    strategy.telemetry._rid_order.append("rid-1")

    # 会话账本：touch 会写 d/L
    cache.session_registry.touch("sessA", "rid-1", prompt_len=200)
    st = cache.session_registry.get("sessA")
    if st is not None:
        st.d = 777
    return strategy


def test_reset_clears_everything():
    print("[1] reset() clears session ledger, strategy counters and plugins")
    cache = build()
    strategy = dirty(cache)

    check(len(cache.session_registry) > 0, "precondition: registry has sessions")

    cache.reset()

    check(len(cache.session_registry) == 0,
          f"SessionRegistry must be empty after reset, got {len(cache.session_registry)}")
    check(not strategy.profiler._total_hit_tokens, "total hit tokens must be cleared")
    check(not strategy.profiler._total_evicted_tokens, "total evicted tokens must be cleared")
    check(strategy.profiler._total_evicted_one_shot == 0.0, "one-shot scalar must be zeroed")
    check(not strategy.profiler._victim_sources, "victim sources must be cleared")
    check(not strategy.telemetry._seen_rids and not strategy.telemetry._rid_order,
          "request dedup set must be cleared")
    check(strategy.ghost.stats()["ghost_entries"] == 0,
          f"Ghost Queue must be cleared, got {strategy.ghost.stats()}")
    check(strategy.node_share.stats()["share_counted"] == 0,
          "node share ledger must be cleared")
    check(not all_nodes(cache), "tree must be empty after reset")


def test_second_run_equals_fresh_run():
    """同一 server 上跑「run A → reset → run B」与直接新建 cache 跑 B，状态必须一致。"""
    print("[2] run A -> reset -> run B  ==  fresh cache -> run B")

    reused = build()
    dirty(reused)
    reused.reset()
    insert(reused, list(range(0, 300)), sid="sessB")
    match(reused, list(range(0, 180)), sid="sessB", rid="b-1")

    fresh = build()
    insert(fresh, list(range(0, 300)), sid="sessB")
    match(fresh, list(range(0, 180)), sid="sessB", rid="b-1")

    def fingerprint(cache):
        return sorted(
            (
                n.reuse_self,
                n.reuse_cross,
                getattr(n.queue_tag, "value", str(n.queue_tag)),
                0 if n.value is None else len(n.value),
            )
            for n in all_nodes(cache)
        )

    check(fingerprint(reused) == fingerprint(fresh),
          "tree fingerprint differs: reuse is contaminated")

    st_reused = reused.session_registry.get("sessB")
    st_fresh = fresh.session_registry.get("sessB")
    check((st_reused is None) == (st_fresh is None), "session presence differs")
    if st_reused is not None and st_fresh is not None:
        check(st_reused.d == st_fresh.d and st_reused.L == st_fresh.L,
              f"session state differs: d={st_reused.d}/{st_fresh.d} L={st_reused.L}/{st_fresh.L}")


def test_tags_rebuilt_from_scratch():
    print("[3] tags are rebuilt from scratch (no leakage of the previous run)")
    cache = build()
    insert(cache, list(range(0, 100)), sid="x")
    # 污染：把某个节点改成 QPRIVATE，模拟旧 run 的残留
    for n in all_nodes(cache):
        n.queue_tag = HeterCacheNodeTag.QPRIVATE
    cache.reset()
    insert(cache, list(range(0, 100)), sid="y")
    # 未登记会话（TRANS）的新节点出生标签必须是 QTRANS；跨会话共享只能由
    # 复用事实追认，残留标签不得带进下一 run
    bad = [n.queue_tag for n in all_nodes(cache)
           if n.queue_tag is not HeterCacheNodeTag.QTRANS]
    check(not bad, f"fresh nodes of an unknown session must be QTRANS, got {bad[:3]}")


def main():
    tests = [
        test_reset_clears_everything,
        test_second_run_equals_fresh_run,
        test_tags_rebuilt_from_scratch,
    ]
    for t in tests:
        try:
            t()
        except Exception as exc:  # noqa: BLE001
            FAILS.append(f"{t.__name__} raised {type(exc).__name__}: {exc}")
            print(f"  ERROR {t.__name__}: {type(exc).__name__}: {exc}")
    print()
    if FAILS:
        print(f"FAILED ({len(FAILS)} problems)")
        for f in FAILS:
            print("  -", f)
        return 1
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
