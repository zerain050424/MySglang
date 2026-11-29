"""HeterCacheRadixCache.evict() 淘汰循环的回归测试（不需要 torch）。

用 stub 顶替 `radix_cache` / `base_prefix_cache` / `registry` 这三个会拉起
torch 的依赖，只加载 `heter_cache/radix_cache.py` 本体，再挂一棵假树。
钉住五件事：

1. **没有 one-shot 叶子时不会崩**：Stage 1 定价必须给出候选
   （历史 bug：`victim` 初始化在循环外 + 基础候选被注释掉 → `_evict_one(None)`）。
2. **候选不跨轮复用**：每轮重新计算，已删除的节点不会被二次删除
   （历史 bug：复用上一轮 victim → 二次 `free_segment` + `_delete_leaf` 断言失败）。
3. **one-shot 永远先走**：Stage 0 硬优先于 Stage 1 定价。
4. **Stage 1 定价键生效**：同形状候选按 (eff_lat, -remain, id) 取最便宜。
5. **Ghost 容量绑定**：evict() 首次拿到非零 allocator 水位时，把
   capacity × ghost_ratio 绑进 strategy.ghost（capacity_tokens 由 0 变为非零）。

    python test/manual/test_evict_loop.py
"""

import importlib.util
import os
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, "..", "..", "python")
_HC = "sglang/srt/mem_cache/heter_cache"

FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print(f"  FAIL  {msg}")
    return cond


# --------------------------------------------------------------------------
# 用 stub 绕开 torch：只把 heter_cache_radix_cache 真正需要的东西装出来
# --------------------------------------------------------------------------


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, os.path.join(PY, relpath))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _install_stubs():
    for name in (
        "sglang",
        "sglang.srt",
        "sglang.srt.mem_cache",
        "sglang.srt.mem_cache.heter_cache",
    ):
        m = types.ModuleType(name)
        m.__path__ = []
        sys.modules[name] = m

    base = types.ModuleType("sglang.srt.mem_cache.base_prefix_cache")

    class EvictParams:
        def __init__(self, num_tokens):
            self.num_tokens = num_tokens

    class EvictResult:
        def __init__(self, num_tokens_evicted=0):
            self.num_tokens_evicted = num_tokens_evicted

    base.EvictParams = EvictParams
    base.EvictResult = EvictResult
    sys.modules[base.__name__] = base

    rc = types.ModuleType("sglang.srt.mem_cache.radix_cache")

    class RadixCache:  # 只需存在，不参与本测试
        def evict(self, params):
            raise AssertionError(
                "HeterCacheStrategy must not fall back to RadixCache.evict()"
            )

    rc.RadixCache = RadixCache
    sys.modules[rc.__name__] = rc

    reg = types.ModuleType("sglang.srt.mem_cache.registry")
    reg.register_radix_cache_backend = lambda *a, **k: None
    sys.modules[reg.__name__] = reg


# --------------------------------------------------------------------------
# 假的树 / 缓存
# --------------------------------------------------------------------------


class FakeNode:
    _next_id = 0

    def __init__(
        self,
        session_id,
        tag,
        tokens=16,
        abs_start=0,
        last_access=None,
        share_sessions=0,
        is_decode=False,
    ):
        FakeNode._next_id += 1
        self.id = FakeNode._next_id
        self.ckey = f"k{self.id}"          # 代替 RadixKey.child_key 的字典键
        self.value = [0] * tokens
        self.key = [0] * tokens
        self.session_id = session_id
        self.queue_tag = tag
        self.share_sessions = share_sessions
        self.session_bloom = 0
        self.absolute = abs_start
        self.abs_start = abs_start
        self.last_access_time = (
            time.monotonic() if last_access is None else last_access
        )
        self.hit_count = 0
        self.reuse_count = 0
        self.reuse_cross = 0
        self.is_decode = is_decode
        self.parent = None
        self.children = {}
        self.lock_ref = 0
        self.evicted = False
        self.priority = 0

    def __repr__(self):
        return f"<{self.ckey}>"


class FakeAllocator:
    """容量恒为 1000 的假分配器：evict() 需要 size/available_size 来定 Ghost 容量。"""

    size = 1000

    def __init__(self, available=800):
        self.freed = []
        self._available = available

    def free_segment(self, value, *, start_pos=0):
        self.freed.append((tuple(value), start_pos))

    def available_size(self):
        return self._available


class FakeEvents:
    def record_remove(self, node):
        pass


class FakeRadixKey:
    """供 TreeNode.key 的轻量替身：child_key 给 _delete_leaf 用，
    token_ids 给 Ghost 的内容指纹哈希（record_evict）用。"""

    def __init__(self, node):
        self._node = node
        key = node.key
        self.token_ids = list(key) if isinstance(key, list) else [0] * len(node.value)

    def child_key(self, page_size):
        return self._node.ckey

    def __len__(self):
        return len(self.token_ids)


def make_cache(cache_cls, strategy, nodes, available=800):
    cache = cache_cls.__new__(cache_cls)
    cache.disable = False
    cache.eviction_strategy = strategy
    cache.session_registry = strategy.session_registry
    cache.node_share = strategy.node_share
    # evict() 依赖这两个由 __init__ 派生的字段；假缓存需要手工接上
    cache.telemetry = strategy.telemetry
    cache._needs_capacity = True
    cache.page_size = 1
    cache.evictable_size_ = 0
    cache._hit_recorder = None
    # 后悔率账本归驱动层持有（__init__ 装配）；假缓存不启用，
    # 但字段必须在，否则 evict() 里的 stamp 钩子会 AttributeError。
    cache._regret = None
    cache._regret_source = "unknown"
    cache._now = time.monotonic
    cache.token_to_kv_pool_allocator = FakeAllocator(available=available)
    cache.kv_events = FakeEvents()
    cache.deleted = []
    cache.metrics = []
    hu = sys.modules["sglang.srt.mem_cache.heter_cache.utils"]
    cache.root_node = FakeNode(None, hu.HeterCacheNodeTag.QTRANS)
    cache.root_node.ckey = "root"
    cache.evictable_leaves = set()
    for n in nodes:
        n.parent = cache.root_node
        cache.root_node.children[n.ckey] = n
        cache.evictable_leaves.add(n)
        # _delete_leaf 会用 node.key.child_key(page_size)；假树里用轻量替身
        n.key = FakeRadixKey(n)
    return cache


def _delete_leaf(self, node):
    if node.parent is not None:
        got = node.parent.children.pop(node.ckey, None)
        assert got is node, f"double delete of {node.ckey}"
    if node in self.evictable_leaves:
        self.evictable_leaves.remove(node)
    assert node not in self.deleted, f"double delete of {node.ckey}"
    self.deleted.append(node)


def _update_eviction_metrics(self, num_evicted, start_time):
    self.metrics.append(num_evicted)


# --------------------------------------------------------------------------
# 用例
# --------------------------------------------------------------------------


def _bootstrap():
    _install_stubs()
    _load("sglang.srt.mem_cache.heter_cache.utils", f"{_HC}/utils.py")
    # evict_policy 直接依赖 selector / ghost / bench_bridge（观测装配）等
    # 子模块：它们必须先于它装载，否则包路径被 stub 掉后无法按名解析。
    _load("sglang.srt.mem_cache.heter_cache.ghost", f"{_HC}/ghost.py")
    _load("sglang.srt.mem_cache.heter_cache.selector", f"{_HC}/selector.py")
    _load("sglang.srt.mem_cache.heter_cache.bench_bridge", f"{_HC}/bench_bridge.py")
    _load("sglang.srt.mem_cache.heter_cache.node_share", f"{_HC}/node_share.py")
    _load("sglang.srt.mem_cache.heter_cache.regret_gate", f"{_HC}/regret_gate.py")
    _load("sglang.srt.mem_cache.heter_cache.override", f"{_HC}/override.py")
    ep = _load("sglang.srt.mem_cache.evict_policy", "sglang/srt/mem_cache/evict_policy.py")
    shc = _load("sglang.srt.mem_cache.heter_cache.radix_cache", f"{_HC}/radix_cache.py")
    cls = shc.HeterCacheRadixCache
    cls._delete_leaf = _delete_leaf
    cls.update_eviction_metrics = _update_eviction_metrics
    return ep, shc, sys.modules["sglang.srt.mem_cache.base_prefix_cache"]


def _strategy(ep, sessions, **share):
    st = ep.HeterCacheStrategy(share=share or None)
    reg = sys.modules["sglang.srt.mem_cache.heter_cache.utils"].SessionRegistry()
    hu = sys.modules["sglang.srt.mem_cache.heter_cache.utils"]
    for sid, stype in sessions.items():
        reg._sessions[sid] = hu.SessionState(session_id=sid, session_type=stype)
    st.session_registry = reg
    return st


def _seed_share(st, node, n):
    """把节点的跨会话共享数直接记进共享数账本（share_of 只认这本账）。"""
    for i in range(n):
        st.node_share.on_hit(node, f"seed-{id(node)}-{i}")


def test_no_one_shot_leaves_does_not_crash(ep, shc, base):
    """历史 P0：没有 one-shot 叶子时 victim 曾是 None / 陈旧节点。"""
    print("[1] no one-shot leaves: Stage 1 priced path still yields a victim")
    hu = sys.modules["sglang.srt.mem_cache.heter_cache.utils"]
    st = _strategy(ep, {"a1": hu.SessionType.PRIVATE})
    nodes = [
        FakeNode("a1", hu.HeterCacheNodeTag.QPRIVATE, tokens=t)
        for t in (16, 32, 48)
    ]
    cache = make_cache(shc.HeterCacheRadixCache, st, nodes)

    try:
        result = cache.evict(base.EvictParams(num_tokens=10_000))
    except Exception as exc:  # noqa: BLE001
        check(False, f"evict() raised {type(exc).__name__}: {exc}")
        return

    check(len(cache.deleted) == 3, f"all leaves evicted, got {len(cache.deleted)}")
    check(result.num_tokens_evicted == 96,
          f"released tokens, got {result.num_tokens_evicted}")
    check(st.profiler._victim_sources.get("priced:private", 0) == 96,
          f"all 96 tokens must come from Stage 1 priced, got {st.profiler._victim_sources}")
    check(not st.profiler._victim_sources.get("one_shot"),
          "no one-shot band should have been used")


def test_victim_not_reused_across_rounds(ep, shc, base):
    """历史 P0：第二轮复用上一轮已删节点 → 二次释放 / 断言失败。"""
    print("[2] victim must be recomputed every round (no double delete)")
    hu = sys.modules["sglang.srt.mem_cache.heter_cache.utils"]
    st = _strategy(ep, {"a1": hu.SessionType.PRIVATE})
    nodes = [
        FakeNode("a1", hu.HeterCacheNodeTag.QPRIVATE, tokens=16) for _ in range(4)
    ]
    cache = make_cache(shc.HeterCacheRadixCache, st, nodes)

    # 每轮只淘汰 16 token -> 必须连跑 4 轮
    for i in range(4):
        try:
            cache.evict(base.EvictParams(num_tokens=16))
        except Exception as exc:  # noqa: BLE001
            check(False, f"round {i} raised {type(exc).__name__}: {exc}")
            return
    check(len(cache.deleted) == 4, f"4 distinct victims, got {len(cache.deleted)}")
    check(len({id(n) for n in cache.deleted}) == 4, "no node evicted twice")
    check(cache.token_to_kv_pool_allocator.freed and
          len(cache.token_to_kv_pool_allocator.freed) == 4,
          f"each node freed exactly once, got {len(cache.token_to_kv_pool_allocator.freed)}")


def test_one_shot_band_first(ep, shc, base):
    """one-shot 叶子先走：不管位置深浅，一律先于受保护节点被清。"""
    print("[3] one-shot leaves are drained before protected ones")
    hu = sys.modules["sglang.srt.mem_cache.heter_cache.utils"]
    st = _strategy(
        ep,
        {"t1": hu.SessionType.TRANS, "s1": hu.SessionType.PRIVATE},
    )
    # 两个未复用的 QTRANS 节点（无豁免期，出生即 one-shot）+ 一个共享的
    # QSTRUCT 节点（受保护）
    shallow = FakeNode(
        "t1", hu.HeterCacheNodeTag.QTRANS, tokens=16, abs_start=0, last_access=1.0
    )
    deep = FakeNode(
        "t1", hu.HeterCacheNodeTag.QTRANS, tokens=16, abs_start=256, last_access=2.0
    )
    # 共享模板必须"新鲜"，否则 struct 老化 TTL 会把它降级成 one-shot。
    shared = FakeNode(
        "s1", hu.HeterCacheNodeTag.QSTRUCT, tokens=16, abs_start=0,
        last_access=time.monotonic())
    _seed_share(st, shared, st.node_share.share_min)
    check(st.is_one_shot(deep) is True, "sanity: unused trans node is one-shot")
    check(st.is_one_shot(shared) is False, "sanity: shared struct is protected")

    cache = make_cache(shc.HeterCacheRadixCache, st, [shallow, deep, shared])
    cache.evict(base.EvictParams(num_tokens=16))

    # 带内排序是 one_shot_key（LRU）：shallow 的 last_access 更早，先走
    check(cache.deleted == [shallow],
          f"LRU-oldest one-shot node must go first, got {cache.deleted}")
    check(st.profiler._victim_sources.get("one_shot") == 16,
          f"source must be 'one_shot', got {st.profiler._victim_sources}")


def test_stage1_priced_picks_cheapest(ep, shc, base):
    """只有受保护的 struct 叶子时，Stage 1 按 (eff_lat, -remain, id) 挑最便宜的那片。"""
    print("[4] Stage 1 priced: LRU-oldest protected struct leaf goes first")
    hu = sys.modules["sglang.srt.mem_cache.heter_cache.utils"]
    st = _strategy(ep, {"s1": hu.SessionType.PRIVATE})
    thr = st.node_share.share_min
    now = time.monotonic()
    old = FakeNode("s1", hu.HeterCacheNodeTag.QSTRUCT, tokens=16, last_access=now - 100)
    new = FakeNode("s1", hu.HeterCacheNodeTag.QSTRUCT, tokens=16, last_access=now - 10)
    _seed_share(st, old, thr)
    _seed_share(st, new, thr)
    cache = make_cache(shc.HeterCacheRadixCache, st, [old, new])

    cache.evict(base.EvictParams(num_tokens=16))

    check(cache.deleted == [old], f"cheapest (LRU-oldest) must be picked, got {cache.deleted}")
    check(
        st.profiler._victim_sources.get("priced:struct", 0) == 16,
        f"source must be priced:struct, got {st.profiler._victim_sources}",
    )


def test_empty_tree_is_noop(ep, shc, base):
    """空树：直接返回 0，不报错。"""
    print("[5] empty tree returns 0")
    hu = sys.modules["sglang.srt.mem_cache.heter_cache.utils"]
    st = _strategy(ep, {})
    cache = make_cache(shc.HeterCacheRadixCache, st, [])
    result = cache.evict(base.EvictParams(num_tokens=128))
    check(result.num_tokens_evicted == 0, f"got {result.num_tokens_evicted}")
    check(cache.deleted == [], "nothing to delete")


def test_aged_struct_prefix_not_cascaded(ep, shc, base):
    """老化 struct：前缀不是叶子时不动；子节点清完后**本轮也不级联**，留作下轮候选。

    级联删除已整体移除（见 ``HeterCacheRadixCache._evict_one``）：一次淘汰只释放
    一个节点，释放量可归因，且不会借 one-shot 的名义清掉别的队列的祖先。
    """
    print("[6] aged struct prefix survives; kids are evicted one per round")
    hu = sys.modules["sglang.srt.mem_cache.heter_cache.utils"]
    st = _strategy(ep, {"s1": hu.SessionType.PRIVATE}, ageing_ttl_s={"struct": 120})
    now = time.monotonic()
    prefix = FakeNode(
        "s1", hu.HeterCacheNodeTag.QSTRUCT, tokens=32, last_access=now - 700)
    kids = [
        FakeNode("s1", hu.HeterCacheNodeTag.QSTRUCT, tokens=8,
                 last_access=now - 700)
        for _ in range(2)
    ]
    for i in range(st.node_share.share_min):
        st.node_share.on_hit(prefix, f"seed-{i}")
    prefix.reuse_count = 1
    check(st.is_aged(prefix), "precondition: shared prefix is aged")

    cache = make_cache(shc.HeterCacheRadixCache, st, [])
    cache.root_node.children[prefix.ckey] = prefix
    prefix.parent = cache.root_node
    for kid in kids:
        prefix.children[kid.ckey] = kid
        kid.parent = prefix
        kid.key = FakeRadixKey(kid)
        cache.evictable_leaves.add(kid)

    result = cache.evict(base.EvictParams(num_tokens=16))
    check(result.num_tokens_evicted == 16,
          f"two kids only = 16 tokens (no cascade), got {result.num_tokens_evicted}")
    check(set(cache.deleted) == {kids[0], kids[1]},
          f"only the two kids may be evicted, got {cache.deleted}")
    check(st.node_share.aged_evicted == 0,
          f"the prefix must survive this round, aged_evicted="
          f"{st.node_share.aged_evicted}")
    check(prefix.children == {} and prefix not in cache.deleted,
          "the prefix must survive as a childless node (no cascade); "
          f"children={list(prefix.children)}, deleted={cache.deleted}")


def test_ghost_capacity_bound_on_first_evict(ep, shc, base):
    """Ghost 容量绑定：evict() 首次拿到非零 allocator 水位时，
    把 capacity × ghost_ratio 绑进 strategy.ghost（此前 capacity_tokens 恒 0，
    Ghost 静默不写入）。"""
    print("[7] first evict with a non-zero capacity binds ghost capacity")
    hu = sys.modules["sglang.srt.mem_cache.heter_cache.utils"]
    st = _strategy(ep, {"t1": hu.SessionType.TRANS})
    node = FakeNode(
        "t1", hu.HeterCacheNodeTag.QTRANS, tokens=16, last_access=time.monotonic()
    )
    check(st.ghost.capacity_tokens == 0,
          f"precondition: ghost capacity unbound, got {st.ghost.capacity_tokens}")

    cache = make_cache(shc.HeterCacheRadixCache, st, [node], available=800)
    cache.evict(base.EvictParams(num_tokens=16))

    expected = int(cache.token_to_kv_pool_allocator.size * st.share.ghost_ratio)
    check(st.ghost.capacity_tokens == expected,
          f"evict() 应把 allocator 容量绑进 ghost，got {st.ghost.capacity_tokens}, "
          f"want {expected}")
    check(cache.deleted == [node],
          f"unused QTRANS node is one-shot and must be evicted, got {cache.deleted}")
    check(st.profiler._victim_sources.get("one_shot") == 16,
          f"source must be 'one_shot', got {st.profiler._victim_sources}")


def main():
    ep, shc, base = _bootstrap()
    tests = [
        test_no_one_shot_leaves_does_not_crash,
        test_victim_not_reused_across_rounds,
        test_one_shot_band_first,
        test_stage1_priced_picks_cheapest,
        test_empty_tree_is_noop,
        test_aged_struct_prefix_not_cascaded,
        test_ghost_capacity_bound_on_first_evict,
    ]
    for t in tests:
        try:
            t(ep, shc, base)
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
