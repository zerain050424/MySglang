"""Proof tests: HeterCache "offset" must be the ABSOLUTE token offset.

HeterCache 的堆键曾用 (-num_hashed_tokens, ...)（块在序列里的结束偏移）。
sglang 移植版一度用 len(node.value)（radix 片段长度）替代，那是拓扑产物、
不是序列位置。这些测试钉住位置记账语义：

  node.abs_start                     == absolute offset of the segment's first token
  node.abs_start + len(node.value)   == absolute end offset ("num_hashed_tokens")
  child.abs_start == parent.abs_start + len(parent.value)

S3-heter 重构后，本文件同时钉住三队列新口径：

  * 队列归属只看节点标签（QTRANS/QSTRUCT/QPRIVATE），没有"全局价值分"；
  * one-shot 带 = 已老化 ∪ 未复用的 QTRANS（无豁免期，不看 is_decode、
    不看会话类型）；带内排序是「老化优先，其余按访问时间升序、平票按节点 id」，
    不再按树偏移，也不再链式级联——每次裁决只释放一个节点；
  * 占用账本（_per_queue_token_count）按 trans/struct/private 三列对齐。

不需要 GPU / 完整 sglang 导入链：`python/` 下模块按路径装载，重依赖用 stub
顶掉（同 test_reuse_count.py / test_heter_ghost_v2.py，见 AGENTS.md 5.2）。

Run:  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD/python python test/manual/test_heter_cache_abs_offset.py
"""

import importlib.util
import os
import sys
import time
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
sel = _load(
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

SessionType = hu.SessionType
HeterCacheNodeTag = hu.HeterCacheNodeTag
SessionRegistry = hu.SessionRegistry
HeterCacheStrategy = ep.HeterCacheStrategy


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


def _kv_events_stub():
    return SimpleNamespace(
        record_store=lambda *a, **k: None,
        record_remove=lambda *a, **k: None,
        record_all_cleared=lambda *a, **k: None,
    )


def new_cache(page_size=1):
    """最小可用的普通 RadixCache（LRU 路径，_heter=None）。"""
    cache = rc.RadixCache.__new__(rc.RadixCache)
    cache._now = time.monotonic
    cache.page_size = page_size
    cache.is_eagle = False
    cache.disable = False
    cache.device = torch.device("cpu")
    cache._heter = None
    cache._hit_recorder = None
    cache._s3_fifo = None
    cache._tlru_bookkeeping = False
    cache.node_share = None
    cache.share_on_hit = None
    cache.share_on_split = None
    cache.session_registry = hu.SessionRegistry()
    cache.telemetry = None
    cache.evictable_leaves = set()
    cache.evictable_size_ = 0
    cache.protected_size_ = 0
    cache.metrics_collector = None
    cache.kv_events = _kv_events_stub()
    cache.reset()
    return cache


def new_heter_cache(*, share_config=None, capacity=100000):
    """最小可用的真 HeterCacheRadixCache + 真 HeterCacheStrategy。

    会话账本每次重建（reset_global），避免用例间经进程级单例串味。
    """
    hu.SessionRegistry.reset_global()
    strategy = ep.HeterCacheStrategy(share=share_config or {})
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
    cache.kv_events = _kv_events_stub()
    strategy.ghost.bind_capacity(capacity, 1)
    cache.reset()
    return cache


def ins(cache, tokens, session_id=None, decode_start=None):
    return cache.insert(
        bpc.InsertParams(
            key=rc.RadixKey(array("q", tokens)),
            value=torch.tensor(tokens, dtype=torch.int64),
            session_id=session_id,
            decode_start=decode_start,
        )
    )


def walk(cache, label):
    """Verify abs_start bookkeeping over the whole tree."""
    ok = True
    stack = [(cache.root_node, 0)]
    while stack:
        node, expected_start = stack.pop()
        got = getattr(node, "abs_start", None)
        if not check(
            got == expected_start,
            f"{label}: node(depth-tokens={expected_start}) abs_start={got}, "
            f"expected {expected_start}",
        ):
            ok = False
            continue
        for child in node.children.values():
            if child.evicted:
                continue
            # child.abs_start == this node's abs_start + len(this node's segment)
            stack.append((child, got + len(node.value)))
    return ok


def _find_len(cache, n):
    for node in cache.root_node.children.values():
        if len(node.value) == n:
            return node
    return None


def test_fresh_insert_starts_at_zero():
    print("[1] fresh insert -> abs_start == 0")
    cache = new_cache()
    ins(cache, list(range(10)))
    leaf = _find_len(cache, 10)
    check(leaf is not None, "expected a 10-token node")
    if leaf is not None:
        check(getattr(leaf, "abs_start", None) == 0, "fresh node abs_start should be 0")
    walk(cache, "fresh")


def test_split_via_insert():
    print("[2] split via second insert -> suffix abs_start == split point")
    cache = new_cache()
    ins(cache, list(range(10)))
    ins(cache, list(range(5)) + [99])
    walk(cache, "split-insert")
    mid = _find_len(cache, 5)
    check(mid is not None, "expected a 5-token prefix node after split")
    if mid is not None:
        check(mid.abs_start == 0, f"prefix node abs_start={mid.abs_start}, expected 0")
        starts = sorted(c.abs_start for c in mid.children.values())
        check(starts == [5, 5], f"suffix children abs_start={starts}, expected [5, 5]")


def test_split_via_match():
    print("[3] split via match_prefix -> same invariants")
    cache = new_cache()
    ins(cache, list(range(10)))
    cache.match_prefix(
        bpc.MatchPrefixParams(key=rc.RadixKey(array("q", list(range(5)))))
    )
    walk(cache, "split-match")
    mid = _find_len(cache, 5)
    check(mid is not None, "match should have split the 10-token node at 5")
    if mid is not None:
        check(mid.abs_start == 0, f"prefix abs_start={mid.abs_start}, expected 0")
        suffix = next(iter(mid.children.values()))
        check(suffix.abs_start == 5, f"suffix abs_start={suffix.abs_start}, expected 5")


def test_deep_tree_offsets():
    print("[4] deep chain -> offsets accumulate down the path")
    cache = new_cache()
    for n in range(1, 6):
        ins(cache, list(range(n)))
    walk(cache, "deep")
    offsets = []
    node = cache.root_node
    while node.children:
        node = next(iter(node.children.values()))
        offsets.append((node.abs_start, len(node.value)))
    check(
        offsets == [(0, 1), (1, 1), (2, 1), (3, 1), (4, 1)],
        f"chain offsets={offsets}, expected [(0,1),(1,1),(2,1),(3,1),(4,1)]",
    )


class FakeNode:
    """TreeNode 的最小替身：策略级判定读的字段 + 可 weakref（共享账本侧表）。"""

    _next_id = [0]

    def __init__(
        self,
        n_tokens=16,
        abs_start=0,
        tag=HeterCacheNodeTag.QTRANS,
        session_id=None,
        decode=False,
        reuse_count=0,
        reuse_cross=0,
        last_access=None,
    ):
        self.value = [0] * n_tokens
        self.key = [0] * n_tokens
        self.abs_start = abs_start
        self.queue_tag = tag
        self.session_id = session_id
        self.is_decode = decode
        self.last_access_time = (
            time.monotonic() if last_access is None else last_access
        )
        self.hit_count = 0
        self.reuse_count = reuse_count
        self.reuse_cross = reuse_cross
        FakeNode._next_id[0] += 1
        self.id = FakeNode._next_id[0]


def _mk_node(n_tokens, abs_start, tag=HeterCacheNodeTag.QSTRUCT):
    return FakeNode(n_tokens, abs_start, tag=tag)


def test_randomized_invariants():
    print("[7] randomized inserts (heavy sharing/splitting) keep invariants")
    import random

    for page_size in (1, 4):
        rng = random.Random(1234)
        cache = new_cache(page_size=page_size)
        for i in range(300):
            n = rng.randint(1, 40)
            toks = [rng.randint(0, 6) for _ in range(n)]
            ins(cache, toks)
            if i % 50 == 0 and not walk(cache, f"random-p{page_size}-i{i}"):
                return
        walk(cache, f"random-p{page_size}-final")
        # deepest resident node must never exceed the longest inserted sequence
        max_end = 0
        stack = [cache.root_node]
        while stack:
            node = stack.pop()
            max_end = max(max_end, getattr(node, "abs_start", 0) + (len(node.value) if node.value is not None else 0))
            stack.extend(c for c in node.children.values() if not c.evicted)
        check(max_end <= 300 * 40, f"max end offset {max_end} exploded")


def test_one_shot_still_drained_first():
    """#2 regression guard: one-shot 带（未复用的 QTRANS）必须先于一切被清。"""
    print("[10] one-shot band still drained first")
    cache = new_heter_cache()

    # 未复用的瞬态内容（出生即 QTRANS，无豁免期 -> 立即进 one-shot 带）
    ins(cache, list(range(0, 100)))
    # 跨会话共享前缀（QSTRUCT，未老化）-> 不参与 Stage 0
    r = ins(cache, list(range(9000, 9032)))
    r.last_device_node.queue_tag = HeterCacheNodeTag.QSTRUCT

    result = cache.evict(bpc.EvictParams(num_tokens=32))
    print(f"      evicted {result.num_tokens_evicted} tokens")
    check(
        result.num_tokens_evicted == 100,
        f"expected the 100-token one-shot node, got "
        f"{result.num_tokens_evicted} tokens",
    )
    survivors = [
        n
        for n in cache.evictable_leaves
        if n.queue_tag == HeterCacheNodeTag.QSTRUCT
    ]
    check(len(survivors) == 1, "the QSTRUCT node must survive")


def test_one_shot_band_orders_aged_first_then_by_access_time():
    """one-shot 带内排序新口径：老化节点最优先，其余按访问时间升序、平票按 id。

    旧口径按「树上结束偏移降序」排（对齐 HeterCache -num_hashed_tokens），
    S3-heter 后 one_shot_key 改为 (aged, last_access_time, id)：先清死链，
    再按 LRU 清瞬态内容，与树位置无关。
    """
    print("[10b] one-shot band: aged first, then by access time")
    clock = {"t": 1000.0}
    st = HeterCacheStrategy(
        share={"ageing_mode": "queue_ttl", "ageing_ttl_s": {"private": 100.0}},
        now=lambda: clock["t"],
    )
    aged = _mk_node(32, 0, tag=HeterCacheNodeTag.QPRIVATE)
    aged.last_access_time = 800.0  # 200s 前，越过 private TTL(100s) -> 老化
    older = _mk_node(32, 0, tag=HeterCacheNodeTag.QTRANS)
    older.last_access_time = 900.0
    newer = _mk_node(32, 0, tag=HeterCacheNodeTag.QTRANS)
    newer.last_access_time = 950.0

    check(st.is_one_shot(aged), "sanity: aged QPRIVATE is one-shot")
    check(st.one_shot_key(aged)[0] == 0, "aged nodes rank before the rest")
    check(
        st.one_shot_key(older) < st.one_shot_key(newer),
        "non-aged band orders by last_access_time ascending",
    )

    victim, source = sel.pick_victim(strategy=st, leaves=[newer, older, aged])
    check(
        victim is aged and source == "one_shot",
        f"selector must pick the aged node first, got source={source}",
    )
    victim, source = sel.pick_victim(strategy=st, leaves=[newer, older])
    check(
        victim is older,
        "within the non-aged band the least-recently-used node goes first",
    )


def test_one_shot_evict_releases_one_node_per_decision():
    """Stage 0 淘汰不再链式级联：每次裁决只释放一个叶子，逐轮重新仲裁。

    场景 A（分支）：共享 prompt 0..100 挂两个 response（30 / 60 token，均为
      未复用的 QTRANS -> one-shot）。带内按访问时间升序：先插入的 response(30)
      先走，再 response(60)；evict(60) 共释放 90。没有级联删除——prompt 是
      分支点，两次裁决都没轮到它，必须留在树上（子树清空后成为可驱逐叶子）。
    场景 B（锁）：锁住 prompt 后删 response，prompt 留在树上且不可驱逐。
    """
    print("[10c] one-shot eviction releases one node per decision (no cascade)")

    # ---- 场景 A：分支点 ----
    cache = new_heter_cache()
    ins(cache, list(range(0, 100)))
    ins(cache, list(range(0, 130)), decode_start=100)
    ins(cache, list(range(0, 100)) + list(range(500, 560)), decode_start=100)
    prompt = _find_node(cache, lambda n: len(n.value) == 100)
    check(prompt is not None and len(prompt.children) == 2,
          f"prompt 应挂两个 response, got {len(prompt.children) if prompt else None}")

    result = cache.evict(bpc.EvictParams(num_tokens=60))
    print(f"      [branch] evicted {result.num_tokens_evicted} tokens")
    check(result.num_tokens_evicted == 90,
          f"两段 response 应按访问序逐个释放(30+60=90), got {result.num_tokens_evicted}")
    prompt = _find_node(cache, lambda n: len(n.value) == 100)
    check(prompt is not None and len(prompt.children) == 0,
          "共享 prompt（分支点）不得被连带删除")
    check(prompt is not None and prompt in cache.evictable_leaves,
          "子树清空后 prompt 自己成为可驱逐叶子")

    # ---- 场景 B：上锁 ----
    cache = new_heter_cache()
    ins(cache, list(range(0, 100)))
    ins(cache, list(range(0, 130)), decode_start=100)
    prompt = _find_node(cache, lambda n: len(n.value) == 100)
    cache.inc_lock_ref(prompt)

    result = cache.evict(bpc.EvictParams(num_tokens=30))
    print(f"      [lock] evicted {result.num_tokens_evicted} tokens")
    check(result.num_tokens_evicted == 30,
          f"锁处必须停：只删 response(30), got {result.num_tokens_evicted}")
    prompt = _find_node(cache, lambda n: len(n.value) == 100)
    check(prompt is not None and prompt.lock_ref == 1,
          "上锁的 prompt 不得被连带删除")
    check(len(cache.evictable_leaves) == 0,
          f"锁下的树不可淘汰, evictable={len(cache.evictable_leaves)}")


def _find_node(cache, pred):
    stack = [cache.root_node]
    while stack:
        n = stack.pop()
        if n is not cache.root_node and pred(n):
            return n
        stack.extend(n.children.values())
    return None


def test_queue_and_band_are_orthogonal():
    """profile 口径：队列归属 与 淘汰带 是两个正交维度。

    新口径下：
      - queue：节点标签（QTRANS/QSTRUCT/QPRIVATE）决定记账归属，node_tag 是
        公开 API；
      - one-shot：已老化 ∪ 未复用的 QTRANS——不看 is_decode、不看会话类型。
        QTRANS 拿到任一复用证据（reuse_count / reuse_cross / 共享数达标）即出带；
        QSTRUCT / QPRIVATE 永不因「未被复用」进带，只剩老化一条路。
    """
    print("[18] queue attribution vs eviction band must be orthogonal")
    st = HeterCacheStrategy()
    st.session_registry = SessionRegistry()

    fresh = _mk_node(32, 0, tag=HeterCacheNodeTag.QTRANS)
    resp = _mk_node(32, 32, tag=HeterCacheNodeTag.QTRANS)
    resp.is_decode = True
    resp.reuse_count = 1  # 多轮 response：被下一轮 prompt 重读过
    shared_trans = _mk_node(32, 0, tag=HeterCacheNodeTag.QTRANS)
    # 被 >= share_min 个不同会话命中过：共享证据达标，退出 one-shot 带
    st.node_share.on_hit(shared_trans, "ext-1")
    st.node_share.on_hit(shared_trans, "ext-2")
    struct_cold = _mk_node(32, 0, tag=HeterCacheNodeTag.QSTRUCT)
    priv = _mk_node(32, 0, tag=HeterCacheNodeTag.QPRIVATE)
    priv.is_decode = True

    check(st.node_tag(fresh) is HeterCacheNodeTag.QTRANS, "node_tag returns the tag")
    check(st.is_one_shot(fresh), "未复用的 QTRANS 立即 one-shot（无豁免期）")
    check(
        not st.is_one_shot(resp),
        "多轮 response（reuse_count>0）出带：is_decode 本身不再决定归属",
    )
    check(
        not st.is_one_shot(shared_trans),
        "QTRANS 一旦被 >=share_min 个外部会话复用就不再是一次性内容",
    )
    check(
        not st.is_one_shot(struct_cold),
        "QSTRUCT 永不因未复用进带（只剩老化一条路）",
    )
    check(
        not st.is_one_shot(priv),
        "QPRIVATE decode 段留在 private 队列，不进 one-shot 带",
    )


def test_queue_occ_accounting_adds_up():
    """占用统计：每个队列的 total/one_shot 必须与插入量对得上（三队列口径）。

    one-shot 判定不读会话分类，所以插入不需要预登记会话：
    private 整行可调度；trans 未复用整行 one-shot；struct 未老化恒为非 one-shot。
    """
    print("[19] queue occupancy accounting must add up")
    cache = new_heter_cache()

    def ins_tagged(tokens, tag):
        result = ins(cache, tokens)
        result.last_device_node.queue_tag = tag
        return result.last_device_node

    ins_tagged(list(range(0, 1000)), HeterCacheNodeTag.QPRIVATE)
    ins_tagged(list(range(0, 2000)), HeterCacheNodeTag.QPRIVATE)
    ins_tagged(list(range(5000, 5100)), HeterCacheNodeTag.QTRANS)
    shared = ins_tagged(list(range(9000, 9100)), HeterCacheNodeTag.QSTRUCT)
    # 把 struct 前缀标记成「已被足够多外部会话复用」：它应退出 one-shot 带
    ns = cache.eviction_strategy.node_share
    ns.on_hit(shared, "ext-1")
    ns.on_hit(shared, "ext-2")

    wl = cache._per_queue_token_count()
    print(f"      queue={ {k:{kk:int(vv) for kk,vv in v.items()} for k,v in wl.items()} }")

    pv = wl.get("private", {})
    check(pv.get("total") == 2000, f"private total={pv.get('total')}, expected 2000")
    check(pv.get("one_shot") == 0,
          f"private one_shot={pv.get('one_shot')}, expected 0 (QPRIVATE 不进 Stage 0)")
    tr = wl.get("trans", {})
    check(tr.get("total") == 100, f"trans total={tr.get('total')}, expected 100")
    check(tr.get("one_shot") == 100, "trans 未复用整行是一次性内容（无豁免期）")
    cd = wl.get("struct", {})
    check(cd.get("total") == 100, f"struct total={cd.get('total')}, expected 100")
    check(cd.get("one_shot") == 0,
          f"struct one_shot={cd.get('one_shot')}, expected 0 (已跨会话复用且未老化)")

    tot_total = sum(v["total"] for v in wl.values())
    tot_os = sum(v["one_shot"] for v in wl.values())
    check(tot_total == 2200, f"total={tot_total}, expected 2200")
    check(tot_os == 100, f"one_shot={tot_os}, expected 100 (只有 trans 整行)")


def test_record_hit_uses_queue_name():
    """命中记账按队列归因到 HeterProfiler，且每请求只记一次。"""
    print("[20] record_hit: profile 按队列记账")
    st = HeterCacheStrategy()
    req = SimpleNamespace(rid="r1", session_id="s1", extra_key=None)
    node = _mk_node(32, 0, tag=HeterCacheNodeTag.QTRANS)
    st.record_hit(req, node, 500, {})
    check(st.profiler._total_hit_tokens.get("trans") == 500,
          f"profile 记到 {list(st.profiler._total_hit_tokens)}, expected trans=500")
    st.record_hit(req, node, 500, {})
    check(st.profiler._total_hit_tokens.get("trans") == 500,
          "同一 rid 重复上报不得重复记账")


def test_record_evict_one_shot_scalar():
    """淘汰记账：队列一本账 + one-shot 一个标量（按节点生效标签归因）。"""
    print("[21] record_evict: 队列账本 + one-shot 标量")
    st = HeterCacheStrategy()
    resp = _mk_node(64, 32, tag=HeterCacheNodeTag.QPRIVATE)
    resp.is_decode = True
    st.record_evict(resp)
    check(st.profiler._total_evicted_tokens.get("private") == 64,
          f"队列记账={st.profiler._total_evicted_tokens}, expected private=64")
    check(st.profiler._total_evicted_one_shot == 0,
          f"QPRIVATE response 不算 one-shot，实际={st.profiler._total_evicted_one_shot}")

    rnd = _mk_node(32, 0, tag=HeterCacheNodeTag.QTRANS)
    st.record_evict(rnd)
    check(st.profiler._total_evicted_tokens.get("trans") == 32,
          f"trans 队列记账: {st.profiler._total_evicted_tokens}")
    check(st.profiler._total_evicted_one_shot == 32,
          f"one_shot scalar={st.profiler._total_evicted_one_shot}, expected 32")


def test_multiturn_decode_is_not_one_shot():
    """is_decode 不再决定 one-shot：判定只看「标签 + 复用证据 + 老化」。

    旧实现把 is_decode 无条件映射到 evict_first，导致「上一轮结束 → 下一轮
    开始」的窗口里多轮 response 被优先驱逐。新口径下只有未复用的 QTRANS
    （无豁免期）与已老化节点进 one-shot 带。
    """
    print("[22] decode flag alone never implies one-shot")
    strat = HeterCacheStrategy()

    cases = [
        (HeterCacheNodeTag.QPRIVATE, True, "private", False),
        (HeterCacheNodeTag.QSTRUCT, True, "struct", False),
        (HeterCacheNodeTag.QSTRUCT, False, "struct", False),
        (HeterCacheNodeTag.QTRANS, True, "trans", True),
        (HeterCacheNodeTag.QTRANS, False, "trans", True),
    ]
    for tt, dec, want_q, want_os in cases:
        n = _mk_node(64, 0, tag=tt)
        n.is_decode = dec
        got_q, got_os = strat.node_tag(n).queue_name, strat.is_one_shot(n)
        print(f"      {tt.value:<18} is_decode={dec!s:<5} -> {got_q:<12} one_shot={got_os}")
        check(got_q == want_q, f"{tt.value} decode={dec}: queue={got_q}, expected {want_q}")
        check(got_os == want_os, f"{tt.value} decode={dec}: one_shot={got_os}, expected {want_os}")

    # 复用证据把 QTRANS 捞出带（多轮 response 的实际路径）
    reused = _mk_node(64, 0, tag=HeterCacheNodeTag.QTRANS)
    reused.is_decode = True
    reused.reuse_count = 1
    check(not strat.is_one_shot(reused),
          "QTRANS decode 段一旦被重读（reuse_count>0）即出带")


def test_decode_band_end_to_end():
    """端到端：同一段 response，归属由标签决定，one-shot 由复用证据决定（三处口径一致）。"""
    print("[23] end-to-end: decode band attribution is consistent")

    def build(tag):
        cache = new_heter_cache()
        # 先有 [0,50) 前缀，再以 decode_start=50 扩展到 100 -> 后段 is_decode=True
        result = ins(cache, list(range(0, 50)))
        result.last_device_node.queue_tag = tag
        result = ins(cache, list(range(0, 100)), decode_start=50)
        result.last_device_node.queue_tag = tag
        return cache

    for tt, label, want_os, want_os_tokens in (
        (HeterCacheNodeTag.QPRIVATE, "private", False, 0.0),
        (HeterCacheNodeTag.QTRANS, "trans", True, 100.0),
    ):
        cache = build(tt)
        dec_nodes = [n for n in cache.evictable_leaves if getattr(n, "is_decode", False)]
        check(bool(dec_nodes), f"{label}: expected at least one is_decode node")
        if not dec_nodes:
            continue
        n = dec_nodes[0]
        got = cache._is_one_shot(n)
        print(f"      {label:<8} is_decode node -> _is_one_shot={got} (expect {want_os})")
        check(got == want_os, f"{label}: _is_one_shot={got}, expected {want_os}")
        check(
            cache.eviction_strategy.is_one_shot(n) == want_os,
            f"{label}: strategy/radix disagreement on one_shot",
        )
        counts = cache._per_queue_token_count()
        rec = counts.get(label, {"total": 0.0, "one_shot": 0.0})
        check(rec["total"] == 100.0, f"{label}: queue total={rec['total']}, expected 100")
        check(
            rec["one_shot"] == want_os_tokens,
            f"{label}: one_shot tokens={rec['one_shot']}, expected {want_os_tokens}",
        )


def main():
    tests = [
        test_fresh_insert_starts_at_zero,
        test_split_via_insert,
        test_split_via_match,
        test_deep_tree_offsets,
        test_randomized_invariants,
        test_one_shot_still_drained_first,
        test_one_shot_band_orders_aged_first_then_by_access_time,
        test_one_shot_evict_releases_one_node_per_decision,
        test_queue_and_band_are_orthogonal,
        test_queue_occ_accounting_adds_up,
        test_record_hit_uses_queue_name,
        test_record_evict_one_shot_scalar,
        test_multiturn_decode_is_not_one_shot,
        test_decode_band_end_to_end,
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
