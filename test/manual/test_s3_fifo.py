"""S3FIFOStrategy 状态机与 Radix 树约束单测（不需要 GPU / torch）。

覆盖：
1. One-hit-wonder 从 S -> G 严格按 FIFO 淘汰（small_tokens >= small_ratio * capacity）；
2. Ghost hit 从 G -> M 晋升（含精确节点匹配与 _split_node 偏移后跨边界前缀匹配）；
3. S 中 freq >= 1 晋升 M 并归零 freq；
4. M 队头二次机会（freq >= 1 减 1 移回队尾，上限 max_freq=3，freq=0 淘汰）；
5. 非叶子与加锁节点在 S/M 队头原地跳过，不改变 FIFO 顺序、不扣减 freq；
6. _split_node (on_split) 原地继承所属队列与 freq，且 token 总量守恒；
7. small_tokens < small_ratio * capacity 但所有可淘汰叶子在 S 时的保底终止、reset() 清理、get_priority() 抛错；
8. mem_cache/utils.py 与 arg_groups/choices.py 中 s3_fifo 注册校验。
"""

import importlib.util
import os
import sys
import types
from array import array

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
_CACHE_DIR = os.path.join(_ROOT, "python", "sglang", "srt", "mem_cache")
_HC_DIR = os.path.join(_CACHE_DIR, "heter_cache")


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


def _load_evict_policy():
    try:
        import sglang.srt.mem_cache.evict_policy as ep

        return ep
    except Exception:
        pass

    for pkg in (
        "sglang",
        "sglang.srt",
        "sglang.srt.mem_cache",
        "sglang.srt.mem_cache.heter_cache",
    ):
        _stub_package(pkg)

    for mod in (
        "utils",
        "occupancy",
        "value",
        "node_share",
        "override",
        "regret_gate",
        "selector",
    ):
        _load(f"sglang.srt.mem_cache.heter_cache.{mod}", os.path.join(_HC_DIR, f"{mod}.py"))

    # Minimal stub for bench_bridge (imported by evict_policy)
    bb = types.ModuleType("sglang.srt.mem_cache.heter_cache.bench_bridge")
    bb.CacheTelemetry = object
    bb.HeterProfiler = object
    sys.modules["sglang.srt.mem_cache.heter_cache.bench_bridge"] = bb

    return _load("sglang.srt.mem_cache.evict_policy", os.path.join(_CACHE_DIR, "evict_policy.py"))


_EP = _load_evict_policy()
S3FIFOStrategy = _EP.S3FIFOStrategy


class _Key:
    def __init__(self, token_ids):
        self.token_ids = array("q", token_ids)


class _Node:
    _next_id = 1

    def __init__(self, tokens, parent=None, abs_start=0, lock_ref=0):
        self.id = _Node._next_id
        _Node._next_id += 1
        self.key = _Key(tokens)
        self.value = list(tokens)
        self.parent = parent
        self.children = {}
        self.abs_start = abs_start
        self.lock_ref = lock_ref
        self.evicted = False


def test_small_to_ghost_fifo_and_ghost_promotion():
    s3 = S3FIFOStrategy(small_ratio=0.2, ghost_ratio=0.9, max_freq=3, ghost_chunk_tokens=16)
    s3.bind_page_size(8)
    root = _Node([], parent=None)

    n1 = _Node(list(range(100, 132)), parent=root, abs_start=0)
    n2 = _Node(list(range(200, 232)), parent=root, abs_start=0)
    n3 = _Node(list(range(300, 332)), parent=root, abs_start=0)
    for n in (n1, n2, n3):
        s3.on_insert(n)

    assert s3._small.tokens == 96
    assert s3._main.tokens == 0

    # capacity=200 => small_limit=40; 96 >= 40 => evict oldest from S (n1) -> G
    v1 = s3.evict_one({n1, n2, n3}, capacity=200)
    assert v1 is n1, f"expected n1, got {v1}"
    s3.on_remove(n1)
    assert s3._small.tokens == 64
    assert s3._ghost_tokens == 32

    # Re-insert same prefix tokens as n1 => Ghost hit => goes directly to Main (M)
    n1_again = _Node(list(range(100, 132)), parent=root, abs_start=0)
    s3.on_insert(n1_again)
    assert s3._entries[id(n1_again)].queue is s3._main
    assert s3._entries[id(n1_again)].freq == 0
    assert s3._main.tokens == 32
    assert s3._small.tokens == 64


def test_ghost_hit_across_split_boundary():
    s3 = S3FIFOStrategy(small_ratio=0.1, ghost_ratio=0.9, ghost_chunk_tokens=16)
    s3.bind_page_size(8)
    root = _Node([], parent=None)

    # Evict a 40-token node [0..40), generating aligned ghost keys at pos=16 and pos=32
    orig = _Node(list(range(1000, 1040)), parent=root, abs_start=0)
    s3.on_insert(orig)
    v = s3.evict_one({orig}, capacity=100)
    assert v is orig
    s3.on_remove(orig)

    # Now same prefix arrives split as parent [0..8) + child [8..40) (crosses pos=16, 32)
    p = _Node(list(range(1000, 1008)), parent=root, abs_start=0)
    s3.on_insert(p)
    c = _Node(list(range(1008, 1040)), parent=p, abs_start=8)
    s3.on_insert(c)
    assert s3._entries[id(c)].queue is s3._main


def test_small_promotion_and_main_second_chance():
    s3 = S3FIFOStrategy(small_ratio=0.2, ghost_ratio=0.9, max_freq=3, ghost_chunk_tokens=16)
    s3.bind_page_size(8)
    root = _Node([], parent=None)

    hot = _Node(list(range(1, 33)), parent=root, abs_start=0)
    cold = _Node(list(range(100, 132)), parent=root, abs_start=0)
    s3.on_insert(hot)
    s3.on_insert(cold)

    # Reuse hit on hot (capped at max_freq=3)
    for _ in range(5):
        s3.on_hit(hot)
    assert s3._entries[id(hot)].freq == 3

    # Evict: hot has freq>=1 in S => promoted to M with freq=0; cold has freq=0 => evicted to G
    v = s3.evict_one({hot, cold}, capacity=100)
    assert v is cold
    s3.on_remove(cold)
    assert s3._entries[id(hot)].queue is s3._main
    assert s3._entries[id(hot)].freq == 0

    # Hit hot in M twice => freq=2; add cold2 in S (freq=0) with small_tokens=32 < small_limit=100*0.5?
    # Use capacity=200 (small_limit=40): small_tokens=32 < 40 => evict from M first!
    s3.on_hit(hot)
    s3.on_hit(hot)
    assert s3._entries[id(hot)].freq == 2

    m_cold = _Node(list(range(500, 532)), parent=root, abs_start=0)
    s3.on_insert(m_cold)
    s3.on_hit(m_cold)  # freq=1 in S -> will promote to M when S is scanned, or put another in M via ghost
    # Promote m_cold into M cleanly:
    s3._small.remove(s3._entries[id(m_cold)])
    s3._entries[id(m_cold)].freq = 0
    s3._main.append(s3._entries[id(m_cold)])

    # Now M = [hot(freq=2), m_cold(freq=0)], S is empty.
    # Scanning M: hot gets second chance (freq 2->1, moved to tail), m_cold (freq=0) is evicted!
    v2 = s3.evict_one({hot, m_cold}, capacity=200)
    assert v2 is m_cold
    s3.on_remove(m_cold)
    assert s3._entries[id(hot)].freq == 1
    assert s3._entries[id(hot)].queue is s3._main

    # Next eviction with only hot in M: hot decrements 1->0 on pass 1, then evicted on pass 2
    v3 = s3.evict_one({hot}, capacity=200)
    assert v3 is hot


def test_skip_non_leaf_and_locked_nodes_in_place():
    s3 = S3FIFOStrategy(small_ratio=0.1, ghost_ratio=0.9, max_freq=3, ghost_chunk_tokens=16)
    s3.bind_page_size(8)
    root = _Node([], parent=None)

    locked_head = _Node(list(range(1, 33)), parent=root, abs_start=0, lock_ref=1)
    internal_node = _Node(list(range(50, 82)), parent=root, abs_start=0)
    leaf_tail = _Node(list(range(90, 122)), parent=root, abs_start=0)

    s3.on_insert(locked_head)
    s3.on_insert(internal_node)
    s3.on_insert(leaf_tail)
    s3.on_hit(locked_head)
    s3.on_hit(internal_node)

    # Promote all 3 to M with freq=1 on locked_head and internal_node, freq=0 on leaf_tail
    for n, f in ((locked_head, 1), (internal_node, 1), (leaf_tail, 0)):
        e = s3._entries[id(n)]
        s3._small.remove(e)
        e.freq = f
        s3._main.append(e)

    # Only leaf_tail is in evictable_leaves (locked_head is locked, internal_node is non-leaf)
    v = s3.evict_one({leaf_tail}, capacity=200)
    assert v is leaf_tail
    s3.on_remove(leaf_tail)

    # Verify locked_head and internal_node kept their exact FIFO order and freq=1 untouched!
    assert s3._main.head.node is locked_head
    assert s3._main.head.next.node is internal_node
    assert s3._entries[id(locked_head)].freq == 1
    assert s3._entries[id(internal_node)].freq == 1


def test_split_node_preserves_queue_freq_order_and_tokens():
    s3 = S3FIFOStrategy(small_ratio=0.1, ghost_ratio=0.9, max_freq=3, ghost_chunk_tokens=16)
    s3.bind_page_size(8)
    root = _Node([], parent=None)

    before = _Node(list(range(1, 17)), parent=root, abs_start=0)
    child = _Node(list(range(100, 140)), parent=root, abs_start=0)
    after = _Node(list(range(200, 216)), parent=root, abs_start=0)
    for n in (before, child, after):
        s3.on_insert(n)
    s3.on_hit(child)
    s3.on_hit(child)  # freq=2

    tokens_before = s3._small.tokens
    assert tokens_before == 16 + 40 + 16

    # Simulate RadixCache._split_node(split_len=16)
    new_parent = _Node(list(range(100, 116)), parent=root, abs_start=0)
    child.parent = new_parent
    child.abs_start = 16
    child.key = _Key(list(range(116, 140)))
    child.value = list(range(116, 140))
    s3.on_split(new_parent, child)

    assert s3._small.tokens == tokens_before
    assert s3._entries[id(new_parent)].queue is s3._small
    assert s3._entries[id(new_parent)].freq == 2
    assert s3._entries[id(child)].freq == 2

    order = []
    cur = s3._small.head
    while cur is not None:
        order.append(cur.node)
        cur = cur.next
    assert order == [before, new_parent, child, after]


def test_fallback_when_small_under_limit_and_reset_and_registration():
    s3 = S3FIFOStrategy(small_ratio=0.9, ghost_ratio=0.9)
    root = _Node([], parent=None)
    only_s = _Node(list(range(1, 17)), parent=root, abs_start=0)
    s3.on_insert(only_s)
    # small_tokens=16 < 0.9*1000=900, M is empty => must fall back to S and terminate
    v = s3.evict_one({only_s}, capacity=1000)
    assert v is only_s

    try:
        s3.get_priority(only_s)
        raise AssertionError("get_priority should raise NotImplementedError")
    except NotImplementedError:
        pass

    s3.reset()
    assert s3._small.tokens == 0 and s3._main.tokens == 0 and s3._ghost_tokens == 0
    assert len(s3._entries) == 0

    # Check registration strings in utils.py and choices.py
    with open(os.path.join(_CACHE_DIR, "utils.py"), "r", encoding="utf-8") as f:
        assert '"s3_fifo": S3FIFOStrategy' in f.read()
    choices_path = os.path.join(_ROOT, "python", "sglang", "srt", "arg_groups", "choices.py")
    with open(choices_path, "r", encoding="utf-8") as f:
        assert '"s3_fifo"' in f.read()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("ALL PASSED")
