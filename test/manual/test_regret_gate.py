"""RegretGate 滑窗后悔率追踪 + 两阶段裁决 + Stage 1 定价的纯逻辑单测（不需要 torch）。

被测对象：
* ``heter_cache/regret_gate.py`` 的 ``RegretGate``（R 计算、滑窗、tail 重算过滤）；
* ``heter_cache/selector.py`` 的 ``pick_victim``（Stage 0 -> Stage 1 -> min(id)）；
* ``heter_cache/override.py`` 的 ``chain_leaf_key`` 与 ``PricedFallback``（S_q 单向放大、
  连续时间尺度近期性）。

口径（三队列去语义化模型）：
* R_q = 窗口内 join 回队列 q 的淘汰内容 token ÷ 同窗从 q 削掉的 token；
* 一个 stamp 只归因一次（join 即摘除）；
* S_q = clip(1 + beta * R_q, 1.0, scale_max)，只放大不缩小；
* Stage 0（Purified）：已老化死链 ∪ 未复用 QTRANS（无豁免期，立即进带）；
* eff_lat = now - (tau_ref/tau_n) * elapsed：private 按会话 gaps 中位数 clip 到
  [tau_private_min_s, tau_private_max_s]（无样本不缩放），struct 按共享度对数加成
  tau_ref * min(struct_share_scale_max, 1 + ln(1+share))。

本文件的 RegretGate 队列键是任意字符串，统一用新队列名 "struct" / "private"。
"""

import importlib.util
import math
import os
import sys
import types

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


def _real():
    try:
        import sglang.srt.mem_cache.evict_policy as ep
        import sglang.srt.mem_cache.heter_cache.utils as hu
        import sglang.srt.mem_cache.heter_cache.regret_gate as rg
        import sglang.srt.mem_cache.heter_cache.selector as qs
        import sglang.srt.mem_cache.heter_cache.override as ov
        return ep, hu, rg, qs, ov
    except Exception:
        return None


loaded = _real()
if loaded is None:
    for _pkg in (
        "sglang",
        "sglang.srt",
        "sglang.srt.mem_cache",
        "sglang.srt.mem_cache.heter_cache",
    ):
        _stub_package(_pkg)
    hu = _load("sglang.srt.mem_cache.heter_cache.utils", os.path.join(_HC_DIR, "utils.py"))
    _load("sglang.srt.mem_cache.heter_cache.ghost", os.path.join(_HC_DIR, "ghost.py"))
    _load("sglang.srt.mem_cache.heter_cache.node_share", os.path.join(_HC_DIR, "node_share.py"))
    _load("sglang.srt.mem_cache.heter_cache.override", os.path.join(_HC_DIR, "override.py"))
    _load("sglang.srt.mem_cache.heter_cache.bench_bridge", os.path.join(_HC_DIR, "bench_bridge.py"))
    rg = _load("sglang.srt.mem_cache.heter_cache.regret_gate", os.path.join(_HC_DIR, "regret_gate.py"))
    qs = _load("sglang.srt.mem_cache.heter_cache.selector", os.path.join(_HC_DIR, "selector.py"))
    ep = _load("sglang.srt.mem_cache.evict_policy", os.path.join(_CACHE_DIR, "evict_policy.py"))
    ov = _load("sglang.srt.mem_cache.heter_cache.override", os.path.join(_HC_DIR, "override.py"))
else:
    ep, hu, rg, qs, ov = loaded

FAILS = []

# pytest 只收集 test_* 函数、不会执行 __main__ 里的 FAILS 汇总，
# 因此在 pytest 下 check 必须直接抛断言，否则失败会被静默吞掉。
_UNDER_PYTEST = "pytest" in sys.modules


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print(f"  FAIL  {msg}")
        if _UNDER_PYTEST:
            raise AssertionError(msg)
    return cond


def _gate(now, **kw):
    params = hu.RegretGateParams(enabled=True, **kw)
    gate = rg.RegretGate(params)
    gate.use_clock(lambda: now[0])
    return gate


def test_r_and_window():
    """R = join 回的 span ÷ 削掉的 span；滑窗过期后老样本退出。"""
    print("[1] R = joined_span / evicted_span, sliding window")
    now = [1000.0]
    g = _gate(now, window_s=100.0, retain_s=1000.0, min_evicted=100)
    # private: 削 3 次 × 1000 = 3000；join 回 2 × 1000 = 2000 → R = 2/3
    for i in range(3):
        g.on_evict(key=100 + i, queue="private", span=1000)
    g.on_request(key=100)
    g.on_request(key=101)
    check(g.r("private") is not None and abs(g.r("private") - 2000 / 3000) < 1e-9,
          f"R = 2/3, got {g.r('private')}")
    # struct: 削 1000，无人回来 → R = 0
    g.on_evict(key=200, queue="struct", span=1000)
    check(g.r("struct") == 0.0, f"无人 join → R=0, got {g.r('struct')}")
    # 一个 stamp 只归因一次：join 已摘除
    g.on_request(key=100)
    check(g._rg_sum["private"] == 2000, f"重复 join 不再归因：{g._rg_sum}")
    # 滑窗：时间推过 100s，private 窗口里的样本全部过期
    now[0] += 150.0
    check(g.r("private") is None, "过期后 R = None")


def test_overwrite_and_retention():
    """同键覆盖（重算重插后再被逐出）不产生双重归因；retain 过期后 join 不上。"""
    print("[2] stamp overwrite + retention")
    now = [1000.0]
    g = _gate(now, window_s=100.0, retain_s=1000.0, min_evicted=100)
    g.on_evict(key=900, queue="private", span=1000)
    now[0] += 50.0
    g.on_evict(key=900, queue="struct", span=1000)  # 覆盖：归因应到 struct
    g.on_request(key=900)
    check(g._rg_sum.get("private", 0) == 0, "覆盖后旧队列不归因")
    check(g._rg_sum.get("struct", 0) == 1000, "归因到新队列")
    # retain 过期：stamp 消失，join 不上
    now[0] += 150.0
    g.on_evict(key=901, queue="private", span=1000)
    now[0] += 1100.0
    g.on_request(key=901)
    check(g._rg_sum.get("private", 0) == 0, "retain 过期后 join 不上")


def test_param_validation():
    print("[3] param validation")
    for kwargs in (
        {"window_s": 0},
        {"min_evicted": -1},
        {"retain_s": 60.0, "window_s": 120.0},   # retain < window
        {"max_stamps": 0},
        {"context": 0},
        {"floor_tokens": -1},
        {"weight": -0.1},
        {"beta": -0.1},
        {"scale_max": 0.5},
        {"floor_by_queue": {"private": -1}},
        {"tail_recompute_min": -1},
        {"tau_ref_s": 0.0},
        {"tau_private_min_s": 0.0},                       # 下界必须 > 0
        {"tau_private_min_s": 400.0, "tau_private_max_s": 300.0},  # min > max
        {"min_gaps": 0},
        {"struct_share_scale_max": 0.5},                  # 加成上限必须 >= 1.0
    ):
        try:
            hu.RegretGateParams(**kwargs)
        except ValueError:
            continue
        check(False, f"非法参数未拒绝：{kwargs}")
    # 已删除的弃权门 / VD 旋钮必须响亮拒绝，不允许静默失效
    for kwargs in ({"k": 1.2}, {"r_min": 0.3}, {"alpha": 0.5},
                   {"scale_min": 1.0}, {"priced_fallback": True},
                   {"early_priced": True}):
        try:
            hu.RegretGateParams(**kwargs)
            check(False, f"已删除的参数应被拒绝：{kwargs}")
        except TypeError:
            continue
    defaults = hu.RegretGateParams()
    check(defaults.enabled is True, "W1-NEW 默认 enabled=True")
    check(defaults.beta == 1.0 and defaults.scale_max == 4.0,
          "HeterCache-TTFT 默认单向 Tail-Regret 参数 (beta=1.0, scale_max=4.0)")
    check(defaults.tail_recompute_min == 2048 and defaults.time_scale_align is True,
          "HeterCache-TTFT 默认 tail_recompute_min=2048, time_scale_align=True")
    check(defaults.floor_by_queue == {"struct": 0, "private": 8192},
          f"HeterCache-TTFT 默认 floor_by_queue: {defaults.floor_by_queue}")
    check(defaults.tau_ref_s == 120.0
          and defaults.tau_private_min_s == 7.5
          and defaults.tau_private_max_s == 360.0,
          f"默认时间尺度参数: tau_ref={defaults.tau_ref_s}, "
          f"private=[{defaults.tau_private_min_s}, {defaults.tau_private_max_s}]")
    check(defaults.min_gaps == 1 and defaults.struct_share_scale_max == 4.0,
          f"默认 min_gaps=1, struct_share_scale_max=4.0: "
          f"{defaults.min_gaps}/{defaults.struct_share_scale_max}")


class _LeafNode:
    """可弱引用的链节点替身（NodeShareLedger 是 WeakKeyDictionary）。"""

    def __init__(self, nid, tokens, lat, rc, parent, sid, tag=None):
        self.id = nid
        self.key = [0] * tokens
        self.last_access_time = lat
        self.reuse_count = rc
        self.reuse_cross = 0
        self.parent = parent
        self.session_id = sid
        self.queue_tag = tag


def _leaf_chain(segments, base_lat, tag=None):
    """segments: [(tokens, reuse_count, session_id), ...] 从浅到深，返回叶子。"""
    parent = None
    for tokens, rc, sid in segments:
        base_lat += 1.0
        parent = _LeafNode(_FakeId.next(), tokens, base_lat, rc, parent, sid, tag)
    return parent


class _FakeId:
    next_id = 0

    @classmethod
    def next(cls):
        cls.next_id += 1
        return cls.next_id


class _FakeStrategy:
    """duck-typed 策略：只提供两阶段 pick_victim 用到的接口。"""

    def __init__(self, priced=None, one_shot_ids=()):
        self.priced_fallback = priced
        self.session_registry = None
        self._one_shot_ids = set(one_shot_ids)
        self.node_tag = lambda n: hu.HeterCacheNodeTag.coerce(
            getattr(n, "queue_tag", None)
        )

    def is_one_shot(self, node):
        return node.id in self._one_shot_ids

    def one_shot_key(self, node):
        return (1, node.last_access_time, node.id)


def test_priced_fallback_beta_weighting():
    """R 归因加权：同形状的两个叶子，历史亏得多的队列更贵。"""
    print("[4] priced fallback: beta * R attribution weighting")
    now = [1000.0]
    g = _gate(now, window_s=1_000_000.0, retain_s=2_000_000.0, min_evicted=100)
    # private R≈0.8，struct R=0
    for i in range(10):
        g.on_evict(key=2000 + i, queue="private", span=1000)
    for i in range(8):
        g.on_request(key=2000 + i)
    for i in range(10):
        g.on_evict(key=3000 + i, queue="struct", span=1000)

    params = hu.RegretGateParams(enabled=True, floor_tokens=4096, weight=0.02, beta=1.0)
    fb = ov.PricedFallback(params, g)

    def mk_leaf(sid, tag=None):
        # 两条同形状的单段链（remain=0），只差队列归属
        return _LeafNode(_FakeId.next(), 1000, 10.0, 1, None, sid, tag=tag)

    private_leaf = mk_leaf("c1", tag=hu.HeterCacheNodeTag.QPRIVATE)
    struct_leaf = mk_leaf("a1", tag=hu.HeterCacheNodeTag.QSTRUCT)
    pick = fb.pick([private_leaf, struct_leaf])
    check(pick is struct_leaf,
          f"R 高的队列叶子更贵 → 选便宜的 struct 叶子: {pick is struct_leaf}")

    # β=0：纯形状定价，同形状叶子平票 → 由 id 定序，两叶价格相等
    key_private = ov.chain_leaf_key(
        private_leaf, floor_tokens=4096, weight=0.02, registry=None,
        expired_of=None, weight_scale=1.0)
    key_struct = ov.chain_leaf_key(
        struct_leaf, floor_tokens=4096, weight=0.02, registry=None,
        expired_of=None, weight_scale=1.0)
    check(key_private[0] == key_struct[0] == 10.0 + 0.02 * 4096,
          f"β=0 同形状同价：{key_private[0]} / {key_struct[0]}")


def test_two_stage_routing():
    """pick_victim 两阶段：Stage 0 one_shot 优先 -> Stage 1 priced -> min(id) 兜底。"""
    print("[5] two-stage pick_victim routing")
    now = [1000.0]
    g = _gate(now, window_s=1_000_000.0, retain_s=2_000_000.0, min_evicted=100)
    params = hu.RegretGateParams(enabled=True, floor_tokens=4096, weight=0.02, beta=1.0)
    fb = ov.PricedFallback(params, g)
    fb.use_clock(lambda: now[0])

    leaf = _LeafNode(_FakeId.next(), 1000, 5.0, 0, None, None,
                     tag=hu.HeterCacheNodeTag.QPRIVATE)
    # Stage 1：priced 装配 → 走 priced 并标 priced 来源
    st = _FakeStrategy(priced=fb)
    v1, s1 = qs.pick_victim(strategy=st, leaves=[leaf])
    check(v1 is leaf and s1 == "priced:private", f"Stage 1 priced 路由: {v1 is leaf}/{s1}")

    # Stage 0：one_shot 硬优先于 priced
    old = _LeafNode(_FakeId.next(), 1000, 1.0, 0, None, None,
                    tag=hu.HeterCacheNodeTag.QTRANS)
    st2 = _FakeStrategy(priced=fb, one_shot_ids={old.id})
    v2, s2 = qs.pick_victim(strategy=st2, leaves=[leaf, old])
    check(v2 is old and s2 == "one_shot", f"Stage 0 one_shot 优先: {v2 is old}/{s2}")

    # 兜底：priced 未装配 → min(id)
    a = _LeafNode(_FakeId.next(), 100, 5.0, 0, None, None)
    b = _LeafNode(_FakeId.next(), 100, 1.0, 0, None, None)
    st3 = _FakeStrategy(priced=None)
    v3, s3 = qs.pick_victim(strategy=st3, leaves=[b, a])
    check(v3 is a and s3 == "fallback", f"无 priced → min(id) 兜底: {v3 is a}/{s3}")

    # 空池
    v4, s4 = qs.pick_victim(strategy=st3, leaves=[])
    check((v4, s4) == (None, None), "空池返回 (None, None)")


def test_queue_scales_one_way():
    """S_q = clip(1 + β·R_q, 1.0, scale_max)：只放大不缩小，上限截断。"""
    print("[6] queue_scales one-way amplification + clip")
    now = [1000.0]
    g = _gate(now, window_s=1_000_000.0, retain_s=2_000_000.0, min_evicted=100)
    # struct R=0.8, private R=0.2
    for i in range(10):
        g.on_evict(key=6000 + i, queue="struct", span=1000)
        g.on_evict(key=7000 + i, queue="private", span=1000)
    for i in range(8):
        g.on_request(key=6000 + i)
    for i in range(2):
        g.on_request(key=7000 + i)

    fb = ov.PricedFallback(g.params, g)
    scales = fb.queue_scales()
    check(abs(scales["private"] - 1.2) < 1e-6, f"private scale={scales['private']}")
    check(abs(scales["struct"] - 1.8) < 1e-6, f"struct scale={scales['struct']}")

    # 高后悔被 scale_max 截断：R = 8192/512 = 16 → S = min(4.0, 17.0) = 4.0
    g2 = _gate(now, window_s=1_000_000.0, retain_s=2_000_000.0, min_evicted=100)
    for i in range(10):
        g2.on_evict(key=8100 + i, queue="private", span=512)
        g2.on_request(key=8100 + i, recompute=8192)
    fb2 = ov.PricedFallback(g2.params, g2)
    scales2 = fb2.queue_scales()
    check(abs(scales2["private"] - g2.params.scale_max) < 1e-6,
          f"R=16 应截到 scale_max={g2.params.scale_max}: {scales2['private']}")
    check(abs(scales2["struct"] - 1.0) < 1e-6, "无样本队列恒 1.0（不缩小）")


def test_chain_leaf_key_struct_and_floor_cap():
    """struct 用 shared_depth 作锚与证据门；private 按 SessionState.L 裁剪 floor。"""
    print("[7] chain_leaf_key: struct shared anchor + floor cap by session L")
    now = [1000.0]
    # struct 队列用 shared_depth 作证据门与锚深（无共享不护，有共享护到 shared_depth）
    st_shared = _leaf_chain([(2000, 0, None)], 10.0, tag=hu.HeterCacheNodeTag.QSTRUCT)
    st_shared._share = 3
    st_unshared = _leaf_chain([(2000, 0, None)], 10.0, tag=hu.HeterCacheNodeTag.QSTRUCT)
    st_unshared._share = 1
    k_sh = ov.chain_leaf_key(st_shared, floor_tokens=0, weight=0.02, queue="struct",
                             share_of=lambda n: getattr(n, "_share", 0), share_min=2)
    k_un = ov.chain_leaf_key(st_unshared, floor_tokens=0, weight=0.02, queue="struct",
                             share_of=lambda n: getattr(n, "_share", 0), share_min=2)
    check(k_sh[0] > k_un[0] and abs(k_sh[0] - (st_shared.last_access_time + 0.02 * 2000)) < 1e-6,
          f"struct 共享模板应护到 shared_depth=2000: shared={k_sh}, unshared={k_un}")

    # private 按 SessionState.L 裁剪 floor_q
    reg = hu.SessionRegistry(now=lambda: now[0])
    reg.touch("s_short", rid="r1", prompt_len=3000)
    reg.touch("s_short", rid="r2", prompt_len=3000)  # len(gaps)=1
    pv_leaf = _leaf_chain([(1000, 0, "s_short"), (1000, 0, "s_short")], 10.0,
                          tag=hu.HeterCacheNodeTag.QPRIVATE)
    k_cap = ov.chain_leaf_key(pv_leaf, floor_tokens=4096, weight=0.02, queue="private",
                              registry=reg, min_gaps=1, cap_floor_by_session_L=True)
    # _leaf_chain 2 节点中首节点为伪根 (parent=None)，故 remain=0，eff_floor=min(4096, 3000)=3000 -> penalty=60.0
    check(abs(k_cap[0] - (pv_leaf.last_access_time + 0.02 * 3000)) < 1e-6,
          f"state.L=3000 应裁剪 floor 4096→3000: got {k_cap}")


def test_tail_regret_timescale_and_purified_stage0():
    """HeterCache-TTFT 三项核心：Tail-Regret 过滤、连续时间尺度归一化、Purified Stage 0。"""
    print("[8] Tail-Regret + time_scale_align + Purified Stage 0")
    hu.SessionRegistry.reset_global()
    now = [1000.0]

    # 1) Tail-Regret: recompute < 2048 不记后悔；recompute >= 2048 按 recompute 记后悔
    g = _gate(now, window_s=120.0, retain_s=900.0, min_evicted=100, tail_recompute_min=2048)
    g.on_evict(key=9001, queue="private", span=512)
    g.on_evict(key=9002, queue="private", span=512)
    g.on_request(key=9001, recompute=512)    # 轻度尾截断 -> 记 0
    check(g.r("private") == 0.0, f"recompute < 2048 不应记入后悔: r={g.r('private')}")
    g.on_request(key=9002, recompute=8192)   # 大重算 -> 记 8192 / 1024 = 8.0
    check(abs(g.r("private") - 8.0) < 1e-6, f"recompute=8192 应记 8.0, got {g.r('private')}")

    # 2) time_scale_align: eff_lat = now - (tau_ref/tau_n) * elapsed
    params = hu.RegretGateParams(enabled=True, time_scale_align=True)
    fb = ov.PricedFallback(params, g, share_of=lambda n: getattr(n, "_share", 0))
    fb.use_clock(lambda: now[0])
    reg = hu.SessionRegistry(now=lambda: now[0])
    fb.bind_registry(reg)

    # private: tau = clip(median(gaps), 7.5, 360)。tau=30s 的会话闲置 1×tau
    # 应比无缩放 struct（tau=tau_ref=120s）同样闲置时长等效更旧。
    reg.promote_private("sp", gap_s=30.0)   # gap 只从 Ghost 路径传入；这里直接构造样本
    p_node = _leaf_chain([(1000, 1, "sp")], now[0] - 30.0, tag=hu.HeterCacheNodeTag.QPRIVATE)
    s_node = _leaf_chain([(1000, 1, "ss")], now[0] - 15.0, tag=hu.HeterCacheNodeTag.QSTRUCT)
    check(fb._effective_lat(p_node, "private", now[0]) < fb._effective_lat(s_node, "struct", now[0]),
          "private (tau=30s) 应比 struct (tau=tau_ref 不缩放) 等效更旧")
    # _leaf_chain 每段 +1s，elapsed 以节点真实 lat 为准
    el_p = now[0] - p_node.last_access_time
    eff_p = fb._effective_lat(p_node, "private", now[0])
    check(abs(eff_p - (now[0] - (120.0 / 30.0) * el_p)) < 1e-9,
          f"private eff_lat 公式 now-(120/30)*elapsed: {eff_p}")

    # 无样本不缩放：已晋升但无 gaps（缓存内命中路径 promote_private 不传 gap）→ tau=tau_ref
    reg.promote_private("sn")               # gap_s=None 不记 gap
    bare = _leaf_chain([(1000, 1, "sn")], now[0] - 30.0, tag=hu.HeterCacheNodeTag.QPRIVATE)
    check(fb._effective_lat(bare, "private", now[0]) == bare.last_access_time,
          "无 gaps 样本 private 不缩放（tau=tau_ref）")

    # private tau 下 clip：gaps 中位数 1.0 < tau_private_min_s=7.5 → 按 7.5 计
    reg.promote_private("sx", gap_s=1.0)
    clip_node = _leaf_chain([(1000, 1, "sx")], now[0] - 15.0, tag=hu.HeterCacheNodeTag.QPRIVATE)
    el_c = now[0] - clip_node.last_access_time
    eff_c = fb._effective_lat(clip_node, "private", now[0])
    check(abs(eff_c - (now[0] - (120.0 / 7.5) * el_c)) < 1e-9,
          f"private tau 应 clip 到 7.5: {eff_c}")

    # struct: share>0 时 tau = tau_ref * min(4.0, 1+ln(1+share))
    hot = _leaf_chain([(1000, 1, "sh")], now[0] - 60.0, tag=hu.HeterCacheNodeTag.QSTRUCT)
    hot._share = 3
    tau_hot = 120.0 * min(4.0, 1.0 + math.log1p(3))
    el_h = now[0] - hot.last_access_time
    eff_h = fb._effective_lat(hot, "struct", now[0])
    check(abs(eff_h - (now[0] - (120.0 / tau_hot) * el_h)) < 1e-9,
          f"struct share=3 对数加成 tau={tau_hot}: {eff_h}")

    # struct 加成上限 struct_share_scale_max=4.0（默认即生效）：share=100 → tau=480
    huge = _leaf_chain([(1000, 1, "sx2")], now[0] - 60.0, tag=hu.HeterCacheNodeTag.QSTRUCT)
    huge._share = 100
    el_x = now[0] - huge.last_access_time
    eff_x = fb._effective_lat(huge, "struct", now[0])
    check(abs(eff_x - (now[0] - (120.0 / 480.0) * el_x)) < 1e-9,
          f"struct 加成应 clip 到 4.0x (tau=480): {eff_x}")

    # 3) Purified Stage 0: 未复用 QTRANS 立即 one-shot（无豁免期）；
    #    复用过（reuse_count / reuse_cross）或已升 QSTRUCT/QPRIVATE 的不进带。
    st = ep.HeterCacheStrategy(now=lambda: now[0])
    st.use_clock(lambda: now[0])

    n_tr = _leaf_chain([(500, 0, "s_tr")], now[0], tag=hu.HeterCacheNodeTag.QTRANS)
    check(st.is_one_shot(n_tr) is True, "未复用 QTRANS 立即进 one-shot（无豁免期）")

    n_re = _leaf_chain([(500, 1, "s_re")], now[0], tag=hu.HeterCacheNodeTag.QTRANS)
    check(st.is_one_shot(n_re) is False, "reuse_count>0 的 QTRANS 不进 one-shot")

    n_x = _leaf_chain([(500, 0, "s_x")], now[0], tag=hu.HeterCacheNodeTag.QTRANS)
    n_x.reuse_cross = 1
    check(st.is_one_shot(n_x) is False, "reuse_cross>0 的 QTRANS 不进 one-shot")

    n_st = _leaf_chain([(500, 0, "s_st")], now[0], tag=hu.HeterCacheNodeTag.QSTRUCT)
    n_pv = _leaf_chain([(500, 0, "s_pv")], now[0], tag=hu.HeterCacheNodeTag.QPRIVATE)
    check(st.is_one_shot(n_st) is False, "未复用 QSTRUCT 不进 one-shot")
    check(st.is_one_shot(n_pv) is False, "未复用 QPRIVATE 不进 one-shot")
    hu.SessionRegistry.reset_global()


if __name__ == "__main__":
    test_r_and_window()
    test_overwrite_and_retention()
    test_param_validation()
    test_priced_fallback_beta_weighting()
    test_two_stage_routing()
    test_queue_scales_one_way()
    test_chain_leaf_key_struct_and_floor_cap()
    test_tail_regret_timescale_and_purified_stage0()
    if FAILS:
        print(f"\n{len(FAILS)} FAILED")
        sys.exit(1)
    print("ALL PASSED")
