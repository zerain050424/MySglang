"""RegretGate 滑窗后悔率追踪 + 两阶段裁决 + Stage 1 定价的纯逻辑单测（不需要 torch）。

被测对象：
* ``heter_cache/regret_gate.py`` 的 ``RegretGate``（R 计算、滑窗、tail 重算过滤）；
* ``heter_cache/selector.py`` 的 ``pick_victim``（Stage 0 -> Stage 1 -> min(id)）；
* ``heter_cache/override.py`` 的 ``chain_leaf_key`` 与 ``PricedFallback``（S_q 单向放大）。

口径（Design.md 两阶段流水线）：
* R_q = 窗口内 join 回队列 q 的淘汰内容 token ÷ 同窗从 q 削掉的 token；
* 一个 stamp 只归因一次（join 即摘除）；
* S_q = clip(1 + beta * R_q, 1.0, scale_max)，只放大不缩小。
"""

import importlib.util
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


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print(f"  FAIL  {msg}")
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
    # chat: 削 3 次 × 1000 = 3000；join 回 2 × 1000 = 2000 → R = 2/3
    for i in range(3):
        g.on_evict(key=100 + i, queue="chat", span=1000)
    g.on_request(key=100)
    g.on_request(key=101)
    check(g.r("chat") is not None and abs(g.r("chat") - 2000 / 3000) < 1e-9,
          f"R = 2/3, got {g.r('chat')}")
    # agentic: 削 1000，无人回来 → R = 0
    g.on_evict(key=200, queue="agentic", span=1000)
    check(g.r("agentic") == 0.0, f"无人 join → R=0, got {g.r('agentic')}")
    # 一个 stamp 只归因一次：join 已摘除
    g.on_request(key=100)
    check(g._rg_sum["chat"] == 2000, f"重复 join 不再归因：{g._rg_sum}")
    # 滑窗：时间推过 100s，chat 窗口里的样本全部过期
    now[0] += 150.0
    check(g.r("chat") is None, "过期后 R = None")


def test_overwrite_and_retention():
    """同键覆盖（重算重插后再被逐出）不产生双重归因；retain 过期后 join 不上。"""
    print("[2] stamp overwrite + retention")
    now = [1000.0]
    g = _gate(now, window_s=100.0, retain_s=1000.0, min_evicted=100)
    g.on_evict(key=900, queue="chat", span=1000)
    now[0] += 50.0
    g.on_evict(key=900, queue="agentic", span=1000)  # 覆盖：归因应到 agentic
    g.on_request(key=900)
    check(g._rg_sum.get("chat", 0) == 0, "覆盖后旧队列不归因")
    check(g._rg_sum.get("agentic", 0) == 1000, "归因到新队列")
    # retain 过期：stamp 消失，join 不上
    now[0] += 150.0
    g.on_evict(key=901, queue="chat", span=1000)
    now[0] += 1100.0
    g.on_request(key=901)
    check(g._rg_sum.get("chat", 0) == 0, "retain 过期后 join 不上")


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
        {"floor_by_queue": {"chat": -1}},
        {"tail_recompute_min": -1},
        {"tau_ref_s": 0.0},
        {"tau_by_queue": {"agentic": 0.0}},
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
    check(defaults.floor_by_queue == {"struct": 0, "agentic": 8192, "chat": 8192},
          f"HeterCache-TTFT 默认 floor_by_queue: {defaults.floor_by_queue}")


class _LeafNode:
    """可弱引用的链节点替身（NodeShareLedger 是 WeakKeyDictionary）。"""

    def __init__(self, nid, tokens, lat, rc, parent, sid, tag=None):
        self.id = nid
        self.key = [0] * tokens
        self.last_access_time = lat
        self.reuse_count = rc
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
    # chat R≈0.8，agentic R=0
    for i in range(10):
        g.on_evict(key=2000 + i, queue="chat", span=1000)
    for i in range(8):
        g.on_request(key=2000 + i)
    for i in range(10):
        g.on_evict(key=3000 + i, queue="agentic", span=1000)

    params = hu.RegretGateParams(enabled=True, floor_tokens=4096, weight=0.02, beta=1.0)
    fb = ov.PricedFallback(params, g)

    def mk_leaf(sid, tag=None):
        # 两条同形状的单段链（remain=0，缺罚 = 0.02×4096），只差队列归属
        return _LeafNode(_FakeId.next(), 1000, 10.0, 1, None, sid, tag=tag)

    chat_leaf = mk_leaf("c1")
    agentic_leaf = mk_leaf("a1")
    chat_leaf.queue_tag = hu.HeterCacheNodeTag.QCHAT
    agentic_leaf.queue_tag = hu.HeterCacheNodeTag.QAGENT
    pick = fb.pick([chat_leaf, agentic_leaf])
    check(pick is agentic_leaf,
          f"R 高的队列叶子更贵 → 选便宜的 agentic 叶子: {pick is agentic_leaf}")

    # β=0：纯形状定价，同形状叶子平票 → 由 id 定序，两叶价格相等
    key_chat = ov.chain_leaf_key(
        chat_leaf, floor_tokens=4096, weight=0.02, registry=None,
        expired_of=None, weight_scale=1.0)
    key_agentic = ov.chain_leaf_key(
        agentic_leaf, floor_tokens=4096, weight=0.02, registry=None,
        expired_of=None, weight_scale=1.0)
    check(key_chat[0] == key_agentic[0] == 10.0 + 0.02 * 4096,
          f"β=0 同形状同价：{key_chat[0]} / {key_agentic[0]}")


def test_two_stage_routing():
    """pick_victim 两阶段：Stage 0 one_shot 优先 -> Stage 1 priced -> min(id) 兜底。"""
    print("[5] two-stage pick_victim routing")
    now = [1000.0]
    g = _gate(now, window_s=1_000_000.0, retain_s=2_000_000.0, min_evicted=100)
    params = hu.RegretGateParams(enabled=True, floor_tokens=4096, weight=0.02, beta=1.0)
    fb = ov.PricedFallback(params, g)
    fb.use_clock(lambda: now[0])

    leaf = _LeafNode(_FakeId.next(), 1000, 5.0, 0, None, None,
                     tag=hu.HeterCacheNodeTag.QCHAT)
    # Stage 1：priced 装配 → 走 priced 并标 priced 来源
    st = _FakeStrategy(priced=fb)
    v1, s1 = qs.pick_victim(strategy=st, leaves=[leaf])
    check(v1 is leaf and s1 == "priced:chat", f"Stage 1 priced 路由: {v1 is leaf}/{s1}")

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
    # struct R=0.8, chat R=0.2, agentic 无样本 R=None
    for i in range(10):
        g.on_evict(key=6000 + i, queue="struct", span=1000)
        g.on_evict(key=7000 + i, queue="chat", span=1000)
    for i in range(8):
        g.on_request(key=6000 + i)
    for i in range(2):
        g.on_request(key=7000 + i)

    fb = ov.PricedFallback(g.params, g)
    scales = fb.queue_scales()
    check(abs(scales["agentic"] - 1.0) < 1e-6,
          f"R=None → S=1.0（不缩小）: {scales['agentic']}")
    check(abs(scales["chat"] - 1.2) < 1e-6, f"chat scale={scales['chat']}")
    check(abs(scales["struct"] - 1.8) < 1e-6, f"struct scale={scales['struct']}")

    # 高后悔被 scale_max 截断：R = 8192/512 = 16 → S = min(4.0, 17.0) = 4.0
    g2 = _gate(now, window_s=1_000_000.0, retain_s=2_000_000.0, min_evicted=100)
    for i in range(10):
        g2.on_evict(key=8100 + i, queue="chat", span=512)
        g2.on_request(key=8100 + i, recompute=8192)
    fb2 = ov.PricedFallback(g2.params, g2)
    scales2 = fb2.queue_scales()
    check(abs(scales2["chat"] - g2.params.scale_max) < 1e-6,
          f"R=16 应截到 scale_max={g2.params.scale_max}: {scales2['chat']}")
    check(abs(scales2["agentic"] - 1.0) < 1e-6, "无样本队列恒 1.0")


def test_chain_leaf_key_struct_and_floor_cap():
    """struct 用 shared_depth 作锚与证据门；agentic/chat 按 SessionState.L 裁剪 floor。"""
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

    # agentic/chat 按 SessionState.L 裁剪 floor_q
    reg = hu.SessionRegistry(now=lambda: now[0])
    reg.touch("s_short", rid="r1", prompt_len=3000)
    reg.touch("s_short", rid="r2", prompt_len=3000)  # len(gaps)=1
    ag_leaf = _leaf_chain([(1000, 0, "s_short"), (1000, 0, "s_short")], 10.0, tag=hu.HeterCacheNodeTag.QAGENT)
    k_cap = ov.chain_leaf_key(ag_leaf, floor_tokens=4096, weight=0.02, queue="agentic",
                              registry=reg, min_gaps=1, cap_floor_by_session_L=True)
    # _leaf_chain 2 节点中首节点为伪根 (parent=None)，故 remain=0，eff_floor=min(4096, 3000)=3000 -> penalty=60.0
    check(abs(k_cap[0] - (ag_leaf.last_access_time + 0.02 * 3000)) < 1e-6,
          f"state.L=3000 应裁剪 floor 4096→3000: got {k_cap}")


def test_chain_lru_clock_sync():
    """ChainLRUStrategy.use_clock 必须同步 SessionRegistry，避免虚拟钟与墙钟错源。"""
    print("[8] ChainLRUStrategy.use_clock syncs SessionRegistry")
    hu.SessionRegistry.reset_global()
    now = [100.0]
    st = ep.ChainLRUStrategy(
        floor_tokens=8192, weight=0.02, gate="multiturn",
        session_ttl_k=3.0, session_ttl_min_s=60.0, session_ttl_max_s=1800.0,
    )
    st.use_clock(lambda: now[0])
    reg = hu.SessionRegistry.global_instance()
    # 模拟 3 轮：t=100, 110, 120 → gaps=[10, 10]，life = max(3*10, 60) = 60s
    reg.touch("s_clk", rid="r1", prompt_len=2000)
    now[0] = 110.0
    reg.touch("s_clk", rid="r2", prompt_len=3000)
    now[0] = 120.0
    reg.touch("s_clk", rid="r3", prompt_len=4000)
    state = reg.get("s_clk")
    check(state is not None and abs(state.last_active - 120.0) < 1e-6,
          f"SessionRegistry.last_active 应为虚拟钟 120.0，实得 {getattr(state, 'last_active', None)}")
    now[0] = 150.0  # 距上次 30s < 60s → 未终结
    check(st._session_expired("s_clk") is False, "30s < 60s 不应终结")
    now[0] = 200.0  # 距上次 80s > 60s → 应终结
    check(st._session_expired("s_clk") is True, "80s > 60s 应判定终结（若时钟错源会恒为 False）")
    hu.SessionRegistry.reset_global()


def test_tail_regret_timescale_and_purified_stage0():
    """HeterCache-TTFT 三项核心：Tail-Regret 过滤、分队列近期性归一化、Purified Stage 0。"""
    print("[9] Tail-Regret + time_scale_align + Purified Stage 0")
    hu.SessionRegistry.reset_global()
    now = [1000.0]

    # 1) Tail-Regret: recompute < 2048 不记后悔；recompute >= 2048 按 recompute 记后悔
    g = _gate(now, window_s=120.0, retain_s=900.0, min_evicted=100, tail_recompute_min=2048)
    g.on_evict(key=9001, queue="chat", span=512)
    g.on_evict(key=9002, queue="chat", span=512)
    g.on_request(key=9001, recompute=512)    # 轻度尾截断 -> 记 0
    check(g.r("chat") == 0.0, f"recompute < 2048 不应记入后悔: r={g.r('chat')}")
    g.on_request(key=9002, recompute=8192)   # 大重算 -> 记 8192 / 1024 = 8.0
    check(abs(g.r("chat") - 8.0) < 1e-6, f"recompute=8192 应记 8.0, got {g.r('chat')}")

    # 2) time_scale_align: chat 闲置 45s vs agentic (tau=15s) 闲置 15s -> agentic 等效 120s 更旧
    params = hu.RegretGateParams(enabled=True, time_scale_align=True)
    fb = ov.PricedFallback(params, g)
    fb.use_clock(lambda: now[0])
    c_node = _leaf_chain([(1000, 1, "sc")], now[0] - 45.0, tag=hu.HeterCacheNodeTag.QCHAT)
    a_node = _leaf_chain([(1000, 1, "sa")], now[0] - 15.0, tag=hu.HeterCacheNodeTag.QAGENT)
    check(fb._effective_lat(a_node, "agentic", now[0]) < fb._effective_lat(c_node, "chat", now[0]),
          "agentic 闲置 15s (1x tau) 应比 chat 闲置 45s (0.375x tau) 等效更旧")

    # 3) Purified Stage 0: TRANS 正常 20s 豁免、承压 3s 豁免；单轮 STRUCT 不进 one_shot
    st = ep.HeterCacheStrategy(now=lambda: now[0])
    st.use_clock(lambda: now[0])
    reg = st.session_registry
    reg.observe_request("s_tr", rid="r1", prompt_len=500)
    reg.touch("s_tr", rid="r1", prompt_len=500)
    reg.observe_request("s_st", rid="r2", prompt_len=500)
    reg.record_cross_session_hit("s_st", "other_sid")
    reg.touch("s_st", rid="r2", prompt_len=500)

    n_tr = _leaf_chain([(500, 0, "s_tr")], now[0], tag=hu.HeterCacheNodeTag.QTRANS)
    n_st = _leaf_chain([(500, 0, "s_st")], now[0], tag=hu.HeterCacheNodeTag.QSTRUCT)
    now[0] += 5.0  # 闲置 5s：常态不进 one_shot，承压态 TRANS 进、STRUCT 不进
    st.update_pressure(available=800, capacity=1000)
    check(st.is_one_shot(n_tr) is False, "常态 5s < 20s 不进 one_shot")
    st.update_pressure(available=10, capacity=1000)  # < 5% 承压
    check(st.is_one_shot(n_tr) is True, "承压态 5s >= 3s TRANS 应立即进 one_shot")
    check(st.is_one_shot(n_st) is False, "Purified Stage 0 不应把单轮 STRUCT 打入 one_shot")
    hu.SessionRegistry.reset_global()


if __name__ == "__main__":
    test_r_and_window()
    test_overwrite_and_retention()
    test_param_validation()
    test_priced_fallback_beta_weighting()
    test_two_stage_routing()
    test_queue_scales_one_way()
    test_chain_leaf_key_struct_and_floor_cap()
    test_chain_lru_clock_sync()
    test_tail_regret_timescale_and_purified_stage0()
    if FAILS:
        print(f"\n{len(FAILS)} FAILED")
        sys.exit(1)
    print("ALL PASSED")
