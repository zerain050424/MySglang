"""RegretGate 滑窗后悔率追踪 + 两阶段裁决 + Stage 1 recost-density 定价纯逻辑单测。

被测对象：
* ``heter_cache/regret_gate.py`` 的 ``RegretGate``（R 计算、滑窗、tail 重算过滤，纯观测）；
* ``heter_cache/selector.py`` 的 ``pick_victim``（Stage 0 -> Stage 1 -> min(id)）；
* ``heter_cache/override.py`` 的 ``PricedFallback``（λ 估计与 Score 定价）。

口径：
* R_q = 窗口内 join 回队列 q 的淘汰内容 token ÷ 同窗从 q 削掉的 token（仅观测，
  不再反馈定价）；
* Stage 1 定价：Score = λ(n,t) × (1 + (D_n + L_n/2)/L_cross)^γ，驱逐最小者；
  λ_priv = S(el)/(E[T−el|T>el]+ε)，λ_struct = reuse_cross/(now−first_hit_t+ε)，
  λ_cold = p0/(el+ε)；
* Stage 0（Purified）：已老化死链 ∪ 未复用 QTRANS（无豁免期，立即进带）。

本文件的 RegretGate 队列键是任意字符串，统一用队列名 "struct" / "private"。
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
    """R = join 回的 span ÷ 削掉的 span；滑窗过期后老样本退出（纯观测面）。"""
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
        {"tail_recompute_min": -1},
        {"p0": 0.0},                    # 复用先验必须 > 0
        {"p0": 1.5},                    # 复用先验必须 <= 1
        {"eps_s": 0.0},                 # 平滑项必须 > 0
        {"l_cross_tokens": 0.0},        # 交叉尺度必须 > 0
        {"gamma": 0.5},                 # 凸放大必须 >= 1.0
    ):
        try:
            hu.RegretGateParams(**kwargs)
        except ValueError:
            continue
        check(False, f"非法参数未拒绝：{kwargs}")
    # 旧链形定价 / 弃权门的旋钮必须响亮拒绝，不允许静默失效
    for kwargs in ({"k": 1.2}, {"r_min": 0.3}, {"alpha": 0.5},
                   {"scale_min": 1.0}, {"priced_fallback": True},
                   {"early_priced": True},
                   {"floor_tokens": 1}, {"weight": 0.02}, {"beta": 1.0},
                   {"scale_max": 4.0}, {"floor_by_queue": {"private": 1}},
                   {"time_scale_align": True}, {"tau_ref_s": 120.0},
                   {"tau_private_min_s": 7.5}, {"min_gaps": 1},
                   {"struct_share_scale_max": 4.0},
                   {"cap_floor_by_session_L": True},
                   {"hazard_release": True}, {"hazard_kappa": 1.0}):
        try:
            hu.RegretGateParams(**kwargs)
            check(False, f"已删除的定价参数应被拒绝：{kwargs}")
        except TypeError:
            continue
    defaults = hu.RegretGateParams()
    check(defaults.enabled is True, "默认 enabled=True")
    check(defaults.p0 == 0.2 and defaults.eps_s == 1.0,
          f"recost 默认先验 p0=0.2 / eps_s=1.0: {defaults.p0}/{defaults.eps_s}")
    check(defaults.l_cross_tokens == 16384.0 and defaults.gamma == 1.0,
          f"recost 默认 L_cross=16384 / gamma=1.0: {defaults.l_cross_tokens}/{defaults.gamma}")
    check(defaults.tail_recompute_min == 2048, "默认 tail_recompute_min=2048")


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


class _FakeId:
    next_id = 0

    @classmethod
    def next(cls):
        cls.next_id += 1
        return cls.next_id


def _leaf_chain(segments, base_lat, tag=None):
    """segments: [(tokens, reuse_count, session_id), ...] 从浅到深，返回叶子。"""
    parent = None
    for tokens, rc, sid in segments:
        base_lat += 1.0
        parent = _LeafNode(_FakeId.next(), tokens, base_lat, rc, parent, sid, tag)
    return parent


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


def test_lambda_estimates():
    """三个 λ 来源的数值口径：private 生存/条件期望、struct 累计密度、cold 先验。"""
    print("[4] lambda estimates: priv / struct / cold")
    now = [1015.0]
    params = hu.RegretGateParams(enabled=True)
    fb = ov.PricedFallback(params)
    fb.use_clock(lambda: now[0])
    reg = hu.SessionRegistry(now=lambda: now[0])
    fb.bind_registry(reg)

    # private：gaps=[10]（会话每 10s 回访），last_active=1010 → el=5
    # S(5)=1/1，E[T-5|T>5]=10-5=5 → λ = 1/6
    reg.touch("s1", rid="r1", prompt_len=100, now=1000.0)
    reg.touch("s1", rid="r2", prompt_len=100, now=1010.0)
    p_node = _leaf_chain([(1000, 1, "s1")], 900.0, tag=hu.HeterCacheNodeTag.QPRIVATE)
    lam = fb._lambda_private(p_node, now[0])
    check(abs(lam - 1.0 / 6.0) < 1e-9, f"λ_priv = S/(E+ε) = 1/6, got {lam}")

    # private：el 超过全部历史间隔（12 > 10）→ S=0 → λ 退到 floor
    # （p0/(cold_gap_s+eps)）：判死 ≠ 处决，退到 cold 档不再零成本清除
    now[0] = 1022.0
    floor = params.p0 / (params.cold_gap_s + params.eps_s)
    got = fb._lambda_private(p_node, now[0])
    check(abs(got - floor) < 1e-9,
          f"el>全部历史间隔 → λ=floor({floor:.6f}), got {got}")

    # private 无 gaps（会话无记录）→ 退 cold：λ = p0/(cold_gap_s+el+ε)
    now[0] = 1015.0
    bare = _leaf_chain([(1000, 1, "s_missing")], 900.0, tag=hu.HeterCacheNodeTag.QPRIVATE)
    lam_cold = fb._lambda_private(bare, now[0])
    el = now[0] - bare.last_access_time
    check(abs(lam_cold - params.p0 / (params.cold_gap_s + el + params.eps_s)) < 1e-9,
          f"无历史退 cold λ=p0/(cold_gap_s+el+ε): {lam_cold}")

    # struct：first_hit=900, cross=4, now=1015 → λ = 4/115
    st_node = _leaf_chain([(1000, 1, None)], 900.0, tag=hu.HeterCacheNodeTag.QSTRUCT)
    st_node.reuse_cross = 4
    fb._first_hit_of = lambda n: 900.0
    lam_st = fb._lambda_struct(st_node, now[0])
    check(abs(lam_st - 4.0 / (1015.0 - 900.0 + 1.0)) < 1e-9,
          f"λ_struct = cross/(now-first+ε): {lam_st}")

    # struct 从未被跨会话命中 → 退 cold
    st_fresh = _leaf_chain([(1000, 1, None)], 900.0, tag=hu.HeterCacheNodeTag.QSTRUCT)
    lam_fresh = fb._lambda_struct(st_fresh, now[0])
    el_f = now[0] - st_fresh.last_access_time
    check(abs(lam_fresh - params.p0 / (params.cold_gap_s + el_f + params.eps_s)) < 1e-9,
          f"struct 无命中退 cold: {lam_fresh}")

    # cold 直呼：λ = p0/(cold_gap_s + el + ε)
    cold_node = _leaf_chain([(1000, 0, None)], 900.0, tag=hu.HeterCacheNodeTag.QPRIVATE)
    lam_c = fb._lambda_cold(cold_node, now[0])
    el_c = now[0] - cold_node.last_access_time
    check(abs(lam_c - 0.2 / (params.cold_gap_s + el_c + 1.0)) < 1e-9,
          f"λ_cold = p0/(cold_gap_s+el+ε): {lam_c}")


def test_two_stage_routing():
    """pick_victim 两阶段：Stage 0 one_shot 优先 -> Stage 1 priced -> min(id) 兜底。"""
    print("[5] two-stage pick_victim routing")
    now = [1000.0]
    params = hu.RegretGateParams(enabled=True)
    fb = ov.PricedFallback(params)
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


def test_score_ranking_and_tiebreak():
    """Score 排序：λ 高的更贵先留；链上叶代价因子更大更受保护；
    完全同分时按 id 稳定 tie-break。"""
    print("[6] score ranking: lambda × cost factor + tie-break")
    now = [1000.0]
    params = hu.RegretGateParams(enabled=True)
    fb = ov.PricedFallback(params)
    fb.use_clock(lambda: now[0])

    # 同为 cold、同 leaf_len，刚被访问（el 小）的 λ 大 → Score 大 → 保留；
    # 闲置久的先走（深度加权 LRU）。
    fresh = _leaf_chain([(1000, 0, None)], 995.0, tag=hu.HeterCacheNodeTag.QPRIVATE)
    stale = _leaf_chain([(1000, 0, None)], 5.0, tag=hu.HeterCacheNodeTag.QPRIVATE)
    pick = fb.pick([fresh, stale])
    check(pick is stale, "同形状下闲置久的叶子 Score 更小，先被驱逐")

    # 链上叶（remain>0）代价因子更大：同 el 同 cold 时，孤立叶先走
    # （两段链首段是伪根不算 remain，用三段链才有 remain=1000）
    lone = _leaf_chain([(1000, 0, None)], 500.0, tag=hu.HeterCacheNodeTag.QPRIVATE)
    deep = _leaf_chain([(1000, 0, None), (1000, 0, None), (1000, 0, None)], 498.0,
                       tag=hu.HeterCacheNodeTag.QPRIVATE)
    pick2 = fb.pick([lone, deep])
    check(pick2 is lone, "同 λ 下链上叶 cost factor 更大，孤立叶先被驱逐")

    # score_key 数值：单段叶 remain=0, leaf=1000 → factor = 1 + 500/16384
    key = fb.score_key(lone, now=1000.0)
    el = 1000.0 - lone.last_access_time
    lam = params.p0 / (params.cold_gap_s + el + params.eps_s)
    factor = 1.0 + 500.0 / params.l_cross_tokens
    check(abs(key[0] - lam * factor) < 1e-9, f"Score = λ×factor: {key[0]} vs {lam*factor}")
    check(key[1] == -0.0 and key[2] == lone.id, f"tie 键 (-remain, id): {key[1]}/{key[2]}")

    # 完全同分的两叶（同 el 同形状同长度）→ 按 id 稳定排序
    twin_a = _leaf_chain([(1000, 0, None)], 500.0, tag=hu.HeterCacheNodeTag.QPRIVATE)
    twin_b = _leaf_chain([(1000, 0, None)], 500.0, tag=hu.HeterCacheNodeTag.QPRIVATE)
    first, second = sorted([twin_a, twin_b], key=lambda n: n.id)
    pick3 = fb.pick([twin_b, twin_a])
    check(pick3 is first, "完全同分 → id 小者先驱逐")


def test_gamma_protection():
    """γ>1 对深层节点超线性保护：构造 λ 差小于 factor 差的场景，
    γ=1 时深叶先走，γ=3 时深叶被凸保护反超（浅叶先走）。"""
    print("[7] gamma convex protection")
    now = [1000.0]
    params = hu.RegretGateParams(enabled=True, gamma=1.0)
    fb = ov.PricedFallback(params)
    fb.use_clock(lambda: now[0])

    # 数值设计（纯 cold 场景，λ=p0/(cold_gap_s+el+ε)；cold_gap_s=120 压平
    # λ 曲线，el 差需拉大才能让 λ 主导）：
    #   浅叶 el=15 → λ=0.2/143 ≈ 0.001399，factor≈1.0305
    #   深叶 el=35 → λ=0.2/163 ≈ 0.001227，remain=1000 → factor≈1.0916
    # γ=1: S浅=0.001442 > S深=0.001339 → 深叶先走（λ 主导，闲置更久先出）；
    # γ=3: S浅=0.001531 < S深=0.001596 → 浅叶先走（深叶受凸保护反超）。
    hot_shallow = _leaf_chain([(1000, 0, None)], 984.0,
                              tag=hu.HeterCacheNodeTag.QPRIVATE)   # el≈15
    cold_deep = _leaf_chain([(1000, 0, None), (1000, 0, None), (1000, 0, None)],
                            962.0, tag=hu.HeterCacheNodeTag.QPRIVATE)  # el≈35, remain=1000

    pick1 = fb.pick([hot_shallow, cold_deep])
    check(pick1 is cold_deep, "γ=1：λ 主导，闲置更久的深叶先走")

    params_hi = hu.RegretGateParams(enabled=True, gamma=3.0)
    fb_hi = ov.PricedFallback(params_hi)
    fb_hi.use_clock(lambda: now[0])
    s_shallow = fb_hi.score_key(hot_shallow, now=1000.0)
    s_deep = fb_hi.score_key(cold_deep, now=1000.0)
    check(s_deep[0] > s_shallow[0], f"γ=3：深叶保护反超（{s_deep[0]:.3g} > {s_shallow[0]:.3g}）")
    pick2 = fb_hi.pick([hot_shallow, cold_deep])
    check(pick2 is hot_shallow, "γ=3：热浅叶被牺牲，冷深叶受凸保护")


def test_tail_regret_and_purified_stage0():
    """Tail-Regret 观测过滤 + Purified Stage 0（定价换血后 Stage 0 语义不变）。"""
    print("[8] Tail-Regret(观测) + Purified Stage 0")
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

    # 2) Purified Stage 0: 未复用 QTRANS 立即 one-shot（无豁免期）；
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
    test_lambda_estimates()
    test_two_stage_routing()
    test_score_ranking_and_tiebreak()
    test_gamma_protection()
    test_tail_regret_and_purified_stage0()
    if FAILS:
        print(f"\n{len(FAILS)} FAILED")
        sys.exit(1)
    print("ALL PASSED")
