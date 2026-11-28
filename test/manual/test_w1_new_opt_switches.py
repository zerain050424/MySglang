"""W1-NEW-OPT 实验开关单元测试（无 torch 依赖，stub 加载）。"""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import types
from types import SimpleNamespace


class _Node:
    def __init__(self, **kw):
        self.__dict__.update(kw)

_REPO = pathlib.Path(__file__).resolve().parents[2]
_MEM_CACHE = _REPO / "python" / "sglang" / "srt" / "mem_cache"
_HETER_DIR = _MEM_CACHE / "heter_cache"


def _load_pkg(name: str, path: pathlib.Path) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    sys.modules[name] = mod
    return mod


def _load_file(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _bootstrap_heter_cache():
    for pkg in ("sglang", "sglang.srt"):
        m = types.ModuleType(pkg)
        m.__path__ = []
        sys.modules[pkg] = m
    _load_pkg("sglang.srt.mem_cache", _MEM_CACHE)
    _load_pkg("sglang.srt.mem_cache.heter_cache", _HETER_DIR)

    _load_file("sglang.srt.mem_cache.heter_cache.bench_bridge", _HETER_DIR / "bench_bridge.py")

    utils = _load_file("sglang.srt.mem_cache.heter_cache.utils", _HETER_DIR / "utils.py")
    _load_file("sglang.srt.mem_cache.heter_cache.node_share", _HETER_DIR / "node_share.py")
    _load_file("sglang.srt.mem_cache.heter_cache.regret_gate", _HETER_DIR / "regret_gate.py")
    override = _load_file("sglang.srt.mem_cache.heter_cache.override", _HETER_DIR / "override.py")
    evict = _load_file("sglang.srt.mem_cache.evict_policy", _MEM_CACHE / "evict_policy.py")
    return utils, override, evict


def test_one_shot_include_struct_switch():
    utils, _override, evict = _bootstrap_heter_cache()

    def _make_strategy(include_struct: bool):
        st = evict.HeterCacheStrategy(
            share={"one_shot_include_struct": include_struct, "one_shot_idle_s": 0.0, "one_shot_idle_pressure_s": 0.0},
            now=lambda: 100.0,
        )
        reg = st.session_registry
        reg.reset_global()
        return st, reg

    # 1) 默认关闭：STRUCT 不进 Stage 0
    st0, reg0 = _make_strategy(False)
    s0 = reg0._get_or_create("s_struct")
    s0.session_type = utils.SessionType.STRUCT
    s0.last_active = 90.0
    node = _Node(
        id=1,
        session_id="s_struct",
        reuse_count=0,
        reuse_cross=0,
        last_access_time=90.0,
        key=list(range(16)),
        value=list(range(16)),
    )
    assert reg0.get("s_struct").session_type is utils.SessionType.STRUCT
    assert st0.is_one_shot(node) is False

    # 2) 开启后：未复用且未达 share_min 的 STRUCT 进 Stage 0
    st1, reg1 = _make_strategy(True)
    s1 = reg1._get_or_create("s_struct")
    s1.session_type = utils.SessionType.STRUCT
    s1.last_active = 90.0
    assert st1.is_one_shot(node) is True

    # 3) 护栏：一旦 reuse_count > 0 或 share_of >= share_min，不再进 Stage 0
    node_reused = _Node(**{**vars(node), "reuse_count": 1})
    assert st1.is_one_shot(node_reused) is False
    node_shared = _Node(**vars(node))
    st1.node_share._meta[node_shared] = [2, set()]
    assert st1.is_one_shot(node_shared) is False


def test_struct_share_scale_max_slows_ageing():
    utils, override, _evict = _bootstrap_heter_cache()
    now = 200.0
    raw_lat = 100.0  # elapsed = 100s
    shares = {1: 1, 2: 5, 3: 500}

    fb_off = override.PricedFallback(
        params=utils.RegretGateParams(struct_share_scale_max=1.0),
        gate=None,
        tag_of=lambda n: None,
        share_of=lambda n: shares[n.id],
    )
    fb_on = override.PricedFallback(
        params=utils.RegretGateParams(struct_share_scale_max=4.0),
        gate=None,
        tag_of=lambda n: None,
        share_of=lambda n: shares[n.id],
    )

    n1 = SimpleNamespace(id=1, last_access_time=raw_lat, session_id="a")
    n2 = SimpleNamespace(id=2, last_access_time=raw_lat, session_id="b")
    n3 = SimpleNamespace(id=3, last_access_time=raw_lat, session_id="c")

    # 关闭时三者完全相同
    assert fb_off._effective_lat(n1, "struct", now) == fb_off._effective_lat(n3, "struct", now) == 100.0

    # 开启后 share 越高 effective_lat 越大（越年轻），且封顶于 4.0×（即 200 - 100/4 = 175.0）
    e1 = fb_on._effective_lat(n1, "struct", now)
    e2 = fb_on._effective_lat(n2, "struct", now)
    e3 = fb_on._effective_lat(n3, "struct", now)
    assert 100.0 < e1 < e2 < e3 == 175.0


def test_build_policy_config_merges_heter_overrides():
    cfg_mod = _load_file("sim_core_config_isolated", _REPO / "sim" / "core" / "config.py")
    SimConfig = cfg_mod.SimConfig
    build_policy_config = cfg_mod.build_policy_config

    cfg = SimConfig(
        eviction_policy="heter_cache",
        policy_config={
            "share": {"one_shot_include_struct": True, "one_shot_idle_pressure_s": 0.0},
            "regret_gate": {"struct_share_scale_max": 4.0},
        },
    )
    built = build_policy_config(cfg)
    assert built["share"]["one_shot_include_struct"] is True
    assert built["share"]["one_shot_idle_pressure_s"] == 0.0
    assert built["share"]["ageing_mode"] == "queue_ttl"
    assert built["regret_gate"]["struct_share_scale_max"] == 4.0
