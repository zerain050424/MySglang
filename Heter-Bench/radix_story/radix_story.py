"""radix_story — HeterCache 分类演化演示（共享系统提示词 + few-shot + 私有 agent 会话）。

用真实 HeterCacheRadixCache 全链路（insert / match_prefix / evict / Ghost / 改标 /
定价）跑一个 4 会话小语料，把 radix tree 的结构演化与节点分类过程渲染成 12 帧 PNG。

装载手法照抄 test/manual/test_heter_ghost_v2.py：stub 顶掉重依赖，python/ 下模块按
路径装载；CacheInitParams 换最小 dataclass，KVCacheEventRecorder 换空方法类。
跑法：
    PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg python3 Heter-Bench/radix_story/radix_story.py
"""

import dataclasses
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
_OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

# ---------------------------------------------------------------------------
# [1] stub 装载（照抄 test_heter_ghost_v2.py:42-103）
# ---------------------------------------------------------------------------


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


class _StubKVEvents:
    """功能性 KVCacheEventRecorder 替身（真实 __init__ 会带参构造）。"""

    def __init__(self, enabled=False, page_size=1):
        self.enabled = enabled
        self.page_size = page_size

    def record_store(self, *a, **k):
        pass

    def record_remove(self, *a, **k):
        pass

    def record_all_cleared(self, *a, **k):
        pass


_stub_module("sglang.srt.mem_cache.events", KVCacheEventRecorder=_StubKVEvents)

hu = _load("sglang.srt.mem_cache.heter_cache.utils", os.path.join(_HC_DIR, "utils.py"))
_load("sglang.srt.mem_cache.heter_cache.ghost", os.path.join(_HC_DIR, "ghost.py"))
_load("sglang.srt.mem_cache.heter_cache.selector", os.path.join(_HC_DIR, "selector.py"))
_load(
    "sglang.srt.mem_cache.heter_cache.node_share", os.path.join(_HC_DIR, "node_share.py")
)
ov = _load("sglang.srt.mem_cache.heter_cache.override", os.path.join(_HC_DIR, "override.py"))
_load(
    "sglang.srt.mem_cache.heter_cache.regret_gate", os.path.join(_HC_DIR, "regret_gate.py")
)
_load(
    "sglang.srt.mem_cache.heter_cache.bench_bridge",
    os.path.join(_HC_DIR, "bench_bridge.py"),
)
ep = _load("sglang.srt.mem_cache.evict_policy", os.path.join(_CACHE_DIR, "evict_policy.py"))

_stub_module(
    "sglang.srt.mem_cache.utils",
    get_eviction_strategy=lambda policy, config=None: ep.HeterCacheStrategy(
        **(config or {})
    ),
    split_node_hash_value=lambda h, n, p: (None, None),
)


@dataclasses.dataclass
class CacheInitParams:
    """真实 __init__ 路径所需的参数组（字段全集，默认值对齐真实 dataclass）。"""

    disable: bool = False
    req_to_token_pool: object = None
    token_to_kv_pool_allocator: object = None
    page_size: int = 1
    is_eagle: bool = False
    tp_cache_group: object = None
    attn_cp_cache_group: object = None
    attn_tp_cache_group: object = None
    pp_cache_group: object = None
    eviction_policy: str = "lru"
    eviction_policy_config: dict = None
    enable_metrics: bool = False
    enable_kv_cache_events: bool = False
    enable_session_radix_cache: bool = False
    enable_mamba_extra_buffer: bool = False
    enable_mamba_extra_buffer_lazy: bool = False
    pp_rank: int = 0
    pp_size: int = 1
    attn_cp_rank: int = 0
    attn_cp_size: int = 1
    chunked_prefill_size: object = None
    sliding_window_size: object = None
    cache_ttl_seconds: object = None
    now: object = None
    tree_components: object = None
    component_registry_override: object = None
    mtp_draft_device_pools: tuple = ()


_stub_module("sglang.srt.mem_cache.cache_init_params", CacheInitParams=CacheInitParams)
bpc = _load(
    "sglang.srt.mem_cache.base_prefix_cache",
    os.path.join(_CACHE_DIR, "base_prefix_cache.py"),
)
rc = _load("sglang.srt.mem_cache.radix_cache", os.path.join(_CACHE_DIR, "radix_cache.py"))
hrc = _load(
    "sglang.srt.mem_cache.heter_cache.radix_cache",
    os.path.join(_HC_DIR, "radix_cache.py"),
)

# ---------------------------------------------------------------------------
# [2] 时钟 / 伪分配器 / 语料
# ---------------------------------------------------------------------------

CLOCK = {"t": 0.0}


class MockAlloc:
    device = "cpu"

    def __init__(self, size):
        self.size = int(size)
        self._alloc = 0

    def available_size(self):
        return self.size - self._alloc

    def free_segment(self, value, start_pos=0):
        self._alloc -= len(value)


VOCAB = {}
INV_VOCAB = {}


def _tok(word):
    if word not in VOCAB:
        idx = len(VOCAB)
        VOCAB[word] = idx
        INV_VOCAB[idx] = word
    return VOCAB[word]


def _decode_key(key, max_words=18):
    try:
        ids = list(key.raw_token_ids()) if hasattr(key, "raw_token_ids") else list(key)
    except Exception:
        ids = []
    words = [INV_VOCAB.get(int(i), "?") for i in ids[:max_words]]
    text = " ".join(words)
    if len(ids) > max_words:
        text += " …"
    return text


def _ids(text):
    return [_tok(w) for w in text.split()]


def _key(text):
    return rc.RadixKey(array("q", _ids(text)), None)


def _words(text):
    return text.split()


# ---- 语料 ------------------------------------------------------------------
H_SYS = """You are a coding agent that fixes GitHub issues in this repository.
Always read the failing test before you edit any source file.
Use the repository search tool to locate the relevant symbols first.
Explain your plan in one short paragraph before making changes.
Run the full test suite after every edit you apply.
Finish with the final patch and a one line summary of the fix."""

H_SHOT1 = ("Example one: task fix a typo in the readme, "
           "thought scan the docs folder, tool edit the file, result done.")
H_SHOT2 = ("Example two: task add a missing import, "
           "thought grep the error message, tool patch the module, result tests pass.")

H_TEXT = " ".join([H_SYS, H_SHOT1, H_SHOT2])

A1 = ("issue four oh two says login refresh loops forever, "
      "thought the token cache never expires, "
      "tool open auth session module, "
      "found the refresh branch ignores retry count, "
      "patch add a bounded retry with backoff, "
      "result login test green again.")
A2 = ("next turn the reviewer asks for a regression test, "
      "thought reuse the login fixture, "
      "tool write test login retry, "
      "assert the loop stops after three tries, "
      "result new test passes with the patch.")
A3 = ("third turn the linter flags a long line, "
      "thought split the retry condition, "
      "tool run the formatter, "
      "result style check green, "
      "patch unchanged in behavior.")
A4 = ("final turn prepare the changelog entry, "
      "thought summarize the retry fix, "
      "tool append changelog, "
      "result ready for review, "
      "summary bounded retry with backoff.")

B1 = ("issue five twelve reports a flaky download test, "
      "thought the temp file name collides, "
      "tool open download helper, "
      "found the tmp name lacks a pid suffix, "
      "patch append process id to temp name, "
      "result flaky test passes ten times in a row.")
B2 = ("second turn add a stress loop, "
      "thought run the helper twenty times, "
      "tool extend the test, "
      "result no collisions observed.")

C_TEXT = ("issue six thirteen wants a dry run mode for the release script, "
          "thought the publish step should print actions without touching files, "
          "tool open the release script, "
          "add a dry run flag that logs every planned step, "
          "wire the flag through staging and upload helpers, "
          "keep the default behavior unchanged for ci, "
          "result the dry run prints a full plan and exits clean, "
          "reviewers can audit the plan before any file changes, "
          "the ci pipeline stays untouched when the flag is absent, "
          "operators gain a safe preview of every publish step, "
          "the plan output is stable across repeated invocations, "
          "the dry run log lines carry the target path of every action.")

D_TAIL = ("meanwhile issue six twenty asks the same script to emit a json plan file, "
          "thought reuse the dry run plan but serialize it, "
          "tool add a json output flag, "
          "result plan file written and validated.")

E_TEXT = ("issue seven oh one asks for a changelog lint rule, "
         "thought validate each entry format, "
         "tool open the changelog file, "
         "add a checker that flags missing issue numbers, "
         "run it over the history, "
         "three entries fail the format, "
         "fix them in place, "
         "result the lint passes and the diff is minimal, "
         "the reviewers sign off quickly, "
         "the release manager asks for a weekly digest, "
         "thought summarize the changelog entries, "
         "tool generate a digest report, "
         "group entries by component and severity, "
         "result the digest covers the last seven days, "
         "the team adopts it for every release review.")

OVERLAP = 70
D_TEXT = " ".join(_words(C_TEXT)[:OVERLAP] + _words(D_TAIL))

H_N = len(_words(H_TEXT))
A_N = [len(_words(t)) for t in (A1, A2, A3, A4)]
B_N = [len(_words(t)) for t in (B1, B2)]
C_N = len(_words(C_TEXT))
D_N = len(_words(D_TEXT))
E_N = len(_words(E_TEXT))

# ---- 机制前提断言 -----------------------------------------------------------
# 三条私有段都以同一词 "issue" 开头：radix 按 token 共享，该词并入共享节点，
# H 节点实际 H_N+1 token，各尾段少 1 token。
BOUND = 64
_c_span = (H_N + 1, H_N + C_N)  # C' 节点跨度（不含并入共享节点的首词）
_c_bounds = [b for b in range(_c_span[0], _c_span[1]) if b % BOUND == 0]
assert _c_bounds, "C' 必须跨过至少一个 64-token chunk 边界，Ghost 指纹才存在"
assert _c_bounds[0] <= H_N + OVERLAP - 2, "S4 与 C 的重叠必须覆盖首个边界，否则 Ghost 命中为 0"
assert C_N - 1 >= E_N - 10, "C 必须足以一次付清 S3b 的空间缺口（frame 08 整段死）"
GHOST_B0, GHOST_B1 = _c_bounds[0], _c_bounds[-1]

# ---------------------------------------------------------------------------
# [3] 缓存装配
# ---------------------------------------------------------------------------

hu.SessionRegistry.reset_global()
CAP = 420
ALLOC = MockAlloc(CAP)

cache = hrc.HeterCacheRadixCache.create_simulated(
    mock_allocator=ALLOC,
    page_size=1,
    eviction_policy="heter_cache",
    eviction_policy_config=None,
    now=lambda: CLOCK["t"],
)
strategy = cache.eviction_strategy
pf = strategy.priced_fallback
registry = cache.session_registry

# 淘汰序列记录：包装 _record_eviction_regret（evict 循环里每 victim 必经）。
EVICT_LOG = []
LAST_EVICT = []
_orig_rer = cache._record_eviction_regret


def _logged_rer(victim, source):
    EVICT_LOG.append(
        {
            "id": victim.id,
            "source": source,
            "tokens": len(victim.value),
            "aged": strategy.is_aged(victim),
            "queue": strategy.node_tag(victim).queue_name,
            "el": round(CLOCK["t"] - victim.last_access_time, 1),
        }
    )
    return _orig_rer(victim, source)


cache._record_eviction_regret = _logged_rer


def resident_tokens():
    total, stack = 0, [cache.root_node]
    while stack:
        node = stack.pop()
        for child in node.children.values():
            total += len(child.key)
            stack.append(child)
    return total


def sync_alloc():
    ALLOC._alloc = resident_tokens()


def do_turn(sid, rid, text, *, touch_len=None):
    """一次请求：match（admission）→ touch（采样轮间隔）→ 需要则预淘汰 → insert。"""
    CLOCK_before = CLOCK["t"]
    result = cache.match_prefix(
        bpc.MatchPrefixParams(
            key=_key(text),
            req=SimpleNamespace(rid=rid, session_id=sid),
            count_reuse=True,
        )
    )
    matched = int(result.device_indices.numel())
    registry.touch(sid, rid, len(_words(text)) if touch_len is None else touch_len)
    suffix = len(_words(text)) - matched
    pre_evict = None
    if ALLOC.available_size() < suffix:
        deficit = suffix - ALLOC.available_size()
        EVICT_LOG.clear()
        cache.evict(bpc.EvictParams(num_tokens=deficit))
        pre_evict = list(EVICT_LOG)
        LAST_EVICT.clear()
        LAST_EVICT.extend(pre_evict)
    EVICT_LOG.clear()
    cache.insert(bpc.InsertParams(key=_key(text), value=None, session_id=sid))
    sync_alloc()
    return matched, suffix, pre_evict


def find_nodes(pred):
    out, stack = [], [cache.root_node]
    while stack:
        node = stack.pop()
        for child in node.children.values():
            if pred(child):
                out.append(child)
            stack.append(child)
    return out


def ghost_entries():
    """{pos: [owner, ...]}：同位置可有多个不同内容哈希的指纹（不同属主）。"""
    out = {}
    for k, (e, _seq) in strategy.ghost._entries.items():
        out.setdefault(int.from_bytes(k[:8], "little"), []).append(e.owner_sid)
    return out


# ---------------------------------------------------------------------------
# [4] 语义命名与快照
# ---------------------------------------------------------------------------

SESSION_ROLE = {
    "S1": "Agent-A",
    "S2": "Agent-B",
    "S3": "OneShot-C",
    "S3b": "Burst-E",
    "S4": "Task-D",
}


def _role_of(sid):
    return SESSION_ROLE.get(sid, sid or "?")


def _semantic_label(sid, start, n, tag):
    """根据真实语料区间映射人类可读的语义段名 (full_label, short_label)。"""
    if start == 0:
        if n > H_N + 5:
            return "Sys+FewShot + A·T1", "Sys+A·T1"
        return "Sys+FewShot", "Sys+FS"
    if sid == "S1":
        if start < H_N + A_N[0] - 5:
            return "A·T1 LoginFix", "A·T1"
        if start < H_N + A_N[0] + A_N[1] - 5:
            return "A·T2 RegTest", "A·T2"
        if start < H_N + A_N[0] + A_N[1] + A_N[2] - 5:
            return "A·T3 Linter", "A·T3"
        return "A·T4 Changelog", "A·T4"
    if sid == "S2":
        if start < H_N + B_N[0] - 5:
            return "B·T1 FlakyFix", "B·T1"
        return "B·T2 StressLoop", "B·T2"
    if sid == "S3":
        return "C·DryRun", "C·DryRun"
    if sid == "S3b":
        return "E·LintBurst", "E·Burst"
    if sid == "S4":
        if tag == "struct" or start == H_N + 1:
            return "C∩D Shared", "C∩D"
        return "D·JSON Tail", "D·Tail"
    return f"{_role_of(sid)}@{start}", f"{_role_of(sid)}"


def _evict_reason(source, aged):
    """将底层 source/aged 转为可读因果标签与是否写入 Ghost。"""
    if source == "one_shot" and aged:
        return "Stage 0 老化死链（不写 Ghost）", False
    if source == "one_shot":
        return "Stage 0 瞬态 → 写 Ghost", True
    if source.startswith("priced:"):
        return "Stage 1 低分驱逐 (λ=0)", False
    return f"驱逐 ({source})", False


def snapshot(*, aged_marks=False):
    nodes, stack = [], [(cache.root_node, None)]
    while stack:
        node, parent_id = stack.pop()
        for child in node.children.values():
            tag = hu.HeterCacheNodeTag.coerce(child.queue_tag).queue_name
            start = int(child.abs_start)
            n_tok = len(child.key)
            full_lbl, short_lbl = _semantic_label(child.session_id, start, n_tok, tag)
            is_leaf = len(child.children) == 0
            is_aged = strategy.is_aged(child)
            entry = {
                "id": child.id,
                "parent": parent_id,
                "tag": tag,
                "start": start,
                "n": n_tok,
                "sid": child.session_id,
                "role": _role_of(child.session_id),
                "label": full_lbl,
                "short_label": short_lbl,
                "text_preview": _decode_key(child.key),
                "last": float(child.last_access_time),
                "share": strategy.node_share.share_of(child),
                "cross": int(getattr(child, "reuse_cross", 0) or 0),
                "leaf": is_leaf,
                "aged": is_aged,
                "status_alert": "",
            }
            if is_leaf:
                lam = pf._lambda(child, CLOCK["t"])
                remain, leaf_len = ov._chain_tokens(child)
                factor = 1.0 + (remain + leaf_len / 2.0) / pf.params.l_cross_tokens
                score = pf.score_key(child, CLOCK["t"])[0]
                st = registry.get(child.session_id)
                gaps = list(getattr(st, "gaps", []) or []) if st else []
                expired = strategy.session_expired(child) if tag != "struct" else False
                life = strategy.session_life_s(st) if st else None
                lam_src = (
                    "cold"
                    if (tag != "struct" and not gaps)
                    or (tag == "struct" and entry["cross"] <= 0)
                    else ("struct" if tag == "struct" else "priv")
                )
                is_os = strategy.is_one_shot(child)
                stage0_pri = 0 if (is_os and is_aged) else (1 if is_os else 2)
                entry.update(
                    {
                        "lam": float(lam),
                        "lam_src": lam_src,
                        "factor": float(factor),
                        "score": float(score),
                        "gaps": [round(float(g), 1) for g in gaps],
                        "expired": bool(expired),
                        "life": round(float(life), 1) if life is not None else None,
                        "stage0_pri": stage0_pri,
                    }
                )
                if aged_marks:
                    if expired or (tag == "struct" and is_aged):
                        entry["status_alert"] = "TTL 超时" if tag == "struct" else "会话过期"
                    elif tag == "private" and life is None:
                        entry["status_alert"] = "gap<3 · λ=0"
                    elif tag == "trans":
                        entry["status_alert"] = "Stage 0 瞬态"
            elif aged_marks and tag == "struct" and is_aged:
                entry["status_alert"] = "TTL超时(非叶)"
            nodes.append(entry)
            stack.append((child, child.id))
    return nodes


# ---------------------------------------------------------------------------
# [5] 渲染桥接（交互式 HTML/SVG + Chromium 高清 PNG）
# ---------------------------------------------------------------------------

import visualizer as viz  # 同目录独立模块

FRAMES = []
PREV_NODES = {}  # id -> 上一帧节点快照


def render(idx, title, subtitle, *, pricing=False, aged_marks=False, event_badge="",
           summary_note="", fname=None):
    global PREV_NODES
    nodes = snapshot(aged_marks=aged_marks)
    now_ids = {n["id"] for n in nodes}

    # 标记帧间状态跃迁（NEW / ↑ Promoted / ✂ Split）
    prev_starts = {(p["sid"], p["start"], p["n"]) for p in PREV_NODES.values()}
    for n in nodes:
        prev = PREV_NODES.get(n["id"])
        if prev is None:
            n["is_new"] = True
            n["promoted"] = False
            n["is_split"] = any(
                p["start"] == n["start"] and p["n"] > n["n"]
                for p in PREV_NODES.values()
            )
        else:
            n["is_new"] = False
            n["promoted"] = prev["tag"] != n["tag"]
            n["is_split"] = prev["n"] > n["n"]

    why_map = {e["id"]: _evict_reason(e["source"], e["aged"]) for e in LAST_EVICT}
    evicted = []
    for nid, p in PREV_NODES.items():
        if nid not in now_ids:
            why_lbl, wrote_ghost = why_map.get(nid, ("Stage 0 瞬态 → 写 Ghost", True))
            evicted.append(
                {
                    "id": nid,
                    "start": p["start"],
                    "n": p["n"],
                    "sid": p["sid"],
                    "role": p["role"],
                    "label": p["label"],
                    "why_label": why_lbl,
                    "wrote_ghost": wrote_ghost,
                }
            )

    ghost_raw = ghost_entries()
    ghost_list = [
        {"pos": int(pos), "owners": sorted({_role_of(o) for o in owners})}
        for pos, owners in sorted(ghost_raw.items())
    ]

    counts = {"trans": 0, "struct": 0, "private": 0}
    for n in nodes:
        counts[n["tag"]] += n["n"]

    frame_obj = {
        "idx": idx,
        "title": title,
        "subtitle": subtitle,
        "event_badge": event_badge,
        "summary_note": summary_note,
        "clock_s": int(CLOCK["t"]),
        "cap": CAP,
        "resident": resident_tokens(),
        "counts": counts,
        "bound": BOUND,
        "x_max": 256,
        "shared_head_len": H_N + 1,
        "pricing": pricing,
        "aged_marks": aged_marks,
        "nodes": nodes,
        "evicted": evicted,
        "ghost": ghost_list,
    }
    FRAMES.append(frame_obj)
    PREV_NODES = {n["id"]: dict(n) for n in nodes}
    print(f"  frame {idx:02d}: {title}  resident={frame_obj['resident']}")
    return nodes


print("== radix_story：共享头部 + 私有 agent 会话的分类演化 ==")
os.makedirs(_OUT_DIR, exist_ok=True)

# 01-04：Agent-A 四轮
CLOCK["t"] = 1
do_turn("S1", "s1-t1", " ".join([H_TEXT, A1]))
render(
    1,
    "Agent-A 第 1 轮写入：一切从 Stage 0 Transient 起步",
    "新会话 Agent-A 首次到达：整条链（共享头部 Sys+FewShot + 私有任务 A·T1）全部标记为 Transient (Stage 0)。"
    "共享头部此时没有任何特权——HeterCache 只认真实复用事实，不靠语义猜测。",
    event_badge="Stage 0 准入",
    summary_note="零语义先验：首轮写入全部进入 Stage 0 (Transient)，防止一次性请求污染 Stage 1。",
)

CLOCK["t"] = 401
do_turn("S1", "s1-t2", " ".join([H_TEXT, A1, A2]))
render(
    2,
    "Agent-A 第 2 轮：同会话重读 → 晋升 Private，新尾块直通 Stage 1",
    "Agent-A 重读自己的前段（缓存内命中且 sid == sid_orig）：命中前段晋升为 Private (Stage 1)，会话确认为多轮私有会话；"
    "新追加的 A·T2 直接作为 Private 进入 Stage 1（免除每轮新尾块的 1-turn miss 税），同时记录首条轮间隔 400s。",
    event_badge="同会话晋升",
    summary_note="已确认的多轮私有会话，后续轮次新后缀直接绕过 Stage 0 进入 Private。",
)

CLOCK["t"] = 951
do_turn("S1", "s1-t3", " ".join([H_TEXT, A1, A2, A3]))
render(
    3,
    "Agent-A 第 3 轮：私有长链继续生长（累计 2 条间隔样本）",
    "新尾块 A·T3 直生 Private (Stage 1)，记录第 2 条间隔 550s。"
    "注意公共头部 Sys+FewShot 此时仍是 Agent-A 名下的 Private——只有被其他会话跨会话命中后才会翻转为 Shared。",
    event_badge="Private 生长",
    summary_note="前缀深度 D_n 持续增长，为 Stage 1 的 Recost-Density 代价因子提供保护依据。",
)

CLOCK["t"] = 1651
do_turn("S1", "s1-t4", " ".join([H_TEXT, A1, A2, A3, A4]))
render(
    4,
    "Agent-A 第 4 轮：动态寿命判据 L_life(s) 武装完毕",
    "A·T4 直生 Private。Agent-A 已积累 3 条轮间隔样本（400 / 550 / 700s），"
    "动态会话寿命 L_life = clip(4 × P90, 180s, 1800s) = 1800s 正式生效，用于后续自动识别死会话。",
    event_badge="寿命武装",
    summary_note="会话累计 ≥3 个间隔样本后自动启用 L_life(s)，既保护慢多轮又清理终结死链。",
)

# 05-06：Agent-B 两轮（跨会话命中）
CLOCK["t"] = 1701
do_turn("S2", "s2-t1", " ".join([H_TEXT, B1]))
_h_nodes = [n for n in snapshot() if n["start"] == 0]
assert all(n["tag"] == "struct" for n in _h_nodes), "H 应已翻成 QSTRUCT"
render(
    5,
    "Agent-B 第 1 轮：跨会话命中 → Sys+FewShot 翻转为 Shared",
    "Agent-B 匹配到公共头部 Sys+FewShot（在分叉点就地切分）：跨会话复用事实触发节点从 Private 翻转为 Shared (Stage 1)，"
    "累加跨会话命中 C_cross 并登记共享锚点。Agent-B 自身尚未证明多轮，其私有后缀 B·T1 留在 Stage 0 (Transient)。",
    event_badge="跨会话晋升",
    summary_note="跨会话复用只晋升公共前缀为 Shared，不让新会话的一次性尾缀搭便车。",
)

CLOCK["t"] = 2251
do_turn("S2", "s2-t2", " ".join([H_TEXT, B1, B2]))
render(
    6,
    "Agent-B 第 2 轮：B·T1 晋升 Private，公共头部保持 Shared",
    "Agent-B 再次回访重读自己的 B·T1 → B·T1 升为 Private、Agent-B 确认为多轮会话（间隔 550s），新后缀 B·T2 直通 Private。"
    "公共头部 Sys+FewShot 保持 Shared 状态，不会被单会话命中拉回 Private。",
    event_badge="双会话共存",
    summary_note="一棵物理 Radix Tree 上，Shared 主干与两条独立 Private 多轮长链自然分层共存。",
)

# 07：OneShot-C 单轮
CLOCK["t"] = 2301
m3, sfx3, _ = do_turn("S3", "s3-t1", " ".join([H_TEXT, C_TEXT]))
render(
    7,
    "OneShot-C 单轮到达：C·DryRun 暂驻 Stage 0，缓存逼近满载",
    f"Sys+FewShot 第 3 次被跨会话命中（共享数 +1）。单轮任务 OneShot-C 的后缀 C·DryRun 以 Transient 写入 Stage 0；"
    f"此刻总驻留 {resident_tokens()} / {CAP} tok，缓存已无余量，下一次写入将触发淘汰。",
    event_badge="逼近容量上限",
    summary_note="OneShot-C 尚未获得二次复用证明，被严格隔离在 Stage 0 优先排空区。",
)

# 08：Burst-E 填充会话到达 → 压力 → C 整段被排空 + 写 Ghost
CLOCK["t"] = 2321
m_e, sfx_e, pre_evict = do_turn("S3b", "s3b-t1", " ".join([H_TEXT, E_TEXT]))
assert pre_evict and all(e["queue"] == "trans" for e in pre_evict), "frame 08 应只排空 QTRANS"
assert sum(e["tokens"] for e in pre_evict) == C_N - 1, "C 应整段被排空（未被 match 切分）"
_g = ghost_entries()
assert GHOST_B0 in _g and GHOST_B1 in _g, "C 的两个 chunk 指纹都应写入 Ghost"
C_KEYS = {k for k, (e, _s) in strategy.ghost._entries.items() if e.owner_sid == "S3"}
assert len(C_KEYS) == 2, "C 应恰好留下两个指纹"
render(
    8,
    "Burst-E 冲刷触发 Stage 0 排空：C·DryRun 整段逐出并写入 Ghost",
    f"单轮突增流量 Burst-E 到达，触发容量淘汰。Stage 0 严格优先排空未复用瞬态节点 C·DryRun（整段 {C_N - 1} tok），"
    f"保护所有 Stage 1 节点零受损；同时在 64-token 边界 @{GHOST_B0}、@{GHOST_B1} 写入 Ghost 指纹（归属 OneShot-C），打破失忆循环。",
    event_badge="Stage 0 排空 → Ghost",
    summary_note=f"非老化 Stage 0 瞬态淘汰写入 Ghost（@{GHOST_B0}, @{GHOST_B1}），仅占元数据、0 KV 显存。",
)

# 09：Task-D 到达：缓存只命中 H；插入时 Ghost 命中 → 切分晋升
CLOCK["t"] = 2341
m4, sfx4, pre_evict4 = do_turn("S4", "s4-t1", " ".join([H_TEXT, D_TEXT]))
_s4_nodes = [n for n in snapshot() if n["sid"] == "S4"]
_promoted = [n for n in _s4_nodes if n["tag"] == "struct"]
assert _promoted and _promoted[0]["share"] >= 2, "Ghost 跨会话晋升应回填共享数到阈值"
assert any(n["tag"] == "trans" for n in _s4_nodes), "尾段应保持 QTRANS"
_alive = {k for k in C_KEYS if k in strategy.ghost._entries}
assert len(_alive) == 1, "C 的 @首边界指纹应被消费，@末边界因内容分叉保留"
render(
    9,
    "Task-D 到达：插入查 Ghost 命中 @128 → 就地切分晋升 Shared",
    f"C·DryRun 虽已不在显存，但 Task-D 插入后缀时查询 Ghost 命中 @{GHOST_B0}（跨会话命中 OneShot-C 指纹）："
    f"前段 C∩D Shared（{_promoted[0]['n']} tok）就地切分直接晋升 Shared (Stage 1) 并回填共享锚点；"
    f"未命中尾段 D·JSON Tail 留在 Stage 0。"
    + ("同轮容量压力顺带排空未复用瞬态 Burst-E 并写入 Ghost。" if pre_evict4 else ""),
    event_badge="Ghost 切分晋升",
    summary_note="Ghost Queue 在零 KV 显存代价下识别出跨会话二次复用，避免共享前段陷入反复淘汰循环。",
)

# 10：定价定格
render(
    10,
    "Stage 1 Recost-Density 定价定格：三类叶子统一可比排序",
    "所有存活叶子在统一公式 Score = λ(n, t) × (1 + (D_n + L_n/2) / L_cross)^γ 下同台定价："
    "Agent-A（3 条间隔且临近回访）λ 最高（≈0.0303）稳居最安全位；Agent-B 仅 1 条慢间隔，λ≈0.0022 偏低；"
    "Task-D 尾段走冷启动先验 λ_cold = p0/(T_cold+el+ε) ≈ 0.0017，T_cold=120s 底座避免新块单价虚高。",
    pricing=True,
    event_badge="Recost-Density 定价",
    summary_note="右侧定价表按淘汰先后顺序排列：Stage 0 瞬态永远先出，Stage 1 内 Score 最低者先削尾。",
)

# 11：时钟快进
CLOCK["t"] = 2341 + 4000
render(
    11,
    "虚拟时钟 +4000s：三类老化与退化机制同时触发",
    "长时间静默后三种淘汰判据同步显现：① Agent-A 闲置 4690s > 动态寿命 1800s，判定会话过期；"
    "② Sys+FewShot 与 C∩D Shared 超过固定 TTL 3600s（前者因有子节点暂不能摘除）；"
    "③ Agent-B 间隔样本 <3 不走老化，但经验生存函数 S(el)=0 使 λ 自动归零沉底。",
    aged_marks=True,
    event_badge="时钟推进 +4000s",
    summary_note="动态寿命（L_life）、共享 TTL 与生存函数归零（S(el)=0）三线协同清理过期死链。",
)

# 12：终局清算
EVICT_LOG.clear()
LAST_EVICT.clear()
cache.evict(bpc.EvictParams(num_tokens=resident_tokens() + CAP))
LAST_EVICT.extend(EVICT_LOG)
sync_alloc()
_final_log = list(EVICT_LOG)
assert resident_tokens() == 0, "终局应清空"
seq_str = " → ".join(
    f"{_evict_reason(e['source'], e['aged'])[0].split('（')[0]}({e['tokens']}t)"
    for e in _final_log
)
render(
    12,
    "终局清算：老化死链、瞬态叶与低分 Stage 1 各走各的门",
    "全量排空完整展示淘汰优先级：① 老化死链（Agent-A 全链 + 超时 Shared 节点）最先被 Stage 0 清除且不写 Ghost；"
    "② 未复用瞬态 D·JSON Tail 次先排空，是唯一新写入 Ghost 的节点；"
    "③ Agent-B 链因 λ=0 在 Stage 1 统一定价中沉底驱逐（不写 Ghost）。",
    event_badge="终局全量排空",
    summary_note=f"实测淘汰序列：{seq_str}",
)

# ---------------------------------------------------------------------------
# [7] 导出交互式 HTML / 高清 PNG / index.md / zip
# ---------------------------------------------------------------------------

assert resident_tokens() == 0
print("\n== 终局核对 ==")
print("  ghost:", strategy.ghost.stats())

os.makedirs(_OUT_DIR, exist_ok=True)
story_payload = {"frames": FRAMES}
html_path = viz.write_interactive_html(story_payload, _OUT_DIR)
print("  html:", html_path)

png_paths = viz.export_png_frames(html_path, len(FRAMES), _OUT_DIR)
print(f"  pngs: {len(png_paths)} frames exported to {_OUT_DIR}")

index_path = os.path.join(_OUT_DIR, "index.md")
with open(index_path, "w", encoding="utf-8") as f:
    f.write("# radix_story — HeterCache 分类演化演示\n\n")
    f.write(
        "共享系统提示词 + few-shot 头部，5 个角色化会话（Agent-A / Agent-B / OneShot-C / Burst-E / Task-D）；"
        "由真实 `HeterCacheRadixCache` 全链路驱动（insert / match / evict / Ghost / 改标 / Recost-Density 定价）。\n\n"
    )
    f.write("- **交互式演播器**：[`radix_story.html`](radix_story.html)（支持播放/步进、悬停查看真实 Prompt 与会话统计）\n\n")
    f.write("| 帧 | 虚拟时钟 | 事件 | 静态帧 |\n|---|---|---|---|\n")
    for fr in FRAMES:
        f.write(
            f"| {fr['idx']:02d} | `t={fr['clock_s']}s` | {fr['title']} | `{fr['idx']:02d}.png` |\n"
        )
    f.write("\n---\n\n")
    for fr in FRAMES:
        f.write(f"## {fr['idx']:02d} · {fr['title']}（`t={fr['clock_s']}s`）\n\n{fr['subtitle']}\n\n")
        f.write(f"![{fr['idx']:02d}]({fr['idx']:02d}.png)\n\n")
print("  index:", index_path)

zip_base = os.path.join(os.path.dirname(_OUT_DIR), "radix_story_out")
os.system(
    f"cd {os.path.dirname(_OUT_DIR)} && rm -f radix_story_out.zip "
    f"&& zip -qr radix_story_out.zip out radix_story.py visualizer.py"
)
print("  zip:", zip_base + ".zip")
print("\nALL FRAMES OK")
