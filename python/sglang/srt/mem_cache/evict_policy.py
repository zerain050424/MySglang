from __future__ import annotations

from abc import ABC, abstractmethod
import bisect
from collections import deque
import dataclasses
import hashlib
import json
import logging
import math
import random
import struct
import time
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple, Union
from sglang.srt.mem_cache.heter_cache.selector import queue_order as _queue_order
from sglang.srt.mem_cache.heter_cache.selector import struct_tier
from sglang.srt.mem_cache.heter_cache.utils import (
    node_num_tokens,
    ONE_SHOT_IDLE_S,
    REUSE_QUEUES,
    ChainParams,
    RegretGateParams,
    ReuseParams,
    SessionRegistry,
    SessionType,
    ShareParams,
    QueueValueParams,
    HeterCacheNodeTag,
)
from sglang.srt.mem_cache.heter_cache.occupancy import QueueOccupancyTracker
from sglang.srt.mem_cache.heter_cache.value import QueueValueTracker
from sglang.srt.mem_cache.heter_cache.node_share import NodeShareLedger
from sglang.srt.mem_cache.heter_cache.override import (
    ChainEvict,
    PricedFallback,
    ReuseScoreEvict,
)
from sglang.srt.mem_cache.heter_cache.regret_gate import RegretGate
from sglang.srt.mem_cache.heter_cache.bench_bridge import (
    CacheTelemetry,
    HeterProfiler,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.radix_cache import TreeNode

logger = logging.getLogger(__name__)



# 节点口径统一在 heter_cache.utils，避免策略/改写器/指标各算一套。
_node_num_tokens = node_num_tokens


class EvictionStrategy(ABC):
    @abstractmethod
    def get_priority(self, node: TreeNode) -> Union[float, Tuple]:
        pass


class LRUStrategy(EvictionStrategy):

    def get_priority(self, node: TreeNode) -> float:
        return node.last_access_time ## LRU返回最近使用时间,较小的时间优先级越低


class LFUStrategy(EvictionStrategy):
    def get_priority(self, node: TreeNode) -> Tuple[int, float]:
        return (node.hit_count, node.last_access_time)


class FIFOStrategy(EvictionStrategy):
    def get_priority(self, node: TreeNode) -> float:
        return node.creation_time


class MRUStrategy(EvictionStrategy):
    def get_priority(self, node: TreeNode) -> float:
        return -node.last_access_time


class FILOStrategy(EvictionStrategy):
    def get_priority(self, node: TreeNode) -> float:
        return -node.creation_time


class PriorityStrategy(EvictionStrategy):
    def get_priority(self, node: TreeNode) -> Tuple[int, float]:
        return (node.priority, node.last_access_time)


class TLRUStrategy(EvictionStrategy):
    def __init__(self, threshold: int = 0, next_prompt_estimate: int = 0):
        self.threshold = threshold
        self.next_prompt_estimate = next_prompt_estimate

    def get_priority(self, node: TreeNode) -> Tuple[int, float]:
        budget = max(
            node._tlru_history_len + self.next_prompt_estimate - self.threshold, 0
        )
        cached_without_this_node = node._tlru_cached_prefix_len - len(node.key)
        tel_safe = cached_without_this_node >= budget
        return (-1 if tel_safe else 0, node.last_access_time)


class SLRUStrategy(EvictionStrategy):
    def __init__(self, protected_threshold: int = 2):
        self.protected_threshold = protected_threshold

    def get_priority(self, node: TreeNode) -> Tuple[int, float]:
        is_protected = 1 if node.hit_count >= self.protected_threshold else 0
        return (is_protected, node.last_access_time)


@dataclasses.dataclass
class _S3Entry:
    node: TreeNode
    queue: "_S3Queue"
    freq: int = 0
    tokens: int = 0
    prev: Optional["_S3Entry"] = None
    next: Optional["_S3Entry"] = None


class _S3Queue:
    """O(1) doubly-linked FIFO queue tracking total resident tokens."""

    def __init__(self, name: str):
        self.name = name
        self.head: Optional[_S3Entry] = None
        self.tail: Optional[_S3Entry] = None
        self.tokens: int = 0
        self.count: int = 0

    def append(self, entry: _S3Entry) -> None:
        entry.queue = self
        entry.prev = self.tail
        entry.next = None
        if self.tail is not None:
            self.tail.next = entry
        else:
            self.head = entry
        self.tail = entry
        self.tokens += entry.tokens
        self.count += 1

    def remove(self, entry: _S3Entry) -> None:
        if entry.queue is not self:
            return
        if entry.prev is not None:
            entry.prev.next = entry.next
        else:
            self.head = entry.next
        if entry.next is not None:
            entry.next.prev = entry.prev
        else:
            self.tail = entry.prev
        entry.prev = None
        entry.next = None
        self.tokens -= entry.tokens
        self.count -= 1

    def insert_before(self, target: _S3Entry, entry: _S3Entry) -> None:
        if target.queue is not self:
            self.append(entry)
            return
        entry.queue = self
        entry.prev = target.prev
        entry.next = target
        if target.prev is not None:
            target.prev.next = entry
        else:
            self.head = entry
        target.prev = entry
        self.tokens += entry.tokens
        self.count += 1

    def move_to_tail(self, entry: _S3Entry) -> None:
        if entry.queue is not self or entry is self.tail:
            return
        self.remove(entry)
        self.append(entry)

    def clear(self) -> None:
        cur = self.head
        while cur is not None:
            nxt = cur.next
            cur.prev = None
            cur.next = None
            cur = nxt
        self.head = None
        self.tail = None
        self.tokens = 0
        self.count = 0


class S3FIFOStrategy(EvictionStrategy):
    """Faithful S3-FIFO (SOSP'23) three-queue (Small/Main/Ghost) eviction for RadixCache.

    Tracks token occupancy across Small (S), Main (M), and Ghost (G) queues,
    increments node frequency only on real reuse hits, preserves queue/freq across
    RadixCache node splits, and skips non-leaf or locked nodes in-place.
    """

    _ROOT_DIGEST = b"\x00" * 8

    def __init__(
        self,
        small_ratio: float = 0.1,
        ghost_ratio: float = 0.9,
        max_freq: int = 3,
        ghost_chunk_tokens: int = 64,
    ):
        self.small_ratio = float(small_ratio)
        self.ghost_ratio = float(ghost_ratio)
        self.max_freq = int(max_freq)
        self.ghost_chunk_tokens = int(ghost_chunk_tokens)
        self._page_size = 1
        self._small = _S3Queue("S")
        self._main = _S3Queue("M")
        self._entries: Dict[int, _S3Entry] = {}
        self._ghost_queue: deque[Tuple[List[bytes], int]] = deque()
        self._ghost_counts: Dict[bytes, int] = {}
        self._ghost_tokens: int = 0

    def bind_page_size(self, page_size: int) -> None:
        self._page_size = max(1, int(page_size))

    def get_priority(self, node: TreeNode) -> Tuple[int, float]:
        raise NotImplementedError(
            "S3FIFOStrategy uses stateful S/M/G eviction via RadixCache.evict"
        )

    def reset(self) -> None:
        self._small.clear()
        self._main.clear()
        self._entries.clear()
        self._ghost_queue.clear()
        self._ghost_counts.clear()
        self._ghost_tokens = 0

    def _chunk_step(self) -> int:
        p = max(1, self._page_size)
        if self.ghost_chunk_tokens <= 0:
            return p
        return ((self.ghost_chunk_tokens + p - 1) // p) * p

    def _tokens_to_bytes(self, tokens) -> bytes:
        if hasattr(tokens, "tobytes"):
            return tokens.tobytes()
        return struct.pack(f"<{len(tokens)}q", *(int(t) for t in tokens))

    def _compute_node_ghost_keys(
        self, node: TreeNode, parent_hash: bytes
    ) -> Tuple[List[bytes], bytes]:
        raw_key = getattr(node, "key", None)
        tokens = getattr(raw_key, "token_ids", raw_key)
        if tokens is None or len(tokens) == 0:
            return [], parent_hash

        p = max(1, self._page_size)
        step = self._chunk_step()
        pos = int(getattr(node, "abs_start", 0))
        n_tok = len(tokens)
        offset = 0
        cur_hash = parent_hash
        keys: List[bytes] = []

        while offset < n_tok:
            next_page = ((pos // p) + 1) * p
            take = min(n_tok - offset, next_page - pos)
            cur_hash = hashlib.blake2b(
                cur_hash + self._tokens_to_bytes(tokens[offset : offset + take]),
                digest_size=8,
            ).digest()
            offset += take
            pos += take
            if pos % step == 0:
                keys.append(struct.pack("<Q", pos) + cur_hash)

        if not keys:
            keys.append(struct.pack("<Q", pos) + cur_hash)
        return keys, cur_hash

    def _ensure_parent_hash(self, node: TreeNode) -> bytes:
        parent = getattr(node, "parent", None)
        if parent is None or getattr(parent, "parent", None) is None:
            return self._ROOT_DIGEST
        cached = getattr(parent, "_s3_end_hash", None)
        if cached is not None:
            return cached
        chain = []
        cur = parent
        base_hash = self._ROOT_DIGEST
        while cur is not None and getattr(cur, "parent", None) is not None:
            h = getattr(cur, "_s3_end_hash", None)
            if h is not None:
                base_hash = h
                break
            chain.append(cur)
            cur = cur.parent
        for anc in reversed(chain):
            _, base_hash = self._compute_node_ghost_keys(anc, base_hash)
            anc._s3_end_hash = base_hash
        return base_hash

    def _node_ghost_keys(self, node: TreeNode) -> List[bytes]:
        parent_hash = self._ensure_parent_hash(node)
        keys, end_hash = self._compute_node_ghost_keys(node, parent_hash)
        node._s3_end_hash = end_hash
        return keys

    def _record_ghost(self, node: TreeNode, tokens: int, ghost_limit: float) -> None:
        if ghost_limit <= 0 or tokens <= 0:
            return
        keys = self._node_ghost_keys(node)
        if not keys:
            return
        self._ghost_queue.append((keys, tokens))
        self._ghost_tokens += tokens
        for k in keys:
            self._ghost_counts[k] = self._ghost_counts.get(k, 0) + 1
        while self._ghost_tokens > ghost_limit and self._ghost_queue:
            old_keys, old_tok = self._ghost_queue.popleft()
            self._ghost_tokens -= old_tok
            for k in old_keys:
                cnt = self._ghost_counts.get(k, 0)
                if cnt <= 1:
                    self._ghost_counts.pop(k, None)
                else:
                    self._ghost_counts[k] = cnt - 1

    @staticmethod
    def _node_tokens(node: TreeNode) -> int:
        val = getattr(node, "value", None)
        return len(val) if val is not None else 0

    def on_insert(self, node: TreeNode) -> None:
        nid = id(node)
        if nid in self._entries:
            return
        tokens = self._node_tokens(node)
        keys = self._node_ghost_keys(node)
        ghost_hit = False
        for k in keys:
            if k in self._ghost_counts:
                ghost_hit = True
                break
        if ghost_hit:
            for k in keys:
                self._ghost_counts.pop(k, None)
            target_q = self._main
        else:
            target_q = self._small
        entry = _S3Entry(node=node, queue=target_q, freq=0, tokens=tokens)
        target_q.append(entry)
        self._entries[nid] = entry

    def on_hit(self, node: TreeNode) -> None:
        entry = self._entries.get(id(node))
        if entry is not None:
            entry.freq = min(entry.freq + 1, self.max_freq)

    def on_split(self, new_parent: TreeNode, child: TreeNode) -> None:
        new_parent._s3_end_hash = None
        child_entry = self._entries.get(id(child))
        if child_entry is None:
            return
        new_parent_tokens = self._node_tokens(new_parent)
        new_child_tokens = self._node_tokens(child)
        delta = new_child_tokens - child_entry.tokens
        child_entry.tokens = new_child_tokens
        child_entry.queue.tokens += delta

        parent_entry = _S3Entry(
            node=new_parent,
            queue=child_entry.queue,
            freq=child_entry.freq,
            tokens=new_parent_tokens,
        )
        child_entry.queue.insert_before(child_entry, parent_entry)
        self._entries[id(new_parent)] = parent_entry

    def on_remove(self, node: TreeNode) -> None:
        entry = self._entries.pop(id(node), None)
        if entry is not None:
            entry.queue.remove(entry)

    def _evict_from_small(
        self, evictable_leaves, small_limit: float, ghost_limit: float, enforce_limit: bool
    ) -> Optional[TreeNode]:
        cur = self._small.head
        while cur is not None:
            if enforce_limit and self._small.tokens < small_limit:
                return None
            nxt = cur.next
            if cur.node not in evictable_leaves:
                cur = nxt
                continue
            self._small.remove(cur)
            if cur.freq >= 1:
                cur.freq = 0
                self._main.append(cur)
                cur = nxt
                continue
            self._entries.pop(id(cur.node), None)
            self._record_ghost(cur.node, cur.tokens, ghost_limit)
            return cur.node
        return None

    def _evict_from_main(self, evictable_leaves) -> Optional[TreeNode]:
        for _ in range(self.max_freq + 1):
            n = self._main.count
            if n == 0:
                return None
            cur = self._main.head
            for _step in range(n):
                if cur is None:
                    break
                nxt = cur.next
                if cur.node not in evictable_leaves:
                    cur = nxt
                    continue
                if cur.freq >= 1:
                    cur.freq -= 1
                    self._main.move_to_tail(cur)
                    cur = nxt
                    continue
                self._main.remove(cur)
                self._entries.pop(id(cur.node), None)
                return cur.node
        return None

    def evict_one(
        self, evictable_leaves, capacity: int = 0
    ) -> Optional[TreeNode]:
        if not evictable_leaves:
            return None
        cap = capacity if capacity > 0 else (self._small.tokens + self._main.tokens)
        small_limit = self.small_ratio * cap
        ghost_limit = self.ghost_ratio * cap

        if self._small.tokens >= small_limit:
            victim = self._evict_from_small(
                evictable_leaves, small_limit, ghost_limit, enforce_limit=True
            )
            if victim is not None:
                return victim

        victim = self._evict_from_main(evictable_leaves)
        if victim is not None:
            return victim

        victim = self._evict_from_small(
            evictable_leaves, small_limit, ghost_limit, enforce_limit=False
        )
        if victim is not None:
            return victim

        victim = self._evict_from_main(evictable_leaves)
        if victim is not None:
            return victim

        return min(evictable_leaves, key=lambda n: getattr(n, "id", 0))


class ChainLRUStrategy(EvictionStrategy):
    """LRU + 链形修正：浅段优先保护、砍链尾（victim 按下游依赖体量选）。

    动机（tail-stress 诊断）：match 刷新的是整条匹配路径的 recency，一条私有
    单子链要么全新要么全旧。链一旦成为全局最旧，``evict`` 里「叶子出堆 → 父
    变新叶子再出堆」会一路剥穿——整链归零。归零后会话下轮 hit=0、整链重插、
    再整链变旧被剥，进入死循环（tail-stress 上 warm 整链丢失 52%，P90 是 OPT
    上界的 5 倍）。

    两个修正只读树形与上游已有计数，不引新账本、不改 evict 循环：

    * 浅段保护（``floor_tokens``）：淘汰叶子后，链上剩余前缀（root→parent 的
      token 数）若低于下限，且这条链有「会被回来」的证据，就把
      ``weight × 缺口`` 秒加进 LRU 键——别的受害者必须比它还旧
      ``weight × 缺口`` 秒才轮得到它。剥得越深罚得越重，链在锚附近自然刹住。
      证据门 ``gate`` 三档（四 cell + tail-stress 实测见
      mixexp/chain_shape_report.md §四/§五）：
      - ``rerode``：路径上有 ``reuse_count > 0`` 的节点（被重读过）。证据只认
        ``reuse_count``（admission match 计数），``hit_count`` 含写路径自增，
        会把刚写的段误判成「被重读过」。真实混合负载上必需（不然一次性冲刷
        链的死锚吃容量），但会漏掉「还没被重读过、但会回来」的链——
        tail-stress 的 warm 第 1 轮出生即裸奔。
      - ``multiturn``：在 ``rerode`` 之外补上「归属会话已观测到 ≥ ``min_gaps``
        个轮间隔」——会回来过一次是「还会再回来」最强的可观测信号，恰好补上
        rerode 漏掉的第一轮。需要节点带 ``session_id``（查 SessionRegistry）。
      - ``none``：不看证据，一律护。只在「全流量都会回来」的人造负载
        （tail-stress）上最优，真实混合负载会积累死锚（四 cell 全跌）。
    * 砍链尾（``tail_first``）：平票时先剥 ``remain`` 大的叶子——长链砍尾只损失
      尾巴，短链砍根损失整链。
    """

    _GATES = ("none", "rerode", "multiturn")

    def __init__(
        self,
        floor_tokens: int = 4096,
        weight: float = 0.01,
        gate: str = "rerode",
        tail_first: bool = True,
        min_gaps: int = 1,
        sla: Optional[Dict[str, float]] = None,
        session_ttl_k: float = 3.0,
        session_ttl_min_s: float = 60.0,
        session_ttl_max_s: float = 1800.0,
    ):
        if floor_tokens < 0:
            raise ValueError(f"floor_tokens must be >= 0, got {floor_tokens}")
        if weight < 0:
            raise ValueError(f"weight must be >= 0, got {weight}")
        if gate not in self._GATES:
            raise ValueError(f"gate must be one of {self._GATES}, got {gate!r}")
        if min_gaps < 1:
            raise ValueError(f"min_gaps must be >= 1, got {min_gaps}")
        self.floor_tokens = int(floor_tokens)
        self.weight = float(weight)
        self.gate = gate
        self.tail_first = bool(tail_first)
        self.min_gaps = int(min_gaps)
        # 每队列 SLA 乘数：乘在锚罚上（penalty = weight × sla_q × 缺口），
        # 类别公平旋钮——面向人、p90 敏感的类给大乘数，它的锚更难被削。
        # 只作用于有重读/回来证据的链（证据门在前），一次性内容不受影响。
        # 未列出的队列（含 untagged 的 trans/random）恒为 1.0。
        self.sla: Dict[str, float] = {}
        if sla is not None:
            if not isinstance(sla, dict):
                raise ValueError(f"sla must be a dict of queue->multiplier, got {sla!r}")
            for queue, mult in sla.items():
                try:
                    mult = float(mult)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"sla[{queue!r}] must be a number, got {mult!r}"
                    ) from None
                if mult <= 0:
                    raise ValueError(
                        f"sla[{queue!r}] must be > 0, got {mult}"
                    )
                self.sla[str(queue)] = mult
        # 会话寿命参数（与 HeterCacheStrategy.session_life_s 同一口径）：
        # 死会话的锚不释放会随 sla 放大成池级死重（chat cell 实测 sla_chat=2
        # 时 chat hit 62.6→54.6，死锚占满池子）。
        self.session_ttl_k = float(session_ttl_k)
        self.session_ttl_min_s = float(session_ttl_min_s)
        self.session_ttl_max_s = float(session_ttl_max_s)
        if self.session_ttl_k <= 0 or self.session_ttl_min_s > self.session_ttl_max_s:
            raise ValueError(
                f"session_ttl_k must be > 0 and min_s <= max_s, got "
                f"k={session_ttl_k}, min={session_ttl_min_s}, max={session_ttl_max_s}"
            )
        # 时钟源：缓存层装配后统一推（RadixCache.__init__ 的 use_clock 分发），
        # 必须与节点时间戳同源，否则「超期」判断拿假 now 减真时间戳。
        self._now = time.monotonic

    def use_clock(self, now: Callable[[], float]) -> None:
        """接管时间源并同步到 SessionRegistry（与 HeterCacheStrategy.use_clock 同一约定）。"""
        self._now = now
        SessionRegistry.global_instance().use_clock(now)

    def _session_returned(self, session_id) -> bool:
        """归属会话是否已观测到 ≥ min_gaps 个轮间隔（= 至少回来过一次）。"""
        if not session_id:
            return False
        state = SessionRegistry.global_instance().get(session_id)
        return state is not None and len(state.gaps) >= self.min_gaps

    def _session_expired(self, session_id) -> bool:
        """会话是否终结：寿命 = k × 轮间隔 p90（夹在 [min, max]），超期即终结。

        与 HeterCacheStrategy.session_life_s 同一口径；证据不足（轮间隔样本
        少于 2）不终结——保守侧，宁多留不少剥。
        """
        if not session_id:
            return False
        state = SessionRegistry.global_instance().get(session_id)
        if state is None:
            return False
        gaps = getattr(state, "gaps", None) or []
        if len(gaps) < 2:
            return False
        ordered = sorted(gaps)
        idx = min(len(ordered) - 1, int(round(0.9 * (len(ordered) - 1))))
        life = min(
            max(self.session_ttl_k * ordered[idx], self.session_ttl_min_s),
            self.session_ttl_max_s,
        )
        return self._now() - state.last_active > life

    def get_priority(self, node: TreeNode) -> Tuple[float, float, int]:
        lat = float(node.last_access_time)
        # remain = 淘汰该叶子后链上仍连续缓存的前缀（root→parent 的 token 数）。
        # 顺路收集证据：reuse_count 只在 admission match 里自增（回扫不算）；
        # multiturn 门补看节点归属会话的轮间隔观测。
        remain = 0
        rerode = getattr(node, "reuse_count", 0) > 0
        session_ids = {getattr(node, "session_id", None)}
        cursor = node.parent
        while cursor is not None and cursor.parent is not None:
            remain += len(cursor.key)
            rerode = rerode or getattr(cursor, "reuse_count", 0) > 0
            session_ids.add(getattr(cursor, "session_id", None))
            cursor = cursor.parent
        evidence = rerode
        if not evidence and self.gate == "multiturn":
            evidence = any(
                self._session_returned(sid) for sid in session_ids if sid
            )
        penalty = 0.0
        if self.gate != "none" and not evidence:
            penalty = 0.0
        elif self.floor_tokens > 0 and remain < self.floor_tokens:
            # SLA 乘数按叶子自己的队列归属取；未列出的队列恒 1.0。
            queue = HeterCacheNodeTag.coerce(
                getattr(node, "queue_tag", None)
            ).queue_name
            penalty = self.weight * self.sla.get(queue, 1.0) * (
                self.floor_tokens - remain
            )
            # 锚出口：归属会话终结 → 释放锚（死锚不随 SLA 放大成池级死重）。
            # 至少要有一个已知会话才谈得上「全终结」；untagged 链不释放。
            if penalty > 0:
                known_sids = [s for s in session_ids if s]
                if known_sids and all(self._session_expired(s) for s in known_sids):
                    penalty = 0.0
        tie = -float(remain) if self.tail_first else 0.0
        return (lat + penalty, tie, int(getattr(node, "id", 0)))


class HeterCacheStrategy(EvictionStrategy):
    """HeterCache 多队列缓存淘汰策略：One-shot 分带清理 + VD 跨队列仲裁。"""

    def __init__(
        self,
        *,
        force_agentic: bool = False,
        share: Union[ShareParams, dict, None] = None,
        reuse: Union[ReuseParams, dict, None] = None,
        value: Union[QueueValueParams, dict, None] = None,
        chain: Union[ChainParams, dict, None] = None,
        regret_gate: Union[RegretGateParams, dict, None] = None,
        now: Optional[Callable[[], float]] = None,
    ):
        self._now = now if now is not None else time.monotonic
        self.share = ShareParams.from_any(share)
        self.reuse = ReuseParams.from_any(reuse)
        self.value = QueueValueParams.from_any(value)
        self.chain = ChainParams.from_any(chain)
        self.force_agentic = bool(force_agentic)

        self.occupancy = QueueOccupancyTracker()
        self.realized = QueueValueTracker(
            horizon_s=self.value.horizon_s,
            smoothing_k=self.value.smoothing_k,
            floor_tokens=self.value.floor_tokens,
            now=self._now,
        )

        self._fallback_rng = random.Random(self.value.seed)
        self.profiler = HeterProfiler()
        self.telemetry = CacheTelemetry(self.profiler)

        self.session_registry = SessionRegistry.global_instance()
        self.node_share = NodeShareLedger(self.share.share_min)
        self.reuse_evicts = (
            {
                q: ReuseScoreEvict(
                    self.reuse, HeterCacheNodeTag.from_queue(q), self.node_tag
                )
                for q in REUSE_QUEUES
            }
            if self.reuse.enabled
            else {}
        )
        rg_params = RegretGateParams.from_any(regret_gate)
        self.regret_gate = RegretGate(rg_params) if rg_params.enabled else None
        self.priced_fallback = (
            PricedFallback(
                rg_params,
                self.regret_gate,
                self.node_tag,
                expired_of=self.session_expired,
                realized=self.realized,
                occupancy=self.occupancy,
                share_of=self.node_share.share_of,
                share_min=self.node_share.share_min,
            )
            if rg_params.priced_fallback
            else None
        )
        self.chain_evicts = (
            {
                q: ChainEvict(
                    self.chain,
                    HeterCacheNodeTag.from_queue(q),
                    tag_of=self.node_tag,
                    expired_of=self.session_expired,
                )
                for q in REUSE_QUEUES
            }
            if self.chain.enabled
            else {}
        )

    def use_clock(self, now: Callable[[], float]) -> None:
        """同步缓存层单调时钟到所有子组件。"""
        self._now = now
        self.occupancy.use_clock(now)
        self.telemetry.use_clock(now)
        self.realized.use_clock(now)
        self.session_registry.use_clock(now)
        for policy in self.reuse_evicts.values():
            policy.use_clock(now)
        for policy in self.chain_evicts.values():
            policy.bind_registry(self.session_registry)
        if self.regret_gate is not None:
            self.regret_gate.use_clock(now)
        if self.priced_fallback is not None:
            self.priced_fallback.use_clock(now)
            self.priced_fallback.bind_registry(self.session_registry)

    def node_tag(self, node) -> HeterCacheNodeTag:
        """返回节点生效标签（含 force_agentic 归并）。"""
        if self.force_agentic:
            return HeterCacheNodeTag.QAGENT
        return HeterCacheNodeTag.coerce(getattr(node, "queue_tag", None))

    def get_priority(self, node: TreeNode) -> Tuple[int, float, float]:
        raise NotImplementedError(
            "HeterCacheStrategy has no single-node ordering; "
            "use queue_weight arbitration (heter_cache.selector.pick_victim) instead"
        )

    def _is_struct_aged(self, node) -> bool:
        """struct 节点仅在达到跨会话共享阈值后按固定 TTL 老化。"""
        ttl = self.share.ageing_ttl_s["struct"]
        if ttl <= 0 or self.node_share.share_of(node) < self.node_share.share_min:
            return False
        return self._now() - node.last_access_time >= ttl

    def is_aged(self, node) -> bool:
        """节点是否已老化（struct 走共享模板 TTL，其余走队列 TTL 或会话寿命）。"""
        tag = self.node_tag(node)
        if tag is HeterCacheNodeTag.QSTRUCT:
            return self._is_struct_aged(node)
        if self.share.ageing_mode == "session_life":
            return self.session_expired(node)
        ttl = self.share.ageing_ttl_s[tag.queue_name]
        return ttl > 0 and (self._now() - node.last_access_time >= ttl)

    def session_life_s(self, state) -> Optional[float]:
        """会话存活上限（秒）：k * 轮间隔 p90，夹在 [min, max]；样本不足返回 None。"""
        gaps = getattr(state, "gaps", None) or []
        if len(gaps) < self.share.session_ttl_min_gaps:
            return None
        ordered = sorted(gaps)
        idx = min(len(ordered) - 1, int(round(0.9 * (len(ordered) - 1))))
        life = self.share.session_ttl_k * ordered[idx]
        return min(max(life, self.share.session_ttl_min_s), self.share.session_ttl_max_s)

    def session_expired(self, node) -> bool:
        """归属会话是否已终结（跨会话共享节点不受单会话终结影响）。"""
        if (
            self.node_share.share_of(node) >= self.node_share.share_min
            or getattr(node, "reuse_cross", 0) > 0
        ):
            return False
        state = self.session_registry.get(getattr(node, "session_id", None))
        if state is None:
            return False
        life = self.session_life_s(state)
        return life is not None and (self._now() - state.last_active > life)

    def is_one_shot(self, node) -> bool:
        """Purified Stage 0：仅收已确认终结的私有死链与超豁免期的未复用 TRANS 瞬态流。"""
        if self.is_aged(node):
            return True
        st = self.session_registry.get(getattr(node, "session_id", None))
        if st is None or getattr(node, "reuse_count", 0) > 0:
            return False
        idle_s = (
            self.share.one_shot_idle_pressure_s
            if self.occupancy.under_pressure
            else self.share.one_shot_idle_s
        )
        anchor = max(st.last_active, getattr(node, "last_access_time", 0.0))
        if self._now() - anchor < idle_s:
            return False
        if self.node_share.share_of(node) >= self.node_share.share_min:
            return False
        return st.session_type is SessionType.TRANS

    def one_shot_key(self, node) -> tuple:
        """One-shot 带内淘汰排序：老化节点最优先，其余按访问时间升序。"""
        return (0 if self.is_aged(node) else 1, node.last_access_time, node.id)

    # ---- 命中/淘汰记账 ----

    def record_hit(self, req, node, hit_tokens: int, by_queue: dict) -> None:
        """记录一次命中；按 rid 去重后累加各队列已兑现命中量。"""
        first = self.telemetry.on_hit(
            tag=self.node_tag(node),
            hit_tokens=hit_tokens,
            req_id=getattr(req, "rid", None),
        )
        if not first:
            return
        for queue, tokens in by_queue.items():
            self.realized.on_hit(queue, tokens)

    def record_evict(self, node) -> None:
        """记录节点淘汰并扣减可调度队列占用（one-shot 节点不扣占用账本）。"""
        tokens = _node_num_tokens(node)
        tag = self.node_tag(node)
        one_shot = self.is_one_shot(node)
        if not one_shot:
            self.occupancy.evict(tag.queue_name, tokens)
        elif self.is_aged(node):
            self.node_share.on_aged_evict(tokens)
        self.telemetry.on_evict(
            node_id=id(node), tag=tag, tokens=tokens, one_shot=one_shot
        )

    def record_victim_source(self, source: str, tokens: float) -> None:
        """记录淘汰决策来源。"""
        self.telemetry.on_victim_source(source, tokens)

    def record_insert(self, node) -> None:
        """新节点挂载时增量计入队列占用（分裂不触发）。"""
        if self.is_one_shot(node):
            return
        self.occupancy.insert(self.node_tag(node).queue_name, _node_num_tokens(node))

    # ---- 跨队列仲裁（VD） ----

    def queue_order(self) -> list:
        """按 VD 升序返回队列；密度越低越先削。"""
        occ = self.occupancy.occ
        return _queue_order(occ, self.realized.densities(occ))

    def queue_victim(self, queue: str, leaves):
        """在指定队列内挑一个淘汰节点；无合适候选返回 None。"""
        target = HeterCacheNodeTag.from_queue(queue)
        if target is None:
            return None
        pool = [n for n in leaves if self.node_tag(n) is target]
        if not pool:
            return None
        if queue == "struct":
            share_of = self.node_share.share_of
            share_min = self.node_share.share_min
            return min(pool, key=lambda n: struct_tier(n, share_of, share_min))
        policy = self.chain_evicts.get(queue) or self.reuse_evicts.get(queue)
        if policy is None:
            return None
        return policy.pick(pool, self.session_registry)

    def fallback(self, leaves):
        """兜底选点：优先走全局软定价器，未装配时均匀随机淘汰。"""
        if self.priced_fallback is not None:
            victim = self.priced_fallback.pick(leaves, self.session_registry)
            if victim is not None:
                return victim
        pool = sorted(leaves, key=lambda n: n.id)
        if not pool:
            return None
        return self._fallback_rng.choice(pool)


# ---------------------------------------------------------------------------
# 离线最优（OPT / Belady）：策略上界，不用于线上选择
# ---------------------------------------------------------------------------
#
# 语义与 UniCache 的 OPT 一致：淘汰「下次被使用时刻最远」的块，永不复用者
# 视为 ``+∞``（最先出）。区别只在数据面：
#
# * 不维护全局 ``PREFILL_CNT`` 游标。策略接口只有 ``get_priority(node)``，
#   没有 tick 推进钩子；把 use map 存成「该前缀被使用的时刻（秒）」后，
#   每次查询用 ``self._now()`` 二分即可，策略变成**只读无状态**，不 pop、
#   不依赖调用顺序，重复调用结果相同。
# * 块标识直接复用缓存自己的 SHA256 累进 hash（``compute_node_hash_values``
#   写进 ``TreeNode.hash_value``），不另造一套 Python ``hash`` 体系。
#
# 因此这是「block 粒度贪心的近似上界」：淘汰单位仍是整个叶子节点，
# 做不到 Belady 的逐块精确最优。


@dataclasses.dataclass(frozen=True)
class OptParams:
    """OPT 上界的参数。

    Attributes:
        use_map_path: ``{block_hash: [使用时刻(秒), ...]}`` 的 JSON 路径。
            必填：缺失时若静默退化成「全部 +∞」，OPT 就变成了任意序，
            实验结果会看起来「跑通了」而实际没有上界语义。
        block_size: use map 的切块粒度（token），必须与缓存 ``page_size``
            一致；两者错配时 hash 分段不同 → 查询全部落空。
        miss_warn: use map 未命中的比例超过该值时告警一次，用于发现
            「粒度错配 / map 与负载不匹配」这类静默退化。
    """

    use_map_path: str
    block_size: int = 1
    miss_warn: float = 0.5
    # 代价加权上界（可选）：``{block_hash: cost}`` 的 JSON。给了之后 OPT 的排序键
    # 不再是「下次使用时刻」，而是按块重算代价缩放过的版本：
    #   cost_mode="protect_deep"：key = -next_use / cost  （贵的块更晚被淘汰）
    #   cost_mode="paper"       ：key = -next_use * cost  （论文 BeladyCompute 字面式）
    # 空字符串 = 退化成经典 hit-optimal Belady，行为与本参数引入前逐位一致。
    cost_map_path: str = ""
    cost_mode: str = "protect_deep"

    def __post_init__(self):
        if not isinstance(self.use_map_path, str) or not self.use_map_path:
            raise ValueError(
                f"opt.use_map_path must be a non-empty str, got {self.use_map_path!r}"
            )
        if self.block_size <= 0:
            raise ValueError(
                f"opt.block_size must be > 0, got {self.block_size}"
            )
        if not isinstance(self.miss_warn, (int, float)) or not (
            0.0 < self.miss_warn <= 1.0
        ):
            raise ValueError(
                f"opt.miss_warn must be in (0, 1], got {self.miss_warn!r}"
            )
        if self.cost_mode not in ("protect_deep", "paper"):
            raise ValueError(
                "opt.cost_mode must be 'protect_deep' or 'paper', "
                f"got {self.cost_mode!r}"
            )
        if not isinstance(self.cost_map_path, str):
            raise ValueError(
                f"opt.cost_map_path must be a str, got {self.cost_map_path!r}"
            )

    @classmethod
    def from_any(cls, value=None) -> "OptParams":
        if isinstance(value, cls):
            return value
        if value is None:
            raise ValueError(
                "opt 策略必须提供 use_map_path（离线 trace 生成的块使用表）；"
                "不做「缺表即全 +∞」的静默退化"
            )
        if not isinstance(value, dict):
            raise TypeError(
                f"opt params must be None/dict/{cls.__name__}, got {type(value).__name__}"
            )
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(value) - known
        if unknown:
            raise ValueError(
                f"unknown opt params {sorted(unknown)}; known: {sorted(known)}"
            )
        return cls(**value)


def load_use_map(path: str) -> Dict[str, Tuple[float, ...]]:
    """读 ``{hash: [t, ...]}``，排序去重后转成不可变元组。

    Args:
        path: JSON 文件路径。

    Returns:
        ``{hash: (t0 <= t1 <= ...)}``。

    Raises:
        ValueError: 文件为空、没有可用的时间序列，或格式不是 dict。
            空表必须显式失败：否则所有节点都拿 ``+∞``，淘汰顺序退化成
            「谁被先遍历谁先出」。
    """

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"use map must be a JSON object, got {type(raw).__name__}")

    table: Dict[str, Tuple[float, ...]] = {}
    for block_hash, times in raw.items():
        if not isinstance(times, (list, tuple)):
            raise ValueError(
                f"use map entry for {block_hash!r} must be a list, got {type(times).__name__}"
            )
        seq = tuple(sorted({float(t) for t in times}))
        if seq:
            table[str(block_hash)] = seq
    if not table:
        raise ValueError(f"use map at {path} carries no usable use times")
    return table


class OPTStrategy(EvictionStrategy):
    """离线 Belady/OPT 上界：优先级 = 下次使用时刻的相反数。

    ``RadixCache._evict`` 用 ``heapq`` 取**最小**优先级，所以返回
    ``-next_use``：下次使用越远（含 ``+∞``）越先被淘汰，与 OPT 语义一致。

    时间轴约定：use map 里的时刻与 ``self._now()`` 必须同源（生产是
    ``time.monotonic``，仿真里是 ``VirtualClock``）。单个节点可能覆盖多个
    page，取其所有 page 中**最早**的下次使用——保守侧，宁可少淘汰。
    """

    def __init__(
        self,
        *,
        use_map_path: str,
        block_size: int = 1,
        miss_warn: float = 0.5,
        cost_map_path: str = "",
        cost_mode: str = "protect_deep",
        now: Optional[Callable[[], float]] = None,
    ):
        self.params = OptParams.from_any(
            {
                "use_map_path": use_map_path,
                "block_size": block_size,
                "miss_warn": miss_warn,
                "cost_map_path": cost_map_path,
                "cost_mode": cost_mode,
            }
        )
        self._use_map = load_use_map(self.params.use_map_path)
        self._cost_map: Dict[str, int] = {}
        if self.params.cost_map_path:
            with open(self.params.cost_map_path, encoding="utf-8") as f:
                raw_costs = json.load(f)
            if not isinstance(raw_costs, dict):
                raise ValueError(
                    "cost map must be a JSON object {block_hash: cost}, got "
                    f"{type(raw_costs).__name__}"
                )
            self._cost_map = {str(k): int(v) for k, v in raw_costs.items()}
        self._page_size = self.params.block_size
        # 时间源可注入；缓存装配完会再推一次（见 RadixCache.__init__）。
        self._now = now if now is not None else time.monotonic

        # 退化可见性：命中率掉到 0 却没人发现是这类策略最贵的失败方式。
        self._lookups = 0
        self._misses = 0
        self._warned = False

    # ---- 协作者装配 -------------------------------------------------------
    def use_clock(self, now: Callable[[], float]) -> None:
        """接管缓存层的时间源（与 ``HeterCacheStrategy.use_clock`` 同一约定）。"""
        self._now = now

    def bind_page_size(self, page_size: int) -> None:
        """校验 use map 的切块粒度与缓存页大小一致。

        Raises:
            ValueError: 不一致。分段不同 → 每个 hash 都查不到 → 全 ``+∞``。
        """
        if page_size != self.params.block_size:
            raise ValueError(
                "OPT use map block_size="
                f"{self.params.block_size} does not match cache page_size={page_size}; "
                "regenerate the use map with the same page size"
            )
        self._page_size = page_size

    # ---- 查询 -------------------------------------------------------------
    def _ensure_hash(self, node) -> list:
        """补齐 ``node.hash_value``（含未计算的祖先）。

        ``compute_node_hash_values`` 只读 ``parent.hash_value[-1]``：父链没算时
        会静默退化成「没有上下文」的 hash，随后每个块都查不到。所以这里沿
        父链**自根向下**逐层补算，而不是只算当前节点。
        """
        if node.hash_value is not None:
            return node.hash_value

        # 延迟导入：utils 依赖本模块（工厂表），模块级导入会成环。
        from sglang.srt.mem_cache.utils import compute_node_hash_values

        pending = []
        cursor = node
        while cursor is not None and cursor.hash_value is None:
            pending.append(cursor)
            cursor = cursor.parent
        # 缓存层已经把 root 的 hash_value 置成 []，正常不会走到 root 之外。
        for item in reversed(pending):
            item.hash_value = compute_node_hash_values(item, self._page_size)
        return node.hash_value

    def _next_use(self, block_hash: str) -> float:
        """该块严格晚于当前时刻的下次使用；没有则 ``+∞``。

        计数在这里逐次累加：``_lookups`` 是**查询次数**，``_misses`` 是其中查不到
        的次数。二者都必须在同一条路径上各自独立计数，否则 `_misses/_lookups`
        恒为 1.0——那会让「粒度错配」的告警变成「miss 过 1000 次」的探测器，
        健康负载也照报 100%。
        """
        self._lookups += 1
        times = self._use_map.get(block_hash)
        if times is None:
            self._misses += 1
            self._maybe_warn()
            return math.inf
        # bisect_right：跳过所有 <= now 的已发生使用。
        index = bisect.bisect_right(times, self._now())
        return times[index] if index < len(times) else math.inf

    def _maybe_warn(self) -> None:
        """只做判据（读 ``_lookups``/``_misses``），不改计数。"""
        if self._warned or self._lookups < 1000:
            return
        ratio = self._misses / self._lookups
        if ratio >= self.params.miss_warn:
            self._warned = True
            logger.warning(
                "OPT use map miss ratio %.1f%% (%d/%d): block 粒度或负载与 map 不匹配，"
                "OPT 已退化为「全 +∞」的任意序",
                ratio * 100.0,
                self._misses,
                self._lookups,
            )

    def get_priority(self, node) -> Tuple[float, float, int]:
        """返回 ``(-next_use, last_access_time, id)``，``heapq`` 取最小即淘汰。

        装配了 ``cost_map_path`` 时（代价加权上界），第一项换成
        ``-next_use / cost``（``protect_deep``，贵的块更晚被淘汰）或
        ``-next_use * cost``（``paper``）。代价取该节点覆盖各块的平均值——
        节点是整段淘汰的，用它代表这段的价值密度。
        """
        hashes = self._ensure_hash(node)
        next_use = min((self._next_use(h) for h in hashes), default=math.inf)
        key = -next_use
        if self._cost_map:
            costs = [self._cost_map.get(h) for h in hashes]
            known = [c for c in costs if c is not None and c > 0]
            if known:
                mean_cost = sum(known) / len(known)
                if self.params.cost_mode == "protect_deep":
                    key = -next_use / mean_cost
                else:
                    key = -next_use * mean_cost
        return (
            key,
            float(getattr(node, "last_access_time", 0.0)),
            int(getattr(node, "id", 0)),
        )