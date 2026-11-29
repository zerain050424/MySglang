"""HeterCache 的 Ghost Queue：Stage 0 淘汰内容的失忆兜底。

Stage 0 严格排空未复用的瞬态节点（见 ``HeterCacheStrategy.is_one_shot``），
但频率主导型负载里大量内容「第一次必 miss、第二次才是复用」——没有记忆
就会陷入「写入 → 未复用淘汰 → 再写入」的失忆循环。Ghost Queue 只记
淘汰块的**哈希指纹**（不占 KV 显存），新插入节点命中 Ghost 即视为复用
证据，按溯源（同/跨会话）晋升分流。

实现要点：

* 增量 ``blake2b``（8-byte digest）前缀链哈希，与 ``S3FIFOStrategy`` 同一
  套算法：按 page 边界切片、chunk 边界落键，键 = ``pack("<Q", pos) + 链哈希``，
  内容与绝对位置共同决定键值，跨会话同前缀天然同键。
* 哈希缓存属性用 ``node._heter_end_hash``，与 S3FIFO 的 ``_s3_end_hash``
  互不干扰。
* 有界 FIFO：容量按 token 数绑定（``ratio × cache_capacity``），超限时从
  队头弹最老条目。命中即消费（从活跃索引弹出），晋升后的节点活在树上，
  后续复用走缓存内命中，Ghost 不再重复触发。
* 容量未绑定（``capacity <= 0``，如 mock 单测）时静默不写入、不报错。
"""

import collections
import dataclasses
import hashlib
import math
import struct
from typing import Dict, List, Optional, Tuple


@dataclasses.dataclass(slots=True)
class GhostEntry:
    """单个 chunk 的 Ghost 记录：属主会话与最后访问时刻。"""

    owner_sid: Optional[str]
    last_access_ts: float


class HeterGhostQueue:
    """有界 FIFO Ghost Queue：记录 Stage 0 淘汰块的内容指纹与溯源信息。"""

    _ROOT_DIGEST = b"\x00" * 8

    def __init__(
        self,
        ratio: float = 1.0,
        page_size: int = 1,
        max_chunk_tokens: int = 64,
    ) -> None:
        if ratio < 0.0:
            raise ValueError(f"ghost ratio must be >= 0.0, got {ratio}")
        self.ratio = float(ratio)
        self._max_chunk_tokens = max(1, int(max_chunk_tokens))
        self._page_size = max(1, int(page_size))
        # chunk 步长严格取 page_size 的整数倍，保证 matched_tokens 页对齐。
        self._step = self._compute_step(self._page_size, self._max_chunk_tokens)
        self._ghost_limit = 0  # bind_capacity 之前静默不写入
        self._queue: collections.deque = collections.deque()  # (keys, tokens, seq)
        self._entries: Dict[bytes, Tuple[GhostEntry, int]] = {}  # key -> (entry, latest_seq)
        self._seq = 0
        self._tokens = 0
        # ---- 观测 ----
        self._writes = 0
        self._hits = 0
        self._fifo_drops = 0

    @staticmethod
    def _compute_step(page_size: int, max_chunk_tokens: int) -> int:
        p = max(1, int(page_size))
        return p if p >= max_chunk_tokens else max(p, (max_chunk_tokens // p) * p)

    # ---- 容量 ----
    def bind_capacity(self, capacity_tokens: int, page_size: int = 1) -> None:
        """把 Ghost 容量绑定到缓存容量（ratio × capacity_tokens）。

        ``ratio`` 为 ``inf`` 时进入无界模式：`_ghost_limit = None`，指纹永不
        FIFO 淘汰（仅受 match_prefix 消费与 reset 影响），用于 A/B 评估
        Ghost 记忆完整存活时的上限收益。
        """
        self._page_size = max(1, int(page_size))
        self._step = self._compute_step(self._page_size, self._max_chunk_tokens)
        if math.isinf(self.ratio):
            self._ghost_limit = None  # 无界模式
            return
        self._ghost_limit = (
            int(capacity_tokens * self.ratio) if capacity_tokens > 0 else 0
        )
        if self._ghost_limit <= 0:
            # 容量归零等价于关闭：清空既有条目，避免旧指纹在新口径下复活。
            self.reset()
        else:
            self._evict_overflow()

    @property
    def capacity_tokens(self) -> Optional[int]:
        """容量上限；None 表示无界模式。"""
        return self._ghost_limit

    # ---- 哈希（与 S3FIFOStrategy 同算法，缓存属性名独立）----
    @staticmethod
    def _tokens_to_bytes(tokens) -> bytes:
        if hasattr(tokens, "tobytes"):
            return tokens.tobytes()
        return struct.pack(f"<{len(tokens)}q", *(int(t) for t in tokens))

    def _compute_node_keys(
        self, node, parent_hash: bytes
    ) -> Tuple[List[Tuple[int, bytes]], bytes]:
        """沿节点内容按页边界推进链哈希，在 chunk 边界落键。

        Returns:
            (keys, end_hash)：keys 为 ``(pos, key)`` 按位置升序；end_hash 为
            节点末尾的链哈希（供子节点增量复用）。
        """
        raw_key = getattr(node, "key", None)
        tokens = getattr(raw_key, "token_ids", raw_key)
        if tokens is None or len(tokens) == 0:
            return [], parent_hash

        p = self._page_size
        step = self._step
        pos = int(getattr(node, "abs_start", 0) or 0)
        n_tok = len(tokens)
        offset = 0
        cur_hash = parent_hash
        keys: List[Tuple[int, bytes]] = []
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
                keys.append((pos, struct.pack("<Q", pos) + cur_hash))
        return keys, cur_hash

    def _ensure_parent_hash(self, node) -> bytes:
        """取父链末尾的链哈希；无缓存时向根方向补算并沿途回填。"""
        parent = getattr(node, "parent", None)
        if parent is None or getattr(parent, "parent", None) is None:
            return self._ROOT_DIGEST
        cached = getattr(parent, "_heter_end_hash", None)
        if cached is not None:
            return cached
        chain = []
        cur = parent
        base_hash = self._ROOT_DIGEST
        while cur is not None and getattr(cur, "parent", None) is not None:
            h = getattr(cur, "_heter_end_hash", None)
            if h is not None:
                base_hash = h
                break
            chain.append(cur)
            cur = cur.parent
        for anc in reversed(chain):
            _, base_hash = self._compute_node_keys(anc, base_hash)
            anc._heter_end_hash = base_hash
        return base_hash

    def _node_keys(self, node) -> List[Tuple[int, bytes]]:
        parent_hash = self._ensure_parent_hash(node)
        keys, end_hash = self._compute_node_keys(node, parent_hash)
        node._heter_end_hash = end_hash
        return keys

    # ---- 写入（Stage 0 淘汰时，父链必须仍完整）----
    def record_evict(self, node, owner_sid: Optional[str], ts: float) -> None:
        """把淘汰节点的全部 chunk 指纹写入 Ghost（容量未绑定时静默跳过）。"""
        if self._ghost_limit is not None and self._ghost_limit <= 0:
            return
        value = getattr(node, "value", None)
        tokens = len(value) if value is not None else int(
            len(getattr(node, "key", None) or [])
        )
        if tokens <= 0:
            return
        keys = self._node_keys(node)
        if not keys:
            return
        self._seq += 1
        seq = self._seq
        entry = GhostEntry(owner_sid=owner_sid, last_access_ts=float(ts))
        self._queue.append((keys, tokens, seq))
        self._tokens += tokens
        self._writes += 1
        for _pos, k in keys:
            # 最新写入覆盖旧 seq：即使同键旧条目仍在 _queue 队头，FIFO 弹出时
            # 因 seq 不匹配不会误删新条目（也免疫 match_prefix 消费后重写）。
            self._entries[k] = (entry, seq)
        self._evict_overflow()

    def _evict_overflow(self) -> None:
        if self._ghost_limit is None:
            return  # 无界模式不淘汰
        while self._tokens > self._ghost_limit and self._queue:
            old_keys, old_tok, old_seq = self._queue.popleft()
            self._tokens -= old_tok
            self._fifo_drops += 1
            for _pos, k in old_keys:
                cur = self._entries.get(k)
                if cur is not None and cur[1] == old_seq:
                    self._entries.pop(k, None)

    # ---- 查询（新插入节点的最长连续前缀命中）----
    def match_prefix(self, node) -> Tuple[int, Optional[str], float]:
        """沿节点前缀按 chunk 边界顺序查询 Ghost。

        Returns:
            ``(matched_tokens, owner_sid, last_access_ts)``：
            - ``matched_tokens == 0`` 表示无命中；
            - 以首个不命中 chunk 为止（最长连续前缀），返回值严格页对齐；
            - 命中跨多个 owner_sid 时 owner_sid 返回 None（按跨会话处理）；
            - 命中即从活跃索引消费（pop）对应 chunk 条目，避免重复触发；
            - ``last_access_ts`` 取命中 chunk 中最新的时间戳。
        """
        if not self._entries:
            return 0, None, 0.0
        keys = self._node_keys(node)
        # 键里的 pos 是树的绝对位置，matched_tokens 要换算成节点内偏移
        # （调用方拿它直接在 new_node.key 上切分）。
        start = int(getattr(node, "abs_start", 0) or 0)
        matched = 0
        owner: Optional[str] = None
        mixed_owner = False
        last_ts = 0.0
        hit_keys: List[bytes] = []
        for pos, k in keys:
            found = self._entries.get(k)
            if found is None:
                break
            entry, _ref = found
            if owner is None and not hit_keys:
                owner = entry.owner_sid
            elif entry.owner_sid != owner:
                mixed_owner = True
            if entry.last_access_ts > last_ts:
                last_ts = entry.last_access_ts
            hit_keys.append(k)
            matched = pos - start
        # 命中即整条消费（不论 refcount）：晋升后的节点已活在树上，后续复用
        # 走缓存内命中；重复的历史淘汰记录不携带新信息。refcount 只服务 FIFO
        # 弹旧路径（同键被后续 evict 重写时，弹最老条目只减一层）。
        for k in hit_keys:
            self._entries.pop(k, None)
        if hit_keys:
            self._hits += 1
        return matched, (None if mixed_owner else owner), last_ts

    # ---- 树结构变更 ----
    def on_split(self, new_parent, child) -> None:
        """节点切分后清掉新父节点的哈希缓存（子节点链哈希不变）。"""
        new_parent._heter_end_hash = None

    # ---- 维护 ----
    def reset(self) -> None:
        self._queue.clear()
        self._entries.clear()
        self._seq = 0
        self._tokens = 0
        self._writes = 0
        self._hits = 0
        self._fifo_drops = 0

    def stats(self) -> Dict[str, int]:
        return {
            "ghost_tokens": self._tokens,
            "ghost_entries": len(self._entries),
            "ghost_limit": self._ghost_limit,
            "ghost_writes": self._writes,
            "ghost_hits": self._hits,
            "ghost_fifo_drops": self._fifo_drops,
        }
