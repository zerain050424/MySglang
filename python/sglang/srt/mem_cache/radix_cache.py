from __future__ import annotations

from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.heter_cache.bench_bridge import start_node_label_logger

"""
Copyright 2023-2024 SGLang Team
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""
The radix tree data structure for managing the KV cache.
"""

import heapq
import logging
import sys
import time
from array import array
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Callable, Iterator, List, Optional, Tuple, Union

import torch

logger = logging.getLogger(__name__)

from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    DecLockRefParams,
    DecLockRefResult,
    EvictParams,
    EvictResult,
    IncLockRefResult,
    InsertParams,
    InsertResult,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.events import KVCacheEventRecorder
from sglang.srt.mem_cache.heter_cache.utils import (
    SessionRegistry,
    HeterCacheNodeTag,
    session_type_to_node_tag,
)
from sglang.srt.mem_cache.evict_policy import (
    HeterCacheStrategy,
    OPTStrategy,
    S3FIFOStrategy,
)
from sglang.srt.mem_cache.utils import (
    get_eviction_strategy,
    split_node_hash_value,
)

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req


class RadixKey:
    """is_bigram=True: token_ids holds raw tokens (N+1 for N bigrams); slices share one boundary token."""

    __slots__ = ("token_ids", "extra_key", "cache_salt", "is_bigram", "limit")

    def __init__(
        self,
        token_ids: array[int], ## 当前这个 RadixKey 所描述的那一段 token 序列", list:  [ptr, ptr, ptr, ...]  →  每个 ptr 指向一个 PyLong 对象（约 28 字节）
                                # array: [int64, int64, int64, ...]  →  每个 8 字节，连续排列
        extra_key: Optional[str] = None,
        is_bigram: bool = False,
        limit: Optional[int] = None,
        cache_salt: Optional[str] = None,
    ):
        # token ids sequence (raw ints in both modes)
        self.token_ids = token_ids
        # Namespaces the tree and storage; omitted from KV events.
        self.extra_key = extra_key
        # Namespaces the tree, storage and KV events.
        self.cache_salt = cache_salt or None
        # bigram view over token_ids: length = max(0, len(token_ids) - 1)
        self.is_bigram = is_bigram
        # Optional cap on raw tokens: behave as if token_ids were sliced to
        # token_ids[:limit], without the O(n) copy. None = use all tokens.
        self.limit = limit

    def _raw_len(self) -> int:
        n = len(self.token_ids)
        if self.limit is not None and self.limit < n:
            return self.limit
        return n

    def raw_token_ids(self) -> array:
        """token_ids honoring `limit` (copies only when capped)."""
        n = self._raw_len()
        t = self.token_ids
        return t if n == len(t) else t[:n]

    def __len__(self) -> int:
        n = self._raw_len()
        if self.is_bigram:
            return n - 1 if n > 0 else 0
        return n

    # TODO(Jialin): vectorize with numpy without PyLong boxing
    def __iter__(self) -> Iterator:
        t = self.token_ids
        n = self._raw_len()
        if self.is_bigram:
            for i in range(n - 1 if n > 0 else 0):
                yield (t[i], t[i + 1])
        elif n == len(t):
            yield from t
        else:
            for i in range(n):
                yield t[i]

    def __getitem__(self, idx: Union[int, slice]) -> RadixKey:
        # Normalize int -> 1-element slice so the rest handles one shape.
        if isinstance(idx, int):
            if idx < 0:
                idx += len(self)
            if idx < 0 or idx >= len(self):
                raise IndexError(f"RadixKey index out of range: {idx}")
            idx = slice(idx, idx + 1)
        start, stop, step = idx.indices(len(self))
        if step != 1:
            raise ValueError("RadixKey slice step must be 1")

        if self.is_bigram:
            # bigrams [start, stop) span raw tokens [start, stop + 1);
            # empty slice -> empty raw tokens (not a dangling boundary token).
            raw = self.token_ids[start : stop + 1] if stop > start else array("q")
            return RadixKey(
                raw,
                self.extra_key,
                is_bigram=True,
                cache_salt=self.cache_salt,
            )
        return RadixKey(
            self.token_ids[start:stop],
            self.extra_key,
            cache_salt=self.cache_salt,
        )

    def __repr__(self) -> str:
        preview = self.token_ids[:10]
        return f"RadixKey(extra_key={self.extra_key!r}, cache_salt={self.cache_salt!r}, token_ids={preview}{'...' if len(self.token_ids) > 10 else ''}, is_bigram={self.is_bigram})"

    def page_aligned(self, page_size: int) -> RadixKey: ### 将RadixKey截断为page_size的整数倍长度
                                                        # 返回新的RadixKey,不足一页的token直接丢弃
        if page_size == 1:
            return self
        aligned_len = len(self) // page_size * page_size
        return self[:aligned_len]

    def maybe_to_bigram_view(
        self,
        is_eagle: bool,
        value: Optional[torch.Tensor] = None,
    ) -> Tuple[RadixKey, Optional[torch.Tensor]]:
        # O(1): flip the bigram flag instead of materializing a tuple list.
        # value is paired with raw tokens and gets truncated to the bigram count.
        if is_eagle and not self.is_bigram:
            self.is_bigram = True
            if value is not None:
                value = value[: len(self)]
        return self, value

    def _check_compatible(self, other: RadixKey) -> None:
        if self.extra_key != other.extra_key:
            raise ValueError(
                f"RadixKey operations require matching extra_key, but got "
                f"{self.extra_key=} != {other.extra_key=}"
            )
        if self.cache_salt != other.cache_salt:
            raise ValueError(
                f"RadixKey operations require matching cache_salt, but got "
                f"{self.cache_salt=} != {other.cache_salt=}"
            )

    def match(self, other: RadixKey, page_size: int = 1) -> int:
        """Logical-unit prefix length shared with ``other``. Result is rounded down to ``page_size``."""
        return self.match_at(other, offset=0, page_size=page_size)

    def match_at(self, other: RadixKey, offset: int, page_size: int = 1) -> int:
        """Match without slicing while preserving bigram boundaries and limit semantics."""
        self._check_compatible(other)
        if self.is_bigram != other.is_bigram:
            raise ValueError("RadixKey operations require matching bigram modes")
        if offset < 0 or offset > len(other):
            raise IndexError(f"RadixKey offset out of range: {offset}")
        t0, t1 = self.token_ids, other.token_ids
        assert type(t0) is type(t1), (type(t0), type(t1))
        n = min(self._raw_len(), other._raw_len() - offset) ###从offset开始匹配，匹配长度为两者的最小长度

        # Exponential search for the first diverging token: gallop in doubling
        # windows (one C-level slice compare each), then binary-search the window
        # holding the divergence -- no per-token Python loop on long shared prefixes.
        matched_tokens = n
        lo = 0
        step = 1
        while lo < n: ## 指数扩展二分查找,step每次翻倍，直到找到不匹配的窗口，然后在窗口内二分查找
            hi = lo + step if lo + step < n else n
            if t0[lo:hi] != t1[offset + lo : offset + hi]:
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if t0[lo:mid] == t1[offset + lo : offset + mid]: ## t0[a:b] != t1[c:d] 这种切片比较在 C 层完成，速度极快
                        lo = mid  ## 如果不相同，在 [lo, mid] 区间内继续二分查找 
                    else:
                        hi = mid
                matched_tokens = lo
                break
            lo = hi ## 如果相同，lo迅速移动到hi，继续下一轮指数扩展，[lo, lo + step]
            step *= 2

        if self.is_bigram:
            matched = max(0, min(matched_tokens - 1, len(self), len(other) - offset))
            return (matched // page_size) * page_size if page_size > 1 else matched

        matched_tokens = min(matched_tokens, len(self), len(other) - offset)
        if page_size == 1:
            return matched_tokens
        return (matched_tokens // page_size) * page_size ## 返回匹配到的token数量，向下取整为page_size的整数倍

    def child_key(self, page_size: int = 1): ## 对child_key_at的封装，默认从offset=0开始截取page_size个逻辑单位作为key
        """Hashable dict-key for the first ``page_size`` logical units, namespaced by ``extra_key``."""
        return self.child_key_at(offset=0, page_size=page_size)

    def child_key_at(self, offset: int, page_size: int = 1): ## 将序列从offset开始截取page_size个逻辑单位作为key,用来索引到它的子节点,用来构造键
        """Hashable child key at ``offset`` without slicing token storage."""
        if offset < 0 or offset + page_size > len(self):
            raise IndexError(
                f"RadixKey child range out of bounds: offset={offset}, "
                f"page_size={page_size}, len={len(self)}"
            )
        t = self.token_ids
        if self.is_bigram:
            if page_size == 1:
                plain = (t[offset], t[offset + 1])
            else:
                plain = tuple(
                    (t[j], t[j + 1]) for j in range(offset, offset + page_size)
                )
        else:
            plain = (
                t[offset] if page_size == 1 else tuple(t[offset : offset + page_size])
            )
        if self.cache_salt is not None:
            return ((self.extra_key, self.cache_salt), plain)
        return plain if self.extra_key is None else (self.extra_key, plain)


class TreeNode:

    counter = 0

    def __init__(
        self, id: Optional[int] = None, priority: int = 0, abs_start: int = 0
    ):
        # ---- 基础基数树元信息----
        self.children = defaultdict(TreeNode)
        self.parent: TreeNode = None
        self.key: RadixKey = None
        self.value: Optional[torch.Tensor] = None
        self.lock_ref = 0 
        self.last_access_time = time.monotonic()
        self.creation_time = time.monotonic()
        self.hit_count = 0
        # 被「重读」的次数：只在 admission match（请求确定自己 KV 缺口的那次前缀
        # 匹配）里自增，一次请求最多 +1。与 `hit_count` 分开：后者数的是「写路径
        # 与匹配路径走过多少遍」（一次请求自己就能加 1、chunked prefill 逐块回扫还会
        # 再加），把两种口径混在一个计数器里会让「有没有被重读」取决于调度器。
        self.reuse_count = 0
        # 把「重读」拆成两种：`reuse_self` 是同会话的后续轮读到它（会话还活着、
        # 内容在会话内复用），`reuse_cross` 是别的会话读到它（真·共享前缀）。
        # 两者含义相反：self 说明「这个会话还会回来」，cross 说明「这段内容是模板」。
        # 只记一个总数会让 one-shot 判据把「会话的下一轮还没来」误当成「永不复用」。
        self.reuse_self = 0
        self.reuse_cross = 0
        # store hash values of each pages
        self.hash_value: Optional[List[str]] = None 
        # Namespace-aware hashes used only for external KV events.
        self.event_hash_value: Optional[List[str]] = None
        # priority for priority-aware eviction
        self.priority = priority
        self.id = TreeNode.counter if id is None else id
        TreeNode.counter += 1

        # ---- HeterCache相关状态 ----
        self.abs_start = abs_start
        self.queue_tag = HeterCacheNodeTag.QTRANS  #归属队列类型
        self.is_decode = False
        self.session_id: Optional[str] = None # 节点归属的会话
        self._tlru_cached_prefix_len: int = 0
        self._tlru_history_len: int = 0

    @property
    def evicted(self): ## 节点是否已经被驱逐，判断依据是节点的值是否为None。
        return self.value is None

    def __lt__(self, other: TreeNode):
        return self.last_access_time < other.last_access_time


from sglang.srt.mem_cache.registry import (  # noqa: E402
    register_radix_cache_backend,
)


def _classic_factory(ctx):
    return RadixCache(ctx.params)


try:
    register_radix_cache_backend("classic", _classic_factory)
except ValueError:  # 重复导入时幂等
    pass


class RadixCache(BasePrefixCache):
    def __init__(self, params: CacheInitParams):
        self.disable = params.disable
        self.req_to_token_pool = params.req_to_token_pool
        self.token_to_kv_pool_allocator = params.token_to_kv_pool_allocator
        self.page_size = params.page_size
        self.is_eagle = params.is_eagle
        self.eviction_policy = params.eviction_policy.lower()
        # 时间源由缓存层单点持有，见 CacheInitParams.now：节点时间戳在这里盖，
        # 策略侧的判据时钟也必须同源（策略装配完后由 use_clock 推过去）。
        self._now = params.now if params.now is not None else time.monotonic

        self.kv_events = KVCacheEventRecorder(
            enabled=params.enable_kv_cache_events, page_size=self.page_size
        )

        if params.enable_metrics:
            self.init_metrics_collector()

        if self.token_to_kv_pool_allocator:
            dev = self.token_to_kv_pool_allocator.device
            if isinstance(dev, (str, torch.device)):
                self.device = torch.device(dev)
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device("cpu")

        self.eviction_strategy = get_eviction_strategy(
            self.eviction_policy, params.eviction_policy_config
        )

        heter = (
            self.eviction_strategy
            if isinstance(self.eviction_strategy, HeterCacheStrategy)
            else None
        )
        self._heter = heter
        # OPT上界同样需要缓存的两件事：时间源与页大小
        opt = (
            self.eviction_strategy
            if isinstance(self.eviction_strategy, OPTStrategy)
            else None
        )
        self._opt = opt
        if opt is not None:
            opt.use_clock(self._now)
            opt.bind_page_size(self.page_size)
        s3_fifo = (
            self.eviction_strategy
            if isinstance(self.eviction_strategy, S3FIFOStrategy)
            else None
        )
        self._s3_fifo = s3_fifo
        if s3_fifo is not None:
            s3_fifo.bind_page_size(self.page_size)
        self._tlru_bookkeeping = self.eviction_policy == "tlru"
        # 任何声明了 use_clock 的策略都统一接缓存时钟：节点时间戳（TreeNode
        # 创建 / match / insert）由本类盖，策略只做差值判断。两边不同源就是
        # 拿假 now 减真时间戳。
        generic_use_clock = getattr(self.eviction_strategy, "use_clock", None)
        if callable(generic_use_clock) and not isinstance(
            self.eviction_strategy, (HeterCacheStrategy, OPTStrategy)
        ):
            generic_use_clock(self._now)
        if heter is not None:
            # 策略的时间源由缓存接管：节点时间戳（TreeNode 创建 / match / insert）
            # 由本类盖，策略只做差值判断。两边不同源就是拿假 now 减真时间戳。
            heter.use_clock(self._now)
            self.telemetry = heter.telemetry
            self._hit_recorder = heter.record_hit

            self._needs_capacity = True
            # 会话共享数记录
            self.node_share = heter.node_share
            # Ghost 容量尽早绑定；mock 场景 allocator 缺席时由 evict() 首个
            # 非零水位兑底绑定（见 HeterCacheRadixCache.evict）。
            allocator = self.token_to_kv_pool_allocator
            if allocator is not None and getattr(allocator, "size", 0):
                heter.ghost.bind_capacity(int(allocator.size), self.page_size)
        else:
            self.telemetry = None
            self._hit_recorder = None
            self._needs_capacity = False
            self.node_share = None

        self.share_on_split = (
            heter.node_share.on_inserted if heter is not None else None
        )
        self.share_on_hit = heter.node_share.on_hit if heter is not None else None

        self.evictable_leaves = set()
        self.session_registry = SessionRegistry.global_instance()
        # 所有策略都共享 session_registry（touch/charge），统一与缓存时钟对齐，
        # 避免虚拟钟与墙钟错源。
        self.session_registry.use_clock(self._now)
        self.reset()
        self.node_labels = start_node_label_logger(self)

    @classmethod
    def create_simulated(
        cls,
        disable: bool = False,
        mock_allocator: Optional[Any] = None,
        mock_req_pool: Optional[Any] = None,
        page_size: int = 1,
        enable_kv_cache_events: bool = False,
        eviction_policy: str = "lru",
        eviction_policy_config: Optional[dict] = None,
        now: Optional[Callable[[], float]] = None,
    ) -> RadixCache:
        """Init a radix cache without memory pools for simulation purpose.

        这是仿真/单测的唯一构造入口：不喂 memory pool，只给一个能回答
        ``size`` / ``available_size()`` / ``free_segment()`` 的替身分配器。

        Args:
            disable: 关掉缓存（命中恒 0，写入无副作用）。
            mock_allocator: 替身分配器；None 时缓存不能调 evict。
            mock_req_pool: 替身 req_to_token 池；只有 ``_adopt`` 会读它
                （``req_to_token[row, :n]``），仿真给一个宽度足够的常量即可。
            page_size: 页对齐粒度（前缀长度会被截到整页）。
            enable_kv_cache_events: 是否记录对外 KV 事件。
            eviction_policy: 淘汰策略名，与 ``--radix-eviction-policy`` 同值。
                选 ``heter_cache`` 时走 HeterCache 后端（多队列 + 权重仲裁）。
            eviction_policy_config: 策略构造参数（原样作 kwargs 展开）。
            now: 时间源；None 表示墙钟。仿真注入 ``sim.clock.VirtualClock``。

        Returns:
            ``cls`` 的实例，因此在子类上调用会得到子类（
            ``HeterCacheRadixCache.create_simulated(...)`` -> HeterCache 后端）。
        """
        params = CacheInitParams(
            disable=disable,
            req_to_token_pool=mock_req_pool,
            token_to_kv_pool_allocator=mock_allocator,
            page_size=page_size,
            enable_kv_cache_events=enable_kv_cache_events,
            eviction_policy=eviction_policy,
            eviction_policy_config=eviction_policy_config,
            now=now,
        )
        return cls(params)

    def _stamp(self, node: TreeNode) -> None:
        """给新建节点盖时间戳"""
        now = self._now()
        node.last_access_time = now
        node.creation_time = now

    ##### Public API #####

    def reset(self):
        if self._s3_fifo is not None:
            self._s3_fifo.reset()
        if self.node_share is not None:
            self.node_share.reset()
        if self._heter is not None:
            self._heter.ghost.reset()
        registry = getattr(self, "session_registry", None)
        if registry is not None:
            registry.clear()
        if self.telemetry is not None:
            self.telemetry.reset()
        self.root_node = TreeNode(priority=-sys.maxsize)
        self._stamp(self.root_node)
        self.root_node.key = RadixKey(token_ids=array("q"), extra_key=None)
        self.root_node.value = []
        self.root_node.lock_ref = 1
        self.root_node.hash_value = []
        self.evictable_size_ = 0
        self.protected_size_ = 0
        self.evictable_leaves.clear()
        self._empty_match_result = MatchResult(
            device_indices=torch.empty(
                (0,),
                dtype=torch.int64,
                device=self.device,
            ),
            last_device_node=self.root_node,
            last_host_node=self.root_node,
            best_match_node=self.root_node,
        )
        self.kv_events.record_all_cleared()

    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        """Find the longest cached prefix of ``key`` in the radix tree.

        The logical namespace for prefix matching is determined by both the
        token id sequence and the optional ``extra_key`` carried by ``RadixKey``.
        Entries that share identical leading token ids but have *different*
        ``extra_key`` values are intentionally kept disjoint and never share
        prefix nodes. This is useful to:

        * Isolate KV cache lines for different LoRA / adapter IDs.
        * Separate requests that intentionally should not share state (e.g.,
          different sampling salt, cache version, or retrieval augmentation
          context) by supplying a distinct ``extra_key``.

        Args:
            params (MatchPrefixParams): Parameters containing the lookup key
                with a list of token ids and an optional ``extra_key`` namespace tag.
                If ``page_size > 1`` the length is internally truncated to a multiple
                of ``page_size`` before matching. Passing an empty key returns an
                empty result with the root as the last node.

        Returns:
            MatchResult: ``device_indices`` is a 1-D ``torch.int64`` tensor of
            the concatenated KV cache indices corresponding to the longest
            cached prefix (may be length 0).
            ``last_device_node`` and ``last_host_node`` (currently the same) are the tree node objects
            representing the terminal node of the matched prefix. This method
            may mutate internal structure by splitting an existing node if the
            match ends inside a stored segment.

        Internal updates:
            * Refreshes access metadata (timestamps) used by the
                configured eviction strategy.
            * If the lookup ends inside a stored segment the node is split once
                to expose a precise boundary; this structural refinement improves
                subsequent match efficiency and does not duplicate data.
        """
        key = params.key
        key, _ = key.maybe_to_bigram_view(self.is_eagle)

        if self.disable or len(key) == 0:
            return self._empty_match_result

        key = key.page_aligned(self.page_size)

        if len(key) == 0:
            return self._empty_match_result

        # Q_struct 频数按不同请求的数目计入;会话状态另按 session 生命周期累计。
        req = params.req
        rid = getattr(req, "rid", None) if req is not None else None
        session_id = getattr(req, "session_id", None) if req is not None else None
        value, last_node, by_queue = self._match_prefix_helper(
            self.root_node, key, rid, session_id, count_reuse=params.count_reuse
        )
        if value:
            value = torch.cat(value)
        else:
            value = self._empty_match_result.device_indices

        if self._hit_recorder is not None and params.req is not None:
            self._hit_recorder(params.req, last_node, value.numel(), by_queue)
        return MatchResult(
            device_indices=value,
            last_device_node=last_node,
            last_host_node=last_node,
            best_match_node=last_node,
        )

    def insert(self, params: InsertParams) -> InsertResult:
        if self.disable:
            return InsertResult(prefix_len=0)

        key = params.key
        value = params.value
        priority = params.priority
        chunked = params.chunked
        decode_start = params.decode_start
        session_id = params.session_id
        key, value = key.maybe_to_bigram_view(self.is_eagle, value)
        key = key.page_aligned(self.page_size)
        if value is not None:
            value = value[: len(key)]
        else:
            # Debug/test fallback: use token ids themselves as values.
            value = torch.tensor(key.token_ids[: len(key)], dtype=torch.int64)

        prefix_len, last_node = self._insert_helper(
            self.root_node, key, value, priority, chunked,
            decode_start, session_id,
        )
        return InsertResult(prefix_len=prefix_len, last_device_node=last_node)

    def _adopt(
        self,
        req: Req,
        token_ids,
        *,
        chunked: bool = False,
        key_limit: Optional[int] = None,
        split_prompt: bool = False,
    ) -> Tuple[RadixKey, torch.Tensor, int]:
        """Insert the page-aligned key of ``token_ids`` (cut at ``key_limit``)
        and free the duplicates it exposed; returns (key, row slice, matched)."""
        kv_indices = self.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, : len(token_ids)
        ]
        radix_key = RadixKey(
            token_ids,
            req.extra_key,
            is_bigram=self.is_eagle,
            cache_salt=req.cache_salt,
        ).page_aligned(self.page_size)
        if key_limit is not None:
            radix_key = radix_key[:key_limit]
        key_len = len(radix_key)
        values = kv_indices[:key_len].to(dtype=torch.int64, copy=True)

        # Radix Cache takes one ref in memory pool
        priority = req.priority or 0
        # 定位 prompt/output 边界，使 decode 部分节点可以单独标记；
        decode_start = (len(req.origin_input_ids) // self.page_size) * self.page_size
        #请求写入后前缀链完整,缺口归零。
        self.session_registry.touch(
            req.session_id, getattr(req, "rid", ""), len(radix_key)
        )
        result = self.insert(
            InsertParams(
                key=radix_key,
                value=values,
                chunked=chunked,
                priority=priority,
                decode_start=decode_start,
                session_id=req.session_id,
               )
           )
        if split_prompt:
            # Split the leaf at the prompt boundary so eviction can drop the
            # output KV without the prompt; a prefix re-insert only changes topology.
            prompt_key = RadixKey(
                token_ids[: len(req.origin_input_ids)],
                req.extra_key,
                is_bigram=self.is_eagle,
                cache_salt=req.cache_salt,
            ).page_aligned(self.page_size)
            if 0 < len(prompt_key) < key_len:
                self.insert(
                    InsertParams(
                        key=prompt_key,
                        value=values[: len(prompt_key)],
                        priority=priority + 1,
                        # The request created these nodes moments ago; another
                        # hit_count bump would promote every prompt node.
                        chunked=True,
                        session_id=req.session_id,
                        decode_start=decode_start
                    )
                )

        self.token_to_kv_pool_allocator.free_segment(
            kv_indices[req.kv.cache_protected_len : result.prefix_len],
            start_pos=req.kv.cache_protected_len,
        )
        return radix_key, kv_indices, result.prefix_len

    def cache_finished_req(self, req: Req, *, owned_kv_len: int):
        """Cache request when it finishes."""
        if not self.disable:
            token_ids = (req.origin_input_ids + req.output_ids)[:owned_kv_len]
            radix_key, _, _ = self._adopt(req, token_ids, split_prompt=True)
            req.kv.cache_protected_len = len(radix_key)
        # The protected prefix is not this req's to free.
        self.free_kv_row(req.kv, [(req.kv.cache_protected_len, owned_kv_len)])
        self.unpin(req)

    def cache_unfinished_req(self, req: Req, chunked=False):
        """Cache request when it is unfinished."""
        if self.disable:
            return

        radix_key, kv_indices, _ = self._adopt(req, req.get_fill_ids(), chunked=chunked)

        # The prefix indices could be updated, reuse it
        # 这次 match 只为取索引：匹配到的是本请求刚插进去的节点，是复核不是重读，
        # 所以不计 reuse_count（与是不是 chunked prefill 无关——插完就回扫一律不算）。
        match_result = self.match_prefix(
            MatchPrefixParams(key=radix_key, count_reuse=False)
        )
        new_indices, new_last_node = (
            match_result.device_indices,
            match_result.last_device_node,
        )
        assert len(new_indices) == len(radix_key), (
            f"{len(new_indices)=}, {len(radix_key)=}"
        )

        self.req_to_token_pool.write(
            (req.kv.req_pool_idx, slice(req.kv.cache_protected_len, len(new_indices))),
            new_indices[req.kv.cache_protected_len :],
        )

        # The cache_protected_len is not always equal to len(req.prefix_indices)
        # since for page_size > 1, the partial part is added to req.prefix_indices, but that part of kv indices is not added to the tree.
        # It should be freed in the next cache_unfinished_req and final cache_finished_req to avoid memory leak.
        # So we introduce this `cache_protected_len` field to make sure the partial part can be freed correctly.
        req.kv.cache_protected_len = len(new_indices)

        self.dec_lock_ref(req.last_node)
        self.inc_lock_ref(new_last_node)

        # `req.prefix_indices` will be used in `PrefillAdder::add_chunked_req` later
        # - page_size != 1: there is a partial page at the end, keep the full kv_indices
        # - eagle case: bigram keys will only cache len - 1 kv indices
        if len(new_indices) < len(kv_indices):
            req.prefix_indices = torch.cat(
                [new_indices, kv_indices[len(new_indices) :]]
            )
        else:
            req.prefix_indices = new_indices

        req.last_node = new_last_node

    def pretty_print(self):
        self._print_helper(self.root_node, 0)
        print(f"#tokens: {self.total_size()}")

    def total_size(self):
        return self._total_size_helper()

    def evict(self, params: EvictParams) -> EvictResult:
        if self.disable:
            return EvictResult()

        start_time = time.perf_counter()
        num_tokens = params.num_tokens
        if self._s3_fifo is not None:
            capacity = (
                int(getattr(self.token_to_kv_pool_allocator, "size", 0) or 0)
                if self.token_to_kv_pool_allocator is not None
                else 0
            )
            num_evicted = 0
            while num_evicted < num_tokens and self.evictable_leaves:
                victim = self._s3_fifo.evict_one(
                    self.evictable_leaves, capacity=capacity
                )
                if victim is None:
                    break
                self.token_to_kv_pool_allocator.free_segment(
                    victim.value, start_pos=0
                )
                num_evicted += len(victim.value)
                self._delete_leaf(victim)
                self.kv_events.record_remove(victim)
            self.update_eviction_metrics(num_evicted, start_time)
            return EvictResult(num_tokens_evicted=num_evicted)
        # 排序后再进堆：``evictable_leaves`` 是 set，迭代序取决于对象地址，而
        # 仿真里同一请求命中的节点时间戳完全相同（平票极多）——平票时 heapq 会
        # 比较 nodes（``__lt__`` 比 last_access_time），输入序一变，淘汰序列就变，
        # 同 seed 的两次 run 会得到不同 fingerprint。``TreeNode.id`` 是单调计数器，
        # 按它排序把「平票选谁」固定下来（只影响平票，不改变策略语义）。
        leaves = sorted(self.evictable_leaves, key=lambda node: node.id)
        eviction_heap = [
            (self.eviction_strategy.get_priority(node), node) for node in leaves
        ]
        heapq.heapify(eviction_heap)

        num_evicted = 0
        while num_evicted < num_tokens and len(eviction_heap):
            _priority, x = heapq.heappop(eviction_heap)

            # Tree values are page-aligned copies of a kv row: page-exact segment.
            self.token_to_kv_pool_allocator.free_segment(x.value, start_pos=0)
            num_evicted += len(x.value)
            self._delete_leaf(x)

            if len(x.parent.children) == 0 and x.parent.lock_ref == 0:
                new_priority = self.eviction_strategy.get_priority(x.parent)
                heapq.heappush(eviction_heap, (new_priority, x.parent))

            self.kv_events.record_remove(x)

        self.update_eviction_metrics(num_evicted, start_time)
        return EvictResult(num_tokens_evicted=num_evicted)

    def _is_one_shot(self, node) -> bool:
        """单次请求判定"""
        fn = getattr(self.eviction_strategy, "is_one_shot", None)
        if fn is not None:
            return bool(fn(node))
        return bool(getattr(node, "is_decode", False))

    def _per_queue_token_count(self) -> dict:
        """按队列统计驻留 token，包含各自的 response(decode) 段.
        返回 {label: {"total": t, "one_shot": o}}；
        one_shot = 该队列中一次性内容的 token（random 整行、struct 的 response 段；多轮恒为 0）。
        Σ(total - one_shot) 即 profile 里的可调度占用。
        """
        out: dict = {}
        stack = [self.root_node]
        while stack:
            node = stack.pop()
            for child in node.children.values():
                if child.evicted:
                    continue
                queue = HeterCacheNodeTag.coerce(
                    getattr(child, "queue_tag", None)
                ).queue_name
                rec = out.setdefault(queue, {"total": 0.0, "one_shot": 0.0})
                n = len(child.key)
                rec["total"] += n
                if self._is_one_shot(child):
                    rec["one_shot"] += n
                stack.append(child)
        return out

    def inc_lock_ref(self, node: TreeNode) -> IncLockRefResult:
        if self.disable:
            return IncLockRefResult(delta=0)

        delta = 0
        while node != self.root_node:
            if node.lock_ref == 0:
                self.evictable_size_ -= len(node.key)
                self.protected_size_ += len(node.key)
                delta -= len(node.key)
            node.lock_ref += 1
            self._update_leaf_status(node)
            node = node.parent
        return IncLockRefResult(delta=delta)

    def dec_lock_ref(
        self, node: TreeNode, params: Optional[DecLockRefParams] = None
    ) -> DecLockRefResult:
        if self.disable:
            return DecLockRefResult(delta=0)

        delta = 0
        while node != self.root_node:
            if node.lock_ref == 1:
                self.evictable_size_ += len(node.key)
                self.protected_size_ -= len(node.key)
                delta += len(node.key)
            node.lock_ref -= 1
            self._update_leaf_status(node)
            if node.parent is None:
                assert node is self.root_node, (
                    "This request holds the node from another tree"
                )
            node = node.parent
        return DecLockRefResult(delta=delta)

    def evictable_size(self):
        return self.evictable_size_

    def protected_size(self):
        # protected size refers to the size of the cache that is locked
        return self.protected_size_

    def all_values_flatten(self):
        values = []

        def _dfs_helper(node: TreeNode):
            for _, child in node.children.items():
                values.append(child.value)
                _dfs_helper(child)

        _dfs_helper(self.root_node)
        return torch.cat(values)

    ##### Internal Helper Functions #####

    def _match_prefix_helper(
        self, node: TreeNode, key: RadixKey, rid=None, session_id=None,
        count_reuse: bool = True,
    ): ## node：当前节点，key：要匹配的RadixKey
        """沿树下行匹配，返回 (value, last_node, by_queue)。

        Args:
            count_reuse: 是否把这次触达算作一次「重读」（`node.reuse_count += 1`）。
                False 用于 `cache_unfinished_req` 插完块后的回扫：匹配到的是本请求
                刚写入的节点，是复核不是重读。`hit_count` 不受它影响，仍按上游
                口径在每次触达时递增。
        """
        access_time = self._now()
        node.last_access_time = access_time

        child_key = key.child_key(self.page_size) 
        ##获取当前key的前page_size个逻辑单位作为child_key，从offset=0开始
        value = []
        # 命中量按节点标签分队列累计
        by_queue = {}
        while len(key) > 0 and child_key in node.children.keys():
            child = node.children[child_key] ## 获取匹配的子节点
            prefix_len = child.key.match(key, page_size=self.page_size)
            if prefix_len < len(child.key):
                new_node = self._split_node(child.key, child, prefix_len)
                self._record_node_hit(
                    new_node, access_time, rid, session_id, by_queue,
                    count_reuse=count_reuse,
                )
                value.append(new_node.value) ## 追加KV张量
                node = new_node ## 将当前节点更新为新创建的节点
                break
            else:
                value.append(child.value) ## 完全匹配追加全量张量
                self._record_node_hit(
                    child, access_time, rid, session_id, by_queue,
                    count_reuse=count_reuse,
                )
                node = child ## 将当前节点更新为子节点
                key = key[prefix_len:] ## 将key截断为剩余未匹配的部分

                if len(key): ## 如果还有剩余的key,以page_size为单位获取child_key，用于下一轮匹配
                    child_key = key.child_key(self.page_size)

        return value, node, by_queue

    def _record_node_hit(
        self,
        node: TreeNode,
        access_time: float,
        rid=None,
        session_id=None,
        by_queue=None,
        count_reuse: bool = True,
    ) -> None:
        """记录一次触达。

        Args:
            count_reuse: 这次触达是否算「重读」。True（admission match）才自增
                `node.reuse_count`、才允许改写 `queue_tag`；回扫传 False。
                `hit_count` 不受影响，仍按上游口径递增（LFU / SLRU 读它）。
        """
        node.hit_count += 1
        if count_reuse:
            # 「重读」只数 admission match：一次请求最多 +1，与它自己被写了多少遍
            # （写路径的 `_inc_hit_count`）无关。
            node.reuse_count += 1
            if self._s3_fifo is not None:
                self._s3_fifo.on_hit(node)
            if session_id is not None and session_id == getattr(node, "session_id", None):
                node.reuse_self += 1
            else:
                node.reuse_cross += 1
        if self.share_on_hit is not None:
            self.share_on_hit(node, session_id)
        # 队列归属只在「真的有人读到这段前缀」时才改写，且仅由复用溯源驱动：
        # 跨会话命中（含属主不明）升 QSTRUCT；同会话命中升 QPRIVATE 并晋升会话。
        # 回扫（count_reuse=False）没有会话上下文，不改写标签。
        if count_reuse and self._heter is not None:
            owner_sid = getattr(node, "session_id", None)
            if (
                session_id is not None
                and owner_sid is not None
                and session_id == owner_sid
            ):
                if node.queue_tag != HeterCacheNodeTag.QSTRUCT:
                    node.queue_tag = HeterCacheNodeTag.QPRIVATE
                # 轮间隔由 touch 按请求流采样：这里只晋升会话、不传 now，
                # 避免提前把 st.last_active 推进到 match 时刻导致随后 _adopt->touch
                # 把请求执行耗时当成轮间间隔写进 st.gaps。
                self.session_registry.promote_private(
                    session_id, gap_s=None, now=None
                )
            else:
                node.queue_tag = HeterCacheNodeTag.QSTRUCT
        node.last_access_time = access_time
        if by_queue is not None:
            # 按追认后的 tag 记：occ 账本在下次reconcile也按新 tag 分区，
            # 分子分母同源，才不会在标签迁移的那一轮把 VD 算偏。
            queue = HeterCacheNodeTag.coerce(node.queue_tag).queue_name
            by_queue[queue] = by_queue.get(queue, 0) + len(node.value)

    def _split_node(
           self,
           key: RadixKey,
           child: TreeNode,
           split_len: int,
           child_abs_start: Optional[int] = None,
           decode_start: Optional[int] = None,
       ):
           new_node = TreeNode(priority=child.priority)
           self._stamp(new_node)
           new_node.abs_start = child.abs_start
           child.abs_start = child.abs_start + split_len
           new_node.hit_count = child.hit_count
           new_node.reuse_count = child.reuse_count
           new_node.reuse_self = child.reuse_self
           new_node.reuse_cross = child.reuse_cross
           new_node.children = {key[split_len:].child_key(self.page_size): child}
           new_node.parent = child.parent
           new_node.lock_ref = child.lock_ref
           new_node.key = child.key[:split_len]
           new_node.value = child.value[:split_len].clone()

           new_node.queue_tag = child.queue_tag
           new_node.is_decode = child.is_decode
           new_node.session_id = child.session_id
           self.session_registry.attach(new_node.session_id, len(new_node.value))
           child.parent = new_node
           child.key = child.key[split_len:]
           child.value = child.value[split_len:].clone()
           if child_abs_start is not None and decode_start is not None:
               child.is_decode = child_abs_start >= decode_start
           new_node.parent.children[key.child_key(self.page_size)] = new_node

            # Split hash_value if it was already computed, otherwise leave as None
           new_node.hash_value, child.hash_value = split_node_hash_value(
             child.hash_value, split_len, self.page_size
            )
           new_node.event_hash_value, child.event_hash_value = split_node_hash_value(
            child.event_hash_value, split_len, self.page_size
           )
           if self.share_on_split is not None:
               self.share_on_split(new_node)
           if self._s3_fifo is not None:
               self._s3_fifo.on_split(new_node, child)
           if self._heter is not None:
               self._heter.ghost.on_split(new_node, child)
           if self._tlru_bookkeeping:
               new_node._tlru_cached_prefix_len = (
                   new_node.parent._tlru_cached_prefix_len + split_len
               )
               new_node._tlru_history_len = child._tlru_history_len

           return new_node

    def _inc_hit_count(self, node: TreeNode, chunked: bool = False):
        # Skip the hit count update for chunked requests to avoid self-referencing
        # inflation where a chunked request increments hit_count on nodes it created
        # in previous chunks.
        if chunked:
            return
        node.hit_count += 1

    def _insert_helper(
        self,
        node: TreeNode,
        key: RadixKey,
        value,
        priority: int = 0,
        chunked: bool = False,
        decode_start: Optional[int] = None,
        session_id: Optional[str] = None,
    ):
        # Convert None priority to 0
        if priority is None:
            priority = 0
        access_time = self._now()
        node.last_access_time = access_time
        # Update priority along the path (take max to propagate higher priority)
        node.priority = max(node.priority, priority)
        if len(key) == 0:
            return 0, node

        child_key = key.child_key(self.page_size) ##获取子键

        total_prefix_length = 0
        while len(key) > 0 and child_key in node.children.keys():
            node = node.children[child_key] ## 下沉到子节点
            node.last_access_time = access_time
            prefix_len = node.key.match(key, page_size=self.page_size) ##计算当前下沉到的子节点与key的匹配长度
            total_prefix_length += prefix_len ## 累加匹配长度
            key = key[prefix_len:] ## 将key截断为剩余未匹配的部分
            value = value[prefix_len:] ## 将KV截断为剩余未匹配的部分

            if prefix_len < len(node.key): ## 如果匹配长度小于key,证明在当前节点中不完全匹配,需要分裂节点
                new_node = self._split_node(node.key, node, prefix_len,child_abs_start=total_prefix_length,decode_start=decode_start)
                new_node.priority = max(new_node.priority, priority)
                self._inc_hit_count(new_node, chunked)
                node = new_node ## 分裂完后继续下沉
            else: ## 完全匹配,更新优先级和命中计数
                node.priority = max(node.priority, priority)
                self._inc_hit_count(node, chunked)
            if len(key): ## 如果还有剩余的key,以page_size为单位获取child_key，用于下一轮匹配
                child_key = key.child_key(self.page_size)

        if len(key): ## 如果还有剩余的key,说明没有匹配到子节点,需要创建新的子节点
            new_node = TreeNode(priority=priority, abs_start=total_prefix_length)
            self._stamp(new_node)
            new_node.parent = node
            new_node.key = key
            new_node.value = value.clone()
            state = self.session_registry.get(session_id)
            # 出生标签只看谁创建了这段：TRANS 会话进 Stage 0（QTRANS），已晋升
            # PRIVATE 会话的 Turn 2+ 新尾块直通 Stage 1（QPRIVATE）。跨会话共享
            # 的事实由复用命中（缓存内 / Ghost）追认，不在出生时猜测。
            new_node.queue_tag = (
                session_type_to_node_tag(state.session_type)
                if state is not None
                else HeterCacheNodeTag.QTRANS
            )
            new_node.is_decode = (
                decode_start is not None and total_prefix_length >= decode_start
            )
            new_node.session_id = session_id
            self.session_registry.attach(session_id, len(new_node.value)) ##插入新请求
            node.children[child_key] = new_node
            if self._s3_fifo is not None:
                self._s3_fifo.on_insert(new_node)
            if self._tlru_bookkeeping:
                new_node._tlru_cached_prefix_len = (
                    node._tlru_cached_prefix_len + len(new_node.key)
                )
                if new_node._tlru_history_len < new_node._tlru_cached_prefix_len:
                    new_node._tlru_history_len = new_node._tlru_cached_prefix_len
                cur = node
                while (
                    cur is not None
                    and cur._tlru_history_len < new_node._tlru_cached_prefix_len
                ):
                    cur._tlru_history_len = new_node._tlru_cached_prefix_len
                    cur = cur.parent

            ghost_prefix = None
            if (
                self._heter is not None
                and new_node.queue_tag is HeterCacheNodeTag.QTRANS
            ):
                # Ghost 前缀匹配：Stage 0 淘汰记忆的兜底复用证据。
                # 命中即按最长连续前缀就地切分，前缀按溯源晋升分流，
                # 后缀保持 QTRANS 留在 Stage 0。
                matched, ghost_sid, ghost_ts = self._heter.ghost.match_prefix(
                    new_node
                )
                if matched > 0:
                    target = new_node
                    if matched < len(new_node.key):
                        target = self._split_node(new_node.key, new_node, matched)
                        self._update_leaf_status(target)
                        ghost_prefix = target
                    if (
                        session_id is not None
                        and ghost_sid is not None
                        and session_id == ghost_sid
                    ):
                        # 同会话 Ghost 命中：升 QPRIVATE、晋升会话；仅当会话账本
                        # 尚未采到间隔（例如会话在 empty_grace 后已被 sweep，或直接
                        # 调 insert 未经 _adopt->touch）时才用 now - ghost_ts 回填，
                        # 避免与 _adopt 先行的 touch 在同一轮双记 gap。
                        st_existing = self.session_registry.get(session_id)
                        ghost_gap = (
                            max(0.0, access_time - ghost_ts)
                            if st_existing is None or not st_existing.gaps
                            else None
                        )
                        target.queue_tag = HeterCacheNodeTag.QPRIVATE
                        target.reuse_count += 1
                        target.reuse_self += 1
                        self.session_registry.promote_private(
                            session_id,
                            gap_s=ghost_gap,
                            now=access_time,
                        )
                    else:
                        # 跨会话 Ghost 命中（含属主不明）：升 QSTRUCT；
                        # 共享证据回填可经 share.ghost_promo_backfill 关闭
                        # （弱晋升：只给标签与 reuse_cross，不给共享锚保护）。
                        target.queue_tag = HeterCacheNodeTag.QSTRUCT
                        target.reuse_cross += 1
                        if (
                            self.share_on_hit is not None
                            and getattr(
                                self._heter.share, "ghost_promo_backfill", True
                            )
                        ):
                            self.share_on_hit(target, ghost_sid)
                            self.share_on_hit(target, session_id)
            self.evictable_size_ += len(key)
            self._update_leaf_status(node)
            self._update_leaf_status(new_node)
            # Hash will be computed lazily during event emission
            if ghost_prefix is not None:
                self.kv_events.record_store(ghost_prefix)
            self.kv_events.record_store(new_node)
            node = new_node
        return total_prefix_length, node

    def _print_helper(self, node: TreeNode, indent: int):
        """Prints the radix tree in a human-readable format."""
        stack = [(node, indent)]
        while stack:
            current_node, current_indent = stack.pop()
            print(
                " " * current_indent,
                len(current_node.key),
                current_node.key.token_ids[:10],
                f"r={current_node.lock_ref}",
            )
            for key, child in current_node.children.items():
                stack.append((child, current_indent + 2))

                assert key == child.key.child_key(self.page_size), (
                    f"{key=}, {child.key.child_key(self.page_size)=}"
                )

    def _delete_leaf(self, node):
        # HeterCache：节点消亡的唯一原语，会话缺口在此累加（覆盖淘汰与释放两条路径）
        if self._s3_fifo is not None:
            self._s3_fifo.on_remove(node)
        self.session_registry.charge(node)
        key = node.key.child_key(self.page_size)
        v = node.parent.children.pop(key, None) ## 从父节点的children字典中删除当前节点，并返回删除的节点
        assert v == node, f"parent does not have child key, {key}"

        self.evictable_size_ -= len(node.key)
        if node in self.evictable_leaves:
            self.evictable_leaves.remove(node)
        self._update_leaf_status(node.parent)

    def _update_leaf_status(self, node: TreeNode):
        if node.evicted or node.lock_ref > 0: ## 节点已被驱逐且被锁
            if node in self.evictable_leaves:
                self.evictable_leaves.remove(node) ## 从可驱逐叶子节点集合中移除该节点
            return

        for child in node.children.values():
            if not child.evicted: ## 如果子节点没有被驱逐，说明当前节点不是叶子节点
                if node in self.evictable_leaves:
                    self.evictable_leaves.remove(node)
                return

        if node not in self.evictable_leaves: ## 节点没有被驱逐且没有被锁，且所有子节点都已被驱逐，说明当前节点是可驱逐叶子节点，将其添加到可驱逐叶子节点集合中
            self.evictable_leaves.add(node)

    def _total_size_helper(self):
        total_size = 0
        stack = [self.root_node]
        while stack:
            current_node = stack.pop()
            total_size += len(current_node.value)
            for child in current_node.children.values():
                if child.evicted:
                    continue
                stack.append(child)
        return total_size


if __name__ == "__main__":
    tree = RadixCache.create_simulated()

    tree.insert(InsertParams(key=RadixKey(token_ids=array("q", [1, 2, 3]))))
    tree.insert(InsertParams(key=RadixKey(token_ids=array("q", [1, 2, 3]))))
    tree.insert(InsertParams(key=RadixKey(token_ids=array("q", [1, 2, 4, 5]))))
    tree.insert(InsertParams(key=RadixKey(token_ids=array("q", [1, 2, 4, 5, 6, 7]))))
    tree.insert(InsertParams(key=RadixKey(token_ids=array("q", [8, 9, 10, 11, 12]))))
    tree.pretty_print()

    print(
        tree.match_prefix(
            MatchPrefixParams(key=RadixKey(token_ids=array("q", [1, 2, 3, 13, 14])))
        )
    )
