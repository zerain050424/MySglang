#!/usr/bin/env python3
"""非侵入式运行时开销采样与 Stage 0/Ghost/撤销机理遥测器（Table 3 & Fig 12）。"""
from __future__ import annotations

import random
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence


def _quantiles(sorted_vals: Sequence[float], probs: Sequence[float]) -> List[float]:
    if not sorted_vals:
        return [0.0 for _ in probs]
    n = len(sorted_vals)
    out: List[float] = []
    for p in probs:
        idx = min(n - 1, max(0, int(round((p / 100.0) * (n - 1)))))
        out.append(round(float(sorted_vals[idx]), 4))
    return out


class _ReservoirTimer:
    """用 time.perf_counter_ns() 对热路径做轻量计时并保留有界蓄水池样本。"""

    def __init__(self, max_samples: int = 8192, seed: int = 0) -> None:
        self.count = 0
        self.total_ns = 0
        self._max = max_samples
        self._samples_ns: List[int] = []
        self._rng = random.Random(seed)

    def record(self, dt_ns: int) -> None:
        self.count += 1
        self.total_ns += dt_ns
        if len(self._samples_ns) < self._max:
            self._samples_ns.append(dt_ns)
        else:
            j = self._rng.randrange(self.count)
            if j < self._max:
                self._samples_ns[j] = dt_ns

    def summary_us(self) -> Dict[str, Any]:
        if self.count == 0:
            return {
                "count": 0,
                "total_ms": 0.0,
                "mean_us": 0.0,
                "p50_us": 0.0,
                "p90_us": 0.0,
                "p99_us": 0.0,
            }
        s = sorted(x / 1000.0 for x in self._samples_ns)
        p50, p90, p99 = _quantiles(s, (50.0, 90.0, 99.0))
        return {
            "count": self.count,
            "total_ms": round(self.total_ns / 1e6, 3),
            "mean_us": round((self.total_ns / self.count) / 1000.0, 3),
            "p50_us": round(p50, 3),
            "p90_us": round(p90, 3),
            "p99_us": round(p99, 3),
        }


class RuntimeInstrumentor:
    """挂载到 RadixCache 实例上，采集 Table 3 系统开销与 Fig 12 微观机理数据。"""

    def __init__(
        self,
        cache: Any,
        *,
        arm: str,
        kv_hbm_bytes: int,
        bin_s: float = 30.0,
        seed: int = 0,
    ) -> None:
        self.cache = cache
        self.arm = arm
        self.kv_hbm_bytes = max(1, int(kv_hbm_bytes))
        self.bin_s = float(bin_s)

        self.timers = {
            "evict": _ReservoirTimer(seed=seed + 1),
            "match_prefix": _ReservoirTimer(seed=seed + 2),
            "insert": _ReservoirTimer(seed=seed + 3),
        }
        self.peak_nodes = 0
        self.peak_ghost_entries = 0
        self._match_calls = 0

        # 30s 时间窗聚合遥测（仅 heter_cache 有 Stage 0/Ghost/撤销明细）
        self._bins: Dict[int, Dict[str, int]] = defaultdict(
            lambda: {
                "stage0_aged_tokens": 0,
                "stage0_trans_tokens": 0,
                "stage1_priv_tokens": 0,
                "stage1_shared_tokens": 0,
                "stage1_cold_tokens": 0,
                "ghost_lookups": 0,
                "ghost_hits_shared": 0,
                "ghost_hits_private": 0,
                "ghost_splits": 0,
                "ghost_promoted_tokens": 0,
                "ghost_kept_trans_tokens": 0,
            }
        )
        self._revocation_delays_s: List[float] = []
        self._revocation_rng = random.Random(seed + 4)
        self._revocation_seen = 0

        self._attach()

    def _count_tree_nodes(self) -> int:
        root = getattr(self.cache, "root_node", None)
        if root is None:
            return 0
        cnt = 0
        stack = [root]
        while stack:
            cur = stack.pop()
            cnt += 1
            children = getattr(cur, "children", None)
            if isinstance(children, dict):
                stack.extend(children.values())
        return cnt

    def _now_s(self) -> float:
        fn = getattr(self.cache, "now", None)
        if callable(fn):
            try:
                return float(fn())
            except Exception:
                pass
        st = getattr(self.cache, "eviction_strategy", None) or getattr(self.cache, "evict_strategy", None)
        if st is not None and callable(getattr(st, "_now", None)):
            try:
                return float(st._now())
            except Exception:
                pass
        return 0.0

    def _bin_idx(self) -> int:
        return max(0, int(self._now_s() // self.bin_s))

    def _attach(self) -> None:
        cache = self.cache

        if hasattr(cache, "evict"):
            orig_evict = cache.evict

            def _wrapped_evict(*args, **kwargs):
                t0 = time.perf_counter_ns()
                try:
                    return orig_evict(*args, **kwargs)
                finally:
                    self.timers["evict"].record(time.perf_counter_ns() - t0)

            cache.evict = _wrapped_evict

        if hasattr(cache, "match_prefix"):
            orig_match = cache.match_prefix

            def _wrapped_match(*args, **kwargs):
                self._match_calls += 1
                if self._match_calls % 250 == 1:
                    self.peak_nodes = max(self.peak_nodes, self._count_tree_nodes())
                t0 = time.perf_counter_ns()
                try:
                    return orig_match(*args, **kwargs)
                finally:
                    self.timers["match_prefix"].record(time.perf_counter_ns() - t0)

            cache.match_prefix = _wrapped_match

        if hasattr(cache, "_insert_helper"):
            orig_insert = cache._insert_helper

            def _wrapped_insert(*args, **kwargs):
                t0 = time.perf_counter_ns()
                try:
                    return orig_insert(*args, **kwargs)
                finally:
                    self.timers["insert"].record(time.perf_counter_ns() - t0)

            cache._insert_helper = _wrapped_insert

        strategy = getattr(cache, "eviction_strategy", None) or getattr(cache, "evict_strategy", None)
        if strategy is None:
            return

        if hasattr(strategy, "record_evict"):
            orig_rec_evict = strategy.record_evict

            def _wrapped_rec_evict(node):
                b = self._bin_idx()
                row = self._bins[b]
                val = getattr(node, "value", None)
                tokens = len(val) if val is not None else len(getattr(node, "key", None) or ())
                is_aged = bool(strategy.is_aged(node))
                if is_aged:
                    row["stage0_aged_tokens"] += tokens
                    reg = getattr(strategy, "session_registry", None)
                    sid = getattr(node, "session_id", None)
                    state = reg.get(sid) if (reg is not None and sid is not None) else None
                    if state is not None:
                        delay = max(0.0, self._now_s() - float(state.last_active))
                        self._revocation_seen += 1
                        if len(self._revocation_delays_s) < 8192:
                            self._revocation_delays_s.append(delay)
                        else:
                            j = self._revocation_rng.randrange(self._revocation_seen)
                            if j < 8192:
                                self._revocation_delays_s[j] = delay
                elif strategy.is_one_shot(node):
                    row["stage0_trans_tokens"] += tokens
                else:
                    qname = strategy.node_tag(node).queue_name
                    if qname == "private":
                        row["stage1_priv_tokens"] += tokens
                    elif qname == "struct":
                        row["stage1_shared_tokens"] += tokens
                    else:
                        row["stage1_cold_tokens"] += tokens
                res = orig_rec_evict(node)
                ghost_obj = getattr(strategy, "ghost", None)
                if ghost_obj is not None:
                    self.peak_ghost_entries = max(
                        self.peak_ghost_entries, len(getattr(ghost_obj, "_entries", {}))
                    )
                return res

            strategy.record_evict = _wrapped_rec_evict

        ghost = getattr(strategy, "ghost", None)
        if ghost is not None and hasattr(ghost, "match_prefix"):
            orig_ghost_match = ghost.match_prefix

            def _wrapped_ghost_match(node):
                b = self._bin_idx()
                row = self._bins[b]
                row["ghost_lookups"] += 1
                matched_tokens, owner_sid, last_ts = orig_ghost_match(node)
                self.peak_ghost_entries = max(
                    self.peak_ghost_entries, len(getattr(ghost, "_entries", {}))
                )
                if matched_tokens > 0:
                    n_len = len(getattr(node, "key", None) or ())
                    if matched_tokens < n_len:
                        row["ghost_splits"] += 1
                        row["ghost_kept_trans_tokens"] += max(0, n_len - matched_tokens)
                    row["ghost_promoted_tokens"] += int(matched_tokens)
                    node_sid = getattr(node, "session_id", None)
                    if owner_sid is not None and owner_sid == node_sid:
                        row["ghost_hits_private"] += 1
                    else:
                        row["ghost_hits_shared"] += 1
                return matched_tokens, owner_sid, last_ts

            ghost.match_prefix = _wrapped_ghost_match

    def export_overhead(self, total_prefill_ms: float = 0.0) -> Dict[str, Any]:
        """导出 Table 3 所需的 CPU 耗时与元数据内存占用指标。"""
        self.peak_nodes = max(self.peak_nodes, self._count_tree_nodes())
        bytes_per_node = 128 if self.arm == "heter_cache" else 64
        bytes_per_ghost = 24
        node_bytes = self.peak_nodes * bytes_per_node
        ghost_bytes = self.peak_ghost_entries * bytes_per_ghost
        meta_bytes = node_bytes + ghost_bytes

        evict_s = self.timers["evict"].summary_us()
        match_s = self.timers["match_prefix"].summary_us()
        insert_s = self.timers["insert"].summary_us()
        total_policy_ms = evict_s["total_ms"] + match_s["total_ms"] + insert_s["total_ms"]
        pct_prefill = (
            round(100.0 * total_policy_ms / total_prefill_ms, 4)
            if total_prefill_ms > 0
            else 0.0
        )

        return {
            "arm": self.arm,
            "evict": evict_s,
            "match_prefix": match_s,
            "insert": insert_s,
            "total_policy_cpu_ms": round(total_policy_ms, 3),
            "total_prefill_sim_ms": round(total_prefill_ms, 3),
            "pct_of_prefill_time": pct_prefill,
            "peak_nodes": self.peak_nodes,
            "peak_ghost_entries": self.peak_ghost_entries,
            "metadata_bytes": meta_bytes,
            "metadata_kib": round(meta_bytes / 1024.0, 2),
            "metadata_pct_of_kv_hbm": round(100.0 * meta_bytes / self.kv_hbm_bytes, 6),
        }

    def export_telemetry(self) -> Dict[str, Any]:
        """导出 Fig 12 所需的 30s 时间窗分桶与死会话撤销延迟分位数。"""
        bins_sorted = [
            {"bin_idx": b, "t_start_s": b * self.bin_s, **self._bins[b]}
            for b in sorted(self._bins.keys())
        ]
        totals = {
            k: sum(row[k] for row in self._bins.values())
            for k in (
                "stage0_aged_tokens",
                "stage0_trans_tokens",
                "stage1_priv_tokens",
                "stage1_shared_tokens",
                "stage1_cold_tokens",
                "ghost_lookups",
                "ghost_hits_shared",
                "ghost_hits_private",
                "ghost_splits",
                "ghost_promoted_tokens",
                "ghost_kept_trans_tokens",
            )
        }
        sorted_delays = sorted(self._revocation_delays_s)
        q_probs = [0, 10, 25, 50, 75, 90, 95, 99, 100]
        return {
            "arm": self.arm,
            "bin_s": self.bin_s,
            "totals": totals,
            "bins": bins_sorted,
            "revocation_delay_count": self._revocation_seen,
            "revocation_delay_quantiles_s": {
                f"p{p}": val for p, val in zip(q_probs, _quantiles(sorted_delays, q_probs))
            },
        }
