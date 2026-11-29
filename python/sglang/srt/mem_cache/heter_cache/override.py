
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, Optional, Tuple
import time
from sglang.srt.mem_cache.heter_cache.utils import (
    HeterCacheNodeTag,
    VALUE_QUEUES,
    median,
    node_num_tokens,
)

if TYPE_CHECKING:  # pragma: no cover
    from sglang.srt.mem_cache.radix_cache import TreeNode


def _node_len(node) -> int:
    key = getattr(node, "key", None)
    if key is not None and hasattr(key, "__len__"):
        return len(key)
    return node_num_tokens(node)


def _chain_walk(node, share_of=None, share_min: int = 2) -> Tuple[list, int, int, int, int, set]:
    """自叶向根遍历链条，返回 (nodes, remain, full, reread_depth, shared_depth, session_ids)。

    remain: 淘汰该叶子后链上仍连续缓存的前缀 token 数（root->parent）。
    reread_depth: 链上最深重读节点的 root->node 深度（0 表示无重读）。
    shared_depth: 链上最深跨会话共享节点的 root->node 深度（0 表示无共享）。
    """
    leaf_len = _node_len(node)
    nodes = [node]
    session_ids = {getattr(node, "session_id", None)}
    cursor = getattr(node, "parent", None)
    while cursor is not None and getattr(cursor, "parent", None) is not None:
        nodes.append(cursor)
        session_ids.add(getattr(cursor, "session_id", None))
        cursor = getattr(cursor, "parent", None)
    full = sum(_node_len(n) for n in nodes)
    remain = full - leaf_len
    reread_depth = 0
    shared_depth = 0
    depth = 0
    for item in reversed(nodes):
        depth += _node_len(item)
        if getattr(item, "reuse_count", 0) > 0:
            reread_depth = depth
        if getattr(item, "reuse_cross", 0) > 0 or (
            share_of is not None and share_of(item) >= share_min
        ):
            shared_depth = depth
    return nodes, remain, full, reread_depth, shared_depth, session_ids


def _has_return_evidence(session_ids: set, registry, min_gaps: int) -> bool:
    """链上任一已知会话是否已观测到至少 min_gaps 次轮间回访。"""
    if registry is None:
        return False
    for sid in session_ids:
        if not sid:
            continue
        state = registry.get(sid)
        if state is not None and len(state.gaps) >= min_gaps:
            return True
    return False


def _max_session_L(session_ids: set, registry) -> int:
    """链上已知会话最近一次 prompt 长度 L 的最大值（无有效记录时返回 0）。"""
    if registry is None:
        return 0
    max_l = 0
    for sid in session_ids:
        if not sid:
            continue
        state = registry.get(sid)
        if state is not None and state.L > max_l:
            max_l = int(state.L)
    return max_l


def chain_leaf_key(
    node,
    *,
    floor_tokens: int,
    weight: float,
    tail_first: bool = True,
    registry=None,
    min_gaps: int = 1,
    expired_of=None,
    weight_scale: float = 1.0,
    queue: Optional[str] = None,
    share_of=None,
    share_min: int = 2,
    cap_floor_by_session_L: bool = False,
    effective_lat: Optional[float] = None,
) -> Tuple[float, float, int]:
    """链形定价键 (eff_lat + penalty, -remain, id)，min 即淘汰。

    Stage 1 全树统一定价：
    - struct 队列：以链上最深跨会话共享深度 shared_depth作为保护配额；
    - private：锚深 = max(有效 floor, 最深重读深度)；
    """
    lat = float(node.last_access_time) if effective_lat is None else float(effective_lat)
    nodes, remain, _full, reread_depth, shared_depth, session_ids = _chain_walk(
        node, share_of=share_of, share_min=share_min
    )
    if queue == "struct":
        anchor = max(floor_tokens, shared_depth)
        has_evidence = shared_depth > 0
    else:
        eff_floor = floor_tokens
        if cap_floor_by_session_L and eff_floor > 0:
            sess_l = _max_session_L(session_ids, registry)
            if sess_l > 0:
                eff_floor = min(eff_floor, sess_l)
        anchor = max(eff_floor, reread_depth)
        has_evidence = bool(reread_depth) or _has_return_evidence(
            session_ids, registry, min_gaps
        )

    penalty = weight * weight_scale * max(0, anchor - remain)
    if penalty > 0 and not has_evidence:
        penalty = 0.0
    if penalty > 0 and expired_of is not None and all(expired_of(item) for item in nodes):
        penalty = 0.0
    tie = -float(remain) if tail_first else 0.0
    return (lat + penalty, tie, int(getattr(node, "id", 0)))


class PricedFallback:
    """Stage 1 全树链形定价器：时间尺度近期性 + 尾重算后悔率单向放大。

    定价键 = chain_leaf_key：(t_lat_aligned + valid * S_q * w *
    max(0, anchor_q - remain), -remain, id)，min即淘汰。
    队列保护乘数S_q = clip(1 + beta * R_q, 1.0, scale_max)
    """

    name = "priced_fallback"

    def __init__(
        self,
        params,
        gate,
        tag_of=None,
        expired_of=None,
        *,
        share_of=None,
        share_min: int = 2,
    ) -> None:
        self.params = params          # RegretGateParams（floor/weight/beta/scale_max/tau）
        self._gate = gate             # RegretGate，提供 r(queue)
        self._tag_of = tag_of or (
            lambda node: HeterCacheNodeTag.coerce(getattr(node, "queue_tag", None))
        )
        self._expired_of = expired_of
        self._share_of = share_of     # NodeShareLedger.share_of
        self._share_min = int(share_min)
        self._now = time.monotonic
        self._registry = None
        # ---- 观测 ----
        self.picks = 0

    def use_clock(self, now) -> None:
        """接管时间源（用于时间尺度归一化计算 elapsed = now - last_access_time）。"""
        self._now = now

    def bind_registry(self, registry) -> None:
        """接会话账本。"""
        self._registry = registry

    def queue_scales(self) -> Dict[str, float]:
        """各队列保护乘数：S_q = clip(1 + beta * R_q, 1.0, scale_max)，单向放大。"""
        beta = self.params.beta
        s_max = getattr(self.params, "scale_max", 4.0)

        scales: Dict[str, float] = {}
        for q in VALUE_QUEUES:
            rg_factor = 1.0
            if beta > 0 and self._gate is not None:
                r_q = self._gate.r(q)
                if r_q is not None:
                    rg_factor = 1.0 + beta * r_q
            scales[q] = min(s_max, max(1.0, rg_factor))
        return scales

    def _effective_lat(self, node, queue: str, now: float) -> float:
        """连续时间尺度近期性：闲置时长按队列特征周期归一化到基准尺度 tau_ref。

        - ``private``：τ(n) = clip(median(会话实测轮间隔 gaps), tau_private_min,
          tau_private_max)，|gaps| >= 1 即生效，无样本回退 tau_ref；
        - ``struct``：τ(n) = tau_ref · min(struct_share_scale_max, 1 + ln(1+share))，
          共享度越高时间尺度越长（热模板被更宽容地对待）。
        """
        raw_lat = float(node.last_access_time)
        if not getattr(self.params, "time_scale_align", True):
            return raw_lat
        tau_ref = float(self.params.tau_ref_s)
        tau_n = tau_ref
        if queue == "private" and self._registry is not None:
            sid = getattr(node, "session_id", None)
            if sid:
                st = self._registry.get(sid)
                if st is not None and len(st.gaps) >= 1:
                    tau_n = min(
                        float(self.params.tau_private_max_s),
                        max(float(self.params.tau_private_min_s), median(st.gaps)),
                    )
        elif queue == "struct" and self._share_of is not None:
            share = max(0, int(self._share_of(node)))
            if share > 0:
                s_max = float(self.params.struct_share_scale_max)
                tau_n = tau_ref * min(s_max, 1.0 + math.log1p(share))
        elapsed = max(0.0, now - raw_lat)
        return now - (tau_ref / tau_n) * elapsed

    def _hazard_scale(self, node, queue: str) -> float:
        """会话回访风险的罚项调制，仅 private 队列，两种模式：

        - ``hazard_release``（分级释放）：φ = S(el)，即会话自身 gaps 的经验
          生存函数直接乘进罚项——会话刚活跃（el 小于最小间隔）→ φ=1 全额
          保护；elapsed 超过历史最大轮间隔 → φ=0 罚项归零（比硬性
          session_life 过期更早、更平滑地放走死链）。
        - ``hazard_kappa``（放大）：φ = 1 + κ·S(el)，单向放大。
        - 两者都关 / 无 gaps 样本 / 无会话 → φ=1（基线行为）。
        """
        release = bool(getattr(self.params, "hazard_release", False))
        kappa = float(getattr(self.params, "hazard_kappa", 0.0) or 0.0)
        if (not release and kappa <= 0.0) or self._registry is None or queue != "private":
            return 1.0
        sid = getattr(node, "session_id", None)
        if not sid:
            return 1.0
        st = self._registry.get(sid)
        if st is None:
            return 1.0
        gaps = getattr(st, "gaps", None) or []
        if not gaps:
            return 1.0
        el = self._now() - float(getattr(st, "last_active", 0.0))
        if release and bool(getattr(self.params, "hazard_release_ever", False)):
            # 视界 = 历史最大轮间隔：闲置未超过它就全额保护（不释放）。
            if el <= float(getattr(st, "gap_max", 0.0)):
                return 1.0
        surv = sum(1 for g in gaps if g >= el) / len(gaps)
        if release:
            floor = float(getattr(self.params, "hazard_release_floor", 0.0) or 0.0)
            if bool(getattr(self.params, "hazard_release_trust", False)):
                # 置信缩放：gaps 样本不足时 floor 抬向 1（不轻信释放），
                # 样本接近 GAP_WINDOW 时过渡到配置的 floor。
                window = float(getattr(self._registry, "GAP_WINDOW", 8) or 8)
                conf = min(1.0, len(gaps) / max(1.0, window))
                floor = 1.0 - (1.0 - floor) * conf
            return max(floor, surv)
        return 1.0 + kappa * surv

    def pick(self, leaves, registry=None) -> Optional["TreeNode"]:
        """全树叶子按时间尺度近期性 + 尾延迟后悔放大链形定价取最便宜；空池弃权。"""
        if registry is not None:
            self._registry = registry
        pool = [node for node in (leaves or ())]
        if not pool:
            return None
        self.picks += 1
        weight = self.params.weight
        scales = self.queue_scales()
        floor_by_queue = getattr(self.params, "floor_by_queue", None) or {}
        default_floor = self.params.floor_tokens
        now = self._now()

        def price(node):
            q = self._tag_of(node).queue_name
            scale = scales.get(q, 1.0)
            floor_q = floor_by_queue.get(q, default_floor)
            eff_lat = self._effective_lat(node, q, now)
            return chain_leaf_key(
                node,
                floor_tokens=floor_q,
                weight=weight,
                tail_first=True,
                registry=self._registry,
                min_gaps=self.params.min_gaps,
                expired_of=self._expired_of,
                weight_scale=scale * self._hazard_scale(node, q),
                queue=q,
                share_of=self._share_of,
                share_min=self._share_min,
                cap_floor_by_session_L=getattr(
                    self.params, "cap_floor_by_session_L", False
                ),
                effective_lat=eff_lat,
            )

        return min(pool, key=price)

    def stats(self) -> Dict[str, float]:
        return {"picks": self.picks}

    def reset(self) -> None:
        self.picks = 0

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"<{type(self).__name__} name={self.name}>"
