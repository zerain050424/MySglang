"""两阶段淘汰裁决：Stage 0 one-shot 分带 -> Stage 1 全树链形定价。

VD 跨队列仲裁（queue_order / queue_victim / 弃权门）已整体删除：
默认配置下 ``priced_fallback`` 恒装配且只在空池弃权，旧 VD 分支不可达；
裁决语义收敛为 Design.md 定义的两阶段流水线。
"""

from __future__ import annotations


def pick_victim(*, strategy, leaves):
    """Stage 0 (one_shot) -> Stage 1 (priced_fallback.pick) -> min(id) 兜底。

    Args:
        strategy: HeterCacheStrategy，提供 one-shot 判据与全树定价器。
        leaves: 当前可驱逐叶子节点集合。

    Returns:
        (victim, source)，其中 source 属于
        {"one_shot", "priced:<queue>", "fallback"}。无候选时返回 (None, None)。
    """
    one_shot = [n for n in leaves if strategy.is_one_shot(n)]
    if one_shot:
        return min(one_shot, key=strategy.one_shot_key), "one_shot"
    if not leaves:
        return None, None

    priced = getattr(strategy, "priced_fallback", None)
    if priced is not None:
        victim = priced.pick(leaves, getattr(strategy, "session_registry", None))
        if victim is not None:
            queue = strategy.node_tag(victim).queue_name
            return victim, f"priced:{queue}"
    return min(leaves, key=lambda n: n.id), "fallback"
