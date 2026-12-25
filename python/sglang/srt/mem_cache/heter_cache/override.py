from __future__ import annotations

import time
from typing import TYPE_CHECKING, Optional, Tuple

from sglang.srt.mem_cache.heter_cache.utils import (
    HeterCacheNodeTag,
    node_num_tokens,
)

if TYPE_CHECKING:  # pragma: no cover
    from sglang.srt.mem_cache.radix_cache import TreeNode


def _node_len(node) -> int:
    key = getattr(node, "key", None)
    if key is not None and hasattr(key, "__len__"):
        return len(key)
    return node_num_tokens(node)


def _chain_tokens(node) -> Tuple[int, int]:
    """返回 (remain, leaf_len)：remain = root→parent 链上 token 数（D_n），
    leaf_len = 叶自身长度（L_n）。

    叶子被驱逐后若被再次命中，需要重算的就是这 leaf_len 个 token（父链仍在，
    只是从 D_n + L_n/2 深度处重新做 attn 交叉），这是代价因子的物理来源。
    """
    leaf_len = _node_len(node)
    remain = 0
    cursor = getattr(node, "parent", None)
    while cursor is not None and getattr(cursor, "parent", None) is not None:
        remain += _node_len(cursor)
        cursor = cursor.parent
    return remain, leaf_len


class PricedFallback:
    """Stage 1 全树淘汰定价器：预期单位时空重算收益密度（recost-density）。

    Score(n, t) = λ(n, t) × (1 + (D_n + L_n/2) / L_cross)^γ，每次驱逐 Score
    最小的叶子。λ 的物理含义是「节点未来单位时间的预期命中次数（s^-1）」，
    代价因子是「单位 token 的二次 prefill 重算代价」（深度越深越贵），两者
    相乘即每保留 1 token 的预期重算节省。空间项 L_n 在 C(n)/M(n) 约分中
    精确消去，无需任何人工 floor/weight。

    λ(n, t) 用同一量纲统一三个来源：

    - private（有 gaps 历史）：λ = S(el) / (E[T−el | T>el] + ε)。S(el) 是
      会话自身轮间隔的经验生存函数，分母是严格条件期望剩余等待；el 超过
      全部历史间隔（会话大概率终结）时回退平均轮间隔。临近回访的慢会话
      λ 自动飙升，无需任何补丁。
    - struct（跨会话模板）：λ = reuse_cross / (now − first_hit_t + ε)，
      累计命中密度；从未被跨会话命中的退 cold。
    - cold（无任何历史）：λ = p0 / (el + ε)，无记忆先验；此时 Score 排序
      退化为深度加权的 LRU。
    """

    name = "priced_fallback"

    def __init__(
        self,
        params,
        tag_of=None,
        *,
        registry=None,
        first_hit_of=None,
    ) -> None:
        self.params = params          # RegretGateParams（p0/eps_s/l_cross_tokens/gamma）
        self._tag_of = tag_of or (
            lambda node: HeterCacheNodeTag.coerce(getattr(node, "queue_tag", None))
        )
        self._registry = registry     # SessionRegistry（λ_priv 的 gaps 来源）
        self._first_hit_of = first_hit_of  # NodeShareLedger.first_hit_of（λ_struct）
        self._now = time.monotonic
        # ---- 观测 ----
        self.picks = 0

    def use_clock(self, now) -> None:
        self._now = now

    def bind_registry(self, registry) -> None:
        self._registry = registry

    # ------------------------------------------------------------ λ 估计
    def _lambda_cold(self, node, now: float) -> float:
        """无历史节点：无记忆先验 p0/(cold_gap_s + el + ε)，el = 节点闲置时长。

        分母带 cold_gap_s 底座：回访概率 p0 摊在典型轮间隔尺度上，而不是
        p0/(el+ε) 在 el≈0 时给出的 p0/s 量纲——后者会把刚写入的无历史内容
        抬到 lambda_priv 的几十倍，压垮 lambda_priv 保护中的深会话。
        """
        el = max(0.0, now - float(getattr(node, "last_access_time", now)))
        return self.params.p0 / (
            self.params.cold_gap_s + el + self.params.eps_s
        )

    def _lambda_private(self, node, now: float) -> float:
        """private：λ = S(el) / (E[T−el | T>el] + ε)。

        el 取会话闲置时长（node 的会话在 touch 时会刷新 last_active，与节点
        闲置时长同拍）。会话无记录 / 无 gaps 样本时退 cold。
        """
        if not getattr(self.params, "use_survival_priv", True):
            return self._lambda_cold(node, now)
        registry = self._registry
        state = (
            registry.get(getattr(node, "session_id", None))
            if registry is not None
            else None
        )
        gaps = getattr(state, "gaps", None) if state is not None else None
        if not gaps:
            return self._lambda_cold(node, now)
        el = max(0.0, now - float(getattr(state, "last_active", now)))
        survivors = [g for g in gaps if g > el]
        s_el = len(survivors) / len(gaps)
        if survivors:
            # 严格条件期望：E[T - el | T > el]
            wait = sum(g - el for g in survivors) / len(survivors)
        else:
            # el 已超过全部历史间隔：会话大概率终结，回退平均轮间隔兜底，
            # 让 λ 只由 S(el)→0 主导（死会话自然沉底）。
            wait = sum(gaps) / len(gaps)
        wait = max(0.0, wait)
        lam = s_el / (wait + self.params.eps_s)
        # 判死 ≠ 处决：S(el)=0（el 越过全部历史间隔）时 λ 归零等于「优先
        # 立即处决」——均匀轮间隔的会话在 el 越过 gap 瞬间被整批清除，
        # 而回访恰在边界之后到达（gx2 均匀 gap 下 Turn8+ -16.8pp 的机制）。
        # 判死语义应是「退到 cold 档」：比 cold 略受歧视（cost 因子仍在），
        # 但不再零成本处决。
        floor_s = (
            self.params.cold_gap_s
            if self.params.lam_floor_s is None
            else self.params.lam_floor_s
        )
        lam_floor = self.params.p0 / (floor_s + el + self.params.eps_s)
        return max(lam, lam_floor)

    def _lambda_struct(self, node, now: float) -> float:
        """struct：λ = reuse_cross / (now − first_hit_t + ε)。

        从未被跨会话命中（reuse_cross=0 / 账本无记录）退 cold：Stage 0 已把
        无复用瞬态清掉，能到这里的 struct 新节点按无记忆先验对待。
        """
        first_t = self._first_hit_of(node) if self._first_hit_of is not None else None
        cross = int(getattr(node, "reuse_cross", 0) or 0)
        if first_t is None or cross <= 0:
            return self._lambda_cold(node, now)
        return cross / (max(0.0, now - float(first_t)) + self.params.eps_s)

    def _lambda(self, node, now: float) -> float:
        queue = self._tag_of(node).queue_name
        if queue == "struct":
            return self._lambda_struct(node, now)
        # private 与 trans（漏过 Stage 0 的已复用瞬态）都走会话回访估计；
        # trans 会话多无 gaps 历史，自然落 cold。
        return self._lambda_private(node, now)

    # ------------------------------------------------------------ 定价
    def score_key(self, node, now: Optional[float] = None) -> Tuple[float, float, int]:
        """定价键 (Score, -remain, id)，min 即淘汰。

        Score = λ(n,t) × (1 + (D_n + L_n/2)/L_cross)^γ；Score 同分时尾优先
        （remain 小的先走，防碎链），再按 id 稳定排序。
        """
        now = self._now() if now is None else float(now)
        if not getattr(self.params, "use_priced_fallback", True):
            return (
                float(getattr(node, "last_access_time", 0.0)),
                0.0,
                int(getattr(node, "id", 0)),
            )
        remain, leaf_len = _chain_tokens(node)
        lam = self._lambda(node, now)
        cost_factor = 1.0 + (remain + leaf_len / 2.0) / float(
            self.params.l_cross_tokens
        )
        score = lam * (cost_factor ** float(self.params.gamma))
        return (score, -float(remain), int(getattr(node, "id", 0)))

    def pick(self, leaves, registry=None) -> Optional["TreeNode"]:
        """全树叶子按预期重算收益密度定价，驱逐 Score 最小的叶子节点。"""
        if registry is not None:
            self._registry = registry
        pool = [node for node in (leaves or ())]
        if not pool:
            return None
        self.picks += 1
        return min(pool, key=self.score_key)

    def stats(self) -> dict:
        return {"picks": self.picks}

    def reset(self) -> None:
        self.picks = 0

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"<{type(self).__name__} name={self.name}>"
