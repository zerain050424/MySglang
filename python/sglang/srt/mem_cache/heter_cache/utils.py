"""HeterCache 的共享数据模型：任务/会话分类、参数组、会话账本。

三个消费者都依赖这里，所以口径必须单点定义，避免"策略算一套、指标算一套"：

* ``evict_policy``：两阶段裁决与 one-shot 判定；
* ``override``：Stage 1 链形定价的作用域、共享数阈值、会话类型；
* ``selector`` / profile：队列标签与占用口径。

命名约定：``HeterCacheNodeTag`` 是**节点级**标签（KV 片段出生时盖章），
``SessionType`` 是**会话级**分类（由分类器推得）。两者经常不一致，判定归属时
必须明确用哪一个（见 ``is_one_shot``）。

进程级状态只有一处：``SessionRegistry.global_instance()``。它被所有 radix cache
实例共享，因此 ``clear()`` 是全局语义（这正是 ``/flush_cache`` 需要的）。
"""

import zlib
import dataclasses
import enum
import logging
import os
import time
from typing import Callable, Dict, List, Optional

class SessionType(str, enum.Enum):
    """会话级分类：只剩「还没证明过自己会被重读」与「同会话复用已兑现」两态。

    会话出生在 TRANS；首次同会话复用（缓存内命中或 Ghost 命中）时由
    ``SessionRegistry.promote_private`` 晋升为 PRIVATE，此后 Turn 2+ 的新追加
    尾块直通 Stage 1。跨会话复用不晋升会话，只改写被命中节点的标签。
    """

    TRANS = "trans"
    PRIVATE = "private"


class HeterCacheNodeTag(str, enum.Enum):
    """节点级标签：KV 片段出生时由会话分类盖章，之后只被少数规则改写。

    与 ``SessionType`` 是两个维度：本枚举回答“这段 KV 是谁创建的”，
    ``SessionType`` 回答“这个会话现在是什么”。两者会不同步，升级规则见
    ``RadixCache._record_node_hit``。评分模型、队列分池、profile 列名都只读本枚举。

    值（``qtrans`` 等）随节点标签快照落盘（JSONL 的 ``tag`` 字段），改值等于改
    数据格式，故保持原样。
    """

    QTRANS = "qtrans"
    QSTRUCT = "qstruct"
    QPRIVATE = "qprivate"

    @classmethod
    def coerce(cls, tag) -> "HeterCacheNodeTag":
        """把节点上的原始值收敛成枚举；缺失/未知按 private 处理。

        回落到 QPRIVATE 而不是 QTRANS：QTRANS 会被排进 one-shot 带直接清掉，
        未知节点按 Stage 1 定价最多是多留一段时间。
        """
        if isinstance(tag, cls):
            return tag
        try:
            return cls(tag)
        except (ValueError, TypeError):
            return cls.QPRIVATE

    @property
    def queue_name(self) -> str:
        """归属队列名（``VALUE_QUEUES`` 的键、profile 的列名）。

        把枚举投影成字符串只是为了对接 CLI 配置（`caps` / `reservations` 的键
        必须是字符串）与日志列名；判定一律用枚举本身。
        """
        return _QUEUE_NAME[self]

    @classmethod
    def from_queue(cls, name) -> "HeterCacheNodeTag | None":
        """队列名反查枚举；没有对应关系时返回 None。

        反向表包含全部三项（含 ``QTRANS`` ↔ ``trans``），因此与旧的"队列名
        等于字符串"判定逐字等价。仲裁层只会传入 ``VALUE_QUEUES`` 里的三个
        名字，其余名字走 None 分支。
        """
        return _QUEUE_TO_TAG.get(name)


def session_bloom_bits(session_id) -> int:
    """把session_id哈希成 64 bit 布隆位图,用于共享数去重."""
    # 1. 序列化
    text = f"sid:{session_id}"
    
    # 2. 基础哈希 (CRC32 结果为无符号32位整数)
    h = zlib.crc32(text.encode("utf-8", "replace"))
    
    # 3. 增强雪崩扩散 (Knuth乘法散列 + 双向异或位移)
    # 解决CRC32线性特征以及低位混合不充分的问题
    h = (h ^ (h >> 16)) * 0x85EBCA6B & 0xFFFFFFFF
    h = (h ^ (h >> 13)) * 0xC2B2AE35 & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFFFF

    # 4. 提取4个[0, 63]的索引
    # 分散利用32位的不同区间，避免只用低 24 位
    bits = 0
    bits |= 1 << (h & 63)              # bits 0~5
    bits |= 1 << ((h >> 8) & 63)       # bits 8~13
    bits |= 1 << ((h >> 16) & 63)      # bits 16~21
    bits |= 1 << ((h >> 24) | ((h & 0x3) << 4))  # 组合高位与剩余位，打乱相关性
    
    return bits


# 共享会话数的饱和上界：8 bit，够用且能原样塞进诊断快照。
SESSION_SHARE_MAX = 255


def session_type_to_node_tag(session_type: SessionType) -> HeterCacheNodeTag:
    """把会话分类结果映射成“新写入 KV 该归哪个队列”的标签。

    只在节点出生时使用：TRANS 会话的新节点进 Stage 0（QTRANS），已晋升
    PRIVATE 会话的 Turn 2+ 新尾块直通 Stage 1（QPRIVATE）。QSTRUCT 不出现在
    出生标签里——跨会话共享只能由复用事实（缓存内命中 / Ghost 命中）追认。
    """
    return {
        SessionType.TRANS: HeterCacheNodeTag.QTRANS,
        SessionType.PRIVATE: HeterCacheNodeTag.QPRIVATE,
    }[session_type]


# ---------------------------------------------------------------------------
# HeterCache 的可调参数组
#
# 用 dataclass 而非裸 kwargs：让 eviction_policy_config 有层级、可校验、可整体
# 传递。配置只接受分组形式
# {"reuse":{...},"share":{...},"value":{...}}，
# 拼错的键会在构造处报错——实验配置静默失效比启动失败更难查。
#
#   ShareParams        : 共享会话数阈值与 Stage 0 老化/豁免参数
#   RegretGateParams   : 滑窗后悔率追踪 + Stage 1 链形定价
# ---------------------------------------------------------------------------


def _coerce_params(cls, value, *, name: str):
    """把 None / dict / 参数组实例统一成实例。

    Args:
        cls: 参数组类。
        value: None（取默认值）、dict（按关键字展开）或已有实例。
        name: 错误消息里的配置分组名（如 ``"value"``）。

    Returns:
        参数组实例。

    Raises:
        ValueError: dict 里出现未知键；消息会列出该组已知键名。
        TypeError: 传入既不是 None/dict 也不是该组的实例。
    """
    if value is None:
        return cls()
    if isinstance(value, cls):
        return value
    if isinstance(value, dict):
        try:
            return cls(**value)
        except TypeError as exc:
            known = ", ".join(f.name for f in dataclasses.fields(cls))
            raise ValueError(
                f"Invalid {name} parameters {sorted(value)}: {exc}. Known keys: {known}."
            ) from None
    raise TypeError(
        f"{name} must be {cls.__name__}, dict or None, got {type(value).__name__}."
    )


# 跨会话模板的共享会话数阈值。
DEFAULT_SHARE_MIN = 2

# 按生效标签的老化阈值（秒）：0 表示不按固定墙钟 TTL 老化。
# 默认 ageing_mode="session_life" 下只有 struct 走固定 TTL（需先达到共享阈值），
# trans/private 交由会话寿命判定。
DEFAULT_AGEING_TTL_S = {
    "trans": 0.0,
    "struct": 3600.0,
    "private": 1800.0,
}


@dataclasses.dataclass
class ShareParams:
    """共享会话数阈值、Stage 0 老化参数与 Ghost Queue 容量比。"""

    share_min: int = DEFAULT_SHARE_MIN
    ageing_ttl_s: Dict[str, float] = dataclasses.field(
        default_factory=lambda: dict(DEFAULT_AGEING_TTL_S)
    )
    # 老化判据：默认 "session_life"（仅终结后的私有残链进 Stage 0，
    # 保守参数 k=4.0, min_s=180s, min_gaps=3 防误杀长间隔活跃会话）。
    ageing_mode: str = "session_life"
    session_ttl_k: float = 4.0
    session_ttl_min_s: float = 180.0
    session_ttl_max_s: float = 1800.0
    session_ttl_min_gaps: int = 3
    # Ghost Queue 容量 = ghost_ratio × 缓存 token 容量。
    ghost_ratio: float = 1.0
    # 跨会话 Ghost 命中是否回填共享证据（两次 share_on_hit 使 share_of>=2）。
    # False 时弱证据晋升只改标签与 reuse_cross，不给共享锚保护。
    ghost_promo_backfill: bool = True

    def __post_init__(self):
        if self.share_min < 2:
            raise ValueError(
                "share.share_min must be >= 2 (>1 个外部会话才算共享), "
                f"got {self.share_min}"
            )
        unknown = set(self.ageing_ttl_s) - set(QUEUE_NAMES)
        if unknown:
            raise ValueError(
                f"share.ageing_ttl_s has unknown queues {sorted(unknown)}; "
                f"expected a subset of {list(QUEUE_NAMES)}."
            )
        if self.ageing_mode not in ("queue_ttl", "session_life"):
            raise ValueError(
                "share.ageing_mode must be 'queue_ttl' or 'session_life', "
                f"got {self.ageing_mode!r}"
            )
        if self.session_ttl_k <= 0:
            raise ValueError(f"share.session_ttl_k must be > 0, got {self.session_ttl_k}")
        if self.session_ttl_min_s > self.session_ttl_max_s:
            raise ValueError(
                "share.session_ttl_min_s must be <= session_ttl_max_s, "
                f"got {self.session_ttl_min_s} > {self.session_ttl_max_s}"
            )
        if self.session_ttl_min_gaps < 1:
            raise ValueError(
                f"share.session_ttl_min_gaps must be >= 1, got {self.session_ttl_min_gaps}"
            )
        if self.ghost_ratio < 0.0:
            raise ValueError(
                f"share.ghost_ratio must be >= 0.0, got {self.ghost_ratio}"
            )
        merged = {**DEFAULT_AGEING_TTL_S, **self.ageing_ttl_s}
        for queue, ttl in merged.items():
            if ttl < 0:
                raise ValueError(
                    f"share.ageing_ttl_s[{queue!r}] must be >= 0, got {ttl}"
                )
        self.ageing_ttl_s = merged

    @classmethod
    def from_any(cls, value=None) -> "ShareParams":
        return _coerce_params(cls, value, name="share")

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class RegretGateParams:
    """滑窗尾重算后悔率追踪 + Stage 1 链形定价参数。

    弃权裁决（k / r_min / early_priced）已随 VD 仲裁整体删除；本参数组只保留
    数据面（滑窗后悔率 R_q）与定价面（PricedFallback）旋钮：

        R_q = 窗口 W 内 join 回队列 q 的淘汰内容 token ÷ 同窗从 q 削掉的 token

    削了没人回来读（冷尾巴）→ R≈0；削了锚（会话回来 miss）→ R 飙升 →
    Stage 1 按 S_q = clip(1 + beta * R_q, 1.0, scale_max) 单向放大该队锚罚。

    Attributes:
        enabled: 是否装配 RegretGate；关闭时 R_q 恒 None，S_q 恒 1。
        window_s: 滑窗 W（秒），所有队列共用，不按队拆。
        min_evicted: 采样下限：窗口内削掉量不足的队列 R_q 返回 None。
        retain_s: stamp 保留时长（秒），须覆盖最大的会话轮间隔，
            否则 join 不上、R 被低估。与 regret_ledger.DEFAULT_RETAIN_S 同值。
        max_stamps: stamp 容量上限（FIFO），内存护栏。
        context: content_key 的上下文 token 数，与 regret_ledger.CONTEXT_TOKENS
            同值——观测账本在场时以账本的为准（键同源才有 join），仅当账本缺席
            而本门单独启用时使用本值。
        floor_tokens / weight / beta: 定价参数；β=0 退化为纯形状定价，
            β>0 把实测后悔密度乘进锚罚（历史亏得多的队列锚罚更重）。
    """

    enabled: bool = True
    window_s: float = 120.0
    min_evicted: int = 4096
    retain_s: float = 900.0
    max_stamps: int = 200_000
    context: int = 16
    floor_tokens: int = 8192
    floor_by_queue: Dict[str, int] = dataclasses.field(
        default_factory=lambda: {"struct": 0, "private": 8192}
    )
    weight: float = 0.02
    beta: float = 1.0
    scale_max: float = 4.0
    tail_recompute_min: int = 2048
    time_scale_align: bool = True
    # Stage 1 连续时间尺度：QPRIVATE 按会话实测轮间隔中位数 clip 到
    # [tau_private_min_s, tau_private_max_s]；QSTRUCT 按共享度对数加成
    # tau_ref * min(struct_share_scale_max, 1 + ln(1 + share))。
    tau_ref_s: float = 120.0
    tau_private_min_s: float = 7.5
    tau_private_max_s: float = 360.0
    min_gaps: int = 1
    struct_share_scale_max: float = 4.0
    # private 锚深 floor 按会话最近 prompt 长度 L 封顶（锚不超整链）：
    # 打开后长会话链的锚深与链长对齐，防止长链因浅锚被定价淘汰造成整链重算。
    cap_floor_by_session_L: bool = False
    # 会话回访风险罚项放大：φ = 1 + hazard_kappa · P̂(还会回来)，仅 private 队列。
    # P̂ 用会话自身 gaps 的经验生存函数（elapsed 超过历史最大轮间隔 → 0）。
    # 单向放大（φ >= 1），κ=0 时完全关闭。
    hazard_kappa: float = 0.0
    # 分级释放：φ = max(hazard_release_floor, S(el)) 直接乘进罚项，会话超过其
    # 历史轮间隔分布后保护平滑衰减到 floor（0=全释放）；比硬性 session_life
    # 过期更早放走死链。仅 private 队列。
    hazard_release: bool = False
    hazard_release_floor: float = 0.0
    # 置信缩放：floor 随 gaps 样本量从 1 线性过渡到 hazard_release_floor
    # （样本不足时不轻信生存估计，保留更多保护）。默认关 = 固定 floor。
    hazard_release_trust: bool = False
    # 释放视界用「历史最大轮间隔」而非滑窗：会话闲置未超过其一生最长间隔时
    # 不释放（突发到达的会话 burst 间大间隔被永久记住，不再被滑窗挤出）。
    hazard_release_ever: bool = False

    def __post_init__(self):
        if self.window_s <= 0:
            raise ValueError(f"regret_gate.window_s must be > 0, got {self.window_s}")
        if self.min_evicted < 0:
            raise ValueError(
                f"regret_gate.min_evicted must be >= 0, got {self.min_evicted}"
            )
        if self.retain_s < self.window_s:
            raise ValueError(
                f"regret_gate.retain_s ({self.retain_s}) must be >= window_s "
                f"({self.window_s}): stamp 活得比窗口短会让 join 迟到丢失"
            )
        if self.max_stamps < 1:
            raise ValueError(f"regret_gate.max_stamps must be >= 1, got {self.max_stamps}")
        if self.context < 1:
            raise ValueError(f"regret_gate.context must be >= 1, got {self.context}")
        if self.floor_tokens < 0:
            raise ValueError(
                f"regret_gate.floor_tokens must be >= 0, got {self.floor_tokens}"
            )
        if self.weight < 0:
            raise ValueError(f"regret_gate.weight must be >= 0, got {self.weight}")
        if self.beta < 0:
            raise ValueError(f"regret_gate.beta must be >= 0, got {self.beta}")
        if self.scale_max < 1.0:
            raise ValueError(
                f"regret_gate.scale_max must be >= 1.0, got {self.scale_max}"
            )
        if self.tail_recompute_min < 0:
            raise ValueError(
                f"regret_gate.tail_recompute_min must be >= 0, got {self.tail_recompute_min}"
            )
        if self.tau_ref_s <= 0:
            raise ValueError(f"regret_gate.tau_ref_s must be > 0, got {self.tau_ref_s}")
        if not (0 < self.tau_private_min_s <= self.tau_private_max_s):
            raise ValueError(
                "regret_gate.tau_private_min_s must be in (0, tau_private_max_s], "
                f"got {self.tau_private_min_s} > {self.tau_private_max_s}"
            )
        if self.min_gaps < 1:
            raise ValueError(
                f"regret_gate.min_gaps must be >= 1, got {self.min_gaps}"
            )
        if self.struct_share_scale_max < 1.0:
            raise ValueError(
                f"regret_gate.struct_share_scale_max must be >= 1.0, got {self.struct_share_scale_max}"
            )
        if self.hazard_kappa < 0.0:
            raise ValueError(
                f"regret_gate.hazard_kappa must be >= 0.0, got {self.hazard_kappa}"
            )
        if not (0.0 <= self.hazard_release_floor <= 1.0):
            raise ValueError(
                f"regret_gate.hazard_release_floor must be in [0.0, 1.0], "
                f"got {self.hazard_release_floor}"
            )
        merged_floors = {"struct": 0, "private": 8192}
        if self.floor_by_queue:
            for q, fl in self.floor_by_queue.items():
                if fl < 0:
                    raise ValueError(f"regret_gate.floor_by_queue[{q!r}] must be >= 0, got {fl}")
                merged_floors[q] = int(fl)
        self.floor_by_queue = merged_floors

    @classmethod
    def from_any(cls, value=None) -> "RegretGateParams":
        return _coerce_params(cls, value, name="regret_gate")

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


# 参与跨队列仲裁的队列。`trans` 不在此列：它整行都是 one-shot，
# 在 Stage 0 就被清掉，永远不会计入 VD 账本。
VALUE_QUEUES = ("struct", "private")


def median(values: List[float]) -> float:
    """计算非空数值序列的中位数。"""
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


# 节点标签到队列名映射
_QUEUE_NAME = {
    HeterCacheNodeTag.QTRANS: "trans",
    HeterCacheNodeTag.QSTRUCT: "struct",
    HeterCacheNodeTag.QPRIVATE: "private",
}
_QUEUE_TO_TAG = {name: tag for tag, name in _QUEUE_NAME.items()}


# profile 的三列，顺序即打印顺序。
# trans 不参与跨队列仲裁：它整行都是 one-shot，在 Stage 0 就被清掉。
QUEUE_NAMES = ("trans", "struct", "private")



def node_num_tokens(node) -> int:
    """节点的片段长度（radix 片段的 token 数），非驻留节点返回 0。"""
    return len(node.value) if node.value is not None else 0




@dataclasses.dataclass
class SessionState:
    """单条会话的 KV 记账 + 复用证据。
    * KV记录：L（最近一次 prompt 长度）与d（当前缺口）。d只在
      两处变化——会话自己的请求写入时归零、其节点被删时累加
      两者只用于观测（summary 的d_sum/d_p50/d_max 与告警），不参与选点。
    * 复用证据：gaps（实测轮间隔滑窗）与 session_type（TRANS/PRIVATE），
      由 touch（请求流）与 promote_private（同会话复用命中）共同维护。

    Attributes:
        L: 最近一次请求的 prompt 长度（token）。
        d: 当前 KV 缺口。
        node_count: 仍驻留的节点数。
        last_rid: 用于 chunked prefill 去重——同一 rid 重入不算新的一轮。
    """

    session_id: str
    L: int = 0                  # 最近一次请求的 prompt 长度
    d: int = 0                  # 当前缺口（token）
    node_count: int = 0         # 仍驻留的节点数
    last_active: float = 0.0    # monotonic
    last_rid: str = ""          # 用于 chunked prefill 去重
    gaps: List[float] = dataclasses.field(default_factory=list)
    gap_max: float = 0.0        # 历史最大轮间隔（滑窗外的不遗忘，供释放视界用）
    attached: int = 0           # 累计挂到该会话名下的 token 数（调试用）
    charged: int = 0            # 累计被删的 token 数（调试用）
    session_type: SessionType = SessionType.TRANS


logger = logging.getLogger(__name__)


class SessionProbe:
    """会话账本的诊断探针：生产态是基类，什么都不做。

    诊断（单会话追踪、缺口越界告警、sweep 耗时采样）全部收在子类里，账本只在
    关键点回调查询。这样 ``charge`` / ``sweep`` 保持纯算法，排查代码不侵入热路径。

    默认不挂探针（账本里是 ``None``）而不是挂一个空对象：少一次方法调用。
    基类只作为注入点与类型边界存在。
    """

    __slots__ = ()

    # 是否需要 sweep 计时。基类不测，账本据此跳过两次 perf_counter。
    wants_sweep_timing = False

    def on_charge(self, node, state: "SessionState", num_tokens: int) -> None:
        """节点被逐出、缺口累加之后、截断之前回调。"""

    def on_sweep(self, elapsed_s: float, scanned: int, dead: int) -> None:
        """一次 sweep 结束后回调。"""

    def sweep_profile(self) -> Dict[str, float]:
        """sweep 耗时统计；不采样的探针返回全零。"""
        return {
            "calls": 0,
            "avg_us": 0.0,
            "max_us": 0.0,
            "last_scan": 0,
            "last_dead": 0,
        }


class DebugSessionProbe(SessionProbe):
    """排查用探针：单会话追踪 + 缺口越界告警 + sweep 耗时采样。

    三项各自独立开关，全关时不建实例（见 ``_probe_from_env``）。

    Attributes:
        trace_sid: 只盯一条会话，逐次打印逐出细节。
        enable_break_log: 缺口远超链长时告警（通常意味着节点 session_id 归属串标）。
        enable_sweep_timing: 记录 sweep 耗时与扫描规模。
    """

    __slots__ = (
        "trace_sid",
        "enable_break_log",
        "wants_sweep_timing",
        "_calls",
        "_us_total",
        "_us_max",
        "_scan",
        "_dead",
    )

    SWEEP_REPORT_EVERY = 64    # 每 N 次 sweep 打一行汇总，太小刷屏、太大漏尖峰
    SWEEP_WARN_US = 2000.0     # 单次 sweep 超过 2ms 就告警
    BREAK_SLACK_TOKENS = 32    # 缺口超出链长多少才值得告警

    def __init__(
        self,
        trace_sid: str = "",
        enable_break_log: bool = False,
        enable_sweep_timing: bool = False,
    ):
        self.trace_sid = trace_sid
        self.enable_break_log = enable_break_log
        self.wants_sweep_timing = enable_sweep_timing
        self._calls = 0
        self._us_total = 0.0
        self._us_max = 0.0
        self._scan = 0
        self._dead = 0

    def on_charge(self, node, state: "SessionState", num_tokens: int) -> None:
        """打印单会话逐出细节与缺口越界告警。"""
        session_id = state.session_id
        if self.trace_sid and session_id == self.trace_sid:
            logger.warning(
                "[session trace charge] nid=%s abs_start=%s key=%d val=%d d=%d L=%d",
                getattr(node, "id", -1),
                getattr(node, "abs_start", None),
                len(getattr(node, "key", []) or []),
                num_tokens,
                state.d,
                state.L,
            )
        if (
            self.enable_break_log
            and state.L
            and state.d > state.L + self.BREAK_SLACK_TOKENS
        ):
            logger.warning(
                "[session d break] sid=%s d=%d L=%d +%d abs_start=%s "
                "attached=%d charged=%d live=%d node_count=%d",
                session_id,
                state.d,
                state.L,
                num_tokens,
                getattr(node, "abs_start", None),
                state.attached,
                state.charged,
                state.attached - state.charged,
                state.node_count,
            )

    def on_sweep(self, elapsed_s: float, scanned: int, dead: int) -> None:
        """累加一次 sweep 样本，按周期或超阈打印。

        同时记录耗时与扫描规模：单看耗时分不清“表小但慢”还是“表大但正常”，
        二者的优化手段完全不同。两者相除就是单会话成本，能直接外推到更大规模。
        """
        us = elapsed_s * 1e6
        self._calls += 1
        self._us_total += us
        self._scan = scanned
        self._dead = dead
        if us > self._us_max:
            self._us_max = us
            # 尖峰立即报，不等周期，否则会被均值抹平。
            if us > self.SWEEP_WARN_US:
                logger.warning(
                    "[Session sweep] SLOW %.1fus (scan=%d, dead=%d) 阈%.0fus",
                    us,
                    scanned,
                    dead,
                    self.SWEEP_WARN_US,
                )
        if self._calls % self.SWEEP_REPORT_EVERY == 0:
            per_session = us / scanned if scanned else 0.0
            logger.info(
                "[Session sweep] n=%d last=%.1fus avg=%.1fus max=%.1fus "
                "scan=%d dead=%d per_session=%.3fus",
                self._calls,
                us,
                self._us_total / self._calls,
                self._us_max,
                scanned,
                dead,
                per_session,
            )

    def sweep_profile(self) -> Dict[str, float]:
        """导出 sweep 耗时统计。"""
        calls = self._calls
        return {
            "calls": calls,
            "avg_us": self._us_total / calls if calls else 0.0,
            "max_us": self._us_max,
            "last_scan": self._scan,
            "last_dead": self._dead,
        }


def _probe_from_env() -> Optional[SessionProbe]:
    """按环境变量装配探针；三项都没开时返回 None（零开销）。

    * ``SGLANG_SESSION_TRACE_SID``：只追踪这一条会话的逐出细节；
    * ``SGLANG_SESSION_D_BREAK_LOG=1``：缺口远超链长时告警；
    * ``SGLANG_SESSION_SWEEP_PROFILE=1``：记录 sweep 耗时。
    """
    trace_sid = os.environ.get("SGLANG_SESSION_TRACE_SID", "")
    break_log = os.environ.get("SGLANG_SESSION_D_BREAK_LOG", "0") == "1"
    sweep_prof = os.environ.get("SGLANG_SESSION_SWEEP_PROFILE", "0") == "1"
    if not (trace_sid or break_log or sweep_prof):
        return None
    return DebugSessionProbe(
        trace_sid=trace_sid,
        enable_break_log=break_log,
        enable_sweep_timing=sweep_prof,
    )

class SessionRegistry:
    """会话KV缺口统计：维护 KV Cache 缺口（d/L 记录）与同会话复用晋升。

    职责边界：
    - promote_private：同会话复用（缓存内命中 / Ghost 命中）触发晋升 PRIVATE。
    - touch / charge / attach：维护 KV 节点增删及缺失（d/L）。

    设计约束：
    1. 进程级单例：多 cache 实例通过 global_instance() 共享同一份状态。
    2. 无锁安全：所有入口严格限定在调度主线程（match / insert / evict）执行，禁止跨线程并发。
    3. 鸭子类型：仅读取 node.session_id 与 node.value，与底层 Radix 树实现解耦。
    """

    _global: Optional["SessionRegistry"] = None

    @classmethod
    def global_instance(cls) -> "SessionRegistry":
        """获取进程单例，初次调用按默认参数惰性创建。"""
        inst = SessionRegistry._global
        if inst is None:
            inst = SessionRegistry()
            SessionRegistry._global = inst
        return inst

    @classmethod
    def reset_global(cls) -> Optional["SessionRegistry"]:
        """销毁单例并返回旧对象。用于单测隔离、重置参数或回放对比。"""
        old = SessionRegistry._global
        SessionRegistry._global = None
        return old

    GAP_WINDOW = 8          # 轮间间隔滑动窗口大小（采样最近 8 次）
    SWEEP_EVERY = 256       # 惰性回收周期：每 N 次 touch 触发一次 sweep

    def __init__(
        self,
        idle_ttl: float = 3600.0,
        empty_grace: float = 60.0,
        probe: Optional[SessionProbe] = None,
        now: Optional[Callable[[], float]] = None,
    ):
        """构造账本。

        Args:
            idle_ttl: 会话无请求的最大存活时间（秒）。
            empty_grace: 节点清空后保留分类证据的宽限期（秒）。
            probe: 诊断探针；``None`` 表示按环境变量装配，全关时不挂探针。
            now: 时间源；``None`` 表示 ``time.monotonic``。这个时钟必须与
                缓存层的 ``CacheInitParams.now`` 同源：``last_active`` 要拿去跟
                节点时间戳做差（one-shot 时间豁免），混源等于拿假 now 减真时间。
        """
        self._sessions: Dict[str, SessionState] = {}
        self.idle_ttl = idle_ttl          # 会话无请求的最大存活时间
        self.empty_grace = empty_grace    # 节点清空后保留分类证据的宽限期
        self._now = now if now is not None else time.monotonic
        self._touches = 0
        self._probe = _probe_from_env() if probe is None else probe
        # 绑定回调而不是每次都判断并调一个空对象：默认态只剩一次 None 判断。
        self._on_charge = self._probe.on_charge if self._probe is not None else None
        # 只有需要计时的探针才挂 on_sweep，这样“不测速”连两次 perf_counter 都省了。
        self._on_sweep = (
            self._probe.on_sweep
            if self._probe is not None and self._probe.wants_sweep_timing
            else None
        )

    # ---- 查询 ----
    def use_clock(self, now: Callable[[], float]) -> None:
        """接管时间源（默认墙钟下等价于无操作）。

        由 ``HeterCacheStrategy.use_clock`` 从缓存层推过来：会话账本里的
        ``last_active`` 与节点 ``last_access_time`` 必须由同一个时钟产生。
        """
        self._now = now

    def get(self, session_id: Optional[str]) -> Optional[SessionState]:
        return self._sessions.get(session_id) if session_id else None

    def __len__(self) -> int:
        return len(self._sessions)

    def _get_or_create(self, session_id: str) -> SessionState:
        st = self._sessions.get(session_id)
        if st is None:
            st = self._sessions[session_id] = SessionState(session_id=session_id)
        return st

    def promote_private(
        self,
        session_id: Optional[str],
        gap_s: Optional[float] = None,
        now: Optional[float] = None,
    ) -> Optional[SessionState]:
        """同会话复用（缓存内或 Ghost 命中）触发：晋升会话为 PRIVATE 并写入实测间隔。

        gap 只从 Ghost 路径传入（只有它知道被淘汰内容的最后访问时刻）；
        缓存内命中不传 gap——该请求的轮间隔由 touch 按请求流正常采样，
        避免同一轮重复记两次。
        """
        if not session_id:
            return None
        st = self._get_or_create(session_id)
        st.session_type = SessionType.PRIVATE
        if gap_s is not None and gap_s >= 0.0:
            st.gaps.append(float(gap_s))
            st.gap_max = max(st.gap_max, float(gap_s))
            if len(st.gaps) > self.GAP_WINDOW:
                del st.gaps[0]
        if now is not None:
            st.last_active = max(st.last_active, float(now))
        return st

    # ---- 缓存水位与缺口记账 ----
    def touch(
        self,
        session_id: Optional[str],
        rid: str = "",
        prompt_len: int = 0,
        now: Optional[float] = None,
    ) -> Optional[SessionState]:
        """新请求落盘时调用：重设有效链长 L，缺口 d 清零，重置活跃时钟。"""
        if not session_id:
            return None
        now = self._now() if now is None else now
        st = self._get_or_create(session_id)
        if rid != st.last_rid and st.last_active > 0.0:
            # 过滤 chunked prefill 重入，确保间隔反映真实轮次交互延时
            gap = now - st.last_active
            st.gaps.append(gap)
            st.gap_max = max(st.gap_max, gap)
            if len(st.gaps) > self.GAP_WINDOW:
                del st.gaps[0]
        st.last_rid = rid
        st.L = prompt_len
        st.d = 0
        st.last_active = now

        # 挂在调度热路径上做摊销清理，避免常驻后台回收线程
        self._touches += 1
        if self._touches % self.SWEEP_EVERY == 0:
            self.sweep(now)
        return st

    def attach(self, session_id: Optional[str], num_tokens: int = 0) -> None:
        """KV 树挂载新节点时累加存活计数，供淘汰及 sweep 存活判定使用。"""
        if not session_id:
            return
        st = self._get_or_create(session_id)
        st.node_count += 1
        st.attached += num_tokens

    def charge(self, node) -> None:
        """KV 节点逐出时调用：累加会话缺口 d，递减节点计数。"""
        session_id = getattr(node, "session_id", None)
        if not session_id:
            return
        value = getattr(node, "value", None)
        num_tokens = len(value) if value is not None else 0
        st = self._get_or_create(session_id)
        st.d += num_tokens
        st.charged += num_tokens
        if st.node_count > 0:
            st.node_count -= 1
        # 探针必须在截断之前回调：截断后 d <= L 恒成立，d > L + slack 分支将不可达
        on_charge = self._on_charge
        if on_charge is not None:
            on_charge(node, st, num_tokens)
        if st.L and st.d > st.L:
            st.d = st.L

    # ---- 状态回收 ----
    def clear(self) -> None:
        """全量清空账本。在 /flush_cache 或测试用例重置时调用，防止实验间脏数据污染。"""
        self._sessions.clear()

    def sweep(self, now: Optional[float] = None) -> int:
        """基于 TTL 与节点存活状态惰性回收僵尸会话。

        回收判定：
        1. 超过 idle_ttl 未活跃；
        2. 节点全被逐出且超过 empty_grace 宽限期。

        这是本模块唯一会全量遍历会话表的地方（O(会话数)），由 ``touch`` 按
        ``SWEEP_EVERY`` 计数触发。开关 ``SGLANG_SESSION_SWEEP_PROFILE=1`` 时
        记录本次耗时与扫描规模，供高负载下定夺要不要做增量回收。

        Args:
            now: 注入时钟，便于回放与测试。

        Returns:
            本次回收的会话数。
        """
        now = self._now() if now is None else now
        # 只有挂了计时探针才取时钟与规模，默认路径不付这个成本。
        on_sweep = self._on_sweep
        if on_sweep is not None:
            started = time.perf_counter()
            scanned = len(self._sessions)
        dead = [
            sid
            for sid, st in self._sessions.items()
            if now - st.last_active > self.idle_ttl
            or (st.node_count <= 0 and now - st.last_active > self.empty_grace)
        ]
        for sid in dead:
            del self._sessions[sid]
        if on_sweep is not None:
            on_sweep(time.perf_counter() - started, scanned, len(dead))
        return len(dead)

    def sweep_profile(self) -> Dict[str, float]:
        """导出 sweep 耗时统计，供压测脚本直接消费。

        样本持有在探针里；没挂探针（默认）时返回全零，不区分“没测”还是“零开销”。

        Returns:
            ``calls`` / ``avg_us`` / ``max_us`` / ``last_scan`` / ``last_dead``。
        """
        probe = self._probe
        if probe is None:
            return SessionProbe().sweep_profile()
        return probe.sweep_profile()

    # ---- 监控指标 ----
    def summary(self) -> Dict[str, float]:
        """导出会话缺口分布。重点关注 d_nonzero（实际发生截断的受损会话量）。"""
        ds = sorted(st.d for st in self._sessions.values())
        if not ds:
            return {"sessions": 0, "d_sum": 0, "d_p50": 0, "d_max": 0, "d_nonzero": 0}
        n = len(ds)
        return {
            "sessions": n,
            "d_sum": sum(ds),
            "d_p50": ds[n // 2],
            "d_max": ds[-1],
            "d_nonzero": sum(1 for x in ds if x > 0),
        }