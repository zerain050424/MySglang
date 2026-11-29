"""请求服务时长模型（虚拟时钟推进依据）。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple


@dataclass(frozen=True)
class ServiceModel:
    """请求在服务端的 Prefill 与 Decode 耗时模型。

    当 ``attn_cross_tokens`` 为 ``None`` 时为纯线性模型；设置特征交叉长度
    ``L_cross = attn_cross_tokens`` 后，引入位置深度加权注意力代价：

        T_prefill(U, M) = (U / v0) * (1 + (M + U / 2) / L_cross)

    其中 ``U`` 为本次需重算的未命中 token 数，``M`` 为已命中的前缀长度。
    """

    prefill_base_s: float = 0.05
    prefill_tokens_per_s: float = 2000.0
    decode_tokens_per_s: float = 40.0
    attn_cross_tokens: Optional[float] = None

    def __post_init__(self) -> None:
        if self.prefill_tokens_per_s <= 0 or self.decode_tokens_per_s <= 0:
            raise ValueError("token 速率必须为正")
        if self.attn_cross_tokens is not None and self.attn_cross_tokens <= 0:
            raise ValueError("attn_cross_tokens 必须为正或 None")

    def prefill_tokens_cost(self, uncached_tokens: int, cached_prefix: int = 0) -> float:
        """不含基础开销的单条请求/分块 Prefill 耗时（秒）。"""
        u = max(0, int(uncached_tokens))
        if u == 0:
            return 0.0
        base = u / self.prefill_tokens_per_s
        if self.attn_cross_tokens is None:
            return base
        m = max(0, int(cached_prefix))
        return base * (1.0 + (m + 0.5 * u) / self.attn_cross_tokens)

    def __call__(
        self, prompt_tokens: int, out_tokens: int = 0, cached_prefix: int = 0
    ) -> float:
        return (
            self.prefill_base_s
            + self.prefill_tokens_cost(prompt_tokens, cached_prefix)
            + max(0, out_tokens) / self.decode_tokens_per_s
        )

    def prefill(self, tokens: int, cached_prefix: int = 0) -> float:
        """计算单批/单条 extend tokens 的 Prefill 执行耗时。"""
        return self.prefill_base_s + self.prefill_tokens_cost(tokens, cached_prefix)

    def prefill_batch(self, items: Iterable[Tuple[int, int]]) -> float:
        """计算整批 Prefill 耗时；每项为 ``(uncached_tokens, cached_prefix)``。"""
        return self.prefill_base_s + sum(
            self.prefill_tokens_cost(u, m) for u, m in items
        )

    def decode_step(self) -> float:
        """计算单步 Decode 耗时（按恒定 TPOT 建模）。"""
        return 1.0 / self.decode_tokens_per_s

    @classmethod
    def from_calibration(
        cls, path: str, *, decode_tokens_per_s: Optional[float] = None
    ) -> "ServiceModel":
        """从 calibrate.py 产出的 JSON 标定文件加载 Prefill 速率与基础延迟。"""
        with open(path, encoding="utf-8") as fp:
            data = json.load(fp)
        rate = data.get("prefill_rate_tok_per_s")
        if not rate:
            raise ValueError(f"{path} 里没有 prefill_rate_tok_per_s，标定未完成？")
        return cls(
            prefill_base_s=float(data.get("ttft_intercept_ms", 0.0)) / 1000.0,
            prefill_tokens_per_s=float(rate),
            decode_tokens_per_s=(
                decode_tokens_per_s
                if decode_tokens_per_s is not None
                else cls.decode_tokens_per_s
            ),
        )
