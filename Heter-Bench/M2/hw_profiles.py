#!/usr/bin/env python3
"""真实 GPU × 真实模型（纯解析 Roofline 推导）物理参数配置生成器。

v2 统一口径（H100-80GiB 单卡跨模型规模对照）：
- 统一原生 FP8 权重 + FP8 KV Cache，零 CPU offload；
- 统一静态显存池占比 mem_fraction_static = 0.80；
- 两套模型：Qwen2.5-14B-Instruct (FP8) 与 Qwen2.5-32B-Instruct (FP8)。
保留 rtx5090_qwen25_7b_fp8 仅作历史脚本向后兼容。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass(frozen=True)
class HardwareModelProfile:
    """单卡 GPU 与目标 Qwen2.5 模型的物理参数配置。"""

    profile_id: str
    gpu_name: str
    model_name: str
    n_layers: int
    d_model: int
    n_q_heads: int
    n_kv_heads: int
    d_head: int
    params_total_b: float
    params_non_emb_b: float
    vram_gb: float
    vram_gib: float
    mem_fraction_static: float
    weights_gb: float
    weights_gib: float
    kv_gib: float
    kv_bytes_per_tok: int
    kv_hbm_bytes: int
    capacity: int
    dense_fp8_tflops: float
    mem_bw_gbps: float
    prefill_tokens_per_s: float
    attn_cross_tokens: float
    decode_tokens_per_s: float
    prefill_base_s: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _build_rtx5090_7b() -> HardwareModelProfile:
    kv_bytes = 2 * 28 * 4 * 128 * 1  # 28 KiB/token (FP8 KV)
    kv_gib = 20.06
    return HardwareModelProfile(
        profile_id="rtx5090_qwen25_7b_fp8",
        gpu_name="NVIDIA RTX 5090 (32 GB GDDR7)",
        model_name="Qwen2.5-7B-Instruct (FP8)",
        n_layers=28,
        d_model=3584,
        n_q_heads=28,
        n_kv_heads=4,
        d_head=128,
        params_total_b=7.61,
        params_non_emb_b=6.52,
        vram_gb=32.0,
        vram_gib=32.0 * (1000 ** 3) / (1024 ** 3),
        mem_fraction_static=0.88,
        weights_gb=8.7,
        weights_gib=8.10,
        kv_gib=kv_gib,
        kv_bytes_per_tok=kv_bytes,
        kv_hbm_bytes=int(kv_gib * (1024 ** 3)),
        capacity=750_000,
        dense_fp8_tflops=838.0,
        mem_bw_gbps=1792.0,
        prefill_tokens_per_s=32_000.0,
        attn_cross_tokens=16_384.0,
        decode_tokens_per_s=100.0,
        prefill_base_s=0.003,
    )


def _build_h100_14b() -> HardwareModelProfile:
    kv_bytes = 2 * 48 * 8 * 128 * 1  # 96 KiB/token (FP8 KV)
    vram_gib = 80.0
    weights_gib = 15.20
    mem_frac = 0.80
    kv_gib = round(vram_gib * mem_frac - weights_gib, 2)  # 48.80 GiB
    capacity = int(((vram_gib * mem_frac - weights_gib) * (1024 ** 3)) // kv_bytes)
    return HardwareModelProfile(
        profile_id="h100_qwen25_14b_fp8",
        gpu_name="NVIDIA H100-80GB SXM5 (80 GiB HBM3)",
        model_name="Qwen2.5-14B-Instruct (FP8)",
        n_layers=48,
        d_model=5120,
        n_q_heads=40,
        n_kv_heads=8,
        d_head=128,
        params_total_b=14.77,
        params_non_emb_b=13.21,
        vram_gb=80.0,
        vram_gib=vram_gib,
        mem_fraction_static=mem_frac,
        weights_gb=16.3,
        weights_gib=weights_gib,
        kv_gib=kv_gib,
        kv_bytes_per_tok=kv_bytes,
        kv_hbm_bytes=int(kv_gib * (1024 ** 3)),
        capacity=capacity,
        dense_fp8_tflops=1979.0,
        mem_bw_gbps=3350.0,
        prefill_tokens_per_s=37_453.0,
        attn_cross_tokens=13_438.0,
        decode_tokens_per_s=153.9,
        prefill_base_s=0.003,
    )


def _build_h100_32b() -> HardwareModelProfile:
    kv_bytes = 2 * 64 * 8 * 128 * 1  # 128 KiB/token (FP8 KV)
    vram_gib = 80.0
    weights_gib = 31.94
    mem_frac = 0.80
    kv_gib = round(vram_gib * mem_frac - weights_gib, 2)  # 32.06 GiB
    capacity = int(((vram_gib * mem_frac - weights_gib) * (1024 ** 3)) // kv_bytes)
    return HardwareModelProfile(
        profile_id="h100_qwen25_32b_fp8",
        gpu_name="NVIDIA H100-80GB SXM5 (80 GiB HBM3)",
        model_name="Qwen2.5-32B-Instruct (FP8)",
        n_layers=64,
        d_model=5120,
        n_q_heads=40,
        n_kv_heads=8,
        d_head=128,
        params_total_b=32.76,
        params_non_emb_b=31.20,
        vram_gb=80.0,
        vram_gib=vram_gib,
        mem_fraction_static=mem_frac,
        weights_gb=34.3,
        weights_gib=weights_gib,
        kv_gib=kv_gib,
        kv_bytes_per_tok=kv_bytes,
        kv_hbm_bytes=int(kv_gib * (1024 ** 3)),
        capacity=capacity,
        dense_fp8_tflops=1979.0,
        mem_bw_gbps=3350.0,
        prefill_tokens_per_s=15_857.0,
        attn_cross_tokens=23_804.0,
        decode_tokens_per_s=73.3,
        prefill_base_s=0.003,
    )


def capacity_for_mem_fraction(profile: HardwareModelProfile, mem_fraction_static: float) -> int:
    """Compute exact FP8 KV capacity in tokens for a given mem_fraction_static."""
    kv_bytes_avail = (profile.vram_gib * float(mem_fraction_static) - profile.weights_gib) * (1024 ** 3)
    if kv_bytes_avail <= 0:
        raise ValueError(
            f"mem_fraction_static={mem_fraction_static} leaves non-positive KV pool for {profile.profile_id}"
        )
    return int(kv_bytes_avail // profile.kv_bytes_per_tok)


DEFAULT_V2_PROFILES = ("h100_qwen25_14b_fp8", "h100_qwen25_32b_fp8")

HW_PROFILES: Dict[str, HardwareModelProfile] = {
    "rtx5090_qwen25_7b_fp8": _build_rtx5090_7b(),
    "h100_qwen25_14b_fp8": _build_h100_14b(),
    "h100_qwen25_32b_fp8": _build_h100_32b(),
}


def ablation_variants(l_cross_tokens: float) -> Dict[str, Dict[str, Any]]:
    """返回 E4 机制消融的 5 组正交配置（与 Full HeterCache 同口径对照）。"""
    base_regret = {"l_cross_tokens": float(l_cross_tokens)}
    return {
        "full": {
            "share": {"ghost_ratio": 1.0, "ageing_mode": "session_life"},
            "regret_gate": {**base_regret, "gamma": 1.0, "use_survival_priv": True},
        },
        "wo_ghost_split": {
            "share": {"ghost_ratio": 0.0, "ageing_mode": "session_life"},
            "regret_gate": {**base_regret, "gamma": 1.0, "use_survival_priv": True},
        },
        "wo_depth_cost": {
            "share": {"ghost_ratio": 1.0, "ageing_mode": "session_life"},
            "regret_gate": {**base_regret, "gamma": 0.0, "use_survival_priv": True},
        },
        "wo_survival_priv": {
            "share": {"ghost_ratio": 1.0, "ageing_mode": "session_life"},
            "regret_gate": {**base_regret, "gamma": 1.0, "use_survival_priv": False},
        },
        "wo_dynamic_revocation": {
            "share": {"ghost_ratio": 1.0, "ageing_mode": "none"},
            "regret_gate": {**base_regret, "gamma": 1.0, "use_survival_priv": True},
        },
        "wo_stage0_gate": {
            "share": {"ghost_ratio": 1.0, "ageing_mode": "session_life", "enable_stage0_trans": False},
            "regret_gate": {**base_regret, "gamma": 1.0, "use_survival_priv": True},
        },
    }


def audit_table_dict() -> Dict[str, Any]:
    """导出用于 Table 1 的硬件与模型物理参数审计字典。"""
    return {pid: p.to_dict() for pid, p in HW_PROFILES.items()}


if __name__ == "__main__":
    print(json.dumps(audit_table_dict(), indent=2, ensure_ascii=False))
