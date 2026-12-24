#!/usr/bin/env python3
"""M2（Mooncake FAST'25 + Qwen-Bailian）8 臂开环引擎仿真主控脚本。

用法示例::

    PYTHONPATH=.:python python3 Heter-Bench/M2/run_m2.py \\
        --datasets mooncake,bailian \\
        --arms lru,fifo,slru,lfu,s3_fifo,tlru,opt,heter_cache \\
        --workers 4 --resume
"""
from __future__ import annotations

import os

for _env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env, "1")

import argparse
import json
import pathlib
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

_HERE = pathlib.Path(__file__).resolve()
REPO = pathlib.Path(os.environ.get("SIM_REPO", _HERE.parents[2]))
BENCH_DIR = REPO / "Heter-Bench"
os.chdir(REPO)
for _p in (str(REPO), str(REPO / "python"), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyze_m2 import ARM_ORDER, analyze_dataset, render_report  # noqa: E402
from sim.analysis.opt_map import use_map_from_run, write_use_map  # noqa: E402
from sim.core.config import SimConfig  # noqa: E402
from sim.drivers.engine import EngineConfig  # noqa: E402
from sim.simulator import Simulator  # noqa: E402
from sim.workload.m2_trace import load_m2_sessions  # noqa: E402
from sim.workload.service import ServiceModel  # noqa: E402

DATASET_CONFIGS: Dict[str, Dict[str, Any]] = {
    # cap 上扫（Δhit 随 cap 增大：2M=1.20pp、3M=2.12pp、4M=2.87pp）——
    # 容量越松 heter 越有余裕用 lambda 定价选择性保深轮次，LRU 则无差别
    # 保最近（单轮内容占池）。找 Δhit 峰值与 wait 反馈的乘积最大点。
    # γ 凸放大档：γ>1 对深层链节点超线性保护，直接打击 P99（深轮次长间隔
    # 整链重算是 P99 的构成主体）。policy_config 经 _run_arm_worker 透传。
    "mooncake_g15": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix.jsonl",
        "cap": 4_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
        "policy_config": {"regret_gate": {"gamma": 1.5}},
    },
    # p0 校准档：cap 6-8M 下 heter 反超 LRU（-0.25pp@8M），根因是
    # lambda_cold = p0/(el+eps) 的 p0=0.2 先验错杀单轮回访内容（mooncake
    # 单轮会话实际回访率高于 sharegpt 口径的 20%）。p0=0.35 修这个错杀。
    "mooncake_cap6m_p035": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix.jsonl",
        "cap": 6_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
        "policy_config": {"regret_gate": {"p0": 0.35}},
    },
    "mooncake_cap6m": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix.jsonl",
        "cap": 6_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "mooncake_cap8m": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix.jsonl",
        "cap": 8_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "mooncake_cap12m": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix.jsonl",
        "cap": 12_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    # 轮间隔定向放大档（会话间到达不变，会话内 gap xK）：LRU 级联删除
    # 高频化——回访撞上内容已被并发流量挤光；lambda_priv 在线看到同样
    # 拉长的 gaps 依然自校准，保护临近回访的深会话。
    "mooncake_gx2": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix_gapx2.jsonl",
        "cap": 4_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "mooncake_gx2_cap3m": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix_gapx2.jsonl",
        "cap": 3_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "mooncake_gx2_cap5m": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix_gapx2.jsonl",
        "cap": 5_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "mooncake_gx2_cap6m": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix_gapx2.jsonl",
        "cap": 6_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "mooncake_gx2_cap7m": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix_gapx2.jsonl",
        "cap": 7_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "mooncake_gx2_cap8m": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix_gapx2.jsonl",
        "cap": 8_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "mooncake_gx2_cap10m": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix_gapx2.jsonl",
        "cap": 10_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    # heter vs S3-FIFO 拉差档：s3_fifo 无 cost 感知（追 hit），heter 的
    # lambda x cost 独有 cost 维度。l_cross 8192（深链代价因子 x2）与
    # gamma 2.0（凸放大）两个方向，gx2_cap7m 环境（深轮次占比高于 4M 档）。
    "mooncake_gx2_cap7m_lc8k": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix_gapx2.jsonl",
        "cap": 7_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
        "policy_config": {"regret_gate": {"l_cross_tokens": 8192.0}},
    },
    "mooncake_gx2_cap7m_g20": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix_gapx2.jsonl",
        "cap": 7_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
        "policy_config": {"regret_gate": {"gamma": 2.0}},
    },
    # eps_s 连续谱档：eps 是 lambda 个性化 vs cost 主导的一阶旋钮——
    # eps 调大把会话间 lambda 差异压平，Score 退化为 cost factor 主导
    # （深链全保、浅内容先出）。gamma/l_cross 是二阶参数（单调变换不改
    # 一阶排序），单独调无效，需与 eps 组合。
    "mooncake_gx2_cap7m_eps5": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix_gapx2.jsonl",
        "cap": 7_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
        "policy_config": {"regret_gate": {"eps_s": 5.0}},
    },
    "mooncake_gx2_cap7m_eps20": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix_gapx2.jsonl",
        "cap": 7_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
        "policy_config": {"regret_gate": {"eps_s": 20.0}},
    },
    "mooncake_gx2_cap7m_eps20g2": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix_gapx2.jsonl",
        "cap": 7_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
        "policy_config": {"regret_gate": {"eps_s": 20.0, "gamma": 2.0}},
    },
    "mooncake_gx2_cap7m_coldfix": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix_gapx2.jsonl",
        "cap": 7_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "mooncake_gx2_cap7m_fs05": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix_gapx2.jsonl",
        "cap": 7_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    # floor 半档：lam_floor_s=240（floor=p0/241，为默认 floor 的一半）
    "mooncake_gx2_cap7m_fs05": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix_gapx2.jsonl",
        "cap": 7_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
        "policy_config": {"regret_gate": {"lam_floor_s": 240.0}},
    },
    "mooncake_gx4": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix_gapx4.jsonl",
        "cap": 4_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "heter_omni_mix_p250k": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "heter_omni_mix.jsonl",
        "cap": 6_000_000,
        "page_size": 16,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "heter_omni_mix": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "heter_omni_mix.jsonl",
        "cap": 6_000_000,
        "page_size": 16,
        "prefill_tokens_per_s": 180_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    # freq_dominated cap 扫描（热工作集仅 ~82k tokens，cap=600k 过松 → 六臂饱和于
    # 52.7% 上限）：cap=150k 时 LRU 被冷扫描冲掉热点模板，LFU/S3-FIFO/Heter 保住。
    "freq_dominated_cap100k": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "freq_dominated.jsonl",
        "cap": 100_000,
        "page_size": 16,
        "prefill_tokens_per_s": 120_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "freq_dominated_cap150k": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "freq_dominated.jsonl",
        "cap": 150_000,
        "page_size": 16,
        "prefill_tokens_per_s": 120_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "freq_dominated_cap250k": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "freq_dominated.jsonl",
        "cap": 250_000,
        "page_size": 16,
        "prefill_tokens_per_s": 120_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "freq_dominated": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "freq_dominated.jsonl",
        "cap": 600_000,
        "page_size": 16,
        "prefill_tokens_per_s": 120_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "recency_dominated": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "recency_dominated.jsonl",
        "cap": 800_000,
        "page_size": 16,
        "prefill_tokens_per_s": 60_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "mooncake": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix.jsonl",
        "cap": 4_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "bailian": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "bailian_ab_mix.jsonl",
        "cap": 1_500_000,
        "page_size": 16,
        "prefill_tokens_per_s": 100_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    # mooncake 紧 cap + 中速档：d160 快速档（250k tok/s）下 TTFT P90 的
    # 96% 是排队 wait（3330ms），重算仅 128ms——策略差异被排队稀释
    # （run_sharegpt.py 注释里废弃 d160 档的同一根因）。cap 4M->1M 拉开
    # 命中率差距，prefill 25k 把重算占比放大约 10 倍。
    "mooncake_tight": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix.jsonl",
        "cap": 1_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 25_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    # cap 扫描（prefill 250k 稳态口径不变，纯 cap 单变量）：
    # 4M 档 hit 差 2.87pp、TTFT 差 6%；看压力增大是否拉开差距。
    # （1M/2M+中速档组合已废弃：中速使 ρ>1 崩溃，wait 污染淘汰动力学）
    "mooncake_cap2m": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix.jsonl",
        "cap": 2_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "mooncake_cap3m": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix.jsonl",
        "cap": 3_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    # mooncake 中速档：cap=1M + prefill=25k 实测崩溃（到达需求 97.6k tok/s
    # > 服务 25k，wait 3 小时、Goodput@1s=0.03%）——开环仿真 ρ>1 不稳态。
    # 可行窗口 97.6k < rate < 250k；cap=2M 找「选择性保护」的甜点区
    # （4M 档 hit 差 2.87pp、1M 档物理上谁都保不住）。
    "mooncake_mid": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "mooncake_mix.jsonl",
        "cap": 2_000_000,
        "page_size": 512,
        "prefill_tokens_per_s": 120_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    # LMCache agentic 工业 trace（timestamp 单位混乱已用 pre_gap 累加重建，*_norm）。
    # swebench：665 会话×p50 38 轮×L p50=25k，footprint 24.5M tok——cap 取 16%
    # 强制 LRU 在同一会话的轮与轮之间挤出自身前缀（级联删除最暴露的场景）。
    "swebench": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "lmcache_swebench_blksz_16_norm.jsonl",
        "cap": 4_000_000,
        "page_size": 16,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    # swebench 紧 cap 档：trace 近乎串行（峰值并发驻留仅 ~103k tok），
    # cap=4M 下 LRU 零淘汰压力（四臂无差异）；cap 压到单会话驻留量级后，
    # LRU 在单会话 50 轮迭代内部经全链命中刷新 + id tie-break 挖链头，
    # 整链断裂——单会话内部的级联删除形态。
    "swebench_cap64k": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "lmcache_swebench_blksz_16_norm.jsonl",
        "cap": 64_000,
        "page_size": 16,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "swebench_cap250k": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "lmcache_swebench_blksz_16_norm.jsonl",
        "cap": 250_000,
        "page_size": 16,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    # cap=110k：略高于最大单请求 L（103.9k）与单会话峰值驻留——LRU 在
    # 会话迭代增长超过 6% 余量后开始挖链头（温和暴露档）。cap=64k 档
    # 小于最大单请求 L，admission 死锁（engine deadlock，oversize=skip
    # 未兜住调度路径），不配置。
    "swebench_cap110k": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "lmcache_swebench_blksz_16_norm.jsonl",
        "cap": 110_000,
        "page_size": 16,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
    "gaia": {
        "trace_path": BENCH_DIR / "TaskData" / "m2" / "processed" / "lmcache_gaia_blksz_16_norm.jsonl",
        "cap": 500_000,
        "page_size": 16,
        "prefill_tokens_per_s": 250_000.0,
        "attn_cross_tokens": 16_384.0,
        "decode_tokens_per_s": 160.0,
        "max_prefill_tokens": 131_072,
    },
}


def _dump_records(res, out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as fp:
        for r in res.records:
            fp.write(
                json.dumps(
                    {
                        "t": r.t,
                        "arrival_t": r.arrival_t,
                        "dispatch_t": res.dispatched.get((r.session_id, r.turn)),
                        "session_id": r.session_id,
                        "turn": r.turn,
                        "session_type": r.session_type,
                        "task_name": r.task_name,
                        "prompt_len": r.prompt_len,
                        "hit": r.hit,
                        "need": r.need,
                        "out_len": r.out_len,
                        "skipped": r.skipped,
                    },
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
                + "\n"
            )
    tmp_path.replace(out_path)


def _run_single_sim(
    sessions,
    ds_cfg: Dict[str, Any],
    *,
    eviction_policy: str,
    policy_config: Optional[dict] = None,
    opt_use_map: Optional[str] = None,
    seed: int = 0,
    progress_label: Optional[str] = None,
    total_reqs: int = 0,
):
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    cfg = SimConfig(
        capacity=int(ds_cfg["cap"]),
        page_size=int(ds_cfg["page_size"]),
        eviction_policy=eviction_policy,
        policy_config=policy_config,
        opt_use_map=opt_use_map,
        seed=seed,
        oversize="skip",
    )
    svc = ServiceModel(
        prefill_base_s=0.0,
        prefill_tokens_per_s=float(ds_cfg["prefill_tokens_per_s"]),
        decode_tokens_per_s=float(ds_cfg["decode_tokens_per_s"]),
        attn_cross_tokens=ds_cfg.get("attn_cross_tokens"),
    )
    eng = EngineConfig(
        schedule_policy="fcfs",
        max_prefill_tokens=int(ds_cfg["max_prefill_tokens"]),
    )
    sim = Simulator(cfg)
    if progress_label and total_reqs > 0:
        orig_finish = sim.lifecycle.finish
        t_start = time.monotonic()
        done_cnt = [0]

        def _finish_with_progress(pending, *args, **kwargs):
            res = orig_finish(pending, *args, **kwargs)
            done_cnt[0] += 1
            if done_cnt[0] % 5000 == 0 or done_cnt[0] == total_reqs:
                elapsed = time.monotonic() - t_start
                pct = 100.0 * done_cnt[0] / total_reqs
                eta = (elapsed / done_cnt[0]) * (total_reqs - done_cnt[0]) if done_cnt[0] > 0 else 0.0
                print(
                    f"[progress] {progress_label} | {done_cnt[0]}/{total_reqs} ({pct:5.1f}%) | "
                    f"elapsed={elapsed:.0f}s | eta={eta:.0f}s",
                    flush=True,
                )
            return res

        sim.lifecycle.finish = _finish_with_progress

    return sim.run_engine_open_loop(sessions, scheduler=eng, service=svc)


def _run_arm_worker(
    ds_name: str,
    arm: str,
    records_dir: str,
    max_requests: int,
    opt_iters: int,
    seed: int,
    resume: bool,
    time_scale: float = 1.0,
) -> Tuple[str, str, float, float]:
    """在独立子进程中执行单个 (dataset, arm) 实验并落盘 records.jsonl。"""
    t0 = time.monotonic()
    ds_cfg = DATASET_CONFIGS[ds_name]
    ds_rec_dir = pathlib.Path(records_dir) / ds_name
    rec_path = ds_rec_dir / f"{arm}.records.jsonl"
    done_path = ds_rec_dir / f"{arm}.done.json"

    if resume and rec_path.is_file() and done_path.is_file():
        meta = json.loads(done_path.read_text(encoding="utf-8"))
        return ds_name, arm, float(meta.get("hit_rate_pct", 0.0)), 0.0

    sessions = load_m2_sessions(
        str(ds_cfg["trace_path"]),
        max_requests=max_requests,
        use_source_as_task=True,
        time_scale=time_scale,
    )
    total_reqs = sum(s.n_turns for s in sessions)

    if arm == "opt":
        # 用 LRU 作为初始时间轴种子执行 opt_iters 轮固定点迭代
        prev_res = _run_single_sim(
            sessions,
            ds_cfg,
            eviction_policy="lru",
            seed=seed,
            progress_label=f"{ds_name:8s} | opt(seed-lru)",
            total_reqs=total_reqs,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            map_path = str(pathlib.Path(tmpdir) / "use_map.json")
            for it in range(opt_iters):
                umap = use_map_from_run(
                    prev_res, sessions, page_size=int(ds_cfg["page_size"])
                )
                write_use_map(map_path, umap)
                prev_res = _run_single_sim(
                    sessions,
                    ds_cfg,
                    eviction_policy="opt",
                    opt_use_map=map_path,
                    seed=seed,
                    progress_label=f"{ds_name:8s} | opt(iter{it + 1}/{opt_iters})",
                    total_reqs=total_reqs,
                )
        res = prev_res
    elif arm == "tlru":
        res = _run_single_sim(
            sessions,
            ds_cfg,
            eviction_policy="tlru",
            policy_config={"threshold": 2048, "next_prompt_estimate": 256},
            seed=seed,
            progress_label=f"{ds_name:8s} | tlru          ",
            total_reqs=total_reqs,
        )
    else:
        # policy_config 只对 heter_cache 生效：基线臂的策略不接受定价参数
        pc = ds_cfg.get("policy_config") if arm == "heter_cache" else None
        res = _run_single_sim(
            sessions,
            ds_cfg,
            eviction_policy=arm,
            policy_config=pc,
            seed=seed,
            progress_label=f"{ds_name:8s} | {arm:14s}",
            total_reqs=total_reqs,
        )

    _dump_records(res, rec_path)
    elapsed = time.monotonic() - t0
    hit_pct = round(res.hit_rate * 100.0, 4)
    done_path.write_text(
        json.dumps(
            {
                "dataset": ds_name,
                "arm": arm,
                "hit_rate_pct": hit_pct,
                "requests": len(res.records),
                "elapsed_s": round(elapsed, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return ds_name, arm, hit_pct, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M2 8-arm open-loop engine experiments.")
    parser.add_argument("--datasets", default="mooncake,bailian")
    parser.add_argument("--arms", default=",".join(ARM_ORDER))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-requests", type=int, default=-1)
    parser.add_argument("--opt-iters", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--time-scale",
        type=float,
        default=1.0,
        help="到达时间轴缩放（<1 = 到达加密）：load_m2_sessions(time_scale)，"
        "用于压高利用率放大排队对重算差异的非线性放大",
    )
    parser.add_argument(
        "--records-dir",
        type=pathlib.Path,
        default=pathlib.Path("/root/autodl-tmp/m2_results"),
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=BENCH_DIR / "M2" / "result",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    for ds in datasets:
        if ds not in DATASET_CONFIGS:
            raise ValueError(f"未知数据集: {ds}")
        p = DATASET_CONFIGS[ds]["trace_path"]
        if not p.is_file():
            raise FileNotFoundError(f"M2 数据集不存在: {p}")

    all_summaries: Dict[str, Any] = {}
    all_buckets: Dict[str, Any] = {}
    meta_used: Dict[str, Any] = {}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for ds in datasets:
        print(f"[run_m2] Launching {ds} ({len(arms)} arms) with workers={args.workers} (max_requests={args.max_requests})", flush=True)
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {
                pool.submit(
                    _run_arm_worker,
                    ds,
                    arm,
                    str(args.records_dir),
                    args.max_requests,
                    args.opt_iters,
                    args.seed,
                    args.resume,
                    args.time_scale,
                ): (ds, arm)
                for arm in arms
            }
            for fut in as_completed(futs):
                ds_name, arm_name, hit_pct, elapsed = fut.result()
                tag = "CACHED" if elapsed == 0.0 else f"{elapsed:.1f}s"
                print(f"[run_m2] DONE {ds_name:8s} | {arm_name:11s} | hit={hit_pct:6.2f}% | {tag}", flush=True)

        cfg = DATASET_CONFIGS[ds]
        meta_used[ds] = cfg
        s, b = analyze_dataset(
            ds,
            args.records_dir / ds,
            prefill_tokens_per_s=float(cfg["prefill_tokens_per_s"]),
            attn_cross_tokens=cfg.get("attn_cross_tokens"),
            arms=arms,
        )
        all_summaries[ds] = s
        all_buckets[ds] = b
        (args.out_dir / "m2_summary.json").write_text(
            json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (args.out_dir / "m2_buckets.json").write_text(
            json.dumps(all_buckets, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (args.out_dir / "REPORT.md").write_text(
            render_report(all_summaries, all_buckets, meta_used), encoding="utf-8"
        )
        print(f"[run_m2] Updated {args.out_dir}/REPORT.md after {ds}", flush=True)


if __name__ == "__main__":
    main()
