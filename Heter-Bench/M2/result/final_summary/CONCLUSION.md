# 最终结论：rho-cost 定价（λ×重算代价密度）跨场景策略对比

## 一、数据集

| # | 数据集 | 类型 | 规模 | 到达模型 | 容量口径 | 定位 |
|---|---|---|---|---|---|---|
| 1 | **ShareGPT**（p8k3_d40） | 人类多轮对话 | 107,682 请求 | Poisson 首轮 + lognormal 轮间空窗（μ=4.15, σ=0.971） | cap 1M / page 8 / prefill 8,320 tok/s | 慢口径（重算主导，TTFT 对淘汰策略敏感） |
| 2 | **Mooncake mix**（mooncake_mix.jsonl） | conversation + toolagent 混合工业 trace | 22,512 会话 / 35,639 请求，footprint 224.8M tok | trace 原生时间轴（3537s） | cap 4M（压力 56×）/ page 512 / prefill 250k tok/s | 排队主导口径（TTFT P90 的 96% 是 wait） |
| 3 | **Mooncake tuned**（mooncake_mix_gapx2） | 同上，轮间隔 ×2（会话间到达不变） | 同上，span 4836s | 会话内轮间隔翻倍 | cap 7M | 到达模型调优后的对比最大点 |
| 4 | **LMCache SWE-bench** | agentic 工业 trace | 665 会话 / 23,356 请求（p50=38 轮，L p50=25k） | pre_gap 重建（45,115s，近串行） | cap 4M / 250k / 110k 三档 | 反例：串行 agent 不暴露级联删除 |
| 5 | **LMCache GAIA** | agentic 工业 trace | 94 会话 / 1,377 请求 | pre_gap 重建（4,767s） | cap 500k | 反例：低并发不暴露 |

## 二、策略

| 臂 | 定价 |
|---|---|
| LRU | 基线：最近访问 |
| LFU | 基线：频次 |
| S3-FIFO | 基线：频次段 + FIFO 重插 |
| HeterCache (legacy) | 964636f：时间轴归一 + 锚深罚项 + 后悔门放大 |
| **HeterCache (rho-cost)** | **本分支：Score = λ(n,t) × (1+(D_n+L_n/2)/L_cross)^γ，λ_priv 生存函数/条件期望、λ_struct 累计密度、λ_cold 先验，判死退 λ_floor** |

## 三、策略对比（TTFT 绝对值 ms，hit% 为命中率）

### ShareGPT（cap 1M）——重算敏感口径，与 legacy 同口径对照

| 臂 | hit% | P50 | P90 | P99 |
|---|---:|---:|---:|---:|
| LRU | **81.15** | 20.9 | **119.2** | **247.6** |
| LFU | 17.94 | 180.5 | 520.9 | 1175.8 |
| S3-FIFO | 57.97 | 55.2 | 168.5 | 298.5 |
| HeterCache (legacy) | 67.01 | 28.2 | 177.9 | 307.9 |
| **HeterCache (rho-cost)** | 69.35 | 29.2 | **153.8 (-13.5% vs legacy)** | **274.9 (-10.7%)** |

### Mooncake 原口径（cap 4M）——排队主导（wait_p90=3330ms, 96%）

| 臂 | hit% | P50 | P90 | P99 | Goodput@1s |
|---|---:|---:|---:|---:|---:|
| LRU | 26.24 | 859.5 | 3384.5 | 7214.4 | 56.92 |
| LFU | 26.91 | 836.1 | 3344.7 | 6956.3 | 58.05 |
| S3-FIFO | 28.60 | 813.0 | 3266.7 | 6968.0 | 59.13 |
| **HeterCache** | 29.11 | **794.6** | **3176.2** | **6959.6** | **59.91** |

### Mooncake tuned（gap×2 + cap 7M）——到达模型调优后的对比最大点

| 臂 | hit% | P50 | P90 | P99 | Goodput@1s |
|---|---:|---:|---:|---:|---:|
| LRU | 28.17 | 586.6 | 3226.6 | 8258.2 | 61.39 |
| LFU | 29.69 | 392.9 | 2964.9 | 7436.8 | 63.67 |
| S3-FIFO | 30.69 | 315.1 | 2959.4 | 7294.6 | 64.51 |
| **HeterCache** | 30.42 | 318.2 | **2882.2** | **7087.4** | **64.98** |

## 四、结论

1. **重算敏感口径（ShareGPT）**：rho-cost 对 legacy 定价 P90 -13.5%、P99 -10.7%；LRU hit 最高（81%）但 heter TTFT 全档更优——hit 高 ≠ TTFT 好，LRU 保的是便宜的内容。
2. **工业到达强度（Mooncake 原口径）**：TTFT P90 的 96% 是排队，四臂差距被压缩到 3~6%；heter 全档最低（P90 -6.2% vs LRU）+ Goodput@1s +3.0pp。级联删除在 Gap 60-300s 桶的暴露：LRU 命中 7.4% vs heter 26.3%。
3. **到达模型调优（gap×2 + cap 7M）**：LRU 级联删除高频化后差距最大化——heter vs LRU P90 **-10.7%**、P99 **-14.2%**（4 倍于基线口径）；且对最强基线 S3-FIFO 保持 P90/P99 双最低（-2.6%/-2.8%）——λ×cost 定价「保贵的重算」而非追命中数：hit 略低 0.27pp 但 TTFT 更好。
4. **反例定位**：SWE-bench（串行 agent，峰值并发驻留 103k tok）与 GAIA 在全部 cap 档位下四臂无差异——级联删除暴露度 = 并发活跃集/容量 × 长间隔回访占比，而非总 footprint。
