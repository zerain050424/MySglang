# HeterCache 项目交接与任务衔接指南（`TaskGuide.md`）

> 本文档供新开启的 Agent 会话快速接手当前工作。阅读本文档 + 仓库根目录 [AGENTS.md](file:///home/rain/MySglang/AGENTS.md) 即可直接无缝衔接，无需翻找历史对话。
> **基线冻结说明**：仓库内所有旧策略 / 旧线性代价模型的历史实验结果与报告已彻底清理，仅保留**当前统一基线配置（`quad_m2_d160`）**的结果以及策略无关的数据集画像与信号分析。

---

## 一、 当前分支、环境拓扑与硬性约束

### 1. 代码分支状态（本地 & 远程均为 `S3-heter`）
- **本地工作区**：`/home/rain/MySglang`，分支 `S3-heter`（暂未 push 到 GitHub `Mysglang-remote`）。
- **远程计算服务器**：AutoDL 容器（`NVIDIA GeForce RTX 4080 32GB`，宿主机 `nproc=128`，**容器 cgroup 配额 16 核**，`503 GiB RAM`），仓库路径 `/root/MySglang`，分支 `S3-heter`（通过 SSH + git bundle 同步）。

### 2. 必须遵守的运行铁律
1. **单线程 PyTorch 铁律**：远程宿主机 `nproc=128` 但容器配额仅 16 核，多进程仿真时**必须**在环境与进程内设置：
   ```bash
   OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
   ```
   并在 worker 内调用 `torch.set_num_threads(1)`，否则 8 个 worker × 64 线程 = 512 线程锁竞争会导致 5–10× 严重降速。
2. **确定性复现铁律（`PYTHONHASHSEED=0`）**：`RadixCache.evictable_leaves` 为 Python `set`，未固定 `PYTHONHASHSEED=0` 会导致 Mooncake 因 tie-breaking 产生 ~1pp 随机波动；所有正式对拍实验必须同时设置 `PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0`。
3. **远程磁盘铁律**：远程 `/` 系统盘剩余不足 **2 GB（94% 满）**；所有原始数据、处理产物、大体积 `records.jsonl` 与日志**必须写入数据盘 `/root/autodl-tmp/`**，并通过软链挂载到 `Heter-Bench/TaskData/`。
4. **非登录 SSH 跑 `opt` 臂需带 `ninja` 路径**：`opt` 臂构造 `use_map` 依赖 `native_hash` C++ 扩展，远程非登录 SSH 运行时须加 `PATH=/root/miniconda3/bin:$PATH`（`ninja` 位于 `/root/miniconda3/bin/ninja`）。
5. **本机无 `torch` 完整链**：本地跑纯逻辑单测请用 stub 加载（参考 [test_heter_ghost_v2.py](file:///home/rain/MySglang/test/manual/test_heter_ghost_v2.py)）并加 `PYTHONDONTWRITEBYTECODE=1`；完整仿真统一在远程 `/root/miniconda3/bin/python3` 运行。
6. **外网下载通道**：GitHub LFS 文件必须用 `https://media.githubusercontent.com/media/...`；Hugging Face 文件在远程必须用 `https://hf-mirror.com/...`。

---

## 二、 当前唯一实验基线配置（Canonical Baseline Spec）

### 1. 仿真器与代价模型配置（[run_m2.py](file:///home/rain/MySglang/Heter-Bench/M2/run_m2.py) / [service.py](file:///home/rain/MySglang/sim/workload/service.py)）
- **Prefill 深度加权二次注意力代价模型**：
  $$T_{\text{prefill}}(U, M) = \frac{U}{v_0} \cdot \Bigl(1 + \frac{M + U/2}{L_{\text{cross}}}\Bigr)$$
  其中 $U$ 为未命中重算 token 数，$M$ 为已命中前缀长度，$L_{\text{cross}} = \text{attn\_cross\_tokens} = 16{,}384$（64K 处单 token 重算代价约为 0K 处的 `4.88×`）。
- **调度与环境参数**：开环静态时间戳 `run_engine_open_loop`、FCFS、`max_prefill_tokens = 131,072`、`seed = 0`、`oversize = "skip"`、`PYTHONHASHSEED = 0`。

| 数据集 | `capacity` | `page_size` | `prefill_tokens_per_s` ($v_0$) | `decode_tokens_per_s` | `attn_cross_tokens` ($L_{\text{cross}}$) |
|---|---:|---:|---:|---:|---:|
| **Mooncake** | `4,000,000` | `512` | `250,000` | `160.0` | `16,384` |
| **Bailian** | `1,500,000` | `16` | `100,000` | `160.0` | `16,384` |

### 2. 当前最优 `heter_cache` 实验配置（`run10_quad` / `f05_ever_g2`）
> 注：`utils.py` 中新增调优旋钮保持 **opt-in 默认关**（默认配置 `policy_config={}` 对应 `base_quad`：Mooncake `28.30%` / P90 `3142.3ms`；Bailian `41.43%` / P90 `55.1ms`）。以下为写入 `quad_m2_d160` 基线的实测最优配置：

```json
{
  "share": {
    "ghost_ratio": 2.0
  },
  "regret_gate": {
    "cap_floor_by_session_L": true,
    "hazard_release": true,
    "hazard_release_floor": 0.5,
    "hazard_release_ever": true
  }
}
```

---

## 三、 策略源码与仿真器位置地图

### 1. 核心淘汰策略（`python/sglang/srt/mem_cache/`）
- **统一策略入口与工厂表**：[evict_policy.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/evict_policy.py)（含 8 臂：`LRU`、`FIFO`、`SLRU`、`LFU`、`S3FIFO`、`TLRU`、`OPT`、`HeterCache`）。
- **HeterCache 模块群**（`python/sglang/srt/mem_cache/heter_cache/`）：
  - [ghost.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/ghost.py)：`HeterGhostQueue`（Stage 0 有界 FIFO 幽灵指纹环表，单调 `seq` 防消费重写误删，`bind_capacity` 动态重算页对齐步长 `_step`）。
  - [utils.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/utils.py)：去语义化三队列枚举（`QTRANS`/`QSTRUCT`/`QPRIVATE`）、`SessionType`（`TRANS`/`PRIVATE`）、`SessionRegistry`（`promote_private` / `touch` / `gaps`）、`ShareParams`、`RegretGateParams`。
  - [selector.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/selector.py)：两阶段流水线编排（Stage 0 `one_shot` → Stage 1 `PricedFallback`）。
  - [override.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/override.py)：Stage 1 `PricedFallback`（连续时间尺度 `_effective_lat` + 尾延迟后悔放大链形定价 + `cap_floor_by_session_L` / `hazard_release` / `hazard_release_ever`）。
  - [regret_gate.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/regret_gate.py)：单向尾延迟后悔门 $R_q^{\text{tail}} \to S_q$。
  - [node_share.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/node_share.py)：跨会话共享账本（`share_sessions` 按会话去重计数）。
  - [radix_cache.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/radix_cache.py)：`HeterCacheRadixCache` 执行层。
  - [bench_bridge.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/bench_bridge.py)：观测接缝（对接 `Heter-Bench/profile/`）。
- **核心设计文档**：[Design.md](file:///home/rain/MySglang/Heter-Bench/Design.md)、[DESIGN_PLAN.md](file:///home/rain/MySglang/Heter-Bench/DESIGN_PLAN.md)、[Experiments_Plan.md](file:///home/rain/MySglang/Heter-Bench/Experiments_Plan.md)。

### 2. 离线前缀缓存仿真器与评测脚本（`sim/` & `Heter-Bench/M2/`）
- [sim/workload/service.py](file:///home/rain/MySglang/sim/workload/service.py)：`ServiceModel`（含 `attn_cross_tokens`、`prefill_tokens_cost`、`prefill_batch`）。
- [sim/drivers/engine.py](file:///home/rain/MySglang/sim/drivers/engine.py) & [sim/simulator.py](file:///home/rain/MySglang/sim/simulator.py)：`EngineScheduler`（`_finish_prefill` 按请求 `(charge, prefilled)` 调用 `service.prefill_batch`）。
- [sim/core/config.py](file:///home/rain/MySglang/sim/core/config.py)、[sim/workload/m2_trace.py](file:///home/rain/MySglang/sim/workload/m2_trace.py)、[sim/analysis/opt_map.py](file:///home/rain/MySglang/sim/analysis/opt_map.py)。
- [Heter-Bench/M2/run_m2.py](file:///home/rain/MySglang/Heter-Bench/M2/run_m2.py) & [Heter-Bench/M2/analyze_m2.py](file:///home/rain/MySglang/Heter-Bench/M2/analyze_m2.py)：M2 8 臂主控与分析脚本（输出 `wait_p50/p90` 与 `recomp_p50/p90` 拆解）。
- [.auto/measure.sh](file:///home/rain/MySglang/.auto/measure.sh) & [.auto/prompt.md](file:///home/rain/MySglang/.auto/prompt.md)：已与远端 `/root/autodl-tmp/s3_tune/run_cell.py` 统一对齐当前深度加权口径。

---

## 四、 当前基线实验结果（`quad_m2_d160`）

> 完整数据与图表目录：[Heter-Bench/M2/result/quad_m2_d160/](file:///home/rain/MySglang/Heter-Bench/M2/result/quad_m2_d160/REPORT.md)（含 [m2_summary.json](file:///home/rain/MySglang/Heter-Bench/M2/result/quad_m2_d160/m2_summary.json)、[m2_buckets.json](file:///home/rain/MySglang/Heter-Bench/M2/result/quad_m2_d160/m2_buckets.json) 及 `figures/{ttft_compare,hit_rate_freq,hit_rate_zoom,hit_rate_by_turn}.{png,pdf}`）。

### 1. Mooncake（8/8 臂，含 `opt`）

| Arm | Hit% | OPT Gap (pp) | TTFT P50 | TTFT P90 | TTFT P99 | WCL | Goodput@1s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lru` | `26.24%` | `15.54` | `859.5ms` | `3384.5ms` | `7214.4ms` | `0.07%` | `56.92%` |
| `fifo` | `26.13%` | `15.65` | `861.2ms` | `3393.3ms` | `7218.6ms` | `0.07%` | `56.83%` |
| `slru` | `26.59%` | `15.19` | `847.7ms` | `3380.2ms` | `6957.0ms` | `0.04%` | `57.56%` |
| `lfu` | `26.91%` | `14.86` | `836.1ms` | `3344.7ms` | `6956.3ms` | `0.04%` | `58.05%` |
| `tlru` | `26.57%` | `15.21` | `857.4ms` | `3374.0ms` | `7032.4ms` | `0.07%` | `57.25%` |
| `s3_fifo` | `28.60%` | `13.18` | `813.0ms` | `3266.7ms` | `6968.0ms` | **`0.04%`** | `59.13%` |
| **`heter_cache` (`run10_quad`)** | **`28.88%`** | **`12.89`** | **`787.3ms`** | **`3067.2ms`** | **`6702.0ms`** | `0.08%` | **`61.02%`** |
| `opt`（上界） | `41.78%` | `0.00` | `61.8ms` | `2303.0ms` | `6035.4ms` | `0.03%` | `71.54%` |

### 2. Bailian（7/8 在线臂）

| Arm | Hit% | TTFT P50 | TTFT P90 | TTFT P99 | WCL | Goodput@200ms | Goodput@1s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lru` | `36.41%` | `7.1ms` | `64.2ms` | `315.8ms` | `4.92%` | `97.96%` | `99.71%` |
| `fifo` | `36.41%` | `7.1ms` | `64.2ms` | `316.0ms` | `5.02%` | `97.97%` | `99.70%` |
| `slru` | `37.74%` | `6.9ms` | `64.5ms` | `315.9ms` | `1.60%` | `97.97%` | `99.71%` |
| `lfu` | `37.82%` | `6.9ms` | `64.5ms` | `315.1ms` | `1.60%` | `97.97%` | `99.71%` |
| `tlru` | `32.47%` | `8.2ms` | `58.7ms` | `280.2ms` | `23.93%` | `98.22%` | `99.75%` |
| `s3_fifo` | `40.79%` | `6.7ms` | `57.1ms` | `242.0ms` | **`1.41%`** | `98.51%` | `99.94%` |
| **`heter_cache` (`run10_quad`)** | **`42.34%`** | **`6.7ms`** | **`52.1ms`** | **`211.3ms`** | `2.09%` | **`98.96%`** | **`99.97%`** |

- **核心结论**：`heter_cache` 在 Mooncake 与 Bailian 两套工业生产 Trace 上，**Hit%、TTFT P50/P90/P99 与 Goodput 全面居在线策略第一**（Mooncake 领先 `s3_fifo` `+0.28pp` / `-199.5ms` P90；Bailian 领先 `s3_fifo` `+1.55pp` / `-30.7ms` P99，领先 `lru` `+5.93pp` / `-18.8%` P90）。

---

## 五、 数据集全景与策略无关信号分析

### 1. 策略无关微观信号剖析（保留作为论文动机）
- [freq_signal_analysis.md](file:///home/rain/MySglang/Heter-Bench/FrequenceExp/result/freq_signal_analysis.md)：三大负载均存在显著 $f=1 \to f\ge 2$ 准入阶跃，但慢多轮对话轨呈生命周期悖论（未来重用率随 $f$ 单调下跌）。
- [m2_data_profile.md](file:///home/rain/MySglang/Heter-Bench/m2_data_profile.md) 与 `Heter-Bench/M2/figs/`（`fig1_session_length`、`fig2_reuse_by_freq`）。

### 2. 已落盘工业生产 Trace（远程 `/root/autodl-tmp/TaskData/m2_traces/`，软链 `Heter-Bench/TaskData/m2`）

| 数据集 | 预处理文件 | 规模 / 时长 / QPS | 无限缓存命中率 / 5m 峰值工作集 |
|---|---|---|---|
| **Mooncake FAST'25** | `processed/mooncake_mix.jsonl` | 35,639 reqs / 3,537s / 10.1 req/s | `48.86%` / `21.09M` tokens (`blk=512`) |
| **Qwen-Bailian (`A+B`)** | `processed/bailian_ab_mix.jsonl` | 215,858 reqs / 7,200s / 30.0 req/s | `55.43%` / `7.60M` tokens (`blk=16`) |

### 3. 扩展工业 Trace 与受控基准
- 扩展工业 Trace 指南：[load_data.md](file:///home/rain/MySglang/Heter-Bench/M2/load_data.md)、[Harvard-Madsys-2026.md](file:///home/rain/MySglang/Heter-Bench/M2/Harvard-Madsys-2026.md)、[Qwen-Coder.md](file:///home/rain/MySglang/Heter-Bench/M2/Qwen-Coder.md)。
- 受控基准脚本（均在远程 `/root/MySglang/Heter-Bench/`）：`exp3` 四格、`drift3` 相位漂移、`tail-stress`、`FrequenceExp`（`A1/A2/B`）。

---

## 六、 下一步衔接任务清单

1. **深度代价感知定价（进一步压低 TTFT P90）**：
   - 将位置深度重算因子 $1 + \frac{\text{depth}}{L_{\text{cross}}}$ 显式引入 Stage 1 `chain_leaf_key` 与 `RegretGate`（按重算耗时而非裸 token 数计后悔与保护权重），在 `run10_quad` 基础上进一步拉大 `TTFT P90` 优势。
2. **新口径下补齐受控基准全量回归**：
   - 在当前统一深度加权口径下重跑 `FrequenceExp-A2/B`、`exp3/chat`、`tail-stress` 并落盘新基线报告。
3. **扩展高异质性工业 Trace 与论文实验收尾**：
   - 在 `qwen_coder + qwen_thinking`、`Harvard Madsys (freeinference + chutes)`、`lmcache-agentic-traces` 上按同口径跑 8 臂对比；
   - 按 [Experiments_Plan.md](file:///home/rain/MySglang/Heter-Bench/Experiments_Plan.md) 推进 M4（容量/QPS 扫描）与 I1–I3 可解释性绘图。
