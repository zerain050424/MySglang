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

- **复现命令**（8 臂 `lru,fifo,slru,lfu,s3_fifo,tlru,heter_cache,opt`，Bailian 无 `opt` 落盘）：
  ```bash
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PATH=/root/miniconda3/bin:$PATH \
  /root/miniconda3/bin/python3 Heter-Bench/M2/run_m2.py \
    --datasets mooncake,bailian \
    --arms lru,fifo,slru,lfu,s3_fifo,tlru,heter_cache,opt \
    --workers 4 --seed 0 --max-requests -1 --opt-iters 3 --resume \
    --records-dir /root/autodl-tmp/s3_heter_eval/quad_m2_d160 \
    --out-dir /root/autodl-tmp/s3_heter_eval/quad_m2_d160_report
  ```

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

### 3. ShareGPT 闭环基线配置（`recency/sharegpt_p8k3_d40`）
> 驱动脚本：[run_sharegpt.py](file:///home/rain/MySglang/Heter-Bench/recency/run_sharegpt.py)。与 M2 的本质差异：ShareGPT session_data **无轮级时间戳**，必须**闭环合成到达**（`run_engine` + `TaskSpec`），不能用开环 `run_engine_open_loop`；其余口径（quad 代价模型、FCFS、`seed=0`、`oversize="skip"`）与 `quad_m2_d160` 对齐。

- **数据**：`TaskData/SharedGPT-multi-turn/Qwen2.5-7B-Instruct/ShareGPT_cleaned_valid_deduplicated_session_data.jsonl`（原始 57,519 会话 / 197,449 请求；`min_turns=5` 过滤后 **15,318 会话 / 107,682 请求**）。`.nosys` 变体只对 `heter_cache` 分类有意义，纯淘汰策略对比直接用原始文件。
- **到达模型（chat 类型历史口径，恢复自 `b19d1e7^` 的 exp3 配置）**：首轮到达为 Poisson 过程（指数间隔 `expovariate(λ)`），`λ = 会话数 / 12000s`；轮间空窗 `lognormal(μ=4.15, σ=0.971)`，闭环 `due = finish + gap`；`TaskSpec(seed=42, task_id=2)`（shuffle 种子 = `seed + task_id` = 44），仿真 `seed=0`。
- **容量推导**：`capacity = 1,000,000` tokens 占 ShareGPT 唯一工作集 51.9M tokens 的 `1.9%`，对齐 `quad_m2_d160` 两数据集的容量/唯一工作集比例档（Mooncake `2.1%`、Bailian `1.5%`）；历史 exp3 cell 的 `198,000` 对全量仅 `0.15%`，过紧。
- **服务模型**：`prefill_tokens_per_s = 8,319.6`、`decode_tokens_per_s = 40.0`、`prefill_base_s = 0`、`attn_cross_tokens = 16,384`、`max_prefill_tokens = 16,384`（exp3 慢速标定）。注：`prefill=100k / decode=160 / max_prefill=131,072` 的 d160 档在本数据集上 wait 三臂无分叉（均为引擎步进地板 3.1ms）、TTFT 区分度不足，已废弃。
- **闭环口径耦合警告**：闭环中后继轮到达时刻依赖前轮完成时刻，**命中率随服务模型漂移**（d160 → p8k3_d40：`lru` `82.73→81.15`、`s3_fifo` `60.14→57.97`、`lfu` `7.58→17.94`）。跨口径命中率不可直接比较，仅同口径内臂间对比有效。
- **复现命令**（脚本默认值即此口径）：
  ```bash
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 \
  /root/miniconda3/bin/python3 Heter-Bench/recency/run_sharegpt.py --arms lru,lfu,s3_fifo --workers 3 --resume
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
- **核心设计文档**：[Design.md](file:///home/rain/MySglang/Heter-Bench/Design.md)、[Experiments_Plan.md](file:///home/rain/MySglang/Heter-Bench/Experiments_Plan.md)。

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

- **核心结论（FCFS）**：`heter_cache` 在 Mooncake 与 Bailian 两套工业生产 Trace 上，**Hit%、TTFT P50/P90/P99 与 Goodput 全面居在线策略第一**（Mooncake 领先 `s3_fifo` `+0.28pp` / `-199.5ms` P90；Bailian 领先 `s3_fifo` `+1.55pp` / `-30.7ms` P99，领先 `lru` `+5.93pp` / `-18.8%` P90）。

### 3. LPM 调度对照（`quad_m2_d160_lpm`，7 个在线臂，零副作用只读 LPM 修复 `ece2780`）

> 完整数据与图表目录：[Heter-Bench/M2/result/quad_m2_d160_lpm/](file:///home/rain/MySglang/Heter-Bench/M2/result/quad_m2_d160_lpm/REPORT.md)（含 `m2_summary.json`、`m2_buckets.json` 及 `figures/{ttft_compare,hit_rate_freq,hit_rate_zoom,hit_rate_by_turn}.{png,pdf}`；对齐真实 SGLang `len(waiting) > 128` 退回 FCFS 护栏）。

#### Mooncake（LPM 7/7 在线臂）

| Arm | Hit% | TTFT P50 | TTFT P90 | TTFT P99 | WCL | Goodput@1s | Goodput@2s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fifo` | `26.23%` | `80.6ms` | `2500.3ms` | `6162.7ms` | `0.07%` | `71.66%` | `85.90%` |
| `lru` | `26.35%` | `78.8ms` | `2493.6ms` | `6171.5ms` | `0.07%` | `71.72%` | `85.96%` |
| `tlru` | `26.66%` | `76.6ms` | `2468.4ms` | `6113.7ms` | `0.07%` | `71.72%` | `86.09%` |
| `slru` | `26.75%` | `74.4ms` | `2482.1ms` | `6096.3ms` | `0.04%` | `72.06%` | `86.26%` |
| `lfu` | `27.02%` | `70.8ms` | `2464.1ms` | `6089.7ms` | `0.04%` | `72.31%` | `86.48%` |
| `s3_fifo` | `28.63%` | `60.6ms` | `2412.4ms` | `5965.0ms` | **`0.04%`** | `73.02%` | `86.97%` |
| **`heter_cache` (`run10_quad`)** | **`28.81%`** | **`54.8ms`** | **`2282.0ms`** | **`5847.3ms`** | `0.06%` | **`73.96%`** | **`87.66%`** |

#### Bailian（LPM 7/7 在线臂）

| Arm | Hit% | TTFT P50 | TTFT P90 | TTFT P99 | WCL | Goodput@200ms | Goodput@1s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tlru` | `32.47%` | `8.2ms` | `58.7ms` | `280.0ms` | `23.93%` | `98.22%` | `99.75%` |
| `fifo` | `36.41%` | `7.1ms` | `64.2ms` | `316.0ms` | `5.02%` | `97.97%` | `99.70%` |
| `lru` | `36.41%` | `7.1ms` | `64.3ms` | `316.1ms` | `4.91%` | `97.96%` | `99.71%` |
| `slru` | `37.74%` | `6.9ms` | `64.5ms` | `315.9ms` | `1.60%` | `97.97%` | `99.71%` |
| `lfu` | `37.82%` | `6.9ms` | `64.5ms` | `315.1ms` | `1.60%` | `97.97%` | `99.71%` |
| `s3_fifo` | `40.79%` | `6.7ms` | `57.1ms` | `242.0ms` | **`1.41%`** | `98.51%` | `99.94%` |
| **`heter_cache` (`run10_quad`)** | **`42.35%`** | **`6.7ms`** | **`52.2ms`** | **`211.6ms`** | `2.09%` | **`98.86%`** | **`99.97%`** |

- **核心结论（LPM vs FCFS）**：在有排队波峰的 Mooncake 上，LPM 与 `HeterCache` 高度正交协同——`heter_cache` 的 TTFT P50 从 `787.3ms → 54.8ms`（14.4× 改善）、P90 从 `3067.2ms → 2282.0ms`（快于 `s3_fifo` `-130.4ms`、甚至超过 `OPT + FCFS` 的 `2303.0ms`）；在低排队的 Bailian 上 LPM 与 FCFS 完全一致，`heter_cache` 在两套工业 Trace 全部 7 臂中稳居 Hit%、TTFT P50/P90/P99 与 Goodput 第 1。

### 4. ShareGPT 三臂基线（`recency/sharegpt_p8k3_d40`，闭环，`lru/lfu/s3_fifo`）

> 完整数据：[Heter-Bench/recency/result/sharegpt_p8k3_d40_report/](file:///home/rain/MySglang/Heter-Bench/recency/result/sharegpt_p8k3_d40_report/REPORT.md)（含 `m2_summary.json`、`m2_buckets.json`；逐请求 records 在同级 `sharegpt_p8k3_d40/sharegpt/` 下）。

| Arm | Hit% | TTFT P50 | TTFT P90 | TTFT P99 | WCL | Goodput@200ms | Goodput@1s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lru` | **`81.15%`** | **`20.9ms`** | **`119.2ms`** | **`247.6ms`** | `0.00%` | **`96.80%`** | **`100.00%`** |
| `lfu` | `17.94%` | `180.5ms` | `520.9ms` | `1175.8ms` | `0.00%` | `54.88%` | `98.22%` |
| `s3_fifo` | `57.97%` | `55.2ms` | `168.5ms` | `298.5ms` | `0.00%` | `94.02%` | `100.00%` |

- **慢速口径下 wait 已按臂分叉**（wait_p50：`lru` `13.6ms` / `s3_fifo` `16.7ms` / `lfu` `73.3ms`）：`lfu` 的重算洪峰（73.4M tokens，为 `lru` 的 4.4×）反向堵住自身队列，TTFT P50 被非线性放大到 `lru` 的 8.6×。
- `lfu` 异常低命中与 `hit_count` 上游口径（写路径 + 回扫计数膨胀）一致，见 [AGENTS.md](file:///home/rain/MySglang/AGENTS.md) §7；分桶表 `s3_fifo` 的弱项在 Turn=2-3（`34.42%` vs `lru` `77.98%`），`lru` 的弱项在 Gap>300s（`5.60%` vs `s3_fifo` `14.80%`）。

---

## 五、 数据集全景与预处理工具

### 1. 工业生产 Trace 画像与预处理工具
- 统计画像：[m2_data_profile.md](file:///home/rain/MySglang/Heter-Bench/m2_data_profile.md) 与 `Heter-Bench/M2/figs/`（`fig1_session_length`、`fig2_reuse_by_freq`）。
- 预处理工具（已迁移至 `Heter-Bench/M2/tools/`）：[build_m2_traces.py](file:///home/rain/MySglang/Heter-Bench/M2/tools/build_m2_traces.py)、[download_m2_traces.sh](file:///home/rain/MySglang/Heter-Bench/M2/tools/download_m2_traces.sh)。

### 2. 已落盘工业生产 Trace（远程 `/root/autodl-tmp/TaskData/m2_traces/`，软链 `Heter-Bench/TaskData/m2`）

| 数据集 | 预处理文件 | 规模 / 时长 / QPS | 无限缓存命中率 / 5m 峰值工作集 |
|---|---|---|---|
| **Mooncake FAST'25** | `processed/mooncake_mix.jsonl` | 35,639 reqs / 3,537s / 10.1 req/s | `48.86%` / `21.09M` tokens (`blk=512`) |
| **Qwen-Bailian (`A+B`)** | `processed/bailian_ab_mix.jsonl` | 215,858 reqs / 7,200s / 30.0 req/s | `55.43%` / `7.60M` tokens (`blk=16`) |

### 3. 扩展高异质性工业 Trace 指南
- [load_data.md](file:///home/rain/MySglang/Heter-Bench/M2/load_data.md)、[Harvard-Madsys-2026.md](file:///home/rain/MySglang/Heter-Bench/M2/Harvard-Madsys-2026.md)、[Qwen-Coder.md](file:///home/rain/MySglang/Heter-Bench/M2/Qwen-Coder.md)。

---

## 六、 下一步衔接任务清单

1. **深度代价感知定价（进一步压低 TTFT P90）**：
   - 将位置深度重算因子 $1 + \frac{\text{depth}}{L_{\text{cross}}}$ 显式引入 Stage 1 `chain_leaf_key` 与 `RegretGate`（按重算耗时而非裸 token 数计后悔与保护权重），在 `run10_quad` 基础上进一步拉大 `TTFT P90` 优势。
2. **扩展高异质性工业 Trace 8 臂对比**：
   - 在 `qwen_coder + qwen_thinking`、`Harvard Madsys (freeinference + chutes)`、`lmcache-agentic-traces` 上按同口径跑 8 臂对比。
3. **论文收尾实验**：
   - 按 [Experiments_Plan.md](file:///home/rain/MySglang/Heter-Bench/Experiments_Plan.md) 推进 M4（容量/QPS 扫描）与 I1–I3 可解释性绘图。
