# HeterCache 项目交接与任务衔接指南（`TaskGuide.md`）

> 本文档供新开启的 Agent 会话快速接手当前工作。阅读本文档 + 仓库根目录 [AGENTS.md](file:///home/rain/MySglang/AGENTS.md) 即可直接无缝衔接，无需翻找历史对话。

---

## 一、 当前分支、环境拓扑与硬性约束

### 1. 代码分支状态（本地 & 远程均为 `W1-NEW-OPT`）
- **本地工作区**：`/home/rain/MySglang`，分支 `W1-NEW-OPT`（基于 `W1-NEW` `2149f1c` 切出，暂未 push 到 GitHub `Mysglang-remote`）。
- **远程计算服务器**：AutoDL 容器（`NVIDIA GeForce RTX 4080 32GB`，宿主机 `nproc=128`，**容器 cgroup 配额 16 核**，`503 GiB RAM`），仓库路径 `/root/MySglang`，分支 `W1-NEW-OPT`。

### 2. 必须遵守的运行铁律
1. **单线程 PyTorch 铁律**：远程宿主机 `nproc=128` 但容器配额仅 16 核，多进程仿真时**必须**在环境与进程内设置：
   ```bash
   OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
   ```
   并在 worker 内调用 `torch.set_num_threads(1)`，否则 8 个 worker × 64 线程 = 512 线程锁竞争会导致 5–10× 严重降速。
2. **远程磁盘铁律**：远程 `/` 系统盘仅剩 **~3.0 GB（91% 满）**；所有原始数据、处理产物、大体积 `records.jsonl` 与日志**必须写入数据盘 `/root/autodl-tmp/`**（剩余 ~33 GB），并通过软链挂载到 `Heter-Bench/TaskData/`。
3. **本机无 `torch` 完整链**：本地跑纯逻辑单测请用 stub 加载（参考 `test/manual/test_w1_new_opt_switches.py`）并加 `PYTHONDONTWRITEBYTECODE=1`；完整仿真统一在远程 `/root/miniconda3/bin/python3` 运行。
4. **外网下载通道**：GitHub LFS 文件必须用 `https://media.githubusercontent.com/media/...`；Hugging Face 文件在远程必须用 `https://hf-mirror.com/...`。

---

## 二、 策略源码与仿真器位置地图

### 1. 核心淘汰策略（`python/sglang/srt/mem_cache/`）
- **统一策略入口与工厂表**：[evict_policy.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/evict_policy.py)
  - 包含全部 8 臂：`LRUStrategy`、`FIFOStrategy`、`SLRUStrategy`、`LFUStrategy`、`S3FIFOStrategy`、`TLRUStrategy`、`OPTStrategy`、`HeterCacheStrategy`。
  - Stage 0 准入判据 `HeterCacheStrategy.is_one_shot` 位于第 `561–580` 行（`W1-NEW-OPT` 新增开关 `share.one_shot_include_struct`）。
- **HeterCache 模块群**（`python/sglang/srt/mem_cache/heter_cache/`）：
  - [utils.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/utils.py)：`SessionRegistry`（在线盲测分类器）、`ShareParams`（含 `one_shot_include_struct`）、`RegretGateParams`（含 `struct_share_scale_max`）。
  - [selector.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/selector.py)：两阶段流水线编排（Stage 0 `one_shot` → Stage 1 `PricedFallback`）。
  - [override.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/override.py)：Stage 1 `PricedFallback`（时间尺度归一化 `_effective_lat` + 尾延迟后悔放大链形定价 + `W1-NEW-OPT` 新增 `struct` 跨会话共享度时间尺度调节）。
  - [regret_gate.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/regret_gate.py)：单向尾延迟后悔门 $R_q^{\text{tail}} \to S_q$。
  - [node_share.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/node_share.py)：跨会话共享账本（`share_sessions` 按会话去重计数）。
  - [radix_cache.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/radix_cache.py)：`HeterCacheRadixCache` 执行层。
  - [bench_bridge.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/bench_bridge.py)：观测接缝（对接 `Heter-Bench/profile/`）。
- **核心设计文档与论文实验总纲**：
  - [Design.md](file:///home/rain/MySglang/Heter-Bench/Design.md)、[Experiments_Plan.md](file:///home/rain/MySglang/Heter-Bench/Experiments_Plan.md)。

### 2. 离线前缀缓存仿真器（`sim/`）
- [sim/core/config.py](file:///home/rain/MySglang/sim/core/config.py)：`SimConfig` 与 `build_policy_config`（已支持 `heter_cache` 的 `policy_config` 深度合并）。
- [sim/drivers/engine.py](file:///home/rain/MySglang/sim/drivers/engine.py) & [sim/simulator.py](file:///home/rain/MySglang/sim/simulator.py)：`EngineScheduler`（同时支持闭环 `run_engine` 与**开环静态时间戳** `run_engine_open_loop`）。
- [sim/workload/m2_trace.py](file:///home/rain/MySglang/sim/workload/m2_trace.py)：M2 紧凑 block-hash JSONL 加载器（按 `[hash_id + 1] * seg_len` 确定性展开，安全低于 `OUTPUT_SENTINEL_BASE = 1<<30`）。
- [sim/analysis/opt_map.py](file:///home/rain/MySglang/sim/analysis/opt_map.py)：Belady OPT 固定点时间轴构建。

---

## 三、 已有数据集全景（特征、规模与路径）

### 1. 受控异构基准负载（均已生成于远程 `/root/MySglang/Heter-Bench/`）

| 数据集 | 路径 | 规模与构成 | 核心特征 |
|---|---|---|---|
| **`exp3` 四格** | `TaskData/exp3/{scan,struct,chat,agentic}/` | 每格 ~25M prompt tokens | 4 类业务并发，每格一类占优 ≥60%（`chat` $T_{50}\approx 118\text{s}$，`agentic` $T_{50}\approx 6.1\text{s}$） |
| **`drift3` 相位漂移** | `TaskData/drift3/` (`bg_{05,10,20}.yaml`) | Warmup→P1(`struct`)→P2(`chat`)→P3(`agentic`)→Cooldown | 非平稳相位轮转 + 0.5×/1×/2× 单轮背景冲刷 |
| **`tail-stress`** | [build_tail_stress.py](file:///home/rain/MySglang/Heter-Bench/mixexp/tools/build_tail_stress.py) 动态生成 | 1,700 请求，`cap=198k` | `hot`(3s) + `warm`(45s, 12k 私有链) + `cold`(7k 模板 + 1k 私有)，专测 LRU 整链剥穿导致 P90 劣化 |
| **`FrequenceExp`** | `FrequenceExp/data/{A1,A2,B,sweep_A2_a*}/` | 每组 ~25M tokens（`A2` 23,164 reqs、`B` 21,141 reqs） | `A1/A2` 为 Zipf 模板+单轮冲刷；`B` 为 60% 模板 + 40% 真实 `apps/chat/agentic` 异构混合 |

### 2. 已落盘工业生产 Trace（远程 `/root/autodl-tmp/TaskData/m2_traces/`，软链 `Heter-Bench/TaskData/m2`）

> 详细画像见 [m2_data_profile.md](file:///home/rain/MySglang/Heter-Bench/m2_data_profile.md)，构建工具为 [download_m2_traces.sh](file:///home/rain/MySglang/Heter-Bench/mixexp/tools/download_m2_traces.sh) 与 [build_m2_traces.py](file:///home/rain/MySglang/Heter-Bench/mixexp/tools/build_m2_traces.py)。

| 数据集 | 预处理文件 | 规模 / 时长 / QPS | 无限缓存命中率 / 5m 峰值工作集 | 统计特征与异质性判断 |
|---|---|---|---|---|
| **Mooncake FAST'25** | `processed/mooncake_mix.jsonl` | 35,639 reqs (`conv` 12k + `tool` 23.6k) / 3,537s / 10.1 req/s | `48.86%` / `21.09M` tokens (`blk=512`) | **70.6% 单轮**；$f\ge 32$ 共享块占 21.5%（重用率 99.97%，$\Delta t$ P50=0s）；$\rho(f,\Delta t\mid f\ge 2)=-0.79$，**强共享前缀/频率主导** |
| **Qwen-Bailian (`A+B`)** | `processed/bailian_ab_mix.jsonl` | 215,858 reqs (`traceA` 43k + `traceB` 172.8k) / 7,200s / 30.0 req/s | `55.43%` / `7.60M` tokens (`blk=16`) | **92.2% 单轮**（`traceB` API 占 80.1%）；$f\ge 32$ 占 33.0%（重用率 99.71%，$\Delta t$ P50=1.2s）；$\rho(f,\Delta t\mid f\ge 2)=-0.85$，**极强频率主导**；因果 `session_id` 还原对拍原生 `parent_chat_id` Recall=`97.43%` |

### 3. 待拉取的高异质性扩展工业 Trace（已编写独立执行手册）
- 执行手册：[Heter-Bench/M2/load_data.md](file:///home/rain/MySglang/Heter-Bench/M2/load_data.md)（共 9 个文件，总计 **~2.84 GB**，全部落盘至 `/root/autodl-tmp/TaskData/m2_traces/raw/`）：
  1. `qwen_coder_blksz_16.jsonl`（132.1 MB）+ `qwen_thinking_blksz_16.jsonl`（27.9 MB）：阿里百炼编程 Agentic + 长推理思考；
  2. `harvardMadsys/2026_prefixcache`：`freeinference.lcp.zst`（76.0 MB，Coding/Agent）+ `chutes.lcp.zst`（232.3 MB，Chat/Roleplay）；
  3. `zeelHz/lmcache-agentic-traces`：5 个 Parquet 分片（2.37 GB，SWE-bench/GAIA 多步私有长链 Agent）。

---

## 四、 已完成实验与核心量化结果

### 1. 论文可解释性第一板块：Frequency 信号剖析（已完成）
- **宏观策略对照**：[FrequenceExp/result/report.md](file:///home/rain/MySglang/Heter-Bench/FrequenceExp/result/report.md)
  - `A2`（模板 + 单轮冲刷）与 `sweep_A2_a0`（$\alpha=0$ 均匀分布）：`LFU/SLRU/S3-FIFO` 领先 `LRU` `+11.76pp ~ +15.39pp` → 证明收益主要来自过滤 `freq=1` 一次性冲刷。
  - `B`（异构多轮混合）：`LFU` 把 `chat` 命中率从 `72.74%` 打崩到 **`14.56%`**（整链丢失 **`74.1%`**），总分反被 `LRU` 反超；`HeterCache` 全面领先。
- **微观策略无关信号剖析**：[analyze_freq_signal.py](file:///home/rain/MySglang/Heter-Bench/FrequenceExp/analyze_freq_signal.py) → [freq_signal_analysis.md](file:///home/rain/MySglang/Heter-Bench/FrequenceExp/result/freq_signal_analysis.md)
  - 三大数据集均存在显著 `f=1 → f>=2` 准入阶跃（`FrequenceExp-B`: `22.1%→94.4%`；`Mooncake`: `22.8%→74.8%`；`Bailian`: `18.2%→85.2%`，其中 `traceB` $f=1$ 仅 `2.8%`）。
  - `FrequenceExp-B` `chat` 轨呈现典型**生命周期悖论**：未来重用率随 $f$ 单调下跌（`83.4% → 80.8% → 76.0% → 61.2% → 60.1%`），$f\ge 2$ 内 `Spearman ρ(f, reuse)` 仅 **`0.223`**。

### 2. M2 双工业 Trace 对比（Mooncake 8/8 臂、Bailian 7/8 臂已完成）
- **脚本与报告**：[run_m2.py](file:///home/rain/MySglang/Heter-Bench/M2/run_m2.py)、[analyze_m2.py](file:///home/rain/MySglang/Heter-Bench/M2/analyze_m2.py)、[MOONCAKE&BAILIAN.md](file:///home/rain/MySglang/Heter-Bench/M2/MOONCAKE&BAILIAN.md)。
- **核心发现**：
  - **Mooncake**：`s3_fifo 26.40%` > `lfu 26.25%` > `heter_cache 26.09%` > `lru 25.58%`（`opt 33.27%`）；但 `heter_cache` 在深多轮 `Turn=8+`（`33.05%`）与 `Gap 60–300s`（`16.04%`）居全在线策略第一。
  - **Bailian**：`s3_fifo 39.02%` > `lfu 38.26%` > `slru 37.97%` > `heter_cache 33.84%` ≈ `lru 33.82%` > `tlru 31.32%`（`opt` 因实例重启未落盘）。
  - **TTFT 拆解**：在当前吞吐下排队等待 `Wait P90` 占 TTFT P90 的 **98.6%–99.99%**，故全局 `Hit%` 差距被饱和 FCFS 队列剧烈放大。

### 3. `W1-NEW-OPT` 策略优化消融（[run_opt_ablation.py](file:///home/rain/MySglang/Heter-Bench/M2/run_opt_ablation.py)）

| 基准组 | 原 `heter_cache` | `v1` (`+STRUCT进Stage0`) | `v1_p0` (`+承压0s`) | **`v2` (`+struct共享度×4`)** | 结论 |
|---|---:|---:|---:|---:|---|
| `FrequenceExp-A2` | `54.68%` (121.8ms) | **`59.16%`** (93.7ms) | `59.15%` | `59.15%` | **`+4.48pp`，追平 `S3-FIFO`** |
| `FrequenceExp-B` | `65.64%` (245.4ms) | `68.59%` (171.5ms) | `68.66%` | **`68.95%`** (161.7ms) | **`+3.31pp`，P90 降 34.1%** |
| `exp3/chat` | `64.15%` (125.8ms) | `64.33%` (122.2ms) | `63.40%` | **`65.34%`** (118.5ms) | **`+1.19pp`，零退化反增** |
| `M2 Mooncake` | `26.09%` (WCL 0.88%) | `26.10%` (0.85%) | **`26.19%`** (0.63%) | `26.14%` (0.74%) | 整链丢失降 28% |
| `M2 Bailian` | `33.84%` (WCL 9.30%) | `34.77%` (7.92%) | `34.83%` (7.90%) | **`34.98%`** (8.01%) | **`+1.14pp`，反超 `LRU`，仍差 `S3-FIFO` 4.04pp** |

---

## 五、 下一步衔接任务清单（供新会话直接开干）

1. **接入高异质性新工业 Trace**：
   - 待下游 Agent 按 [load_data.md](file:///home/rain/MySglang/Heter-Bench/M2/load_data.md) 拉完 9 个原始文件后，立刻用 `analyze_freq_signal.py` 对 **`qwen_coder + qwen_thinking + traceA`** 以及 **`Harvard Madsys (freeinference + chutes)`** 做异质性画像，构建真正具有多时间尺度异质性的工业 M2 基准。
2. **算法侧关键缺口（攻克频率主导负载最后 `4pp`）**：
   - 在 `W1-NEW-OPT` 上为 Stage 0 增加一个极轻量的 **Ghost Queue（幽灵指纹环表）**：记录近期被 Stage 0 排空节点的哈希，二次到达时直接豁免进入 Stage 1（纯二元准入记忆，不用于 Stage 1 频次排序），有望在保持异构多轮压倒性优势的同时在 `Bailian` 上追平/反超 `S3-FIFO`。
3. **补齐收尾项与后续论文实验**：
   - 补跑 `tail-stress` 消融（传入 `SIM_REPO=/root/MySglang`）与 `bailian/opt`；
   - 按 [Experiments_Plan.md](file:///home/rain/MySglang/Heter-Bench/Experiments_Plan.md) 推进 M4（容量/QPS 扫描）与 I1–I3 可解释性绘图数据导出。
