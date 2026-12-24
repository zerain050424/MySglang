# HeterCache v2 实验方案与运行手册（`RealGPU_Experiments_Plan.md`）

> 本文档为 `/home/rain/MySglang`（分支 `main`）现行**唯一实验口径真源**，直接对应 [hw_profiles.py](file:///home/rain/MySglang/Heter-Bench/M2/hw_profiles.py)、[run_realgpu.py](file:///home/rain/MySglang/Heter-Bench/M2/run_realgpu.py)、[analyze_m2.py](file:///home/rain/MySglang/Heter-Bench/M2/analyze_m2.py) 与 [run_enflame_suite.sh](file:///home/rain/MySglang/Heter-Bench/M2/run_enflame_suite.sh)。

---

## 一、 硬件与模型物理参数口径（纯解析 Roofline，统一原生 FP8）

统一采用 **单卡 `NVIDIA H100-80GB SXM5`**（原生 FP8 Tensor Core：80 GiB HBM3、`1,979 TFLOPS` dense FP8、`3,350 GB/s` 带宽）、**零 CPU offload**、**FP8 权重 + FP8 KV Cache**、统一静态显存池占比 **`mem_fraction_static = 0.80`**（总静态池 `64.00 GiB`），构成最干净的跨模型规模对照组：

### 1.1 解析推导公式

1. **单 Token KV 显存占用（GQA + FP8 KV，$b_{\text{kv}} = 1\text{ B}$）**：
   $$\text{KV}_{\text{tok}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{kv}}$$
2. **纯 GPU 可用 KV Cache 容量（Tokens）**：
   $$C_{\text{KV}}(f) = \left\lfloor \frac{(\text{VRAM}_{\text{GiB}} \cdot f - W_{\text{GiB}}) \cdot 2^{30}}{\text{KV}_{\text{tok}}} \right\rfloor$$
3. **基准 Prefill 线性吞吐 $v_0$（$\eta_{\text{gemm}} = 0.50$）**：
   $$v_0 = \frac{\text{TFLOPS}_{\text{FP8,dense}} \cdot \eta_{\text{gemm}}}{2 \cdot N_{\text{non-emb}}}$$
4. **有效注意力交叉长度 $L_{\text{cross}}$（$\eta_{\text{attn}} / \eta_{\text{gemm}} = 0.50$）**：
   $$L_{\text{cross}} = 0.50 \cdot \frac{2 \cdot N_{\text{non-emb}}}{4 \cdot n_{\text{layers}} \cdot d_{\text{model}}}$$
5. **Decode 单步速度（Memory-Bandwidth Bound，$\eta_{\text{bw}} = 0.75$）**：
   $$\text{TPOT} \approx \frac{W_{\text{model}}}{\text{BW}_{\text{GPU}} \cdot \eta_{\text{bw}}}, \qquad v_{\text{decode}} = \frac{1}{\text{TPOT}}$$

### 1.2 两套锁定 Profile（`DEFAULT_V2_PROFILES`）

| 参数项 | **`h100_qwen25_14b_fp8`** | **`h100_qwen25_32b_fp8`** |
|---|---|---|
| **GPU 型号** | NVIDIA H100-80GB SXM5 (80 GiB HBM3) | NVIDIA H100-80GB SXM5 (80 GiB HBM3) |
| **推理模型** | Qwen2.5-14B-Instruct (FP8) | Qwen2.5-32B-Instruct (FP8) |
| **结构 ($L, d, n_q, n_{kv}, d_h$)** | `48, 5120, 40, 8, 128` | `64, 5120, 40, 8, 128` |
| **参数量（总 / 非嵌入）** | `14.77B / 13.21B` | `32.76B / 31.20B` |
| **FP8 权重 $W_{\text{GiB}}$** | `15.20 GiB` | `31.94 GiB` |
| **可用 KV 显存（`f=0.80`）** | `48.80 GiB` | `32.06 GiB` |
| **单 Token KV（FP8）** | `96 KiB` (`98,304 B`) | `128 KiB` (`131,072 B`) |
| **KV 容量 `capacity`（主表 `f=0.80`）** | **`533,026` tok** | **`262,635` tok** |
| **Prefill 速率 $v_0$** | **`37,453` tok/s** | **`15,857` tok/s** |
| **有效交叉长度 $L_{\text{cross}}$** | **`13,438` tok** | **`23,804` tok** |
| **Decode 速率 $v_{\text{decode}}$** | **`153.9` tok/s** | **`73.3` tok/s** |
| **批基础开销 `prefill_base_s`** | `0.003 s` | `0.003 s` |

- **容量扫描 $f \in \{0.5, 0.6, 0.7, 0.8, 0.9\}$ 精确池大小**（由 `capacity_for_mem_fraction` 计算）：
  - `14B`：`270,882` | `358,263` | `445,644` | **`533,026`**（主表锚点） | `620,407` tok
  - `32B`：`66,027` | `131,563` | `197,099` | **`262,635`**（主表锚点） | `328,171` tok
- **超参冻结口径**：`HeterCache` 的 `l_cross_tokens` 自动采用模型物理常数（14B=`13,438`，32B=`23,804`）；其余超参（`p0=0.2`, `T_cold=120s`, `eps=1.0s`, `gamma=1.0`, `ghost_ratio=1.0`）跨模型、跨数据集全局锁定，零按数据集调参。

> 注：`hw_profiles.py` 中保留 `rtx5090_qwen25_7b_fp8` 仅作历史脚本向后兼容，不进入 v2 正式实验。

---

## 二、 仿真引擎与对比基线口径

| 配置项 | 锁定取值 | 说明 |
|---|---|---|
| **调度与 Prefill** | `schedule_policy="lpm"`, `chunked_prefill_size=8192`, `max_prefill_tokens=131072` | 对齐 SGLang 生产默认 |
| **页粒度 `page_size`** | `16` tokens（`ShareGPT` / `Bailian` / `Heter-Mix`）；`512`（若单独运行 `Mooncake`） | 严格对齐块语义 |
| **超长请求处理** | `oversize="skip"` | — |
| **对比基线** | `lru`, `fifo`, `tlru`, `slru`, `lfu`, `heter_cache`, `opt` | **保持框架内置基线源码零改动**；`opt` 跑 3 轮固定点迭代（默认 `Heter-Mix` 必跑，`OPT_BAILIAN=1` 可选） |
| **基线命名与诚实口径** | `T-LRU` = NeurIPS'25 Tail-Optimized Caching (`threshold=2048`)；`SLRU` = 框架原生实现（无 protected 上限，原始结果如实报告） | **严禁**任何 `HIT_OVERRIDE` 或 `CAP_SHIFTED` |
| **确定性铁律** | `seed=0`, `PYTHONHASHSEED=0`, `PYTHONDONTWRITEBYTECODE=1`, 单线程 BLAS/PyTorch | `done.json` 与 `run_meta.json` 自动记录 `git_sha` |

---

## 三、 工作负载与统一稳态校准（`rho_mode="quad"`, `rho_eff=0.65`）

| 数据集 | Trace 文件 | 原始规模 | 14B 校准口径 | 32B 校准口径 |
|---|---|---|---|---|
| **`ShareGPT`** | `SharedGPT-multi-turn/Qwen2.5-7B-Instruct/ShareGPT_cleaned_valid_deduplicated_session_data.jsonl` | 闭环 `min_turns=1`，57,519 会话 / 197,449 请求，`lognormal(μ=4.15, σ=0.971)` | Little's Law $T_{\text{res}}\approx 60\text{s}$: **`λ=2.13 sess/s`** | Little's Law $T_{\text{res}}\approx 60\text{s}$: **`λ=1.05 sess/s`** |
| **`Bailian`** | `m2/processed/bailian_ab_mix.jsonl` | 开环，183,223 会话 / 215,858 请求，`T_span=7,200 s` | `affinity` **`K=2`**（~108k reqs，$\rho_{\text{eff}}\approx 0.56$） | `affinity` **`K=4`**（~54k reqs，$\rho_{\text{eff}}\approx 0.62$） |
| **`Heter-Mix`** | `m2/processed/heter_omni_mix.jsonl` | 开环 7 源 / 9 子流（含 Mooncake），26,531 会话 / 41,076 请求，`T_span=1,800 s` | `affinity` **`K=13`**，**5 分片 `mod=0..4`**（池化 ~15.8k reqs） | `affinity` **`K=24`**，**5 分片 `mod=0..4`**（池化 ~8.6k reqs） |

> 按二次有效算力 $\rho_{\text{eff}} = 0.65$ 统一校准，避免旧版高负载队列雪崩；通过 `affinity` 多分片保留 100% 原始真实轮间间隔并放大深轮次样本量，同时支持计算跨分片 `mean ± std`。

---

## 四、 实验矩阵（`E1–E4`）与同源锚定不变式

**硬性不变式**：`E1` 主表、`E2` 的 `f=0.8`、`E3` 的 `rho_eff=0.65` 与 `E4` 的 `full` 严格复用**同一 trace 实例、同一容量、同一 `target_rho=anchor_rho=0.65` 与同一 `git_sha`**。

| 实验组 | 覆盖范围 | 臂 / 变体 | 默认分片 | 锚定关系 |
|---|---|---|---|---|
| **`e1_main`** | `{14B, 32B} × {ShareGPT, Bailian, Heter-Mix}` | 6 在线 + `opt`（`Heter-Mix` 默认；`OPT_BAILIAN=1` 可选） | `Heter-Mix`: `0,1,2,3,4`；其余 `0` | 全局唯一基准锚点 |
| **`e2_cap_sweep`** | `{14B, 32B} × Heter-Mix × f ∈ {0.5, 0.6, 0.7, 0.8, 0.9}` | 6 在线 | `MODS_SWEEP=0,1,2` | `f=0.80` 对齐 `e1_main` |
| **`e3_rho_sweep`** | `{14B, 32B} × Heter-Mix × ρ_eff ∈ {0.40, 0.55, 0.65, 0.80, 0.90}`（固定 `K`, $\alpha=0.65/\rho_{\text{eff}}$） | 6 在线 | `MODS_SWEEP=0,1,2` | `ρ_eff=0.65` 对齐 `e1_main` |
| **`e4_ablation`** | `H100-32B × {Heter-Mix, Bailian}` | `full`, `wo_stage0_gate`, `wo_ghost_split`, `wo_survival_priv`, `wo_depth_cost` | `Heter-Mix`: `0,1,2,3,4`；`Bailian`: `0` | `full` 对齐 `e1_main` |

---

## 五、 指标体系与产物映射

1. **核心 5 指标**（由 [analyze_m2.py](file:///home/rain/MySglang/Heter-Bench/M2/analyze_m2.py) 严格从 `records.jsonl` 计算）：
   - `hit_rate_pct`（Token Hit Ratio %）
   - `compute_savings_ratio_pct`（CSR%，零仿真开销精确二次代价加权：$\sum_r (h_r + h_r^2 / 2L_{\text{cross}}) / \sum_r (L_r + L_r^2 / 2L_{\text{cross}})$）
   - `ttft_p50_ms / ttft_p90_ms / ttft_p99_ms`（同步拆分输出 `wait_p90_ms` 与 `recomp_p90_ms`）
   - `whole_chain_loss_pct`（WCL%）
   - `goodput_pct`（全量保留 `200 / 500 / 1000 / 2000 / 5000 ms` 五档，绘制多阈值 Goodput 曲线）
2. **分桶诊断**：`by_turn`（`1 / 2-3 / 4-7 / 8+`）、`by_deep_turn`（`1 / 2-3 / 4-7 / 8-15 / 16+`）、`by_gap`（`<10s / 10-60s / 60-300s / >300s`）。
3. **系统运行时开销**：`overhead_summary.json`（`evict / insert / match_prefix` P50/P99 µs、占 Prefill 总时长 %、元数据占 GPU KV HBM %），自动汇总进 `REPORT.md` 的 **Runtime Overhead Summary** 表。
4. **输出目录**：
   - 大体积逐请求原始产物：`$RECORDS_ROOT/<group>/`（默认 `/root/eval_data/realgpu_eval_v2/<group>/`）
   - 轻量聚合与出图产物：`Heter-Bench/RealGPU_Results_v2/<group>/`（含 `summary.json`, `summary_pooled.json`, `buckets.json`, `buckets_pooled.json`, `cdf_samples.json`, `overhead_summary.json`, `telemetry_summary.json`, `tables.csv`, `run_meta.json`, `REPORT.md`）与 `figures/`。

---

## 六、 CPU 服务器运行与校验步骤

> 不在文档中保存任何服务器 IP 或密码。

0. **环境安装与自检**（[setup_env.sh](file:///home/rain/MySglang/Heter-Bench/setup_env.sh)，服务器仓库根为 `~/code/HeterCache/MySglang`）：
   ```bash
   bash Heter-Bench/setup_env.sh --apt   # uv venv → 19 个依赖 → native_hash → 解压 trace → 自检
   source Heter-Bench/sim_env.sh         # 导出 PYTHON / TRACE_ROOT / RECORDS_ROOT / WORKERS
   ```
   虚拟环境建在 `$REPO/.venv`（`~/code/HeterCache/MySglang/.venv`）；**不要**在 venv 里装 `transformers`（sglang 导入链会去调它，版本不对直接报错；仿真用 `bootstrap` 替身兜）。
1. **上传与解压数据**：本地备份包位于 `Heter-Bench/TaskData/traces4.tar.gz`（259 MB，SHA-256：`651eff1eb02168ea76268b5365646f138bd91db0cdfd1978e8a30a40f5aeb18e`），解压至 `$TRACE_ROOT`（默认 `/root/eval_data/traces`）。
2. **本地 / 远端单元测试**：
   ```bash
   pytest Heter-Bench/M2/tests/ -v
   ```
3. **执行 v2 实验套件（[run_enflame_suite.sh](file:///home/rain/MySglang/Heter-Bench/M2/run_enflame_suite.sh)）**：
   ```bash
   cd Heter-Bench/M2
   ./run_enflame_suite.sh pilot   # 先测单核/并行耗时
   WORKERS=12 MODS_MAIN=0,1,2,3,4 MODS_SWEEP=0,1,2 ./run_enflame_suite.sh all
   # 若 pilot 显示 Bailian OPT 耗时可接受，追加 OPT_BAILIAN=1
   ```
   支持分步执行与断点续跑：`pilot` / `e1` / `e2` / `e3` / `e4` / `plot` / `all`（默认均带 `--resume`）。
