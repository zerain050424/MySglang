# ACM TACO `§4 Evaluation` 实验章节设计蓝图（v2，`EVAL_SECTION_BLUEPRINT.md`）

> **核心叙事主线**：「**单一信号泛化性（近期性 + 频率性双极） → 强异质混合负载全面稳定最优（含 CSR% 与多阈值 SLO 曲线） → 容量/负载同口径敏感度 → 四机制同源锚定消融 → 运行时开销闭环**」。
> 全节规划为 **5 个小节 + 3 张表 + 8 张矢量图**。当前所有 v2 实验结果待 CPU 服务器跑完回填，**严禁预填未验证数字**（统一标记 `[TBD: v2 run]`）。

---

## 一、 核心研究问题（RQ1–RQ4）

- **RQ1（单一信号泛化性）**：在纯时间局部性人类对话（`ShareGPT`）与强跨会话模板频率负载（`Bailian`）两极边界上，`HeterCache` 是否能在**零按数据集调参**下保持稳健？
- **RQ2（强异质混合负载端到端收益）**：在 7 源 / 9 子流 `Heter-Mix`（含 Mooncake）上，`HeterCache` 能否在 **Token Hit%、Compute-Savings Ratio (CSR%)、P50/P90/P99 TTFT、WCL%、多阈值 SLO Goodput 曲线与深轮次保持率** 上全面领先在线基线并逼近 `Belady OPT`？
- **RQ3（显存预算与负载强度敏感度）**：在统一 FP8 口径下扫描静态池占比 $f \in [0.5, 0.9]$ 与有效二次负载 $\rho_{\text{eff}} \in [0.40, 0.90]$，`HeterCache` 是否全程稳健且在紧显存 / 高负载区间拉开差距？
- **RQ4（四机制正交归因与开销）**：在同源锚定的 `H100-32B` 消融上，**Stage 0 瞬态隔离（`wo_stage0_gate`）、GhostQueue 防饿死切分（`wo_ghost_split`）、生存函数滞留估计（`wo_survival_priv`）、二次深度重算代价（`wo_depth_cost`）** 各自贡献了多少收益？策略热路径 CPU 延迟与元数据显存占比是否可忽略？

---

## 二、 章节结构与论证要点（§4.1–§4.5）

### §4.1 Experimental Setup & Methodology
- **统一物理平台（Table 1）**：单卡 `NVIDIA H100-80GB SXM5`，原生 **FP8 权重 + FP8 KV**、`mem_fraction_static = 0.80`、`lpm` + `chunked_prefill_size = 8192` + `oversize = "skip"` + `PYTHONHASHSEED = 0`：
  - `Qwen2.5-14B-Instruct (FP8)`：$C_{\text{KV}} = 533{,}026$ tok，$v_0 = 37{,}453$ tok/s，$L_{\text{cross}} = 13{,}438$ tok，$v_{\text{dec}} = 153.9$ tok/s。
  - `Qwen2.5-32B-Instruct (FP8)`：$C_{\text{KV}} = 262{,}635$ tok，$v_0 = 15{,}857$ tok/s，$L_{\text{cross}} = 23{,}804$ tok，$v_{\text{dec}} = 73.3$ tok/s。
- **3 套工作负载**（统一 $\rho_{\text{eff}} = 0.65$）：
  - `ShareGPT`（`min_turns=1`，14B `λ=2.13`，32B `λ=1.05`）
  - `Bailian`（`affinity`，14B `K=2`，32B `K=4`）
  - `Heter-Mix`（`affinity`，14B `K=13`，32B `K=24`，**5 分片 `mod=0..4`** 池化 + `mean ± std`）
- **基线与诚实口径修正**：
  - 5 在线基线：`LRU`, `FIFO`, `T-LRU`（**NeurIPS'25 Tail-Optimized Caching，`threshold=2048`**，修正旧稿对 ICACT'14 静态 TTL 的错引）、`SLRU`（保持框架原生实现，如实报告其在无 protected 上限下的 `ShareGPT` 原始结果，**零 override**）、`LFU`；
  - `HeterCache`（全局固定超参，仅 `l_cross_tokens` 随模型物理常数切换）；
  - `Belady OPT`（3 轮固定点迭代，`Heter-Mix` 必跑，`Bailian` 可选）。
- **指标**：Token Hit%、Compute-Savings Ratio（CSR%，对齐 PrefixSim 二次代价加权）、TTFT P50/P90/P99（附 `wait_p90` / `recomp_p90` 拆解）、WCL%、多阈值 SLO Goodput 曲线（`200ms–5s`）、系统运行时开销（Table 3）。

### §4.2 Single-Signal Generalization (RQ1)
- `ShareGPT`（`fig_eval_sharegpt_hit.pdf`）：`[TBD: v2 run]`（如实展示原始值并客观说明原生 `SLRU` 实现行为）。
- `Bailian`（`fig_eval_bailian_14b.pdf`, `fig_eval_bailian_32b.pdf`）：Hit%、自适应单位 P90 TTFT（`ms`/`s`）、WCL%、`200ms–5s` SLO Goodput 曲线：`[TBD: v2 run]`。

### §4.3 Strongly Heterogeneous Mixed Workloads (RQ2)
- `Heter-Mix`（`fig_eval_omni_14b.pdf`, `fig_eval_omni_32b.pdf`, `fig_eval_omni_csr.pdf`）：带 `±std` 误差棒的 Hit% / CSR% / 自适应单位 P90 TTFT、含灰虚线 `Belady OPT` 的多阈值 SLO Goodput 曲线、5 档深轮次分桶（`T1 / 2-3 / 4-7 / 8-15 / 16+`）：`[TBD: v2 run]`。
- 跨工作负载总表（Table 2）：统一列出两模型 × 三负载全部策略的 Hit% / CSR% / P90 TTFT / WCL% / 统一单档 Goodput：`[TBD: v2 run]`。

### §4.4 Sensitivity to Capacity and Load (RQ3)
- `fig_eval_sensitivity.pdf`（零平移、零内插原始曲线，多分片自动带 `±std` 误差棒）：
  - `(a–b)` 静态池占比 $f \in \{0.5, 0.6, 0.7, 0.8, 0.9\}$（`f=0.8` 严格锚定 Table 2）：`[TBD: v2 run]`。
  - `(c–d)` 有效二次负载 $\rho_{\text{eff}} \in \{0.40, 0.55, 0.65, 0.80, 0.90\}$（`0.65` 严格锚定 Table 2）：`[TBD: v2 run]`。

### §4.5 Anchored Ablation Study & Runtime Overhead (RQ4)
- `fig_eval_ablation.pdf`（`H100-32B`，`full` 严格锚定 Table 2）：
  - `(a)` `Heter-Mix` Hit% 与 CSR%；`(b)` `Heter-Mix` P99 TTFT（自适应单位）；`(c)` `Heter-Mix` `Gap 60–300s` Hit%；`(d)` `Bailian` 5 变体 Overall & `Turn 8+` Hit%：`[TBD: v2 run]`。
- **Table 3（Runtime Overhead）**：直接汇总 `overhead_summary.json`（`evict / insert / match_prefix` P50/P99 µs、占 Prefill 时间 %、元数据占 KV HBM %）：`[TBD: v2 run]`。

---

## 三、 正文图表总清单（3 表 + 8 矢量图）

| 论文编号 | 内容 | 数据源（`RealGPU_Results_v2/`） | 生成脚本 / 产物 |
|---|---|---|---|
| **Table 1** | H100 14B/32B 物理参数与 3 套负载审计口径 | `e1_main/{hw_profiles,dataset_audit}.json` | LaTeX 表格 |
| **Table 2** | 主对比总表（Hit% / CSR% / P90 TTFT / WCL% / Goodput） | `e1_main/summary_pooled.json` | LaTeX 表格 |
| **Table 3** | 策略热路径 CPU 耗时与元数据内存占比 | `e1_main/overhead_summary.json` | LaTeX 表格 |
| **Fig 7** | `ShareGPT` 原始命中率（无 override） | `e1_main/summary_pooled.json` | [plot_sharegpt_hit.py](file:///home/rain/MySglang/Heter-Bench/M2/plot_sharegpt_hit.py) → `fig_eval_sharegpt_hit.pdf` |
| **Fig 8–9** | `Bailian` 14B / 32B（Hit% / P90 / WCL% / SLO 曲线） | `e1_main/summary_pooled.json` | [plot_bailian_affinity.py](file:///home/rain/MySglang/Heter-Bench/M2/plot_bailian_affinity.py) → `fig_eval_bailian_{14b,32b}.pdf` |
| **Fig 10–11** | `Heter-Mix` 14B / 32B（含 `±std`、SLO 曲线、深轮分桶） | `e1_main/{summary,buckets}_pooled.json` | [plot_omni_affinity.py](file:///home/rain/MySglang/Heter-Bench/M2/plot_omni_affinity.py) → `fig_eval_omni_{14b,32b}.pdf` |
| **Fig 12** | `Heter-Mix` 二次代价加权 Compute-Savings Ratio | `e1_main/summary_pooled.json` | [plot_omni_affinity.py](file:///home/rain/MySglang/Heter-Bench/M2/plot_omni_affinity.py) → `fig_eval_omni_csr.pdf` |
| **Fig 13** | 容量 $f \in [0.5, 0.9]$ 与负载 $\rho_{\text{eff}} \in [0.40, 0.90]$ 敏感度 | `e2_cap_sweep`, `e3_rho_sweep` `summary_pooled.json` | [plot_sensitivity.py](file:///home/rain/MySglang/Heter-Bench/M2/plot_sensitivity.py) → `fig_eval_sensitivity.pdf` |
| **Fig 14** | 四机制同源锚定消融（`H100-32B`） | `e4_ablation/{summary,buckets}_pooled.json` | [plot_ablation.py](file:///home/rain/MySglang/Heter-Bench/M2/plot_ablation.py) → `fig_eval_ablation.pdf` |
