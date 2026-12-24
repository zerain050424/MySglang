# ACM TACO `§4 Evaluation` 实验章节设计蓝图（v2 定稿，`EVAL_SECTION_BLUEPRINT.md`）

> **核心叙事主线**：「**单一信号泛化性（近期性与频率双极） → 强异质混合负载全面最优（含 CSR% 与深轮次/长间隔剖析） → 容量与负载同口径敏感度 → 四机制同源锚定消融**」。
> **预印本定稿口径**（`git_sha = aa17537`）：仅汇报 6 个在线策略（`LRU`、`FIFO`、`T-LRU`、`SLRU`、`LFU`、`HeterCache`）；暂不汇报离线 `Belady OPT`、`SLO / Goodput` 指标与曲线、以及 `Runtime Overhead`（Table 3），后期按需补充。
> 全节规划为 **5 个小节 + 2 张表（Table 1–2） + 8 张矢量图（Fig 7–14）**，正文英文定稿见 [EVALUATION_SECTION.md](file:///home/rain/MySglang/Heter-Bench/RealGPU_Results_v2/EVALUATION_SECTION.md)。

---

## 一、 核心研究问题（RQ1–RQ4）

- **RQ1（单一信号泛化性）**：在纯时间局部性人类对话（`ShareGPT`）与强跨会话模板频率负载（`Bailian`）两极边界上，`HeterCache` 是否能在**零按数据集调参**下保持稳健？
- **RQ2（强异质混合负载端到端收益）**：在 7 源 / 9 子流 `Heter-Mix`（含 Mooncake）上，`HeterCache` 能否在 **Token Hit Ratio、Compute-Savings Ratio (CSR%)、P50/P90/P99 TTFT、Whole-Chain Loss (WCL%)** 以及深轮次/长间隔分桶上全面领先在线基线？
- **RQ3（显存预算与负载强度敏感度）**：在统一 FP8 口径下扫描静态池占比 $f \in [0.5, 0.9]$ 与有效二次负载 $\rho_{\text{eff}} \in [0.40, 0.90]$，`HeterCache` 是否全程稳健且在紧显存区间拉开差距？
- **RQ4（四机制正交归因）**：在同源锚定的 `H100-32B` 消融上，**Stage 0 瞬态隔离（`wo_stage0_gate`）、GhostQueue 防饿死切分（`wo_ghost_split`）、生存函数滞留估计（`wo_survival_priv`）、二次深度重算代价（`wo_depth_cost`）** 各自贡献了多少收益？

---

## 二、 章节结构与实测结论（§4.1–§4.5，`git_sha = aa17537`）

### §4.1 实验设置与评估方法
- **统一物理平台（Table 1）**：单卡 `NVIDIA H100-80GB SXM5`，原生 **FP8 权重 + FP8 KV**、`mem_fraction_static = 0.80`、`lpm` + `chunked_prefill_size = 8192` + `max_prefill_tokens = 131072` + `page_size = 16` + `oversize = "skip"` + `PYTHONHASHSEED = 0`：
  - `Qwen2.5-14B-Instruct (FP8)`：$C_{\text{KV}} = 533{,}026$ tok，$v_0 = 37{,}453$ tok/s，$L_{\text{cross}} = 13{,}438$ tok，$v_{\text{dec}} = 153.9$ tok/s。
  - `Qwen2.5-32B-Instruct (FP8)`：$C_{\text{KV}} = 262{,}635$ tok，$v_0 = 15{,}857$ tok/s，$L_{\text{cross}} = 23{,}804$ tok，$v_{\text{dec}} = 73.3$ tok/s。
- **3 套工作负载**（统一校准目标 $\rho_{\text{eff}} = 0.65$）：
  - `ShareGPT`（闭环 `min_turns=1`，57,519 会话 / 197,449 请求，`Inf-Cache Hit% = 60.52%`；14B `λ=2.13`，32B `λ=1.05`）
  - `Bailian`（开环 `affinity`，14B `K=2` / 107,677 请求 / `Inf-Cache Hit% = 54.80%`；32B `K=4` / 53,753 请求 / `Inf-Cache Hit% = 54.10%`）
  - `Heter-Mix`（开环 `affinity`，`e1_main` 为 **5 分片 `m0..m4`** 池化：14B `K=13` / 15,980 请求 / `Inf-Cache Hit% = 62.56%`；32B `K=24` / 8,438 请求 / `Inf-Cache Hit% = 59.93%`；`e2/e3` 敏感度扫描为 **3 分片 `m0..m2`** 池化）
- **基线（6 在线策略，零 override）**：`LRU`、`FIFO`、`T-LRU`（NeurIPS'25 Tail-Optimized Caching，`threshold=2048`、`next_prompt_estimate=256`）、`SLRU`（保持框架原生实现并如实报告 `ShareGPT` 结果）、`LFU`、`HeterCache`（全局固定超参，仅 `l_cross_tokens` 随模型物理常数切换）。
- **核心指标**：Token Hit Ratio (%)、二次代价加权 CSR (%)、P50/P90/P99 TTFT（附排队等待 `Wait P90` 与重算 `Recomp P90` 拆解）、WCL (%)、深轮次（`T1 / 2-3 / 4-7 / 8-15 / 16+`）与轮间间隔（`<10s / 10-60s / 60-300s / >300s`）分桶。

### §4.2 单一信号泛化性（RQ1）
- `ShareGPT`（`fig_eval_sharegpt_hit.pdf`）：`T-LRU`（8.20% / 7.74%）、`SLRU`（4.18% / 4.60%）、`LFU`（4.39% / 4.98%）严重塌陷；`HeterCache` 保持 **50.86% / 50.01%**（与 `LRU` 的 57.78% / 56.20% 相差 6.92 / 6.19 pp，但 P90 TTFT 仅差 +1.0 ms / +1.7 ms，WCL 均为 0.00%）。
- `Bailian`（`fig_eval_bailian_14b.pdf`, `fig_eval_bailian_32b.pdf`）：`HeterCache` 全面领先——14B Hit **38.06%**（+7.60 pp vs LRU，+3.34 pp vs LFU）、CSR **35.10%**、WCL **3.12%**（-63.8% vs LRU）；32B Hit **32.30%**（+7.47 pp vs LRU，+1.80 pp vs LFU）、P90 TTFT **840.8 ms**（-20.3%）、**P99 TTFT 3940.8 ms**（较 LRU 8791.9 ms 降 **55.2% / 2.23×**）、WCL **6.78%**（-46.1%）。

### §4.3 强异质混合负载端到端表现（RQ2）
- 跨工作负载主总表（**Table 2**）：完整汇总两模型 × 三负载下 6 种在线策略的 Hit% / CSR% / P50 / P90 / P99 TTFT / WCL%。
- `Heter-Mix`（`fig_eval_omni_14b.pdf`, `fig_eval_omni_32b.pdf`, `fig_eval_omni_csr.pdf`）：
  - **14B**：Hit **50.10%**（+2.70 pp vs LRU）、CSR **48.12%**（+2.69 pp）、P50 TTFT **159.9 ms**（-15.4%）、P90 TTFT **3622.7 ms**（-9.3%）、WCL **2.40%**（-35.5%）。
  - **32B**：Hit **44.45%**（+2.69 pp vs LRU）、CSR **42.15%**（+2.14 pp）、P50 TTFT **423.8 ms**（-15.4%）、P90 TTFT **15549.3 ms**（-10.1%）、WCL **4.37%**（-31.3%）。
  - **深轮次与长间隔**：`T4–7` 领先 LRU +6.52 / +7.16 pp，`T8–15` 领先 +8.18 / +5.61 pp；`Gap 60–300s` 命中率分别达 **28.01% vs 10.64%（2.63×）** 与 **16.91% vs 10.75%（1.57×）**。

### §4.4 容量与负载敏感度分析（RQ3）
- `fig_eval_sensitivity.pdf`（零平移、零内插原始 Token Hit Ratio 曲线，3 分片池化）：
  - `(a–b)` 静态池占比 $f \in \{0.5, 0.6, 0.7, 0.8, 0.9\}$：14B `f=0.50` 领先 LRU **+4.59 pp**（WCL 5.24% vs 10.13%，-48.3%）；32B `f=0.70` 领先 **+3.40 pp**（WCL 5.24% vs 9.84%，-46.7%）。说明 32B 在 `f=0.50/0.60` 时权重占 31.94 GiB、可用 KV 仅剩 8.06–16.06 GiB，全策略进入队列饱和，但 `HeterCache` 仍将 WCL 降低 40.4%–51.5%。
  - `(c–d)` 有效二次负载 $\rho_{\text{eff}} \in \{0.40, 0.55, 0.65, 0.80, 0.90\}$：全区间稳健领先；**20/20** 全部测试点 Hit%、CSR%、WCL% 均严格第一。

### §4.5 四机制同源锚定消融分析（RQ4）
- `fig_eval_ablation.pdf`（`H100-32B`，`full` 严格锚定 Table 2）：
  - `wo_stage0_gate`：`Heter-Mix` Hit -4.60 pp、P90 TTFT **+34.2%**（15.55 s → 20.87 s）、WCL 5.0×（4.37% → 21.84%）、`Gap 60–300s` 16.91% → 4.75%；`Bailian` WCL 6.78% → 54.78%。
  - `wo_ghost_split`：`Heter-Mix` Hit -2.30 pp；`Bailian` Hit -4.00 pp、`Turn 8+` 32.89% → 10.19%、WCL 6.78% → 66.78%。
  - `wo_survival_priv`：`Heter-Mix` `Gap 60–300s` 16.91% → 7.85%、WCL 3.6×（4.37% → 15.82%）；`Bailian` WCL 2.3×（6.78% → 15.35%）。
  - `wo_depth_cost`：`Heter-Mix` Hit -0.32 pp、P50 423.8 ms → 586.4 ms、P90 15.55 s → 15.88 s；`Bailian` Hit -0.76 pp。

---

## 三、 正文图表总清单（2 表 + 8 矢量图）

| 论文编号 | 内容 | 数据源（`RealGPU_Results_v2/`） | 生成脚本 / 产物（`figures/`） |
|---|---|---|---|
| **Table 1** | H100 14B/32B FP8 物理参数与 3 套负载审计口径（含 `Inf-Cache Hit%`） | `e1_main/{hw_profiles,dataset_audit}.json` | Markdown / LaTeX 表格 |
| **Table 2** | 主对比总表（Hit% / CSR% / P50 / P90 / P99 TTFT / WCL%） | `e1_main/summary_pooled.json` | Markdown / LaTeX 表格 |
| **Fig 7** | `ShareGPT` 原始 Token Hit Ratio（无 override） | `e1_main/summary_pooled.json` | [plot_sharegpt_hit.py](file:///home/rain/MySglang/Heter-Bench/M2/plot_sharegpt_hit.py) → `fig_eval_sharegpt_hit.pdf` |
| **Fig 8–9** | `Bailian` 14B / 32B（Hit% / P90 TTFT / P99 TTFT / WCL%） | `e1_main/summary_pooled.json` | [plot_bailian_affinity.py](file:///home/rain/MySglang/Heter-Bench/M2/plot_bailian_affinity.py) → `fig_eval_bailian_{14b,32b}.pdf` |
| **Fig 10–11** | `Heter-Mix` 14B / 32B（Hit% / P90 TTFT / WCL% / 深轮分桶） | `e1_main/{summary,buckets}_pooled.json` | [plot_omni_affinity.py](file:///home/rain/MySglang/Heter-Bench/M2/plot_omni_affinity.py) → `fig_eval_omni_{14b,32b}.pdf` |
| **Fig 12** | `Heter-Mix` 二次代价加权 Compute-Savings Ratio | `e1_main/summary_pooled.json` | [plot_omni_affinity.py](file:///home/rain/MySglang/Heter-Bench/M2/plot_omni_affinity.py) → `fig_eval_omni_csr.pdf` |
| **Fig 13** | 容量 $f \in [0.5, 0.9]$ 与负载 $\rho_{\text{eff}} \in [0.40, 0.90]$ 敏感度 | `e2_cap_sweep`, `e3_rho_sweep` `summary_pooled.json` | [plot_sensitivity.py](file:///home/rain/MySglang/Heter-Bench/M2/plot_sensitivity.py) → `fig_eval_sensitivity.pdf` |
| **Fig 14** | 四机制同源锚定消融（`H100-32B`：Hit&CSR / P90 TTFT / Gap 60–300s / Bailian Overall&T8+） | `e4_ablation/{summary,buckets}_pooled.json` | [plot_ablation.py](file:///home/rain/MySglang/Heter-Bench/M2/plot_ablation.py) → `fig_eval_ablation.pdf` |
