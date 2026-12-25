# HeterCache 职责拆分式消融实验（`Heter-Bench/ablation/`）

本目录将消融实验按机制职责拆分为互补的两部分，均严格统一在 **A100-SXM4-80GB / `Qwen2.5-7B-Instruct` (BF16), `mem_fraction=0.30` (`cap=174,304` tok), `v0=18,467.58 tok/s`, `L_cross=24,472.9 tok`, `prefill_base_s=0.015734 s`, `out=16`, `<=32,752` tok** 的同一物理口径下：

- **Part A（真实 `Heter-Mix` 多源负载，真机 A100-7B 实测）→ 验证 Stage 0 门控 + GhostQueue 防饿死切分**
  - 真实多源流量中瞬态/一次性请求占比高（89.5% 淘汰发生在 Stage 0），最适合直接暴露 **Stage 0 门控 (`wo_stage0_gate`)** 与 **GhostQueue 切分 (`wo_ghost_split`)** 的端到端收益。
- **Part B（受控微基准 `v3_rho65_c174k`，CPU 模拟器实测 + 真机一键复现脚本）→ 验证 Stage 2 整体定价及其正交子项**
  - 构造高并发短寿 `QPRIVATE` 浅链 + 深周期 `deep_agent` 长链 + 共享模板 `struct` + 少量 `one_shot` 噪声，将淘汰压力直接导入 Stage 2 (`PricedFallback`)，剥离 Stage 0 吸收干扰，定量证明 **Stage 2 整体定价 (`wo_stage2_pricing`)**、**生存函数滞留估计 (`wo_survival_priv`)** 与 **二次深度重算代价 (`wo_depth_cost`)** 的 TTFT / WCL 保护作用。

---

## 目录结构

```text
Heter-Bench/ablation/
├── README.md                              # 本说明与汇总表
├── build_stage2_microbench.py             # v3_rho65_c174k 确定性微基准生成器（M2 JSONL + Simulator）
├── run_stage2_ablation_sim.py             # Part B CPU 模拟器复现脚本（原生 use_priced_fallback 开关）
├── run_stage2_ablation_live.sh            # Part B A100 真机一键复现脚本
└── results/
    ├── part_a_heter_mix_live/             # Part A：A100-7B 真机 e4_ablation_7b + pilot_7b_tight 锚点
    │   ├── summary.json
    │   ├── buckets.json
    │   ├── REPORT.md
    │   ├── tables.csv
    │   ├── run_meta.json
    │   └── pilot_anchor_summary.json
    └── part_b_stage2_microbench_sim/      # Part B：A100-7B 模拟器 7 臂消融（含 hm_K8_c75k 对照）
        ├── summary.json
        ├── v3_rho65_c174k/*.records.jsonl
        └── hm_K8_c75k/*.records.jsonl
```

> 主库最小开关：`RegretGateParams.use_priced_fallback: bool = True`（[utils.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/utils.py)）+ `PricedFallback.score_key` 短路退化为 `(last_access_time, 0.0, id)`（[override.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/override.py)）+ `ablation_variants()["wo_stage2_pricing"]`（[hw_profiles.py](file:///home/rain/MySglang/Heter-Bench/M2/hw_profiles.py)），默认值为 `True`，不影响既有行为。

---

## Part A：`Heter-Mix` 真机消融（Stage 0 + GhostQueue）

数据源：[summary.json](file:///home/rain/MySglang/Heter-Bench/ablation/results/part_a_heter_mix_live/summary.json)、[buckets.json](file:///home/rain/MySglang/Heter-Bench/ablation/results/part_a_heter_mix_live/buckets.json)、[pilot_anchor_summary.json](file:///home/rain/MySglang/Heter-Bench/ablation/results/part_a_heter_mix_live/pilot_anchor_summary.json)。
工况：`heter_omni_mix`, `K=8, mod=0`, `f=0.30 (cap=174,304)`, `600s, warmup=180s`, `N=1,093`。

| 策略臂 | Hit% | CSR% | TTFT P50 (ms) | TTFT P90 (ms) | TTFT P99 (ms) | WCL% | 关键机制结论 |
|---|---:|---:|---:|---:|---:|---:|---|
| `lru`（锚点基线） | 42.55% | 42.70% | 353.6 | 1953.7 | 5667.9 | 9.63% | 真机基线对照 |
| `full`（锚点） | **44.85%** | **44.77%** | **340.0** | **1726.4** | **4086.1** | **5.61%** | P99 `-27.9%` vs LRU，WCL `-41.7%` |
| **`wo_stage0_gate`** | **35.81%** | **36.73%** | **511.1** | **2119.4** | **5904.0** | **27.01%** | Hit **`-9.04 pp`**、P99 **`+44.5%`**、WCL **`4.81×`** |
| **`wo_ghost_split`** | **43.83%** | **43.70%** | 334.1 | **1796.5** | **4832.2** | **7.75%** | Hit **`-1.02 pp`**、P99 **`+18.3%`**、WCL **`+38.1%`** |
| `wo_survival_priv` | 44.65% | 44.54% | 336.2 | 1706.2 | 3973.1 | 5.88% | 仅 10.5% 淘汰进二阶段，信号被 Stage 0 掩盖 |
| `wo_depth_cost` | 45.32% | 45.18% | 327.9 | 1651.1 | 4125.0 | 5.88% | 同上（见 Part B 隔离验证） |

---

## Part B：`v3_rho65_c174k` Stage 2 定价消融（模拟器）

数据源：[summary.json](file:///home/rain/MySglang/Heter-Bench/ablation/results/part_b_stage2_microbench_sim/summary.json)。
工况：`seed=42, cap=174,304 (f=0.30), 600s, warmup=120s, out=16, N=1,282`；`Deep` 子集定义为 `prompt_len >= 8192` 且 (`turn >= 2` 或 `task_name == "deep_agent"`)，`deep_n=165`（`deep_followup_requests=147`）。

| 策略臂 | Hit% | CSR% | P50 (ms) | **P90 (ms)** | **P99 (ms)** | Wait P90 | **Deep P90** | **Deep P99** | **Deep Hit%** | **Deep WCL** | WCL% | `priced_picks` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lru` | 35.70% | 33.34% | 639.8 | 3552.8 | 6385.3 | 2634.9 | 5157.6 | 7209.2 | 16.94% | 74.15% | 20.56% | 0 |
| `wo_stage0_gate` | 43.55% | 44.63% | 207.2 | 1707.4 | 3562.8 | 866.7 | 2237.8 | 4671.4 | 53.20% | 36.73% | 60.00% | 3222 |
| `wo_ghost_split` | 29.96% | 27.32% | 863.9 | 3850.8 | 7048.8 | 2780.6 | 5798.7 | 8891.6 | 2.95% | 97.28% | 37.57% | 1288 |
| **`wo_stage2_pricing`** | **28.11%** | **26.95%** | **805.5** | **4387.6** | **8710.7** | **3579.3** | **6164.1** | **9878.4** | **17.11%** | **75.51%** | **59.63%** | **1903** |
| **`wo_survival_priv`** | 37.85% | 38.10% | 292.1 | **2181.4** | **4188.5** | 1319.1 | **3189.4** | **5313.0** | 34.72% | **62.59%** | 68.04% | 1653 |
| **`wo_depth_cost`** | 42.42% | 43.56% | 226.6 | **1930.5** | **4024.0** | 1024.7 | **2613.9** | **4807.5** | 51.99% | 38.10% | 68.22% | 1517 |
| **`full`** | **41.23%** | **42.70%** | **227.1** | **1650.1** | **3394.6** | **854.9** | **2004.4** | **4149.2** | **52.20%** | **39.46%** | **73.46%** | **1488** |

**核心定量结论（`v3_rho65_c174k`）**：
- **`full` vs `wo_stage2_pricing`（Stage 2 整体定价净保护）**：Hit **`+13.12 pp`**、CSR **`+15.74 pp`**、P50 **`-71.8%` (3.55×)**、P90 **`-62.4%` (2.66×)**、P99 **`-61.0%` (2.57×)**、Wait P90 **`-76.1%` (4.19×)**；Deep Hit **`+35.09 pp`**、Deep P90 **`-67.5%` (3.08×)**、Deep P99 **`-58.0%` (2.38×)**、Deep WCL **`-36.05 pp` (`-47.7%`)**。
- **`full` vs `lru`**：Hit **`+5.53 pp`**、CSR **`+9.36 pp`**、P50 **`-64.5%`**、P90 **`-53.6%`**、P99 **`-46.8%`**、Deep P90 **`-61.1%`**、Deep P99 **`-42.4%`**、Deep WCL **`-34.69 pp`**。
- **子机制正交拆分（对比 `full`）**：
  - 去掉 `survival_priv`：P90 **`+32.2%`**、P99 **`+23.4%`**、Deep P90 **`+59.1%`**、Deep WCL **`+23.13 pp`**。
  - 去掉 `depth_cost`：P90 **`+17.0%`**、P99 **`+18.5%`**、Deep P90 **`+30.4%`**、Deep P99 **`+15.9%`**。
- *口径提示*：全量 WCL（73.46%）高是因为 2 轮短寿 `short_churn` 被主动舍弃以保护 `deep_agent`，论文汇报建议主报 `Deep WCL`（`39.46%` vs `75.51%` / `74.15%`）。

> `results/part_b_stage2_microbench_sim/summary.json` 中同时归档了紧池真实负载对照 `hm_K8_c75k`（`full` vs `wo_stage2_pricing`：P99 **`-15.9%`**、Deep P99 **`-20.6%`**）。

---

## 复现命令

### 1. 导出微基准 JSONL
```bash
python Heter-Bench/ablation/build_stage2_microbench.py \
  --out Heter-Bench/ablation/stage2_microbench_v3_rho65.jsonl
```

### 2. CPU 模拟器复现（Part B）
```bash
source Heter-Bench/sim_env.sh
"$PYTHON" Heter-Bench/ablation/run_stage2_ablation_sim.py --workers 7
# 如需同时复现 hm_K8_c75k：追加 --include-hm-k8-c75k
```

### 3. A100 真机一键复现（Part B）
```bash
bash Heter-Bench/ablation/run_stage2_ablation_live.sh
```
可通过环境变量覆盖 `PYTHON`、`TRACE_ROOT`、`RECORDS_DIR`、`OUT_DIR`、`CALIBRATION`、`MODEL_7B`、`PORT`、`MEM_FRACTION`、`WARMUP_S`。
