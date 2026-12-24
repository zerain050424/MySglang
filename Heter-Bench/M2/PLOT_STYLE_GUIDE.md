# HeterCache ACM TACO Evaluation 绘图规范（v2，`PLOT_STYLE_GUIDE.md`）

> 本规范对齐 `/home/rain/write/taco-paper/figs/figstyle.mplstyle` 与 `FIGURE_PIPELINE.md`，由 [plot_style.py](file:///home/rain/MySglang/Heter-Bench/M2/plot_style.py) 提供可复用实现，服务于 `Heter-Bench/M2` 全部 v2 出图脚本（统一读取 `RealGPU_Results_v2/`）。

---

## 1. 数据真实性与版心刚性规范

| 规范项 | 锁定参数 | 说明 |
|---|---|---|
| **零手动篡改** | 严禁 override 字典、曲线平移或人工内插 | 所有图表数值 100% 直读 `summary_pooled.json` / `buckets_pooled.json` |
| **单位真实自适应** | `max < 2000 ms` 用 `ms`，否则除以 `1000` 用 `s` | 标题、纵轴标签与数值严格同步，杜绝跨数量级错标 |
| **SLO 曲线优先** | `200ms / 500ms / 1s / 2s / 5s` 五档完整曲线 | 消除单点阈值挑选质疑 |
| **统计不确定度** | 多分片汇总自动绘制 `±std`（`ddof=1`）误差棒 | 对应 `Heter-Mix` 池化结果 |
| **模板与栏宽** | `acmsmall` 单栏，`\textwidth = 5.48 in` (`395.82 pt`) | 按最终物理尺寸成图，禁止大图缩印 |
| **字体与嵌入** | `Linux Libertine O`（`serif`），`pdf.fonttype = 42` | 杜绝 Type-3 位图字体，最小字号 ≥ `5.2 pt`（主刻度/图例 ≥ `6.8 pt`） |
| **双盲卫生** | 清空 PDF `Author` / `Creator` / `Producer` / `Title` | 满足 `acmart anonymous` 投稿要求 |

---

## 2. 7 策略臂视觉编码表（Okabe–Ito + 灰度双编码）

| 策略臂 (`arm_key`) | 显示名 | 视觉角色 | Hex 颜色 | 线型 (`ls`) | 线宽 (`lw`) | 标记 (`marker`) | 柱状纹理 (`hatch`) | `zorder` |
|---|---|---|---|---|---:|---|---|---:|
| `heter_cache` | **HeterCache** | **Hero（主方案）** | `#0072B2`（深蓝） | `-` 实线 | `1.8` | `o` 实心圆 | 无（实心） | `5` |
| `opt` | **Belady OPT** | **Oracle 上界** | `#222222`（深炭黑） | `--` 虚线 | `1.3` | `D` 空心菱形 | `..` 密点 | `4` |
| `lru` | **LRU** | **最强基线对照** | `#D55E00`（朱红） | `-` 实线 | `1.2` | `s` 空心方块 | `///` 右斜线 | `3` |
| `slru` | SLRU | 次级基线 | `#009E73`（蓝绿） | `-.` 点划线 | `1.1` | `^` 空心上三角 | `\\\` 左斜线 | `2` |
| `lfu` | LFU | 次级基线 | `#E69F00`（琥珀橙） | `:` 点线 | `1.2` | `v` 空心下三角 | `xxx` 交叉网格 | `2` |
| `tlru` | **T-LRU** | 次级基线（NeurIPS'25） | `#CC79A7`（洋红紫） | `(0,(3,1,1,1))` | `1.1` | `P` 空心加号 | `---` 横线 | `2` |
| `fifo` | FIFO | 次级基线 | `#56B4E9`（天蓝） | `(0,(4,2))` 长虚线 | `1.0` | `X` 空心叉 | `+++` 正交网格 | `2` |

---

## 3. v2 出图脚本与产物清单

| 脚本 | 输出产物（`$OUT_ROOT/figures/`） | 关键面板 |
|---|---|---|
| [plot_sharegpt_hit.py](file:///home/rain/MySglang/Heter-Bench/M2/plot_sharegpt_hit.py) | `fig_eval_sharegpt_hit.{pdf,png}` | H100-14B / H100-32B 原始命中率 |
| [plot_bailian_affinity.py](file:///home/rain/MySglang/Heter-Bench/M2/plot_bailian_affinity.py) | `fig_eval_bailian_{14b,32b}.{pdf,png}` | Hit%、自适应 P90 TTFT、WCL%、SLO 曲线 |
| [plot_omni_affinity.py](file:///home/rain/MySglang/Heter-Bench/M2/plot_omni_affinity.py) | `fig_eval_omni_{14b,32b,csr}.{pdf,png}` | Hit%（含 `±std`）、自适应 P90、SLO 曲线（含 OPT）、深轮分桶、CSR% |
| [plot_sensitivity.py](file:///home/rain/MySglang/Heter-Bench/M2/plot_sensitivity.py) | `fig_eval_sensitivity.{pdf,png}` | $f \in [0.5, 0.9]$ 与 $\rho_{\text{eff}} \in [0.40, 0.90]$ 原始曲线（含 `±std`） |
| [plot_ablation.py](file:///home/rain/MySglang/Heter-Bench/M2/plot_ablation.py) | `fig_eval_ablation.{pdf,png}` | `H100-32B` 5 变体：Hit% & CSR%、P99 TTFT、Gap 60–300s、Bailian 总/Turn 8+ |

统一一键出图入口：`./run_enflame_suite.sh plot`（或逐脚本传 `--results-root <dir>`）。
