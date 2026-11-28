# FrequenceExp：模板复用下频率策略相对 LRU 优势验证实验

本目录独立于 `Heter-Bench/mixexp/` 与 `python/sglang/srt/mem_cache/`（零侵入），直接复用 `sim_exp3_cells.py` 仿真驱动，验证在 **超容模板工作集 + Zipf 偏斜访问** 条件下，频率类淘汰策略（`lfu`、`slru`、`s3_fifo`）相对 `lru`、`fifo`、`heter_cache`、`opt` 的真实表现。

---

## 一、 实验矩阵（默认 `25M` prompt tokens、`cap=198000`、`page=8`）

| 场景 | 构成 | 模板数 `K`（工作集/容量） | Zipf $\alpha$ | 实验目的 |
|---|---|---|---|---|
| **A1** | `100% struct` | `200`（`400k = 2.0× cap`） | `1.0` | 纯净模板竞争：隔离多轮会话干扰，验证频率优势 |
| **A2** | `70% struct` + `30% synth apps` | `150`（`300k = 1.5× cap`） | `1.0` | 模板 + 单轮零复用冲刷：验证抗扫描与热模板锁定 |
| **B** | `60% struct` + `40% exp3 配角` | `150`（`300k = 1.5× cap`） | `1.0` | 异构混合回归：放回真实 `apps`/`chat`/`agentic` 观察权衡 |
| **$\alpha$ 扫描** | 基于 `A2` | `150` | `0.0, 0.8, 1.0, 1.2` | 证明频率增益随流行度偏斜单调放大 |

> **工程保证**：所有 `struct` 变体前 8 个 token 使用互不重叠的 ID 空间（`300_000 + v*8 + i`），正文与合成 `apps` 使用更高位 ID 空间，彻底避免 Radix 树前缀折叠。

---

## 二、 准备本地运行环境与 B 组数据

### 1. 轻量 CPU 仿真环境（A1/A2/B 仿真需要 `torch` CPU + `msgspec` + `pyyaml`）

```bash
python3 -m venv ~/venvs/sim_freq
~/venvs/sim_freq/bin/pip install torch msgspec pyyaml
```

### 2. 从服务器拉取 B 组配角数据（仅 3 个 jsonl 文件）

将服务器 `Heter-Bench/TaskData/exp3/struct/` 下的以下 3 个文件拉取到本地 `Heter-Bench/FrequenceExp/data/support/`：
- `apps_exp3.nosys.jsonl`
- `chat_exp3.nosys.jsonl`
- `agentic_exp3.nosys.jsonl`

```bash
mkdir -p Heter-Bench/FrequenceExp/data/support
scp <user>@<server>:/path/to/MySglang/Heter-Bench/TaskData/exp3/struct/{apps,chat,agentic}_exp3.nosys.jsonl \
    Heter-Bench/FrequenceExp/data/support/
```

---

## 三、 运行方式

### 一键运行全套实验（自动跳过缺少配角数据的 B 组）

```bash
PYTHON_BIN=~/venvs/sim_freq/bin/python bash Heter-Bench/FrequenceExp/run_all.sh
```

### 分步运行

```bash
# 1. 构建数据（纯 stdlib，无需 torch/yaml）
python3 Heter-Bench/FrequenceExp/build_freq_data.py \
    --scenarios A1,A2,B --sweep-alpha 0.0,0.8,1.0,1.2 --skip-missing-support

# 2. 运行仿真
~/venvs/sim_freq/bin/python Heter-Bench/FrequenceExp/run_freq_exp.py \
    --scenarios A1,A2,B --sweep-alpha 0.0,0.8,1.0,1.2 --skip-missing

# 3. 生成分析报告（含 Hot-20% vs Cold-80% 与 3 条 Gate 自检）
python3 Heter-Bench/FrequenceExp/analyze_freq_exp.py
```

输出报告位于 `Heter-Bench/FrequenceExp/result/report.md`，汇总 JSON 位于 `Heter-Bench/FrequenceExp/result/summary.json`。
