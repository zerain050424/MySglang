# HeterCache 顶会论文正文大实验方案（Main Experiments & Interpretability Plan）

---

## 一、 评测环境底座与基线阵列
### 1.2 对比基线阵列（7 臂基线 + `HeterCache`）
覆盖工业默认、经典启发式、现代抗扫描机制、LLM 专用尾延迟优化以及离线理论上界：

| 类别 | 策略标识 | 算法定义与选型动机 | 仓库实现位置 |
|---|---|---|---|
| **工业默认** | `LRU` | SGLang / vLLM 默认驱逐策略，基于全局访问时刻 $t_{\text{access}}$ | `evict_policy.py` (`LRUStrategy`) |
| **经典启发式** | `FIFO` | 先进先出，完全不感知复用频次与近期性 | `evict_policy.py` (`FIFOStrategy`) |
| **经典启发式** | `SLRU` | 分段 LRU（Probationary vs Protected），检验固定阈值晋升 | `evict_policy.py` (`SLRUStrategy`) |
| **经典启发式** | `LFU` | 最不经常使用，展示频次陷阱对多轮新会话的饿死效应 | `evict_policy.py` (`LFUStrategy`) |
| **现代抗扫描** | `S3-FIFO` | SOSP'23 现代云缓存算法，利用小 FIFO 队列快速排空单轮瞬态冲刷 | 待补充实现接入工厂表 |
| **LLM 尾延迟感知** | `T-LRU` | 针对前缀缓存尾延迟预算自适应调整优先级的启发式策略 | `evict_policy.py` (`TLRUStrategy`) |
| **离线理论上界** | `OPT` | Belady 离线最优全知策略，提供物理天花板 | `evict_policy.py` (`OPTStrategy`) |
| **本工作** | `HeterCache` | 纯净瞬态回收 + 时间尺度归一化近期性 + 分队列保护基线 × 尾延迟单向后悔放大 | `heter_cache/` 模块群 |

---

## 二、 核心主实验清单（M1–M4，论证 Effectiveness）

### M1. 多源异构混合基准评测（Controlled Heterogeneous Mix）
- **核心科学问题**：在不同压力源分别占优的异构多队列混合场景下，`HeterCache` 能否兼顾长尾延迟与命中率，且不伤及任一在场队列？
- **负载与场景设计**：
  - 采用 `exp3` 四格混合负载（`scan` / `struct` / `chat` / `agentic`，每格 ~25M prompt tokens），每格内四类业务同时并发，但有一类在 prompt tokens 上占优（$\ge 60\%$）：
    - `scan` 格：高并发零复用单轮冲刷占优；
    - `struct` 格：跨会话高复用 JSON/SQL 模板占优；
    - `chat` 格：多轮长间隔（$T_{50} \approx 118\text{s}$）人工交互占优；
    - `agentic` 格：超长多步（单条 ~89k tokens）、高频工具调用（$T_{50} \approx 6.1\text{s}$）占优。
- **评测指标**：
  - 全局 Token 命中率（%）；
  - TTFT 分位数（P50、P90、P95、P99 ms）；
  - Prefill 重算总量（Total Recompute Tokens）；
  - 分队列命中率明细（验证是否存在牺牲某一类换取总分的“拆东墙补西墙”现象）。
- **图表展现形态**：
  - 核心总表（8 策略 × 4 Cell 的 Hit% 与 TTFT P90）；
  - TTFT 分位数阶梯分布图。

---

### M2. 双工业公开生产 Trace 外推验证（Production Trace Generalization）
- **核心科学问题**：脱离实验室自构造负载后，在工业界真实大规模生产轨迹中，策略是否依然大幅领先且无过拟合？
- **负载与数据源设计**：
  1. **Mooncake FAST'25 生产轨迹** (`kvcache-ai/Mooncake`)：
     - `conversation_trace.jsonl`（真实多轮交互，~1.2 万次请求）；
     - `toolagent_trace.jsonl`（真实工具/Agent 调用，~2.3 万次请求）；
     - 双源按原始时间戳混合重叠的“真实异构并发流”。
  2. **Qwen / 阿里云百炼生产轨迹** (`alibaba-edu/qwen-bailian-usagetraces-anon`)：
     - 单集群多租户原生异构混合请求轨迹，包含自然突发、真实请求长度与前缀共享模式。
- **工程与口径规范（已拍板）**：
  - **因果前缀还原虚拟 `session_id`**：严格保持零未来泄漏，仅依据请求到达时与 Radix 树历史节点的前缀单调重合关系因果还原会话线索（模拟推理网关透传 `conversation_id` 的线上常态）；
  - **业务队列标签 100% 在线自识别**：不依赖任何人工标注或外部先验，全部由 `SessionRegistry` 在线提取特征动态分类。
- **评测指标**：
  - 全程 Token 命中率与距 `OPT` 的 Gap；
  - 端到端 TTFT P50/P90/P99；
  - 多轮会话整链丢失率（Whole-Chain Loss Rate）；
  - SLO 达成率（Goodput，定义不同 TTFT 目标下的可用吞吐）。
- **图表展现形态**：
  - 双生产 Trace 主性能对比表；
  - 按会话轮次深度与到达间隔分桶的命中率收益柱状图。

---

### M3. 非平稳构成漂移与抗冲刷评测（Non-Stationary Phase Shift）
- **核心科学问题**：当线上主导业务随时间发生相位切换、且叠加不同强度单轮冲刷时，策略能否免调参实时自适应，且无动态滞后与路径依赖？
- **负载与场景设计**：
  - 采用 `drift3` 动态矩阵：
    - 时间轴相位轮转：`Warmup` $\to$ `P1 (struct)` $\to$ `P2 (chat)` $\to$ `P3 (agentic)` $\to$ `Cooldown`；
    - 背景冲刷注入：单轮零复用瞬态流按 `bg = 0.5× / 1.0× / 2.0×` 三档倍率叠加；
    - 对照组：`Stationary`（每相位恒定构成对照）与 `Reverse`（逆向轮转 `agentic` $\to$ `chat` $\to$ `struct`）。
- **评测指标**：
  - 三档背景倍率下的全程总命中率；
  - 各相位独立命中率明细；
  - 相位切换后的稳态恢复时间（$T_{90}$ 延迟响应）；
  - 增益随背景倍率的放大斜率（验证背景冲刷越猛，多队列收益越大的理论预测）；
  - 正序 vs 逆序路径依赖偏差（$< 0.3\text{pp}$ 视为无路径依赖）。
- **图表展现形态**：
  - 分相位性能明细表与多倍率增益斜率折线图；
  - 动态命中率随时间演化曲线（Time-Series Hit Rate）。

---

### M4. 容量、负载边界扫描与极端长尾压力测试（Capacity/QPS Sweep & Tail-Stress）
- **核心科学问题**：策略在什么显存压力与到达率区间收益最显著？在极端紧缩到充裕容量下是否稳健？在受控极端长尾场景下对 P90/P99 的保护天花板在哪里？
- **负载与场景设计**：
  1. **显存容量灵敏度扫描（MRC 曲线）**：
     - 在代表性混合负载（`exp3/chat` + Mooncake 混合）下，扫描 KV 池容量：`0.5× / 0.75× / 1.0× / 1.5× / 2.0× / 4.0×` 工作集大小。
  2. **到达率 / QPS 阶梯扫描**：
     - 逐步压缩请求到达间隔，从低并发（冷态高闲置）扫描至高并发逼近排队饱和。
  3. **受控极端长尾压测（`tail-stress`）**：
     - 1,700 请求标准长尾基准，显存容量固定为 198k tokens；
     - 包含三种典型节奏负载：
       - `hot`（28.2%）：短间隔（3s）、多轮私有链；
       - `warm`（18.8%）：长间隔（45s）、长私有链（12k tokens）；
       - `cold`（52.9%）：单轮大模板共享（7k 共享 + 1k 私有）。
- **评测指标**：
  - 命中率-容量曲线（Miss/Hit Ratio Curve）；
  - TTFT P90/P99 随容量与 QPS 的敏感度曲线；
  - `tail-stress` 全局分位数（P50/P90/P95/P99）；
  - `hot` / `warm` / `cold` 的分项命中率、整链丢失率与均值 miss token 数。
- **图表展现形态**：
  - 双主图（MRC 曲线图 + TTFT P90 随 QPS 变化曲线）；
  - `tail-stress` 极端压力综合对比表。

---

## 三、 可解释性论证实验清单（I1–I3，论证 Why It Works）

> **目标**：不堆砌中间配置消融，直接将 [Design.md](file:///home/rain/MySglang/Heter-Bench/Design.md) 中纯净 Stage 0、时间尺度对齐 $\tilde{t}_{\text{lat}}$ 与尾延迟单向后悔闭环 $R_q^{\text{tail}} \to S_q$ 转化为审稿人一眼看懂的物理因果证据。

### I1. 重算代价分布与断链存活剖析（Recompute CDF & Chain-Survival）
- **要回答的核心因果**：为什么在 `tail-stress` 上 `HeterCache` 总命中率仅比 `LRU` 高 `2.55pp`（80.62% vs 78.07%），但 **TTFT P90 却能降低 51.9%（380.7ms vs 792.1ms）**？
- **实验与数据来源**：
  - 提取 `tail-stress` 与 M2 真实生产 Trace 下逐请求的未命中重算量 $\Delta L_{\text{recomp}} = L_{\text{prompt}} - L_{\text{matched}}$ 日志。
- **可视化呈现**：
  1. **单请求重算量重尾 CDF 图（Log-scale Tail CDF）**：
     - 对比 `LRU`、`S3-FIFO`、`T-LRU`、`HeterCache` 与 `OPT`；
     - 证明 `LRU` 存在大量 $>10,000$ tokens 的严重重算极端长尾，而 `HeterCache` 将几乎所有未命中截断在 $< 2,000$ tokens 的浅层安全区。
  2. **多轮链存活深度与整链剥穿比例柱状图**：
     - 统计各会话在第 1~8 轮交互中的存活前缀比例；
     - 证明 `HeterCache` 把 `warm` 队列的整链丢失率从 `LRU` 的 `52.2%` 压至 `24.1%`，消除了“剥穿 $\to$ 重插 $\to$ 再被剥穿”的恶性循环。

---

### I2. 时间轴闭环动态追踪 Case Study（Timeline Causal Trace）
- **要回答的核心因果**：内部三大机制是如何在动态运行中紧密联动的？如何证明这不是参数巧合，而是因果闭环？
- **实验与数据来源**：
  - 截取 `drift3 (bg_2×)` 相位切换过渡期（300s~600s）与 `tail-stress` 承压期的高频时序采样日志。
- **可视化呈现（三轨联动同步时序图）**：
  - **轨 1（冲刷拦截轨）**：系统内存压力水位 $p(t)$ 曲线，同步叠放 Stage 0（零后悔直接排空）与 Stage 1（全局比价）驱逐流量占比面积图。证明背景瞬态洪峰在 Stage 0 被 100% 吸收，未挤入 Stage 1。
  - **轨 2（跨队列近期性公平轨）**：跟踪同一时刻被驱逐的 `agentic` 叶子与 `chat` 叶子。对比其**真实物理闲置秒数**与**时间尺度对齐后的等效年龄 $\tilde{t}_{\text{lat}}$**。证明 15s 未访问的 `agentic` 等效变旧程度等同于 120s 的 `chat`，从而消除了高频流对低频慢速会话的时间戳霸凌。
  - **轨 3（尾延迟后悔闭环轨）**：当偶发断链导致单次重算 $> 2048$ tokens 时，观测后悔门 $R_q^{\text{tail}}$ 脉冲跳跃 $\to$ 驱动保护斜率 $S_q$ 抬升至 $2\sim 4\times$ $\to$ 随后数十秒内长尾 TTFT 尖峰被迅速压平恢复平稳的闭环全过程。

---

### I3. 诚实边界、分类纯度与失效保护剖析（Honest Boundary & Revocation Case Study）
- **要回答的核心因果**：策略的局限与失效边界在哪里？全自动在线分类是否会误判？会不会导致死会话“僵尸占坑”？
- **实验与数据来源**：
  - 针对 `exp3/struct` 细颗粒度节点驻留统计、M1/M2 全局分类日志与 `session_expired` 触发追踪。
- **剖析内容与呈现**：
  1. **边界与反例正面归因（`exp3/struct` 分析）**：
     - 诚实解释 `HeterCache` 在纯模板高频主导负载下比 `LRU` 略低 `0.68pp` 的微观物理成因：在去除激进固定 TTL 后，跨会话高共享前缀获得了长期稳定的强保护，导致池内模板占用偏高，使得极低频队列的偶发私有后缀置换门槛变高。这是系统做出的确定性“以少量边缘命中换取全局确定性长尾保护”的 Trade-off。
  2. **在线分类器混淆矩阵（Classification Confusion Matrix）**：
     - 对比 `SessionRegistry` 在线纯无监督识别出的 `TRANS / STRUCT / CHAT / AGENTIC` 标签与真实业务 Ground Truth，证明分类纯度在绝大多数场景下 $> 90\%$。
  3. **失效保护（Protection Revocation）时间分布**：
     - 统计已终结会话在最后一次访问后，触发 `session_expired` 剥离保护基线并分流进入 Stage 0 排空的延迟分布，证明系统在会话自然死亡后能迅速释放缓存配额，无长期僵尸泄漏。

---

## 四、 论文正文图表规划全景（Paper Layout Blueprint）

| 论文节次 (Section) | 对应实验编号 | 展现形式 | 传递的核心审稿论点 |
|---|---|---|---|
| **§5.1 End-to-End Performance** | **M1** (exp3) + **M2** (Mooncake/Qwen) | Table 1 (M1 主表)<br>Table 2 (M2 主表)<br>Figure 4 (TTFT CDF) | 在自构造异构负载与真实工业生产轨迹下，`HeterCache` 在保证最高命中率的同时，实现 TTFT P90/P99 大幅下降（领先所有 7 臂基线）。 |
| **§5.2 Trace Generalization & Goodput** | **M2** (Mooncake/Qwen) | Figure 5 (分桶增益)<br>Figure 6 (Goodput 曲线) | 生产 Trace 外推不降质；长会话整链丢失率显著降低，高并发下 TTFT SLO 达成吞吐大幅提升。 |
| **§5.3 Non-Stationary Robustness** | **M3** (drift3) | Table 3 (分相位矩阵)<br>Figure 7 (抗冲刷斜率) | 面对主导负载轮转与单轮冲刷无滞后自适应，冲刷越强多队列优势越显著，无路径依赖。 |
| **§5.4 Sensitivity & Extremes** | **M4** (Sweep & tail-stress) | Figure 8 (MRC 曲线)<br>Figure 9 (QPS 敏感度)<br>Table 4 (tail-stress 明细) | 清晰界定不同显存水位与到达率下的有效收益区间；在极端长尾压力下 TTFT P90 降低 51.9%。 |
| **§5.5 Why It Works: Tail Breakdown** | **I1** (Recompute CDF) | Figure 10 (重算 CDF)<br>Figure 11 (整链存活率) | 核心因果 1：证明将极端整链剥穿灾难转化为了安全无痛的浅尾截断。 |
| **§5.6 Why It Works: Dynamic Synergy** | **I2** (Timeline Trace) | Figure 12 (三轨同步 Trace) | 核心因果 2：直观展示 Stage 0 冲刷吸收、时间尺度对齐与后悔反馈自救的闭环协同过程。 |
| **§5.7 Boundary & Limitations** | **I3** (Boundary & Revocation) | Figure 13 (混淆矩阵)<br>Figure 14 (失效释放延迟) | 核心因果 3：诚实界定算法边界与 Trade-off，证明在线分类与失效保护高可靠。 |
| *(后续真机阶段补入)* | **Overhead Breakdown** | Table 5 (CPU $\mu\text{s}$ & RAM) | 证明热路径上零锁竞争、驱逐微秒级低延迟与极低内存元数据开销。 |

---

## 五、 后续工程落地执行路线（Action Plan）

1. **基线补齐与驱动接入**：
   - 在 `evict_policy.py` 中补充标准 `S3FIFOStrategy`；
   - 检查并确保仿真启动脚本（`sim_exp3_cells.py` / `drift3_run.py` / `build_tail_stress.py`）完整支持 8 臂命令行传入（`lru,fifo,slru,lfu,s3_fifo,t_lru,opt,heter_cache`）。
2. **生产 Trace 下载与预处理转换器**：
   - 接入 Mooncake FAST'25 轨迹（`conversation_trace.jsonl` 与 `toolagent_trace.jsonl`）；
   - 接入 Qwen/Bailian 匿名生产轨迹；
   - 编写因果虚拟 `session_id` 标注与 token block 格式转换器。
3. **M4 扫描与 I1–I3 剖析采集脚本落盘**：
   - 扩充容量与 QPS 阶梯自动化运行脚本；
   - 落地 `tail-stress` 与 `drift3` 细粒度 event-level 日志埋点导出，产出 I1、I2、I3 绘图数据。
4. **全套结果自动化汇总与真机验证推进**。
