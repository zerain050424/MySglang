# HeterCache（`S3-heter` 架构规范）

## 一、 Motivation

### 1.1 TTFT P90 由长前缀链被整链逐出后的重算峰值决定

在大模型推理服务中，单次请求的首字延迟可写为：

$$\text{TTFT} = T_{\text{queue}} + \text{Cost}_{\text{prefill}}\bigl(L_{\text{prompt}},\ L_{\text{prompt}} - L_{\text{hit}}\bigr)$$

`tail-stress` 实验表明：`LRU` 与 `OPT` 的总命中率仅相差 `7.2pp`（78.1% vs 85.3%），但 **TTFT P90 相差 4.4 倍**（792ms vs 180ms）。原因在于：
* 将 `12,000` 个未命中 token 均摊到 20 次请求（每次削尾 `600` token），单次仅增加约 `72ms`，完全不会进入 P90；
* 若把某条活跃多轮会话的前缀**从叶到根整条淘汰**（`hit = 0`），单次重算 `12,000` token 直接产生 **`1.44s`** 尖峰，且下一轮重插后在空窗期再次变旧被淘汰，陷入整链重算 → 重新插入 → 再被整链淘汰的恶性循环。

### 1.2 频率信号的二象性与 Stage 0 失忆循环

对多组异构基准（`FrequenceExp-B`）与工业生产 Trace（`Mooncake FAST'25`、`Qwen-Bailian A+B`）的策略无关微观统计揭示了频率信号的双重特性：
1. **极强的准入阶跃（$f=1 \to f\ge 2$）**：三大负载均存在显著的二元准入分水岭——`FrequenceExp-B`（`22.1% → 94.4%`）、`Mooncake`（`22.8% → 74.8%`）、`Bailian`（`18.2% → 85.2%`，其中单轮 API `traceB` $f=1$ 仅 `2.8%` 重用）。
2. **多轮场景下的 $f\ge 2$ 生命周期悖论**：在 `FrequenceExp-B` 慢多轮对话轨上，未来重用率随历史频次 $f$ 升高反而单调下跌（`83.4% → 60.1%`），用原始 LFU 频次做淘汰排序会把慢多轮命中率打崩。
3. **Stage 0 失忆循环**：在高压单轮冲刷下，若所有首轮块都归入优先淘汰区且淘汰后不留记忆，当淘汰周转周期（数秒至二十秒）短于次轮到达间隔（`Mooncake` `f=1` 重用间隔 P50=`132.0s`、`Bailian` P50=`136.7s`）时，高价值共享前缀与首轮多轮前缀会在积累到第二次命中前被反复淘汰、重新插入、再次淘汰。

因此，**频率应严格用作“Stage 0 → Stage 1 升级门控（配合 Ghost 记忆打破失忆循环）”，而非 Stage 1 的淘汰排序依据**；同时彻底摒弃脆弱的前置语义分类器（如 `tool_call`、上下文增长量、人工硬阈值），仅依靠**复用溯源（跨会话 vs 同会话）**与**实测轮间间隔**驱动全系统。

---

## 二、 Core Architecture

### 2.1 三队列模型（零语义启发式）

全系统彻底取消 `agentic`/`chat` 硬切分与前置语义分类器，仅保留 **3 个因果定义队列**：

| 队列枚举 | 队列名 | 所处阶段 | 因果定义与职责 |
|---|---|---|---|
| **`QTRANS`** | `trans` | Stage 0 | 首次出现且未获复用证明的瞬态块（含未确认会话首轮块、跨会话模板后的私有一次性后缀）。严格优先排空，对 Stage 1 零污染。 |
| **`QSTRUCT`** | `struct` | Stage 1 | 经**跨会话复用**（缓存内命中或 Ghost 命中且 `incoming_sid != owner_sid`）晋升的共享前缀模板块。 |
| **`QPRIVATE`** | `private` | Stage 1 | 经**同会话复用**（缓存内命中或 Ghost 命中且 `incoming_sid == owner_sid`）晋升的私有长链块，以及已晋升多轮会话（`SessionType.PRIVATE`）后续轮次新追加的后缀块。 |

### 2.2 两阶段流水线 + Ghost 门控总览

```mermaid
flowchart TD
    Req["新请求到达 (session_id, tokens)"] --> Match["RadixCache 前缀匹配"]
    Match -->|"缓存内命中"| HitCheck{"incoming_sid == node.owner_sid ?"}
    HitCheck -->|"否 (跨会话)"| PromStructHit["节点升为 QSTRUCT<br/>reuse_cross+=1, node_share+1"]
    HitCheck -->|"是 (同会话)"| PromPrivHit["节点升为 QPRIVATE, reuse_count+=1<br/>会话升为 PRIVATE, 记录 gap"]

    Match -->|"未命中后缀插入"| SessCheck{"会话已是 PRIVATE ?"}
    SessCheck -->|"是 (Turn 2+ 新后缀)"| DirectPriv["直通 Stage 1 (QPRIVATE)"]
    SessCheck -->|"否 (新会话 / 单轮会话)"| GhostCheck["按页/块查 Ghost Queue<br/>求最长连续 Ghost 命中前缀 L_g"]

    GhostCheck -->|"L_g == 0"| StayTrans["整节点入 Stage 0 (QTRANS)"]
    GhostCheck -->|"0 < L_g <= L_node"| SplitNode["若 L_g < L_node 则在 L_g 处切分<br/>尾块留 Stage 0 (QTRANS)"]
    SplitNode --> GhostProvenance{"incoming_sid == ghost.owner_sid ?"}
    GhostProvenance -->|"否 (跨会话 Ghost 命中)"| GhostStruct["前缀升为 QSTRUCT<br/>回填 reuse_cross=1 & node_share"]
    GhostProvenance -->|"是 (同会话 Ghost 命中)"| GhostPriv["前缀升为 QPRIVATE, 回填 reuse_count=1<br/>会话升为 PRIVATE, 记录 gap=now-ghost.ts"]

    StayTrans -->|"Stage 0 淘汰 (非老化)"| WriteGhost["写入 Ghost Queue<br/>hash -> (owner_sid, last_access_ts)"]
    PromStructHit & PromPrivHit & DirectPriv & GhostStruct & GhostPriv --> Stage1["Stage 1 全树统一定价<br/>连续 τ(n) + baseline_q + RegretGate S_q"]
```

---

## 三、 Eviction Policy

### 3.1 Stage 0 准入隔离、Ghost Queue 与复用溯源分流

#### 1. Stage 0 严格排空判据（无豁免期、无比例超参）
节点 $n$ 进入 Stage 0 当且仅当满足以下任一条件：
1. **已老化/终结的死链节点**：`is_aged(n) == True`
   - `QSTRUCT`：达到跨会话共享阈值后按固定 TTL 老化；
   - `QPRIVATE`：非跨会话共享（`share_of(n) < share_min` 且 `reuse_cross(n) == 0`）且会话闲置超过动态寿命：
     $$L_{\text{life}}(s) = \text{clip}\bigl(4.0 \times P_{90}(s.\text{gaps}),\ 180\text{s},\ 1800\text{s}\bigr) \qquad (|s.\text{gaps}| \ge 3)$$
2. **未复用的 `QTRANS` 瞬态节点**：
   $$\text{tag}(n) = \text{QTRANS} \ \land\ \text{reuse\_count}(n) = 0 \ \land\ \text{reuse\_cross}(n) = 0 \ \land\ \text{share\_of}(n) < \text{share\_min}$$

只要可淘汰叶子集合 $\mathcal{L}$ 中存在 Stage 0 节点，淘汰器**一律先排空 Stage 0**，队内排序键为：
$$\text{key}_0(n) = \bigl(\mathbb{I}[\neg\text{is\_aged}(n)],\ t_{\text{last}}(n),\ \text{id}(n)\bigr)$$
（老化死链最先，其次未复用 `QTRANS` 按最早访问时间升序排空）。

#### 2. Ghost Queue 规格（打破失忆循环）
* **数据结构**：有界 FIFO 环表，容量上限默认等于 **`1.0 ×` 缓存总 token 容量**（仅存元数据，不占 KV 显存）。
* **键粒度**：沿前缀路径按页/块边界计算增量 `blake2b` 8-byte 哈希（与 `S3-FIFO` 同源，含绝对位置与父链哈希）。
* **值内容**：每个哈希条目记录 **`(owner_sid, last_access_ts)`**。
* **写入来源**：仅**非老化 Stage 0（`QTRANS`）**节点被淘汰时写入 Ghost；老化死链与 Stage 1 淘汰节点不写入 Ghost，防止冷块挤占 Ghost 窗口。

#### 3. 插入时最长连续 Ghost 匹配、切分与证据回填
当新请求向 `RadixCache` 插入未命中后缀节点 $n$ 时：
1. 若归属会话已晋升为 `SessionType.PRIVATE` → 整节点直接标 `QPRIVATE` 进入 Stage 1（避免多轮会话每轮新尾块承受 1-turn miss 税）。
2. 否则先标 `QTRANS`，从前缀向后缀顺序查询 Ghost，找到**最长连续命中前缀长度 $L_g$**（并记录该命中前缀的 `(owner_sid, last_access_ts)`）：
   * 若 $L_g = 0$：整节点留 Stage 0（`QTRANS`）。
   * 若 $0 < L_g < |n|$：在 $L_g$ 处就地切分节点，仅将前段 $[0, L_g)$ 晋升，后段 $[L_g, |n|)$ 保持 `QTRANS` 留在 Stage 0（防止单轮私有尾块搭共享前缀便车）。
   * 对晋升前缀段 $p$ 按复用溯源分流并**回填 Stage 1 证据**：
     * **跨会话（`incoming_sid != owner_sid` 或任一为 `None`）**：标 `QSTRUCT`，回填 `p.reuse_cross = 1` 并向 `NodeShareLedger` 登记 `(owner_sid, incoming_sid)`；**不晋升当前会话**。
     * **同会话（`incoming_sid == owner_sid` 且非 `None`）**：标 `QPRIVATE`，回填 `p.reuse_count = 1`，同步调用 `SessionRegistry.promote_private(incoming_sid, gap = now - last_access_ts, now)` 将该会话晋升为 `PRIVATE` 并写入首条轮间间隔。

---

### 3.2 Stage 1 连续时间尺度对齐

彻底移除按队列硬编码的 `tau_agentic` / `tau_chat` 先验，Stage 1 仅对 `QPRIVATE` 与 `QSTRUCT` 使用统一的基准参考尺度 $\tau_{\text{ref}} = 120\text{s}$，按各自因果信号计算节点特征时间尺度 $\tau(n)$：

$$\tau(n) = \begin{cases} \text{clip}\bigl(\text{median}(s.\text{gaps}),\ \tau_{\min},\ \tau_{\max}\bigr), & \text{if } q = \text{private} \ \land\ s \neq \text{None} \ \land\ |s.\text{gaps}| \ge 1 \\ \tau_{\text{ref}}, & \text{if } q = \text{private} \ \land\ (s = \text{None} \ \lor\ |s.\text{gaps}| = 0) \\ \tau_{\text{ref}} \cdot \min\Bigl(S_{\text{share}}^{\max},\ 1.0 + \ln\bigl(1 + \text{share}(n)\bigr)\Bigr), & \text{if } q = \text{struct} \end{cases}$$

其中默认参数：$\tau_{\text{ref}} = 120\text{s}$，$\tau_{\min} = 7.5\text{s}$，$\tau_{\max} = 360\text{s}$，$S_{\text{share}}^{\max} = 4.0$。

由此定义**时间尺度归一化后的等效访问时刻 $\tilde{t}_{\text{lat}}(n)$**（值越小代表等效空闲度越高、越优先淘汰）：

$$\tilde{t}_{\text{lat}}(n) = t_{\text{now}} - \frac{\tau_{\text{ref}}}{\tau(n)} \cdot \bigl(t_{\text{now}} - t_{\text{last}}(n)\bigr)$$

* **物理含义**：
  * **高频私有会话**（如实测 `median(gaps) = 6s` → 夹至 `7.5s`）：活跃时极新鲜，一旦停顿 15s 即等效折旧 `240s`，迅速让位；
  * **慢速私有会话**（如实测 `median(gaps) = 120s`）：停顿 45s 仅等效折旧 `45s`，在空窗期内不受高频会话 recency 挤压；
  * **高扇出共享模板**（`QSTRUCT`）：随跨会话共享度 `share(n)` 对数增长至最高 `4×` 衰减抗性，稳定保护热系统提示词，同时避免低频 `share=2` 冷模板长期霸占缓存。

---

### 3.3 分队列 TTFT 保护基线与失效保护机制

#### 1. 分队列保护基线（Protection Baseline）

| 队列 $q$ | 有效证据门 `has_evidence(n)` | TTFT 保护基线 $\text{baseline}_q(n)$ |
|---|---|---|
| **`struct`** | $\text{shared\_depth}(n) > 0$（链上存在 `share_of >= share_min` 或 `reuse_cross > 0`） | $\text{shared\_depth}(n)$（`floor = 0`） |
| **`private`** | $\text{reread\_depth}(n) > 0$ 或 $|s.\text{gaps}| \ge 1$ | $\max\bigl(8192,\ \text{reread\_depth}(n)\bigr)$ |

#### 2. 会话老化两级失效保护
* **Stage 1 失效**：当路径上所有归属会话均满足 `session_expired == True` 时，有效性开关 $\mathbb{I}[\text{valid}(n)] = 0$，保护基线罚项归零；
* **Stage 0 回收**：老化节点同时命中 `is_aged(n)`，直接进入 Stage 0 最优先排空（且不写入 Ghost）。

---

### 3.4 面向尾延迟的后悔保护 $R_q^{\text{tail}}$

后悔门在 Stage 1 两队列 $q \in \{\text{struct}, \text{private}\}$ 上独立追踪大重算事件：
1. **写入侧**：Stage 1 淘汰节点 $v$ 时，登记其断点页内容键哈希，并在滑窗 $W$（默认 `120s`）内累加淘汰量 $E_q(W) += \text{span}$。
2. **反馈侧**：前缀未完全命中时，设重算量 $\Delta L_{\text{recomp}} = L_{\text{prompt}} - L_{\text{matched}}$；若断点键命中滑窗记录，则：
   $$G_{\text{event}} = \begin{cases} \Delta L_{\text{recomp}}, & \Delta L_{\text{recomp}} \ge L_{\text{tail}} \ (\text{默认 } 2048\text{ tok}) \\ 0, & \text{otherwise} \end{cases}$$
   累加 $G_q(W) += G_{\text{event}}$。
3. **单侧放大乘数 $S_q$（Monotonic Tail Boost）**：
   $$R_q^{\text{tail}} = \begin{cases} \dfrac{G_q(W)}{E_q(W)}, & E_q(W) \ge E_{\min} \ (\text{默认 } 4096) \\ 0, & \text{otherwise} \end{cases}, \qquad S_q = \text{clip}\bigl(1.0 + \beta \cdot R_q^{\text{tail}},\ 1.0,\ S_{\max}\bigr)$$
   默认 $\beta = 1.0,\ S_{\max} = 4.0$。

---

### 3.5 Stage 1 淘汰优先级计算公式

Stage 1 对全树所有可淘汰叶子 $n \in \mathcal{L}$ 计算单一可比排序键（取 `min` 淘汰）：

$$\text{key}_1(n) = \Bigl(\tilde{t}_{\text{lat}}(n) + \mathbb{I}[\text{valid}(n)] \cdot S_q \cdot w \cdot \max\bigl(0,\ \text{baseline}_q(n) - \text{remain}(n)\bigr),\ -\text{remain}(n),\ \text{id}(n)\Bigr)$$

其中 $w = 0.02$；$\mathbb{I}[\text{valid}(n)] = 1$ 当且仅当 `has_evidence(n)` 为真且链上并非所有节点均已 `session_expired`。
