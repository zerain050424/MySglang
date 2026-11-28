# HeterCache

## 一、 Motivation

### 1.1 TTFT P90 由长前缀链被整链逐出后的重算峰值决定

在大模型推理服务中，单次请求的首字延迟可写为：

$$\text{TTFT} = T_{\text{queue}} + \text{Cost}_{\text{prefill}}\bigl(L_{\text{prompt}},\ L_{\text{prompt}} - L_{\text{hit}}\bigr)$$

`tail-stress` 实验表明：`LRU` 与 `OPT` 的总命中率仅相差 `7.2pp`（78.1% vs 85.3%），但 **TTFT P90 相差 4.4 倍**（792ms vs 180ms）。原因在于：
* 将 `12,000` 个未命中 token 均摊到 20 次请求（每次削尾 `600` token），单次仅增加约 `72ms`，完全不会进入 P90；
* 若把某条活跃多轮会话的前缀**从叶到根整条淘汰**（`hit = 0`），单次重算 `12,000` token 直接产生 **`1.44s`** 尖峰，且下一轮重插后在空窗期再次变旧被淘汰，陷入整链重算 → 重新插入 → 再被整链淘汰的恶性循环。


## 二、key strategy

### 2.1 多队列设计的作用
1. **冲刷隔离**：识别并快速排空零复用的单轮瞬态流（`QTRANS`）与已确认终结的死会话残链，防止单次无价值流量冲刷多轮前缀。
2. **分队列近期性**：不同队列的近期性不在同一尺度上（闲置 30s 的 `agentic` 已历时 5× $T_{50}$，而闲置 30s 的 `chat` 仅历时 0.25× $T_{50}$）。通过分队列近期性隔离,消除高频流对低频长链的系统性 recency 挤压。
3. **分队列TTFT保护配额与尾延迟后悔保护**：按队列语义定义TTFT保底配额，并用面向**大重算事件**的后悔率放大受灾队列的保护强度。

### 2.2 两阶段决策流水线

![alt text](image.png)

---

## 三、 Eviction Policy

### 3.1 Stage 0：单次请求隔离与垃圾会话回收
节点 $n$ 进入 Stage 0 当且仅当满足以下任一条件：
1. **未复用的单轮瞬态节点**：
   $$\text{session\_type}(n) = \text{TRANS} \ \land\ \text{reuse\_count}(n) = 0 \ \land\ \text{share\_of}(n) < \text{share\_min}$$
2. **已确认终结的私有会话节点**：
   $$\text{share\_of}(n) < \text{share\_min} \ \land\ \text{reuse\_cross}(n) = 0 \ \land\ \text{session\_expired}(n) = \text{True}$$
   其中 `session_expired`为真条件为: 会话闲置时长超过其寿命 $L_{\text{life}} = \text{clip}(4 \times \text{该会话最近 8 次轮间隔的 P90},\ 180\text{s},\ 1800\text{s})$ 时触发


---

### 3.2 分队列近期性：时间尺度对齐

为消除高频短间隔的Agentic队列在近期性上对低频长间隔Chat队列有着天然的巨大优势，定义节点 $n$（归属队列 $q$，归属会话状态 $s$）的**特征回访时间尺度 $\tau(n)$**：

$$\tau(n) = \begin{cases} \text{clip}\bigl(\text{median}(s.\text{gaps}),\ 0.5\,\tau_q,\ 3.0\,\tau_q\bigr), & \text{if } s \neq \text{None} \ \land\ |s.\text{gaps}| \ge 2 \\ \tau_q, & \text{otherwise} \end{cases}$$

其中队列先验尺度取自负载统计特征（$\tau_{\text{ref}}$是整个多队列时间对齐机制的基准参考时间尺度,在设计中固定取 chat 队列的先验周期）：
* $\tau_{\text{chat}} = 120\text{s}$（对应多轮人工交互尺度）；
* $\tau_{\text{agentic}} = 15\text{s}$（对应高频工具调用尺度）；
* $\tau_{\text{struct}} = 120\text{s}$（模板按基准墙钟尺度衰减）。

由此定义**时间尺度归一化后的等效访问时刻 $\tilde{t}_{\text{lat}}(n)$**（当前时间减去等效空闲时间,值越小代表等效空闲时间越高,近期性越差）：

$$\tilde{t}_{\text{lat}}(n) = t_{\text{now}} - \frac{\tau_{\text{ref}}}{\tau(n)} \cdot \bigl(t_{\text{now}} - t_{\text{last}}(n)\bigr)$$

* **物理含义**：
  * 对 `chat`（$\tau = 120\text{s}$）：闲置 $45\text{s}$ 等效折旧 $45\text{s}$；
  * 对 `agentic`（$\tau = 15\text{s}$）：闲置 $15\text{s}$ 已历经一个完整周期，等效折旧时间 $\frac{120}{15} \times 15 = 120\text{s}$！
  * 当 `agentic` 活跃（3s 内刚访问）时，其等效折旧时间仅 $24\text{s}$，仍受充分保护；一旦 `agentic` 闲置超过十余秒未归，它会比正常空窗期（45s）内的 `chat` 更快出池，从而在不设硬配额的前提下实现**跨队列近期性公平**。

---

### 3.3 分队列TTFT保护配额 $\text{baseline}_q(n)$ 与失效保护机制

在统一链形定价中，不同队列依据自身的负载类型使用差异化的**TTFT保护配额**，并辅以严格的**失效保护机制**以避免僵尸会话长期占用缓存：

#### 1. 分队列保护基线（Protection Baseline）
保护基线 $\text{baseline}_q(n)$ 定义了系统为防止断链重算尖峰所承诺给予的前缀最小保护深度：

| 队列 $q$ | 依据 | TTFT保护配额 |
|---|---|---|
| **`struct`** | $\text{shared\_depth}(n) > 0$（链上存在 `share_of >= share_min` 或 `reuse_cross > 0`） | $\text{shared\_depth}(n)$ |
| **`chat`** | `reread_depth > 0` 或 `len(s.gaps) >= 1` | $\max\bigl(\text{floor}_{\text{chat}},\ \text{reread\_depth}(n)\bigr)$（默认 $\text{floor}_{\text{chat}} = 8192$） |
| **`agentic`** | `reread_depth > 0` 或 `len(s.gaps) >= 1` | $\max\bigl(\text{floor}_{\text{agentic}},\ \text{reread\_depth}(n)\bigr)$（默认 $\text{floor}_{\text{agentic}} = 8192$） |

#### 2. 会话老化淘汰机制
为了防止未终结前缀被误杀，系统给予TTFT保底配额以保护TTFT时延；但若会话已自然终结（如用户离开、Agent 任务结束），继续维持保护基线会导致新会话被拒之门外。
为此设计两级联动失效保护：
1. **Stage1失效**：
   在 Stage 1 排序键中引入有效性开关 $\mathbb{I}[\text{valid}(n)]$。当检测到会话已终结,立即置 $\mathbb{I}[\text{valid}(n)] = 0$。
   节点获得的保护直接归零，其排序键退化为基础时间戳 $\tilde{t}_{\text{lat}}(n)$，在全树比价中迅速浮上水面被淘汰。
2. **Stage 0 直接淘汰**：
   老化的会话，直接分流进入 Stage 0，在显存池承压时优先淘汰

---

### 3.4 面向尾延迟的后悔保护 $R_q^{\text{tail}}$
1. **写入侧**：
   * Stage 1 淘汰节点 $v$ 时，对其断点页内容键做哈希，并在滑窗 $W$ 内累加淘汰量 $E_q(W) += \text{span}$。
2. **反馈侧**：
   * 请求在前缀匹配时发生前缀未完全命中时，设本次重算量为 $\Delta L_{\text{recomp}} = L_{\text{prompt}} - L_{\text{matched}}$。
   * 若 `matched` 处的断点键命中已有的哈希,则开始计算**尾重算后悔量**：
     $$G_{\text{event}} = \begin{cases} \Delta L_{\text{recomp}}, & \Delta L_{\text{recomp}} \ge L_{\text{tail}} \ (\text{默认 } 2048\text{ tok，对应显著 TTFT 劣化}) \\ 0, & \Delta L_{\text{recomp}} < L_{\text{tail}} \ (\text{轻微尾截断不触发尾延迟保护放大}) \end{cases}$$
     滑窗内累加 $G_q(W) += G_{\text{event}}$。
3. **单侧放大乘数 $S_q$（Monotonic Tail Boost）**：
   $$R_q^{\text{tail}} = \begin{cases} \dfrac{G_q(W)}{E_q(W)}, & E_q(W) \ge E_{\min} \ (\text{默认 } 4096) \\ 0, & \text{otherwise} \end{cases}$$
   $$S_q = \text{clip}\Bigl(1.0 + \beta \cdot R_q^{\text{tail}},\ \mathbf{1.0},\ S_{\max}\Bigr) \qquad (\text{默认 } \beta = 1.0,\ S_{\max} = 4.0)$$
---

### 3.5 Stage 1 淘汰优先级计算公式:

综合 3.2–3.4，Stage 1 对全树所有可淘汰叶子 $n \in \mathcal{L}$ 计算单一可比排序键（取 `min` 淘汰）：

$$\text{key}(n) = \Bigl(\tilde{t}_{\text{lat}}(n) + \mathbb{I}[\text{valid}(n)] \cdot S_q \cdot w \cdot \max\bigl(0,\ \text{baseline}_q(n) - \text{remain}(n)\bigr),\ -\text{remain}(n),\ \text{id}(n)\Bigr)$$

其中 $\mathbb{I}[\text{valid}(n)]$ 为会话老化降级门控：当 `has_evidence(n)` 为真且未触发 `session_expired` 时为 $1$；一旦触发失效保护，保护基线惩罚项清零，允许平滑淘汰。

---