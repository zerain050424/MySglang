# S3-FIFO 在 SGLang RadixCache 中的策略设计

---

## 一、 设计背景与 RadixCache 适配挑战

**S3-FIFO**（SOSP '23）是面向 KV / 对象缓存的三队列（**Small / Main / Ghost**）淘汰算法：利用一个占比较小的 FIFO 队列（Small）快速过滤只访问一次的瞬态流（one-hit-wonder），利用 Ghost 队列捕获“刚被淘汰又立刻回访”的对象并直接晋升至主队列（Main），而 Main 队列仅通过极低成本的饱和计数（`freq <= max_freq`）执行 Second-Chance FIFO，从而同时获得抗扫描能力与接近 LFU 的热点保留效果。

将原论文面向固定大小 KV 对象的 S3-FIFO 移植到 SGLang 的变长前缀树 **`RadixCache`** 时，必须解决以下 5 个结构性约束：

1. **叶子节点与锁约束（Leaf-Only & Lock-Safe）**：`RadixCache` 只能淘汰 `evictable_leaves`（当前无子节点且 `lock_ref == 0` 的叶子）。队列头部的节点可能是内部节点或正在被请求锁定的节点，淘汰扫描必须**原地跳过**它们，且**不得破坏其 FIFO 相对位置，也不能错误扣减其 `freq`**。
2. **变长节点与树分裂（Node Split）**：新请求部分命中已有节点时，`RadixCache._split_node` 会将一个节点一分为二（`new_parent` + `child`）。分裂不能重置或丢失原节点所在队列与已积累的 `freq`，且队列的 `tokens` 总量必须保持严格守恒。
3. **真实复用口径（Admission Match Only）**：写入新节点时的 `_inc_hit_count` 或 chunked prefill 写完后的回扫不应计为“复用”。`freq` 只能在实际发生缓存复用命中（`_match_prefix_helper` 且 `count_reuse=True`）时递增。
4. **Ghost 队列跨分裂边界匹配**：节点被逐出写入 Ghost 时是一个特定长度的后缀段；当它随后再次被请求插入时，前缀树可能已在更浅或更深的位置发生分裂，导致重插节点与原淘汰节点的切分边界不同。若仅以整节点对象或整段哈希作为 Ghost key，分裂后将无法命中 Ghost。
5. **有状态逐出接管**：S3-FIFO 的淘汰决策依赖 `S`/`M` 队列水位、队头 `freq` 判断与就地移动，无法用无状态的堆优先级 `get_priority(node)` 表达，需在 `RadixCache.evict` 中接管逐出循环。

---

## 二、 核心数据结构与默认参数

### 2.1 策略参数（`S3FIFOStrategy.__init__`）

| 参数 | 默认值 | 含义 |
|---|---|---|
| `small_ratio` | `0.1` | Small 队列目标容量占总缓存容量 `capacity` 的比例（10%） |
| `ghost_ratio` | `0.9` | Ghost 队列记录的虚拟 token 上限占 `capacity` 的比例（90%） |
| `max_freq` | `3` | 节点访问频次饱和上限（2-bit 等效计数，范围 `0..3`） |
| `ghost_chunk_tokens` | `64` | Ghost 指纹切片步长基线（实际向上对齐到 `page_size` 的整数倍） |

### 2.2 内部状态

* **`_small` / `_main`（`_S3Queue`）**：两个基于双向链表实现的 $O(1)$ FIFO 队列，实时维护队列总驻留 `tokens` 与节点数 `count`，支持 `append`、`remove`、`insert_before` 与 `move_to_tail`。
* **`_entries: Dict[int, _S3Entry]`**：以 `id(node)` 为键，记录每个活跃树节点对应的 `_S3Entry(node, queue, freq, tokens)`。
* **`_ghost_queue` 与 `_ghost_counts`**：`_ghost_queue` 按 FIFO 顺序保存 `(keys, tokens)` 以便按 `_ghost_tokens > ghost_limit` 逐出过期幽灵记录；`_ghost_counts: Dict[bytes, int]` 维护当前活跃 Ghost 指纹的多重集计数，支持多个分支共享片段时安全扣减。

---

## 三、 生命周期钩子与 `RadixCache` 接缝

`RadixCache` 在初始化检测到 `isinstance(self.eviction_strategy, S3FIFOStrategy)` 后保存 `self._s3_fifo`，绑定 `page_size`（`bind_page_size`），并在以下 5 个节点生命周期原语中同步调用：

| RadixCache 位置 | 触发时机 | S3-FIFO 钩子 | 行为说明 |
|---|---|---|---|
| `reset()` | 清空前缀树 | `reset()` | 清空 `S` / `M` / `G` 与 `_entries` 映射 |
| `_insert_helper()` | 插入新叶子 `new_node` | `on_insert(new_node)` | 计算 `new_node` 的 Ghost 指纹集合 `keys`；若任一 key 命中 `_ghost_counts`，清除对应 Ghost 计数并直接插入 **`M` 队尾**（`freq=0`）；否则插入 **`S` 队尾**（`freq=0`） |
| `_match_prefix_helper()` | 命中节点且 `count_reuse=True` | `on_hit(node)` | `entry.freq = min(entry.freq + 1, max_freq)` |
| `_split_node()` | 节点分裂为 `new_node` + `child` | `on_split(new_node, child)` | 将 `new_node` 通过 `insert_before` 原地插在 `child` 之前，**继承 `child` 所在队列（`S` 或 `M`）与当前 `freq`**；按分裂后的实际 `value` 长度重算双方 `tokens`，保持所在队列 `queue.tokens` 守恒，并置空 `new_node._s3_end_hash` |
| `_delete_leaf()` | 淘汰或释放叶子节点 | `on_remove(node)` | 从 `_entries` 与所在队列中 $O(1)$ 移除并扣减 `queue.tokens` |

> **禁用无状态接口**：`S3FIFOStrategy.get_priority(node)` 显式抛出 `NotImplementedError`，防止任何调用路径误按静态堆序执行淘汰。

---

## 四、 淘汰状态机（`evict_one`）

在 `RadixCache.evict` 中，每次需要腾出空间时循环调用 `self._s3_fifo.evict_one(self.evictable_leaves, capacity=capacity)`，依次释放 `victim` 并触发 `_delete_leaf(victim)`。单次挑选逻辑如下：

```
capacity_eff = capacity if capacity > 0 else (S.tokens + M.tokens)
small_limit  = small_ratio * capacity_eff
ghost_limit  = ghost_ratio * capacity_eff
```

1. **优先检查 Small 队列（当 `S.tokens >= small_limit` 时，`enforce_limit=True`）**：
   * 从 `S.head` 向后遍历：
     * 若 `S.tokens < small_limit`，停止扫描并转入步骤 2；
     * 若 `cur.node not in evictable_leaves`（内部节点或被锁节点），**原地跳过**，保留在 `S` 原位；
     * 若 `cur.freq >= 1`：说明在 Small 中被真实重读过，将其从 `S` 移出，**`freq` 归零后追加到 `M` 队尾**，继续向后扫描；
     * 若 `cur.freq == 0`：确认为 one-hit-wonder，将其从 `S` 与 `_entries` 移除，调用 `_record_ghost` 写入 Ghost 队列（超出 `ghost_limit` 时从 `G` 队头淘汰旧记录），返回 `cur.node` 作为本轮 `victim`。
2. **扫描 Main 队列（`_evict_from_main`）**：
   * 最多扫描 `max_freq + 1` 轮（保证原本 `freq == max_freq` 的节点也能在扣减后被淘汰，避免死循环）：
     * 从 `M.head` 遍历当前队列长度 `n` 个节点：
     * 若 `cur.node not in evictable_leaves`，**原地跳过**，不扣减 `freq`、不移动位置；
     * 若 `cur.freq >= 1`：**`cur.freq -= 1` 并移至 `M` 队尾**（Second-Chance）；
     * 若 `cur.freq == 0`：从 `M` 与 `_entries` 移除并**直接返回 `cur.node` 淘汰**（从 Main 淘汰的节点**不再进入 Ghost**）。
3. **保底降级路径（Fallback）**：
   * 极端情况下（例如 `S.tokens < small_limit`，但 `M` 中所有节点均为不可淘汰的内部节点或加锁节点，`evictable_leaves` 全在 `S` 中），步骤 1 未执行且步骤 2 返回 `None`。
   * 此时放宽限制执行 `_evict_from_small(..., enforce_limit=False)` 允许抽干 `S` 中的可淘汰叶子；若仍无（如在遍历过程中发生晋升使所有叶子进入 `M`），再执行一轮 `_evict_from_main`；最终兜底返回 `min(evictable_leaves, key=lambda n: n.id)`，确保只要 `evictable_leaves` 非空就必有进展。

---

## 五、 Ghost 队列链式前缀指纹设计

为解决节点分裂导致的前缀切分粒度不一致问题，Ghost 指纹采用**从根到叶的链式前缀 Blake2b-64 增量哈希 + Page 对齐定长分片**：

1. **块步长对齐（`_chunk_step`）**：将 `ghost_chunk_tokens`（默认 64）向上对齐为 `page_size` 的最小整数倍 `step`。
2. **链式累加与缓存（`_ensure_parent_hash` / `_compute_node_ghost_keys`）**：
   * 根节点起始摘要为全零 8 字节 `_ROOT_DIGEST`。
   * 计算某节点的 Ghost keys 时，先沿 `parent` 链向上查找或懒计算父节点的结束摘要 `_s3_end_hash`。
   * 从节点的绝对起始位置 `abs_start` 出发，按 `page_size` 边界逐页将 `token_ids`（以小端 `int64` 序列化）喂入 `hashlib.blake2b(..., digest_size=8)` 累积更新 `cur_hash`。
   * 每当累计位置 `pos % step == 0` 时，生成一条切片指纹 `struct.pack("<Q", pos) + cur_hash`；若节点不足一个 `step` 未触发整除，则在节点末尾补记一条指纹，并将最终 `cur_hash` 缓存在 `node._s3_end_hash` 供后代复用。
3. **效果**：只要后续重插请求与此前被淘汰分支在任意 `step`（如 64 tokens）对齐边界上具有相同的前缀序列，即便中间经历过任意次 `_split_node`，其产生的 `keys` 仍能精确匹配 `_ghost_counts`，实现准确的 Ghost 召回与 `G -> M` 晋升。

---
