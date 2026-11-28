# HeterCache `S3-heter` 架构重构实施手册（`DESIGN_PLAN.md`）

> **受众**：执行本次代码重构的下游 Agent。
> **前置必读**：[Design.md](file:///home/rain/MySglang/Heter-Bench/Design.md)（架构规范）、[AGENTS.md](file:///home/rain/MySglang/AGENTS.md)（仓库硬约束与口径不变量）、[TaskGuide.md](file:///home/rain/MySglang/Heter-Bench/TaskGuide.md)（远程环境与运行铁律）。

---

## 0. 分支、原则与硬性约束

1. **目标分支**：所有修改必须在 **`S3-heter`** 分支进行（本地与远程均从当前 `S3-heter` 切出/同步，严禁在 `W1-NEW` / `W1-NEW-OPT` 上直接修改；未经用户明确要求**禁止 `git push`**）。
2. **破坏性重构原则（零前向兼容）**：
   - 彻底删除 `QAGENT`/`QCHAT`、`SessionType.{STRUCT,CHAT,AGENTIC}`、语义分类器（`tool_call`、`context_growth`、`GAP_SPLIT_S`）、`force_agentic`、`one_shot_include_struct`、`one_shot_idle_s`、`one_shot_idle_pressure_s`、`tau_by_queue`。
   - **禁止**为了兼容旧测试或旧配置保留兼容开关、别名或 fallback 分支。
3. **三条不可破坏的口径不变量**（源自 [AGENTS.md](file:///home/rain/MySglang/AGENTS.md)）：
   - `record_evict` 必须早于 `free_segment` 和 `_delete_leaf`；**Ghost 写入必须在节点摘树（`_delete_leaf`）之前完成**（依赖完整父链计算前缀哈希）。
   - `SessionProbe.on_charge` 必须在 `d` 截断之前回调。
   - 节点“是否被重读”只认 `TreeNode.reuse_count` / `reuse_cross`，绝不用上游 `hit_count`。
4. **本地/远程测试铁律**：
   - 本地无 `torch` 完整链，纯逻辑单测必须用 stub 加载并加 `PYTHONDONTWRITEBYTECODE=1`（参考 [test_share_one_shot.py](file:///home/rain/MySglang/test/manual/test_share_one_shot.py)）。
   - 远程仿真必须设置 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1` 并在 worker 内调 `torch.set_num_threads(1)`；结果写入 `/root/autodl-tmp/`。

---

## Batch 1：新增 Ghost Queue 模块

### 目标文件
- **[NEW]** `python/sglang/srt/mem_cache/heter_cache/ghost.py`

### 设计规格与接口
复用 [evict_policy.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/evict_policy.py#L243-L321) 中 `S3FIFOStrategy` 经过验证的增量 `blake2b`（8-byte digest）前缀哈希算法，实现 `HeterGhostQueue`：

```python
@dataclasses.dataclass(slots=True)
class GhostEntry:
    owner_sid: Optional[str]
    last_access_ts: float

class HeterGhostQueue:
    def __init__(self, ratio: float = 1.0, page_size: int = 1, max_chunk_tokens: int = 64) -> None: ...
    def bind_capacity(self, capacity_tokens: int, page_size: int = 1) -> None: ...
    def on_split(self, new_parent: TreeNode, child: TreeNode) -> None: ...
    def record_evict(self, node: TreeNode, owner_sid: Optional[str], ts: float) -> None: ...
    def match_prefix(self, node: TreeNode) -> Tuple[int, Optional[str], float]:
        """沿节点前缀按 chunk 边界顺序查询 Ghost。
        返回 (matched_tokens, owner_sid, last_access_ts)：
        - matched_tokens == 0 表示无命中；
        - 若连续多个 chunk 命中，以首个不命中 chunk 为止（最长连续前缀）；
        - 若命中跨多个 owner_sid，owner_sid 返回 None（按跨会话处理）；
        - 命中后从活跃索引中消费（pop）对应 chunk 条目，避免重复触发。
        """
    def reset(self) -> None: ...
    def stats(self) -> Dict[str, int]: ...
```

### 关键实现要点
1. **哈希缓存属性名**：使用 `node._heter_end_hash`（避免与 `S3FIFOStrategy._s3_end_hash` 冲突）。
2. **有界 FIFO 淘汰**：维护 `collections.deque[(keys, tokens)]` 与 `dict[bytes, GhostEntry]`（可附引用计数防重复 key 误删），当 `self._ghost_tokens > self._ghost_limit`（`int(capacity_tokens * ratio)`）时从队头弹旧条目。
3. **Chunk 步长**：`step = page_size`（当 `page_size >= max_chunk_tokens`）或 `max(page_size, (max_chunk_tokens // page_size) * page_size)`；`match_prefix` 必须保证返回的 `matched_tokens` **严格对齐 `page_size`**（供 `RadixCache._split_node` 直接切分）。
4. **容量未绑定保护**：若 `capacity_tokens <= 0`（如部分 mock 单测未传 allocator 容量），默认兜底 `ghost_limit = 0`（静默不写入，不报错），单测可显式调用 `bind_capacity(...)`。

### 本批验收
- 编写最小纯 Python 断言验证：`record_evict` 写入 → `match_prefix` 命中全前缀/部分前缀（返回精确 `page_size` 对齐长度）→ 超出 `capacity * ratio` 后最老条目被 FIFO 淘汰 → 命中后不再重复命中。

---

## Batch 2：数据模型与会话账本彻底去语义化

### 目标文件
- **[MODIFY]** [python/sglang/srt/mem_cache/heter_cache/utils.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/utils.py)

### 精确修改点
1. **精简枚举与常量（L31–L140 及模块尾部常量表）**：
   - `SessionType` 仅保留：`TRANS = "trans"`、`PRIVATE = "private"`（删除 `STRUCT`、`CHAT`、`AGENTIC`）。
   - `HeterCacheNodeTag` 仅保留：`QTRANS = "qtrans"`、`QSTRUCT = "qstruct"`、`QPRIVATE = "qprivate"`。
   - `HeterCacheNodeTag.coerce` 缺失/未知时回落 `QPRIVATE`（原回落 `QCHAT`）。
   - `QUEUE_NAMES = ("trans", "struct", "private")`，`VALUE_QUEUES = ("struct", "private")`。
   - `_QUEUE_NAME = {QTRANS: "trans", QSTRUCT: "struct", QPRIVATE: "private"}`，`_QUEUE_TO_TAG` 同步更新。
   - `DEFAULT_AGEING_TTL_S = {"trans": 0.0, "struct": 3600.0, "private": 1800.0}`（移除 `agentic`/`chat`）。
   - `session_type_to_node_tag`：`{SessionType.TRANS: QTRANS, SessionType.PRIVATE: QPRIVATE}`。
   - 删除不再使用的 `ONE_SHOT_IDLE_S`、`ONE_SHOT_IDLE_PRESSURE_S`、`_REUSE_CONFIG`（若 `regret_ledger.py` 引用 `reuse_interval_median`，检查并更新为返回 `None` 或直接读政策视野）。

2. **精简 `ShareParams`（L208–L275）**：
   - 删除：`one_shot_idle_s`、`one_shot_idle_pressure_s`、`one_shot_include_struct`。
   - 新增：`ghost_ratio: float = 1.0`（校验 `>= 0.0`）。
   - 保留：`share_min`、`ageing_ttl_s`、`ageing_mode`、`session_ttl_k`、`session_ttl_min_s`、`session_ttl_max_s`、`session_ttl_min_gaps`。

3. **更新 `RegretGateParams`（L277–L388）**：
   - 删除：`tau_by_queue`。
   - 更新默认值：`floor_by_queue = {"struct": 0, "private": 8192}`。
   - 新增/固化连续时间尺度参数：
     - `tau_ref_s: float = 120.0`
     - `tau_private_min_s: float = 7.5`
     - `tau_private_max_s: float = 360.0`
     - `struct_share_scale_max: float = 4.0`（默认 `4.0`，不再是 `1.0` 开关）
   - 校验：`0 < tau_private_min_s <= tau_private_max_s`，`struct_share_scale_max >= 1.0`。

4. **彻底清理 `SessionState` 与 `SessionRegistry`（L465–L955）**：
   - `SessionState` 删除：`first_context_len`、`latest_context_len`、`tool_call_count`、`cross_session_shared`、`classifier_gaps`、`classifier_last_request_start`、`classifier_last_rid`、`turn_count`。保留：`session_id`、`session_type`（默认 `SessionType.TRANS`）、`gaps`、`L`、`d`、`last_active`、`last_rid`、`node_count`、`attached`。
   - `SessionRegistry` 删除：`observe_request`、`record_cross_session_hit`、`_classify` 及类常量 `MULTI_TURN_MIN` / `GAP_SPLIT_S` / `AGENTIC_CONTEXT_GROWTH_TOKENS`。
   - `SessionRegistry` 新增单一晋升方法：
     ```python
     def promote_private(
         self,
         session_id: Optional[str],
         gap_s: Optional[float] = None,
         now: Optional[float] = None,
     ) -> Optional[SessionState]:
         """同会话复用（缓存内或 Ghost）触发：晋升会话为 PRIVATE 并写入实测间隔。"""
         if not session_id:
             return None
         st = self._get_or_create(session_id)
         st.session_type = SessionType.PRIVATE
         if gap_s is not None and gap_s >= 0.0:
             st.gaps.append(float(gap_s))
             if len(st.gaps) > self.GAP_WINDOW:
                 del st.gaps[0]
         if now is not None:
             st.last_active = max(st.last_active, float(now))
         return st
     ```
   - `touch()` 保持不变（继续在同会话新请求落盘时更新 `L`/`d`/`last_active` 与常规 `gaps` 采样；注意避免与 `promote_private` 在同一请求上重复追加两次 `gap`——可通过 `rid` 去重或由 `promote_private` 仅在 `len(st.gaps) == 0` / Ghost 命中时写入 `gap_s`）。

### 本批验收
- `rg -n "QAGENT|QCHAT|AGENTIC|tool_call_count|GAP_SPLIT_S|one_shot_include_struct|one_shot_idle" python/sglang/srt/mem_cache/heter_cache/utils.py` 归零。

---

## Batch 3：策略层与 Stage 1 定价更新

### 目标文件
- **[MODIFY]** [python/sglang/srt/mem_cache/evict_policy.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/evict_policy.py)
- **[MODIFY]** [python/sglang/srt/mem_cache/heter_cache/override.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/override.py)

### 精确修改点

#### 1. `evict_policy.py`（`HeterCacheStrategy`，L457–L609）
- `__init__`：
  - 删除 `force_agentic` 参数与属性；删除 `self.under_pressure` 与 `update_pressure`（或若 `HeterCacheRadixCache` 需 `needs_capacity` 绑定 Ghost 容量，改为 `needs_capacity = True` 属性供缓存层绑定 `ghost.bind_capacity(capacity, page_size)`）。
  - 装配 `self.ghost = HeterGhostQueue(ratio=self.share.ghost_ratio)`。
- `node_tag(self, node)`：直接返回 `HeterCacheNodeTag.coerce(getattr(node, "queue_tag", None))`。
- `is_one_shot(self, node)` 收敛为纯粹两条件：
  ```python
  def is_one_shot(self, node) -> bool:
      """Stage 0：已老化死链 ∪ 未复用的 QTRANS 瞬态节点（无豁免期）。"""
      if self.is_aged(node):
          return True
      if self.node_tag(node) is not HeterCacheNodeTag.QTRANS:
          return False
      if getattr(node, "reuse_count", 0) > 0 or getattr(node, "reuse_cross", 0) > 0:
          return False
      if self.node_share.share_of(node) >= self.node_share.share_min:
          return False
      return True
  ```
- `record_evict(self, node)`：保持在 `_release_node` 最先调用，若 `one_shot and not self.is_aged(node)`，记录 Ghost（`self.ghost.record_evict(node, getattr(node, "session_id", None), float(getattr(node, "last_access_time", self._now())))`）——注意此时节点父链尚未摘除，哈希计算安全！

#### 2. `override.py`（`PricedFallback._effective_lat`，L191–L214）
改为无开关连续公式：
```python
def _effective_lat(self, node, queue: str, now: float) -> float:
    raw_lat = float(node.last_access_time)
    if not getattr(self.params, "time_scale_align", True):
        return raw_lat
    tau_ref = float(self.params.tau_ref_s)
    tau_n = tau_ref
    if queue == "private" and self._registry is not None:
        sid = getattr(node, "session_id", None)
        if sid:
            st = self._registry.get(sid)
            if st is not None and len(st.gaps) >= 1:
                tau_n = min(
                    float(self.params.tau_private_max_s),
                    max(float(self.params.tau_private_min_s), median(st.gaps)),
                )
    elif queue == "struct" and self._share_of is not None:
        share = max(0, int(self._share_of(node)))
        if share > 0:
            s_max = float(self.params.struct_share_scale_max)
            tau_n = tau_ref * min(s_max, 1.0 + math.log1p(share))
    elapsed = max(0.0, now - raw_lat)
    return now - (tau_ref / tau_n) * elapsed
```

---

## Batch 4：RadixCache 匹配、插入切分与 Ghost 接缝

### 目标文件
- **[MODIFY]** [python/sglang/srt/mem_cache/radix_cache.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/radix_cache.py)
- **[MODIFY]** [python/sglang/srt/mem_cache/heter_cache/radix_cache.py](file:///home/rain/MySglang/python/sglang/srt/mem_cache/heter_cache/radix_cache.py)

### 精确修改点

#### 1. `radix_cache.py`
- **`__init__` / `reset`**：
  - 删除 `self.force_agentic` 及相关传递；
  - 若 `self._heter is not None`，绑定 `self._heter.ghost.bind_capacity(self.token_to_kv_pool_allocator.size, self.page_size)`（在 `reset()` 时调 `self._heter.ghost.reset()`）。
- **`match_prefix`（L558–L570）**：
  - 删除 `self.session_registry.observe_request(...)` 调用。
- **`_match_prefix_helper` & `_record_cross_session_hit`（L915–L944）**：
  - 删除 `_record_cross_session_hit`（跨会话逻辑已完全收口在 `_record_node_hit`）。
- **`_record_node_hit`（L945–L1009）**：
  - 当 `count_reuse=True` 且 `self._heter is not None` 时，仅按复用溯源更新标签与会话状态（彻底删除 `force_agentic` 和旧 `delta < 8.0` legacy 分支）：
    ```python
    owner_sid = getattr(node, "session_id", None)
    if session_id is not None and owner_sid is not None and session_id == owner_sid:
        node.reuse_self += 1
        if node.queue_tag != HeterCacheNodeTag.QSTRUCT:
            node.queue_tag = HeterCacheNodeTag.QPRIVATE
        self.session_registry.promote_private(
            session_id,
            gap_s=delta if delta >= 0.0 else None,
            now=access_time,
        )
    else:
        node.reuse_cross += 1
        node.queue_tag = HeterCacheNodeTag.QSTRUCT
    ```
- **`_split_node`（L1010–L1060）**：
  - 继承 `reuse_count`、`reuse_self`、`reuse_cross`、`queue_tag`；
  - 调用 `if self._heter is not None: self._heter.ghost.on_split(new_node, child)`（清空 `new_node._heter_end_hash`）。
- **`_insert_helper`（L1112–L1165）**：
  - 新节点出生标签：`QPRIVATE`（若 `state is not None and state.session_type is SessionType.PRIVATE`），否则 `QTRANS`；
  - 删除 L1152–L1158 的 `len(node.children) >= 2` 强制标 `QSTRUCT` 块（跨会话共享已由 `_record_node_hit` 和 Ghost 准确判定，且同会话分支不应被误判为 `QSTRUCT`）；
  - **Ghost 前缀匹配与就地切分**：当 `self._heter is not None` 且 `new_node.queue_tag is HeterCacheNodeTag.QTRANS` 时：
    1. 调用 `matched, ghost_sid, ghost_ts = self._heter.ghost.match_prefix(new_node)`；
    2. 若 `matched > 0`：
       - 若 `matched < len(new_node.key)`：先通过 `_split_node`（或拆分为 `prefix_node` + `suffix_node`）在 `matched` 处切分，使 `prefix_node` 成为 `node` 的子节点、`suffix_node` 成为 `prefix_node` 的子节点（`suffix_node` 保持 `QTRANS` 留在 Stage 0，且注意 `evictable_size_` / `_update_leaf_status` / `session_registry.attach` 账目精确）；
       - 对晋升的 `prefix_node`（若全长命中则为 `new_node`）：
         - 若 `session_id is not None and ghost_sid is not None and session_id == ghost_sid`（**同会话 Ghost 命中**）：
           - `prefix_node.queue_tag = HeterCacheNodeTag.QPRIVATE`
           - `prefix_node.reuse_count = 1`
           - `prefix_node.reuse_self = 1`
           - `self.session_registry.promote_private(session_id, gap_s=max(0.0, access_time - ghost_ts), now=access_time)`
         - 否则（**跨会话 Ghost 命中**）：
           - `prefix_node.queue_tag = HeterCacheNodeTag.QSTRUCT`
           - `prefix_node.reuse_cross = 1`
           - 若 `self.share_on_hit is not None`：依次调用 `self.share_on_hit(prefix_node, ghost_sid)` 与 `self.share_on_hit(prefix_node, session_id)`（确保 `share_of >= 2`）。

#### 2. `heter_cache/radix_cache.py`
- `evict()`（L75–L81）：删除 `update_pressure` 调用；首次拿到的 `capacity` 若 `ghost` 尚未绑定则调用 `strategy.ghost.bind_capacity(int(capacity), self.page_size)`。
- `_release_node()`（L134–L148）：保持 `strategy.record_evict(node)` 在 `free_segment` 和 `_delete_leaf` 之前，确保 Ghost 写入时父链完整。

### 本批关键防错检查（对照 [AGENTS.md](file:///home/rain/MySglang/AGENTS.md)）
1. 删改后逐个确认关键方法都在：`rg -c "def (inc_lock_ref|_match_prefix_helper|_insert_helper|_delete_leaf|_split_node)" python/sglang/srt/mem_cache/radix_cache.py`。
2. 切分节点时 `evictable_size_` 总增量必须恒等于 `len(key)`，且 `prefix_node` 不得留在 `evictable_leaves` 中（仅叶子 `suffix_node` 在 `evictable_leaves`）。

---

## Batch 5：遥测、仿真器与单元测试迁移

### 目标文件
- **[MODIFY]** [Heter-Bench/profile/regret_ledger.py](file:///home/rain/MySglang/Heter-Bench/profile/regret_ledger.py)：检查 `_per_queue_horizons` 中对 `reuse_interval_median` 的调用，兼容三队列 `VALUE_QUEUES = ("struct", "private")`（回退政策视野）。
- **[MODIFY]** [sim/selfcheck.py](file:///home/rain/MySglang/sim/selfcheck.py)：将 `Tag.QCHAT` / `ageing_ttl_s["chat"]` / `ONE_SHOT_IDLE_S` 更新为三队列与无豁免期语义。
- **[DELETE]** 过时测试：
  - `test/manual/test_force_agentic.py`
  - `test/manual/test_w1_new_opt_switches.py`
- **[MODIFY]** 受队列枚举变更影响的现存单测：
  - `test/manual/test_share_one_shot.py`
  - `test/manual/test_evict_loop.py`
  - `test/manual/test_reuse_count.py`
  - `test/manual/test_regret_gate.py`
  - `test/manual/test_session_type_classifier.py`（精简为仅测 `promote_private` / `touch` / `gaps` / `sweep`）
- **[NEW]** `test/manual/test_heter_ghost_v2.py`（无 `torch` 依赖 stub 单测），必须覆盖 6 个核心断言：
  1. Stage 0 非老化 `QTRANS` 淘汰写入 Ghost，老化死链淘汰**不**写入 Ghost；
  2. 跨会话 Ghost 命中：前缀切分升 `QSTRUCT` + `reuse_cross=1` + `share_of>=2`，后缀留 `QTRANS`，且会话不晋升；
  3. 同会话 Ghost 命中：前缀升 `QPRIVATE` + `reuse_count=1` + 会话晋升 `PRIVATE` + `gaps` 写入 `now - ghost.ts`；
  4. 已晋升 `PRIVATE` 会话的 Turn 2+ 新尾块直通 Stage 1（`is_one_shot == False`）；
  5. `PricedFallback._effective_lat` 对 `QPRIVATE` 按 `clip(median(gaps), 7.5, 360)` 连续缩放（`|gaps| >= 1` 即生效），对 `QSTRUCT` 按 `min(4.0, 1 + ln(1 + share))` 缩放；
  6. Ghost 超过 `1.0 × capacity` 后 FIFO 淘汰最老条目。

### 本批本地验收命令
```bash
# 1. 旧符号归零检查
rg -n "QAGENT|QCHAT|AGENTIC|force_agentic|one_shot_include_struct|one_shot_idle_s|tau_by_queue" \
  python/sglang/srt/mem_cache/ Heter-Bench/profile/ sim/

# 2. 本地纯逻辑单测（禁字节码缓存）
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD/python python3 test/manual/test_heter_ghost_v2.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD/python python3 -m pytest -q \
  test/manual/test_share_one_shot.py test/manual/test_regret_gate.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD/python python3 test/manual/test_evict_loop.py
```

---

## Batch 6：远程全量基准回归与对拍验收

将 `S3-heter` 分支代码同步至远程 `/root/MySglang`（切换/创建远程 `S3-heter` 分支），运行全量基准对拍（务必遵守单线程 PyTorch 与 `/root/autodl-tmp/` 数据盘铁律）：

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
cd /root/MySglang

# 1. 仿真器基础自检
/root/miniconda3/bin/python3 -m sim.selfcheck

# 2. 六大核心基准回归（结果落盘 /root/autodl-tmp/s3_heter_eval/）
#    - FrequenceExp-A2
#    - FrequenceExp-B
#    - exp3/chat
#    - tail-stress (传入 SIM_REPO=/root/MySglang)
#    - M2 Mooncake
#    - M2 Bailian
```

### 预期验收门槛（对比 `W1-NEW-OPT v2` 与 `S3-FIFO`）

| 基准集 | `S3-FIFO` | 旧 `W1-NEW-OPT v2` | `S3-heter` 验收目标 |
|---|---:|---:|---|
| **`M2 Bailian`** | `39.02%` | `34.98%` | **≥ `38.0%`**（逼近/反超 `S3-FIFO`） |
| **`M2 Mooncake`** | `26.40%` | `26.14%` | **≥ `26.40%`**（追平/反超 `S3-FIFO`，保持 `Turn=8+` 第一） |
| **`FrequenceExp-A2`** | `59.17%` | `59.15%` | **≥ `59.1%`**（零退化） |
| **`FrequenceExp-B`** | `60.50%` | `68.95%` | **≥ `68.5%`**（保持对 `S3-FIFO` `+8pp+` 压倒性优势） |
| **`exp3/chat`** | — | `65.34%` | **≥ `65.0%`**（零退化，P90 ≤ `120ms`） |
| **`tail-stress`** | — | — | 无整链逐出尖峰退化 |

> 若 `M2 Bailian` 实测仍显著低于 `38%`，优先用 profile/stats 检查三项指标：① Ghost 命中率与切分次数（确认 `capacity` 已正确绑定到 `ghost`）；② Ghost 命中后 `QSTRUCT` 节点是否被误判回 Stage 0（确认 `reuse_cross` 与 `node_share` 回填成功）；③ Stage 1 淘汰分布中 `QSTRUCT` 热块是否因 `share` 统计偏低被过早换出。
