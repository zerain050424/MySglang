# Autoresearch：S3-heter Stage 1 定价改进（M2 Mooncake + Bailian）

> 本文件是本轮 autoresearch 的预登记规则。上一轮（heter-vs-lru）的规则已被
> 本文件取代：优化目标从「相对 LRU 的可复现收益」改为「M2 双工业 Trace 上
> 击败经典策略、缩小与 OPT 的差距」。

## 目标

在现有两阶段淘汰（Stage 0 one-shot 分带 + Stage 1 全树链形定价）的基础上，
**只动 Stage 1**（`selector.pick_victim` 的 priced_fallback / chain_leaf_key
路径及其输入信号），利用现有机制已能获取的信息（会话 gaps/last_active/L、
reuse_self/cross、share 账本、regret R_q、ghost 溯源），在
**Mooncake** 与 **Bailian** 两个 M2 数据集上：

1. 击败经典策略臂：lru / fifo / slru / lfu / s3_fifo / tlru；
2. 尽可能缩小与 OPT（Belady 上界）的命中率差距。

## 预登记负载与口径（冻结，不得中途更换）

- 主基准：`Heter-Bench/M2/run_m2.py` 的 `DATASET_CONFIGS`（对齐 `da89c96` 深度加权代价模型）：
  - `mooncake`: `cap=4,000,000, page=512, prefill=250k tok/s, decode=160 tok/s, attn_cross_tokens=16384`；
  - `bailian`: `cap=1,500,000, page=16, prefill=100k tok/s, decode=160 tok/s, attn_cross_tokens=16384`；
  - Prefill 代价模型：$T_{\text{prefill}}(U, M) = \frac{U}{v_0} \cdot \bigl(1 + \frac{M + U/2}{L_{\text{cross}}}\bigr)$（64K 处约 `4.88×`）；
  - `seed=0, oversize=skip`, trace 文件与统计代码冻结（`mooncake_mix.jsonl` / `bailian_ab_mix.jsonl`，sha256 见 `/root/MySglang/.auto/data_manifest.sha256`）。
- 主指标 `mean_hit_pct` = 两数据集 overall token hit rate 的算术平均
  （方向：越高越好）。次指标：各数据集 hit、whole_chain_loss、TTFT p90（含 `wait_p90` / `recomp_p90` 拆解）、
  goodput@1000ms、followup_zero_hit。
- 护栏（防过拟合）：任何在主指标上胜出的候选，必须加跑
  FrequenceExp-A2 / FrequenceExp-B（与 M2 不同族的负载）；护栏退化 >0.5pp
  即弃用，即使主指标更好。最终候选还要跑 exp3/chat 确认无退化。
- 经典臂参照值（同配置 `da89c96` 实测，见 `Heter-Bench/M2/result/quad_m2_d160/REPORT.md`，
  冻结引用不重跑）：
  - `mooncake`：`s3_fifo 28.60%` / `lfu 26.91%` / `slru 26.59%` / `lru 26.24%`（`heter_cache` 默认基线 `28.30%` / `run10_quad` **`28.88%`**，TTFT P90=`3067.2ms`）；OPT 上界 **`41.78%`**；
  - `bailian`：`s3_fifo 40.79%` / `lfu 37.82%` / `slru 37.74%` / `lru 36.41%`（`heter_cache` 默认基线 `41.43%` / `run10_quad` **`42.34%`**，TTFT P90=`52.1ms`）；OPT 暂未落盘，不设门槛。
- 判定「击败」：主指标 mean 超过 s3_fifo 同口径值（`34.70%`），且单数据集不落后
  s3_fifo 超过 0.1pp。

## 硬约束（不可破坏）

- AGENTS.md 三条口径不变量（record_evict 时序 / on_charge 先于截断 /
  重读只认 reuse_count）。
- Stage 0 的成员判定（is_one_shot）与带内排序（one_shot_key）本轮不动；
  全部实验只改 Stage 1 定价与晋升证据强度。
- 不引入硬上限、保底预留、按队列配额、全局权重表；放大类因子保持
  单向（只放大不缩小）。
- 所有新旋钮必须 config 门控且**默认关**（默认行为 = S3-heter 基线），
  防止污染默认路径与既有测试。

## 流程纪律

- 每次 `run_experiment` = 一个预登记 cell（tag + policy_config），
  mooncake 与 bailian 同批跑完（ProcessPool 2 workers，seed=0，
  确定性对拍；同代码同配置必须复现历史值）。
- 结果只读真实落盘 JSON；METRIC 行由 runner 打印，禁止手改。
- 每个 cell 的代码改动单独 commit；`log_experiment keep` 的自动提交
  之前，先手动提交实验代码，避免扫入无关文件。
- 远端：/root/MySglang 分支 `S3-tune`（receive.denyCurrentBranch=updateInstead）；
  结果落 /root/autodl-tmp/s3_tune/<cell>/。
- 与 OPT 的差距按数据集分别报告（bailian OPT 缺失时只报绝对值与经典臂差）。
