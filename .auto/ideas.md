# Ideas backlog（S3-heter Stage 1 autoresearch，2026-11-29）

> **口径对齐声明（2026-11-29 `da89c96`）**：`.auto/prompt.md` 与远端 `/root/autodl-tmp/s3_tune/run_cell.py` 已统一对齐至最新仿真口径（`mooncake 250k` / `bailian 100k` / `decode 160` / `attn_cross_tokens=16384` 深度加权模型）。新口径默认基线：`mean_hit=34.87%`（mooncake `28.30%` / P90 `3142.3ms`；bailian `41.43%` / P90 `55.1ms`），对拍 `s3_fifo` `mean_hit=34.70%`（`28.60%` / `40.79%`）。下文旧记录中的 H1–H10 均跑在旧线性模型下（且 H7–H10 受 `run_m2.py` 切高带宽影响，实际与 `base_new` 同口径），后续新实验一律以新口径重测为准。

## 已验证结论（旧线性口径历史记录，仅供参考）
- ✅ 采纳候选（config 门控，默认关）：
  `{"regret_gate":{"cap_floor_by_session_L":true,"hazard_release":true,"hazard_release_floor":0.5}}`
  mean_hit 31.01→35.32（+4.31pp）；mooncake 26.38→29.23（超 s3_fifo +2.83pp，
  距 OPT 4.04pp）；bailian 35.64→41.40（超 s3_fifo +2.38pp）；bl_p90 217s→37.7ms；
  wcl 8.44→1.72；mc_p90 7216→862ms。
- 机制：两个「释放过度保护」旋钮把 Stage 1 的死保护换成活容量
  （regret r_private 0.94→0.31、followup 零命中 −80%、turn8+ 命中 +24~32pp）。
- ⚠️ 结构性代价：FrequenceExp-B −0.90pp（68.86→67.96，仍超 s3_fifo +7.46pp）；
  A2/exp3/chat 无退化。floor 0.5/0.8 均无法救回 B——B 的多轮配角会话
  依赖满额锚保护，与 M2 死链释放是一对真实冲突，非旋钮可调。
- ❌ 已证伪：hazard_kappa 放大（−0.07pp）；weakpromo（−0.03pp）；
  ghost_ratio 2/4/inf（bailian 单调变差）；ghost=inf+capfl 组合（全面负）。

## 未做的方向（按预期收益排序）
- [ ] Stage 0 带内按会话 hazard 排序（one_shot_key）——设计决策锁定，
  需用户明确批准后才可试；bailian >300s 桶可能受益。
- [ ] mooncake gap 10-60s 桶回退（41.17→38.89）的成因分析：
  8 样本 gap 窗口的生存估计对慢化会话偏乐观，可试「gap 窗口自适应 floor」。
- [ ] bailian OPT 臂补跑（历史轮因实例重启未落盘），补齐上界参照。

## H8 证伪记录（2026-11-29 第 8 cell）
- hazard_release_trust（floor 随样本量缩放）：M2 持平 35.32，freq-B 仍 −0.85pp。证伪。
- 逐请求记录诊断锁定 B 退化来源：ShareGPT −9.15pp（Struct +1.09pp）。
  机制：突发到达下 GAP_WINDOW=8 的滑窗让 burst 内小间隔挤掉 burst 间大间隔，
  max(gaps) 塌缩 → 释放误伤存活会话。属滑窗统计对突发到达的系统性偏差。
- 剩余路线（均需新机制或用户批准）：
  a) SessionState 记 running max-gap（不遗忘历史最大间隔）作为释放下界——
     可救突发会话，但需验证不破坏 bailian 释放收益（死链 el 仍会越过历史最大）。
  b) Stage 0 带内 hazard 排序（锁定项，需用户批准）。
  c) bailian OPT 臂补跑（纯测量，~50min）。
