# Ideas backlog（S3-heter Stage 1 autoresearch，2026-11-29 会话终态）

## 已验证结论（cell 级对拍，确定性复现）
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
