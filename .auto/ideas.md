# Ideas backlog（S3-heter Stage 1 autoresearch）

- [ ] hazard 罚项放大（主候选）：φ = 1 + κ·S(el)，S 为会话自身 gaps 的经验生存函数，
  仅 private 队列；会话刚活跃 → 满保护，超过历史最大轮间隔 → 无放大。
  config: regret_gate.hazard_kappa（默认 0 = 关）。
- [ ] weakpromo：跨会话 Ghost 命中不再回填 share（去掉两次 share_on_hit），
  降低弱证据晋升的锚保护强度。config: share.ghost_promo_backfill（默认 True = 关）。
- [ ] cap_floor_by_session_L 单变量消融（上一轮与 ghost=inf 混杂，未单独测过）。
- [ ] 晋升带衰减锚：ghost 晋升节点打 provenance 标，首次真实命中前锚深减半
  （机制改动较大，等 hazard/weakpromo 结论后再议）。
- [ ] Stage 0 带内按会话 hazard 排序（one_shot_key 改动）——当前设计决策锁定
  为 last_access 升序，动它需要用户明确批准，先不碰。
- [ ] 已证伪（勿重试）：ghost_ratio 2/4/inf 在 bailian 单调变差
  （35.64 → 35.19 → 34.38 → 33.72），ghost=inf+capfloor 组合两数据集全面负收益；
  机制诊断：无界记忆 → 弱证据晋升洪流 → 挤掉 <10s 热内容。
