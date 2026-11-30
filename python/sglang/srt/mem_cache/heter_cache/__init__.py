"""HeterCache 组件包：Stage 0 one-shot 分带 + Stage 1 recost-density 定价。

- utils：会话类型、节点标签、参数组与 SessionRegistry。
- selector：纯策略两阶段裁决（pick_victim）。
- node_share：跨会话共享数账本。
- regret_gate：滑窗尾重算后悔率追踪（R_q）。
- override：Stage 1 全树淘汰定价器（PricedFallback，λ×重算代价密度）。
- radix_cache：HeterCacheRadixCache，负责单节点释放与树观测。
- bench_bridge：对接 Heter-Bench 观测实现的桥接层。
"""
