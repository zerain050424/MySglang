# Live GPU Evaluation Report — `e4_ablation`

- `warmup_s=180.0`, `git_sha=ec4fa91`

## `a100_qwen25_7b_bf16__heter_omni_mix__affinity__ablation`

| Arm | Hit% | CSR% | TTFT P50 (ms) | TTFT P90 (ms) | TTFT P99 (ms) | WCL% | Reqs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full` | 44.85% | 44.77% | 340.0 | 1726.4 | 4086.1 | 5.61% | 1093 |
| `wo_stage0_gate` | 35.81% | 36.73% | 511.1 | 2119.4 | 5904.0 | 27.01% | 1093 |
| `wo_ghost_split` | 43.83% | 43.70% | 334.1 | 1796.5 | 4832.2 | 7.75% | 1093 |
| `wo_survival_priv` | 44.65% | 44.54% | 336.2 | 1706.2 | 3973.1 | 5.88% | 1093 |
| `wo_depth_cost` | 45.32% | 45.18% | 327.9 | 1651.1 | 4125.0 | 5.88% | 1092 |
