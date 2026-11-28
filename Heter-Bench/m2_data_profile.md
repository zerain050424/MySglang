# M2 生产 Trace 数据集统计画像报告

## Mooncake FAST'25 (conversation + toolagent)

- **输出文件**: `/root/autodl-tmp/TaskData/m2_traces/processed/mooncake_mix.jsonl`
- **总请求数**: 35,639（过滤无效记录 0 条）
- **来源分布**: conversation: 12,031, toolagent: 23,608
- **时间跨度 / QPS**: 3537.0s | 均值 10.08 req/s | 10s 峰值 19.90 req/s
- **Prompt 长度 (tokens)**: P50=6,410, P90=20,822, P99=72,102, Max=126,195
- **Output 长度 (tokens)**: P50=169, P90=544, P99=971, Max=2,000
- **无限缓存理论前缀命中率上界**: **48.86%** (169,897,190 / 347,733,907 tokens)
- **工作集估算 (block_size=512)**: 全量唯一块 366,090 (187.44M tokens) | 5min 峰值 21.09M tokens | 15min 峰值 53.28M tokens
- **因果还原会话画像**: 共 22,512 条会话（多轮 6,613 条, 占比 29.38%），轮次 P50=1 / P90=3 / Max=43，同会话到达间隔 T50=54.0s / T90=339.0s

## Qwen-Bailian (traceA + traceB)

- **输出文件**: `/root/autodl-tmp/TaskData/m2_traces/processed/bailian_ab_mix.jsonl`
- **总请求数**: 215,858（过滤无效记录 0 条）
- **来源分布**: traceA: 43,058, traceB: 172,800
- **时间跨度 / QPS**: 7200.0s | 均值 29.98 req/s | 10s 峰值 45.40 req/s
- **Prompt 长度 (tokens)**: P50=714, P90=2,405, P99=9,682, Max=89,286
- **Output 长度 (tokens)**: P50=65, P90=452, P99=1,303, Max=8,192
- **无限缓存理论前缀命中率上界**: **55.43%** (143,229,076 / 258,411,828 tokens)
- **工作集估算 (block_size=16)**: 全量唯一块 6,360,727 (101.77M tokens) | 5min 峰值 7.60M tokens | 15min 峰值 18.50M tokens
- **因果还原会话画像**: 共 183,223 条会话（多轮 14,337 条, 占比 7.82%），轮次 P50=1 / P90=1 / Max=458，同会话到达间隔 T50=73.85s / T90=590.67s
- **Bailian `parent_chat_id` 真值对拍**: Precision=59.58%, Recall=97.43%, F1=73.94% (TP=19,444, FP=13,191, FN=513, TN=182,735)
