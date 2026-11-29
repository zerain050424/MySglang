#!/bin/bash
# S3-tune cell 测量入口（run_experiment 唯一入口）。
# 用法: bash .auto/measure.sh <TAG> [CONFIG_JSON]
#   bash .auto/measure.sh base
#   bash .auto/measure.sh hazard1 '{"regret_gate":{"hazard_kappa":1.0}}'
# 在实验机（/root/MySglang，分支 S3-tune）上执行；结果落
# /root/autodl-tmp/s3_tune/<TAG>/，METRIC 行供 run_experiment 解析。
set -euo pipefail
cd "$(dirname "$0")/.."

PY=python3
command -v "$PY" >/dev/null 2>&1 || PY=/root/miniconda3/bin/python3

# 语法快检（<1s，出错立即失败）
"$PY" -m py_compile \
  python/sglang/srt/mem_cache/heter_cache/override.py \
  python/sglang/srt/mem_cache/heter_cache/utils.py \
  python/sglang/srt/mem_cache/heter_cache/ghost.py \
  python/sglang/srt/mem_cache/heter_cache/selector.py \
  python/sglang/srt/mem_cache/heter_cache/radix_cache.py \
  /root/autodl-tmp/s3_tune/run_cell.py

TAG="${1:?usage: measure.sh <TAG> [CONFIG_JSON]}"
CONFIG="${2:-}"
exec "$PY" /root/autodl-tmp/s3_tune/run_cell.py --tag "$TAG" --config "$CONFIG"
