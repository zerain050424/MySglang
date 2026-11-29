#!/bin/bash
# S3-tune cell 测量入口（run_experiment 唯一入口，本地编排）。
# 用法: bash .auto/measure.sh <TAG> [CONFIG_JSON]
#   bash .auto/measure.sh base
#   bash .auto/measure.sh hazard1 '{"regret_gate":{"hazard_kappa":1.0}}'
# 实际仿真在实验机 /root/MySglang（分支 S3-tune）上跑；结果落
# /root/autodl-tmp/s3_tune/<TAG>/；METRIC 行经 ssh 流回供 run_experiment 解析。
set -euo pipefail
cd "$(dirname "$0")/.."

PY=python3
command -v "$PY" >/dev/null 2>&1 || PY=/root/miniconda3/bin/python3

TAG="${1:?usage: measure.sh <TAG> [CONFIG_JSON]}"
CONFIG="${2:-}"
B64=$(printf '%s' "$CONFIG" | base64 -w0)
REMOTE=${S3_REMOTE:-root@connect.westc.seetacloud.com}
PORT=${S3_PORT:-34449}

# 本地语法快检（<1s，出错立即失败，不打扰远端）
"$PY" -m py_compile \
  python/sglang/srt/mem_cache/heter_cache/override.py \
  python/sglang/srt/mem_cache/heter_cache/utils.py \
  python/sglang/srt/mem_cache/heter_cache/ghost.py \
  python/sglang/srt/mem_cache/heter_cache/selector.py \
  python/sglang/srt/mem_cache/heter_cache/radix_cache.py \
  sim/workload/service.py \
  sim/drivers/engine.py

exec ssh -p "$PORT" "$REMOTE" "
set -euo pipefail
cd /root/MySglang
git log --oneline -1
/root/miniconda3/bin/python3 -m py_compile /root/autodl-tmp/s3_tune/run_cell.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 S3_ARMS="${S3_ARMS:-heter_cache}" S3_SCHED="${S3_SCHED:-fcfs}" \
/root/miniconda3/bin/python3 /root/autodl-tmp/s3_tune/run_cell.py --tag '$TAG' --config-b64 '$B64'
"
