#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
TOTAL_TOKENS="${TOTAL_TOKENS:-25000000}"
SUPPORT_DIR="${SUPPORT_DIR:-Heter-Bench/FrequenceExp/data/support}"
ARMS="${ARMS:-lru,fifo,lfu,slru,s3_fifo,heter_cache,opt}"

"$PYTHON_BIN" Heter-Bench/FrequenceExp/build_freq_data.py \
    --scenarios A1,A2,B \
    --sweep-alpha 0.0,0.8,1.0,1.2 \
    --total-tokens "$TOTAL_TOKENS" \
    --support-dir "$SUPPORT_DIR" \
    --skip-missing-support

"$PYTHON_BIN" Heter-Bench/FrequenceExp/run_freq_exp.py \
    --scenarios A1,A2,B \
    --sweep-alpha 0.0,0.8,1.0,1.2 \
    --arms "$ARMS" \
    --skip-missing

"$PYTHON_BIN" Heter-Bench/FrequenceExp/analyze_freq_exp.py \
    --records-dir Heter-Bench/FrequenceExp/result/records \
    --data-dir Heter-Bench/FrequenceExp/data \
    --out-md Heter-Bench/FrequenceExp/result/report.md
