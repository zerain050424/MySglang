#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
BGS="${BGS:-bg_05 bg_10 bg_20}"
ARMS="${ARMS:-lru,fifo,lfu,slru,s3_fifo,tlru,heter_cache,opt}"
SEED="${SEED:-42}"
WARM_CHAT_RATIO="${WARM_CHAT_RATIO:-0.5}"
STRUCT_VARIANTS="${STRUCT_VARIANTS:-150}"
STRUCT_ALPHA="${STRUCT_ALPHA:-1.0}"
REVERSE="${REVERSE:-1}"

"$PYTHON_BIN" Heter-Bench/drift-enhance/build_drift_enhance_data.py \
    --force \
    --warm-chat-ratio "$WARM_CHAT_RATIO" \
    --struct-variants "$STRUCT_VARIANTS" \
    --struct-alpha "$STRUCT_ALPHA"

PLANS=()
for bg in $BGS; do
    PLANS+=("Heter-Bench/drift-enhance/data/${bg}.json")
done

EXTRA_ARGS=()
if [ "$REVERSE" = "1" ]; then
    EXTRA_ARGS+=("--reverse")
fi

"$PYTHON_BIN" Heter-Bench/mixexp/scripts/sim/drift3_run.py \
    --plan "${PLANS[@]}" \
    --arms "$ARMS" \
    --seed "$SEED" \
    --out Heter-Bench/drift-enhance/result \
    --records-dir Heter-Bench/drift-enhance/result/records \
    "${EXTRA_ARGS[@]}"

"$PYTHON_BIN" Heter-Bench/drift-enhance/analyze_drift_enhance.py \
    --records-dir Heter-Bench/drift-enhance/result/records \
    --data-dir Heter-Bench/drift-enhance/data \
    --summary-dir Heter-Bench/drift-enhance/result \
    --out-md Heter-Bench/drift-enhance/result/report.md
