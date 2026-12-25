#!/usr/bin/env bash
set -euo pipefail

# Part B (Stage-2 pricing stress microbenchmark `v3_rho65_c174k`) live A100-7B launcher.
# Override any variable below via environment variables before running.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$(cd "$BENCH_DIR/.." && pwd)"

PYTHON="${PYTHON:-python}"
TRACE_ROOT="${TRACE_ROOT:-/root/eval_data/traces}"
RECORDS_DIR="${RECORDS_DIR:-/root/eval_data/realgpu_live/stage2_ablation_7b}"
OUT_DIR="${OUT_DIR:-$BENCH_DIR/RealGPU_Live_Results/stage2_ablation_7b}"
CALIBRATION="${CALIBRATION:-$BENCH_DIR/RealGPU_Live_Results/a100_calibrated_tight.json}"
MODEL_7B="${MODEL_7B:-/root/models/Qwen2.5-7B-Instruct}"
DTYPE="${DTYPE:-bfloat16}"
PORT="${PORT:-30000}"
MEM_FRACTION="${MEM_FRACTION:-0.30}"
WARMUP_S="${WARMUP_S:-120}"
SEED="${SEED:-42}"
WINDOW_S="${WINDOW_S:-600}"

TRACE_OUT="$TRACE_ROOT/m2/processed/stage2_microbench_v3_rho65.jsonl"

echo "[1/3] Generating deterministic Stage-2 microbenchmark -> $TRACE_OUT"
"$PYTHON" "$SCRIPT_DIR/build_stage2_microbench.py" \
  --out "$TRACE_OUT" \
  --seed "$SEED" \
  --window-s "$WINDOW_S" \
  --block-size 16 \
  --out-len 16

echo "[2/3] Running anchors (lru, heter_cache) on A100-7B (f=$MEM_FRACTION, warmup=${WARMUP_S}s)"
"$PYTHON" "$BENCH_DIR/M2/run_live_gpu.py" \
  --group e1_main \
  --profiles a100_qwen25_7b_bf16 \
  --datasets stage2_microbench \
  --arms lru,heter_cache \
  --mem-fraction "$MEM_FRACTION" \
  --warmup-s "$WARMUP_S" \
  --window-s "$WINDOW_S" \
  --calibration "$CALIBRATION" \
  --trace-root "$TRACE_ROOT" \
  --records-dir "$RECORDS_DIR/anchor" \
  --out-dir "$OUT_DIR/anchor" \
  --model-7b "$MODEL_7B" \
  --dtype "$DTYPE" \
  --port "$PORT" \
  --resume

echo "[3/3] Running Stage-2 ablation arms (wo_stage2_pricing, wo_survival_priv, wo_depth_cost)"
"$PYTHON" "$BENCH_DIR/M2/run_live_gpu.py" \
  --group e4_ablation \
  --profiles a100_qwen25_7b_bf16 \
  --datasets stage2_microbench \
  --ablation-arms wo_stage2_pricing,wo_survival_priv,wo_depth_cost \
  --mem-fraction "$MEM_FRACTION" \
  --warmup-s "$WARMUP_S" \
  --window-s "$WINDOW_S" \
  --calibration "$CALIBRATION" \
  --trace-root "$TRACE_ROOT" \
  --records-dir "$RECORDS_DIR/ablation" \
  --out-dir "$OUT_DIR/ablation" \
  --anchor-e1-dir "$RECORDS_DIR/anchor" \
  --model-7b "$MODEL_7B" \
  --dtype "$DTYPE" \
  --port "$PORT" \
  --resume

echo "Done. Results written under $OUT_DIR"
