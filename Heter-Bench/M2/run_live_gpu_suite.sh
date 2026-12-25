#!/usr/bin/env bash
# HeterCache Live Real-GPU Evaluation Suite Launcher (Single A100/A800-80GB BF16)
#
# Usage:
#   ./run_live_gpu_suite.sh calibrate  # 3-min prefill roofline + KV capacity calibration
#   ./run_live_gpu_suite.sh pilot      # Sanity check (14B Heter-Mix mod=0, lru vs heter_cache)
#   ./run_live_gpu_suite.sh e1         # E1 Main Table (50 runs: 7B/14B x ShareGPT/Bailian/Heter-Mix)
#   ./run_live_gpu_suite.sh e2         # E2 Capacity Sweep (20 runs: 14B, f=0.5,0.6,0.7,0.9)
#   ./run_live_gpu_suite.sh e3         # E3 Load Sweep (20 runs: 14B, rho=0.40,0.55,0.80,0.90)
#   ./run_live_gpu_suite.sh e4         # E4 Ablation (16 runs: 14B x Heter-Mix m0-2 + Bailian)
#   ./run_live_gpu_suite.sh plot       # Render all PDF/PNG figures using existing plot_*.py
#   ./run_live_gpu_suite.sh all        # Run calibrate -> e1 -> e2 -> e3 -> e4 -> plot
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
PYTHON="${PYTHON:-python3}"

export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1

MODEL_7B="${MODEL_7B:-/root/models/Qwen2.5-7B-Instruct}"
MODEL_14B="${MODEL_14B:-Qwen/Qwen2.5-14B-Instruct}"
TRACE_ROOT="${TRACE_ROOT:-/root/eval_data/traces}"
RECORDS_ROOT="${RECORDS_ROOT:-/root/eval_data/realgpu_live}"
OUT_ROOT="${OUT_ROOT:-$REPO/Heter-Bench/RealGPU_Live_Results}"
CALIBRATION_FILE="${CALIBRATION_FILE:-$OUT_ROOT/a100_calibrated_tight.json}"
MEM_FRACTION="${MEM_FRACTION:-0.30}"
PORT="${PORT:-30000}"
WARMUP_S="${WARMUP_S:-180}"
TARGET_RHO="${TARGET_RHO:-0.65}"
DTYPE="${DTYPE:-bfloat16}"

run_calibrate() {
  echo "[live_suite] === Calibrating A100/A800 7B BF16 ==="
  "$PYTHON" "$SCRIPT_DIR/calibrate_gpu.py" \
    --profile a100_qwen25_7b_bf16 \
    --launch-server --model-path "$MODEL_7B" --dtype "$DTYPE" --port "$PORT" \
    --trace-root "$TRACE_ROOT" --target-rho "$TARGET_RHO" \
    --out "$CALIBRATION_FILE"

  echo "[live_suite] === Calibrating A100/A800 14B BF16 ==="
  "$PYTHON" "$SCRIPT_DIR/calibrate_gpu.py" \
    --profile a100_qwen25_14b_bf16 \
    --launch-server --model-path "$MODEL_14B" --dtype "$DTYPE" --port "$PORT" \
    --trace-root "$TRACE_ROOT" --target-rho "$TARGET_RHO" \
    --out "$CALIBRATION_FILE"
}

run_pilot() {
  echo "[live_suite] === PILOT sanity check (14B Heter-Mix m0, lru vs heter_cache) ==="
  "$PYTHON" "$SCRIPT_DIR/run_live_gpu.py" \
    --group e1_main \
    --profiles a100_qwen25_14b_bf16 \
    --datasets heter_omni_mix \
    --arms lru,heter_cache \
    --heter-mods 0 \
    --warmup-s "$WARMUP_S" \
    --target-rho "$TARGET_RHO" \
    --calibration "$CALIBRATION_FILE" \
    --trace-root "$TRACE_ROOT" \
    --records-dir "$RECORDS_ROOT/pilot" \
    --out-dir "$OUT_ROOT/pilot" \
    --model-7b "$MODEL_7B" --model-14b "$MODEL_14B" --dtype "$DTYPE" --port "$PORT" \
    --resume
}

run_e1() {
  echo "[live_suite] === E1 Main Table (mem_fraction=$MEM_FRACTION) ==="
  "$PYTHON" "$SCRIPT_DIR/run_live_gpu.py" \
    --group e1_main \
    --profiles a100_qwen25_7b_bf16 \
    --datasets sharegpt,bailian,heter_omni_mix \
    --arms lru,tlru,slru,lfu,heter_cache \
    --heter-mods 0,1,2 \
    --mem-fraction "$MEM_FRACTION" \
    --warmup-s "$WARMUP_S" \
    --target-rho "$TARGET_RHO" --anchor-rho "$TARGET_RHO" \
    --calibration "$CALIBRATION_FILE" \
    --trace-root "$TRACE_ROOT" \
    --records-dir "$RECORDS_ROOT/e1_main" \
    --out-dir "$OUT_ROOT/e1_main" \
    --model-7b "$MODEL_7B" --model-14b "$MODEL_14B" --dtype "$DTYPE" --port "$PORT" \
    --resume
}

run_e2() {
  echo "[live_suite] === E2 Capacity Sweep (7B f=0.25,0.35,0.45,0.60) ==="
  "$PYTHON" "$SCRIPT_DIR/run_live_gpu.py" \
    --group e2_cap_sweep \
    --profiles a100_qwen25_7b_bf16 \
    --datasets heter_omni_mix \
    --arms lru,tlru,slru,lfu,heter_cache \
    --heter-mods 0 \
    --mem-fractions "0.25,0.35,0.45,0.60" \
    --warmup-s "$WARMUP_S" \
    --target-rho "$TARGET_RHO" --anchor-rho "$TARGET_RHO" \
    --calibration "$CALIBRATION_FILE" \
    --trace-root "$TRACE_ROOT" \
    --records-dir "$RECORDS_ROOT/e2_cap_sweep" \
    --out-dir "$OUT_ROOT/e2_cap_sweep" \
    --anchor-e1-dir "$RECORDS_ROOT/e1_main" \
    --model-7b "$MODEL_7B" --model-14b "$MODEL_14B" --dtype "$DTYPE" --port "$PORT" \
    --resume
}

run_e3() {
  echo "[live_suite] === E3 Load Sweep (7B rho=0.40,0.55,0.80,0.90, mem_fraction=$MEM_FRACTION) ==="
  "$PYTHON" "$SCRIPT_DIR/run_live_gpu.py" \
    --group e3_rho_sweep \
    --profiles a100_qwen25_7b_bf16 \
    --datasets heter_omni_mix \
    --arms lru,tlru,slru,lfu,heter_cache \
    --heter-mods 0 \
    --mem-fraction "$MEM_FRACTION" \
    --rho-grid "0.40,0.55,0.80,0.90" \
    --warmup-s "$WARMUP_S" \
    --target-rho "$TARGET_RHO" --anchor-rho "$TARGET_RHO" \
    --calibration "$CALIBRATION_FILE" \
    --trace-root "$TRACE_ROOT" \
    --records-dir "$RECORDS_ROOT/e3_rho_sweep" \
    --out-dir "$OUT_ROOT/e3_rho_sweep" \
    --anchor-e1-dir "$RECORDS_ROOT/e1_main" \
    --model-7b "$MODEL_7B" --model-14b "$MODEL_14B" --dtype "$DTYPE" --port "$PORT" \
    --resume
}

run_e4() {
  echo "[live_suite] === E4 Anchored Ablation (7B, mem_fraction=$MEM_FRACTION) ==="
  "$PYTHON" "$SCRIPT_DIR/run_live_gpu.py" \
    --group e4_ablation \
    --profiles a100_qwen25_7b_bf16 \
    --datasets heter_omni_mix,bailian \
    --heter-mods 0 \
    --mem-fraction "$MEM_FRACTION" \
    --ablation-arms wo_stage0_gate,wo_ghost_split,wo_survival_priv,wo_depth_cost \
    --warmup-s "$WARMUP_S" \
    --target-rho "$TARGET_RHO" --anchor-rho "$TARGET_RHO" \
    --calibration "$CALIBRATION_FILE" \
    --trace-root "$TRACE_ROOT" \
    --records-dir "$RECORDS_ROOT/e4_ablation" \
    --out-dir "$OUT_ROOT/e4_ablation" \
    --anchor-e1-dir "$RECORDS_ROOT/e1_main" \
    --model-7b "$MODEL_7B" --model-14b "$MODEL_14B" --dtype "$DTYPE" --port "$PORT" \
    --resume
}

run_plot() {
  echo "[live_suite] === Rendering live-GPU figures ==="
  local out_fig="$OUT_ROOT/figures"
  mkdir -p "$out_fig"
  "$PYTHON" "$SCRIPT_DIR/plot_sharegpt_hit.py" \
    --results-root "$OUT_ROOT" --profiles a100_qwen25_7b_bf16,a100_qwen25_14b_bf16 --out-dir "$out_fig"
  "$PYTHON" "$SCRIPT_DIR/plot_bailian_affinity.py" \
    --results-root "$OUT_ROOT" --profiles a100_qwen25_7b_bf16,a100_qwen25_14b_bf16 --out-dir "$out_fig"
  "$PYTHON" "$SCRIPT_DIR/plot_omni_affinity.py" \
    --results-root "$OUT_ROOT" --profiles a100_qwen25_7b_bf16,a100_qwen25_14b_bf16 --out-dir "$out_fig"
  "$PYTHON" "$SCRIPT_DIR/plot_sensitivity.py" \
    --results-root "$OUT_ROOT" --profiles a100_qwen25_14b_bf16 --out-dir "$out_fig"
  "$PYTHON" "$SCRIPT_DIR/plot_ablation.py" \
    --results-root "$OUT_ROOT" --profile a100_qwen25_14b_bf16 --out-dir "$out_fig"
}

cmd="${1:-}"
case "$cmd" in
  calibrate) run_calibrate ;;
  pilot) run_pilot ;;
  e1) run_e1 ;;
  e2) run_e2 ;;
  e3) run_e3 ;;
  e4) run_e4 ;;
  plot) run_plot ;;
  all)
    run_calibrate
    run_e1
    run_e2
    run_e3
    run_e4
    run_plot
    ;;
  *)
    echo "Usage: $0 {calibrate|pilot|e1|e2|e3|e4|plot|all}" >&2
    exit 1
    ;;
esac
