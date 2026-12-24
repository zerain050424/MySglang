#!/usr/bin/env bash
# HeterCache v2 Evaluation Suite Launcher for Enflame (燧原) CPU Server
#
# Usage:
#   ./run_enflame_suite.sh pilot   # Quick timing calibration (32B Bailian + 32B Heter-Mix mod=0)
#   ./run_enflame_suite.sh e1      # Main table (14B/32B x ShareGPT/Bailian/Heter-Mix)
#   ./run_enflame_suite.sh e2      # Capacity sweep (f = 0.5, 0.6, 0.7, 0.8, 0.9)
#   ./run_enflame_suite.sh e3      # Load sweep (rho_eff = 0.40, 0.55, 0.65, 0.80, 0.90)
#   ./run_enflame_suite.sh e4      # Anchored ablation (32B x Heter-Mix/Bailian)
#   ./run_enflame_suite.sh plot    # Generate all PDF/PNG figures (zero overrides)
#   ./run_enflame_suite.sh all     # Run e1 -> e2 -> e3 -> e4 -> plot
#
# Key environment overrides:
#   WORKERS=12  TRACE_ROOT=/root/eval_data/traces  RECORDS_ROOT=/root/eval_data/realgpu_eval_v2
#   OUT_ROOT=$REPO/Heter-Bench/RealGPU_Results_v2
#   MODS_MAIN=0,1,2,3,4  MODS_SWEEP=0,1,2  OPT_BAILIAN=0  PYTHON=python3
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
PYTHON="${PYTHON:-python3}"

export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

WORKERS="${WORKERS:-12}"
TRACE_ROOT="${TRACE_ROOT:-/root/eval_data/traces}"
RECORDS_ROOT="${RECORDS_ROOT:-/root/eval_data/realgpu_eval_v2}"
OUT_ROOT="${OUT_ROOT:-$REPO/Heter-Bench/RealGPU_Results_v2}"
PROFILES="${PROFILES:-h100_qwen25_14b_fp8,h100_qwen25_32b_fp8}"
MODS_MAIN="${MODS_MAIN:-0,1,2,3,4}"
MODS_SWEEP="${MODS_SWEEP:-0,1,2}"
OPT_BAILIAN="${OPT_BAILIAN:-0}"
TARGET_RHO="${TARGET_RHO:-0.65}"
ONLINE_ARMS="lru,fifo,tlru,slru,lfu,heter_cache"
MAIN_ARMS="lru,fifo,tlru,slru,lfu,heter_cache,opt"

if [[ "$OPT_BAILIAN" == "1" ]]; then
  OPT_DATASETS="heter_omni_mix,bailian"
else
  OPT_DATASETS="heter_omni_mix"
fi

run_pilot() {
  echo "[enflame] === PILOT timing check ==="
  local t0 t1 t2
  t0="$(date +%s)"
  "$PYTHON" "$SCRIPT_DIR/run_realgpu.py" \
    --group e1_main \
    --profiles h100_qwen25_32b_fp8 \
    --datasets bailian \
    --mappings affinity \
    --arms lru,heter_cache \
    --mods 0 \
    --heter-mods 0 \
    --target-rho "$TARGET_RHO" \
    --rho-mode quad \
    --workers "$WORKERS" \
    --trace-root "$TRACE_ROOT" \
    --records-dir "$RECORDS_ROOT/pilot" \
    --out-dir "$OUT_ROOT/pilot_bailian" \
    --resume
  t1="$(date +%s)"
  echo "[enflame] PILOT Bailian 32B (2 arms) elapsed: $((t1 - t0))s"

  "$PYTHON" "$SCRIPT_DIR/run_realgpu.py" \
    --group e1_main \
    --profiles h100_qwen25_32b_fp8 \
    --datasets heter_omni_mix \
    --mappings affinity \
    --arms lru,heter_cache,opt \
    --mods 0 \
    --heter-mods 0 \
    --opt-datasets heter_omni_mix \
    --target-rho "$TARGET_RHO" \
    --rho-mode quad \
    --workers "$WORKERS" \
    --trace-root "$TRACE_ROOT" \
    --records-dir "$RECORDS_ROOT/pilot" \
    --out-dir "$OUT_ROOT/pilot_omni" \
    --resume
  t2="$(date +%s)"
  echo "[enflame] PILOT Heter-Mix 32B (3 arms incl. OPT) elapsed: $((t2 - t1))s"
  echo "[enflame] PILOT total elapsed: $((t2 - t0))s"
}

run_e1() {
  echo "[enflame] === E1 Main Table (heter_mods=$MODS_MAIN, opt_datasets=$OPT_DATASETS) ==="
  "$PYTHON" "$SCRIPT_DIR/run_realgpu.py" \
    --group e1_main \
    --profiles "$PROFILES" \
    --datasets sharegpt,bailian,heter_omni_mix \
    --mappings affinity \
    --arms "$MAIN_ARMS" \
    --mods 0 \
    --heter-mods "$MODS_MAIN" \
    --opt-datasets "$OPT_DATASETS" \
    --target-rho "$TARGET_RHO" \
    --anchor-rho "$TARGET_RHO" \
    --rho-mode quad \
    --workers "$WORKERS" \
    --trace-root "$TRACE_ROOT" \
    --records-dir "$RECORDS_ROOT/e1_main" \
    --out-dir "$OUT_ROOT/e1_main" \
    --resume
}

run_e2() {
  echo "[enflame] === E2 Capacity Sweep f=0.5..0.9 (heter_mods=$MODS_SWEEP) ==="
  "$PYTHON" "$SCRIPT_DIR/run_realgpu.py" \
    --group e2_cap_sweep \
    --profiles "$PROFILES" \
    --datasets heter_omni_mix \
    --arms "$ONLINE_ARMS" \
    --mods 0 \
    --heter-mods "$MODS_SWEEP" \
    --mem-fractions "0.5,0.6,0.7,0.8,0.9" \
    --target-rho "$TARGET_RHO" \
    --anchor-rho "$TARGET_RHO" \
    --rho-mode quad \
    --workers "$WORKERS" \
    --trace-root "$TRACE_ROOT" \
    --records-dir "$RECORDS_ROOT/e2_cap_sweep" \
    --out-dir "$OUT_ROOT/e2_cap_sweep" \
    --resume
}

run_e3() {
  echo "[enflame] === E3 Load Sweep rho_eff=0.40..0.90 (heter_mods=$MODS_SWEEP) ==="
  "$PYTHON" "$SCRIPT_DIR/run_realgpu.py" \
    --group e3_rho_sweep \
    --profiles "$PROFILES" \
    --datasets heter_omni_mix \
    --arms "$ONLINE_ARMS" \
    --mods 0 \
    --heter-mods "$MODS_SWEEP" \
    --rho-grid "0.40,0.55,0.65,0.80,0.90" \
    --target-rho "$TARGET_RHO" \
    --anchor-rho "$TARGET_RHO" \
    --rho-mode quad \
    --workers "$WORKERS" \
    --trace-root "$TRACE_ROOT" \
    --records-dir "$RECORDS_ROOT/e3_rho_sweep" \
    --out-dir "$OUT_ROOT/e3_rho_sweep" \
    --resume
}

run_e4() {
  echo "[enflame] === E4 Anchored Ablation 32B (heter_mods=$MODS_MAIN) ==="
  "$PYTHON" "$SCRIPT_DIR/run_realgpu.py" \
    --group e4_ablation \
    --profiles h100_qwen25_32b_fp8 \
    --datasets heter_omni_mix,bailian \
    --mappings affinity \
    --mods 0 \
    --heter-mods "$MODS_MAIN" \
    --target-rho "$TARGET_RHO" \
    --anchor-rho "$TARGET_RHO" \
    --rho-mode quad \
    --workers "$WORKERS" \
    --trace-root "$TRACE_ROOT" \
    --records-dir "$RECORDS_ROOT/e4_ablation" \
    --out-dir "$OUT_ROOT/e4_ablation" \
    --resume
}

run_plot() {
  echo "[enflame] === Plotting v2 evaluation figures (zero overrides) ==="
  "$PYTHON" "$SCRIPT_DIR/plot_sharegpt_hit.py" --results-root "$OUT_ROOT" --profiles "$PROFILES"
  "$PYTHON" "$SCRIPT_DIR/plot_bailian_affinity.py" --results-root "$OUT_ROOT" --profiles "$PROFILES"
  "$PYTHON" "$SCRIPT_DIR/plot_omni_affinity.py" --results-root "$OUT_ROOT" --profiles "$PROFILES"
  "$PYTHON" "$SCRIPT_DIR/plot_sensitivity.py" --results-root "$OUT_ROOT" --profiles "$PROFILES"
  "$PYTHON" "$SCRIPT_DIR/plot_ablation.py" --results-root "$OUT_ROOT" --profile h100_qwen25_32b_fp8
}

cmd="${1:-}"
case "$cmd" in
  pilot) run_pilot ;;
  e1)    run_e1 ;;
  e2)    run_e2 ;;
  e3)    run_e3 ;;
  e4)    run_e4 ;;
  plot)  run_plot ;;
  all)   run_e1; run_e2; run_e3; run_e4; run_plot ;;
  *)
    echo "Usage: $0 {pilot|e1|e2|e3|e4|plot|all}" >&2
    exit 2
    ;;
esac
