#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_DIR="${M2_DATA_DIR:-/root/autodl-tmp/TaskData/m2_traces}"

RAW_DIR="${OUT_DIR}/raw"
PROC_DIR="${OUT_DIR}/processed"
REPORT_DIR="${OUT_DIR}/reports"

mkdir -p "${RAW_DIR}" "${PROC_DIR}" "${REPORT_DIR}"

LINK_PATH="${BENCH_DIR}/TaskData/m2"
if [ -L "${LINK_PATH}" ] || [ ! -e "${LINK_PATH}" ]; then
  ln -sfn "${OUT_DIR}" "${LINK_PATH}"
  echo "[m2-download] Symlinked ${LINK_PATH} -> ${OUT_DIR}"
else
  echo "[m2-download] Warning: ${LINK_PATH} exists and is not a symlink; skipping symlink."
fi

verify_file() {
  local path="$1"
  local expected_bytes="$2"
  if [ ! -f "${path}" ]; then
    return 1
  fi
  local actual_bytes
  actual_bytes=$(wc -c < "${path}" | tr -d '[:space:]')
  if [ "${actual_bytes}" -ne "${expected_bytes}" ]; then
    echo "[m2-download] Size mismatch for ${path}: got ${actual_bytes}, expected ${expected_bytes}"
    return 1
  fi
  python3 -c '
import json, sys
p = sys.argv[1]
with open(p, "r", encoding="utf-8") as f:
    first = f.readline().strip()
if not first or first.startswith("version https://git-lfs.github.com"):
    raise SystemExit(f"Invalid/LFS pointer file: {p}")
json.loads(first)
' "${path}"
}

download_and_verify() {
  local url="$1"
  local dest="$2"
  local expected_bytes="$3"
  local name
  name="$(basename "${dest}")"

  if verify_file "${dest}" "${expected_bytes}" 2>/dev/null; then
    echo "[m2-download] [OK] ${name} already present and verified (${expected_bytes} bytes)."
    return 0
  fi

  if [ -f "${dest}" ]; then
    local cur_bytes
    cur_bytes=$(wc -c < "${dest}" | tr -d '[:space:]')
    if [ "${cur_bytes}" -lt 512 ] || [ "${cur_bytes}" -gt "${expected_bytes}" ]; then
      rm -f "${dest}"
    fi
  fi

  echo "[m2-download] Downloading ${name} ..."
  if ! curl -fL --retry 3 --retry-delay 2 -C - -o "${dest}" "${url}"; then
    rm -f "${dest}"
    curl -fL --retry 3 --retry-delay 2 -o "${dest}" "${url}"
  fi

  verify_file "${dest}" "${expected_bytes}"
  echo "[m2-download] [VERIFIED] ${name} (${expected_bytes} bytes)"
}

download_and_verify \
  "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/conversation_trace.jsonl" \
  "${RAW_DIR}/mooncake_conversation.jsonl" \
  3029533

download_and_verify \
  "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/toolagent_trace.jsonl" \
  "${RAW_DIR}/mooncake_toolagent.jsonl" \
  4415857

download_and_verify \
  "https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main/qwen_traceA_blksz_16.jsonl" \
  "${RAW_DIR}/qwen_traceA_blksz_16.jsonl" \
  56354493

download_and_verify \
  "https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main/qwen_traceB_blksz_16.jsonl" \
  "${RAW_DIR}/qwen_traceB_blksz_16.jsonl" \
  96209982

echo "[m2-download] All 4 raw traces verified in ${RAW_DIR}."
