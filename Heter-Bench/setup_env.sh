#!/usr/bin/env bash
# =============================================================================
# HeterCache v2 实验环境安装 / 自检（CPU 服务器）
#
# 做六件事：
#   1. 探测容器资源（cgroup CPU 配额 / 内存上限 / swap / 磁盘余量），算建议 WORKERS
#   2. 用 uv 在仓库根建虚拟环境 `$REPO/.venv`，并补装依赖（共 19 个包）：
#      torch(CPU) + sim 直接 import 的 msgspec/numpy + sglang 导入链拉的 13 个
#      （orjson psutil pybase64 requests packaging pillow starlette pyzmq pydantic
#       ipython tqdm aiohttp triton）+ 分析/画图 matplotlib/zstandard + 测试 pytest
#   3. 检查 opt 臂所需的 C++ 工具链（g++ / ninja / libssl-dev），并预编译 native_hash
#   4. 解压 Heter-Bench/TaskData/traces4.tar.gz 到 $TRACE_ROOT
#   5. 自检：python -m sim、Heter-Bench/M2/tests
#   6. 生成 Heter-Bench/sim_env.sh（source 之后直接跑 run_enflame_suite.sh）
#
# 用法：
#   bash Heter-Bench/setup_env.sh                # 全流程（缺 uv 时提示并回退系统 python+pip）
#   bash Heter-Bench/setup_env.sh --check-only   # 只探测 + 自检，不装、不解压、不写文件
#   bash Heter-Bench/setup_env.sh --no-install   # 跳过 uv/pip/apt 安装（也不建 venv）
#   bash Heter-Bench/setup_env.sh --no-uv        # 不用 uv，直接用系统 python + pip
#   bash Heter-Bench/setup_env.sh --venv DIR     # 虚拟环境目录（默认 $REPO/.venv，
#                                                # 服务器上即 ~/code/HeterCache/MySglang/.venv）
#   bash Heter-Bench/setup_env.sh --no-trace     # 不解压 trace
#   bash Heter-Bench/setup_env.sh --skip-tests   # 跳过 M2 单元测试（约 30s）
#   bash Heter-Bench/setup_env.sh --apt          # 缺系统包时自动 apt-get install（需 root）
#   bash Heter-Bench/setup_env.sh --trace-root DIR --records-root DIR
#
# 环境变量：
#   PYTHON         建 venv 的基准解释器（默认 python3，需要 >= 3.10）
#   VENV_DIR       虚拟环境目录（默认 $REPO/.venv）
#   TRACE_ROOT     trace 解压目录（默认 /root/eval_data/traces）
#   RECORDS_ROOT   逐请求 records 落盘目录（默认 /root/eval_data/realgpu_eval_v2）
#   TORCH_INDEX_URL  torch 轮子源（默认 PyTorch CPU 源）
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON="${PYTHON:-python3}"
TRACE_ROOT="${TRACE_ROOT:-/root/eval_data/traces}"
RECORDS_ROOT="${RECORDS_ROOT:-/root/eval_data/realgpu_eval_v2}"
OUT_ROOT="${OUT_ROOT:-$SCRIPT_DIR/RealGPU_Results_v2}"
TAR_PATH="$SCRIPT_DIR/TaskData/traces4.tar.gz"
ENV_FILE="$SCRIPT_DIR/sim_env.sh"
VENV_DIR="${VENV_DIR:-$REPO/.venv}"

CHECK_ONLY=0
DO_INSTALL=1
DO_TRACE=1
DO_TESTS=1
DO_APT=0
WRITE_ENV=1
USE_UV=1

while [ $# -gt 0 ]; do
  case "$1" in
    --check-only)   CHECK_ONLY=1; DO_INSTALL=0; DO_TRACE=0; WRITE_ENV=0; shift ;;
    --no-install)   DO_INSTALL=0; shift ;;
    --no-uv)        USE_UV=0; shift ;;
    --venv)         VENV_DIR="${2:?--venv 需要一个目录}"; shift 2 ;;
    --no-trace)     DO_TRACE=0; shift ;;
    --skip-tests)   DO_TESTS=0; shift ;;
    --apt)          DO_APT=1; shift ;;
    --trace-root)   TRACE_ROOT="${2:?--trace-root 需要一个目录}"; shift 2 ;;
    --records-root) RECORDS_ROOT="${2:?--records-root 需要一个目录}"; shift 2 ;;
    -h|--help)      sed -n '2,34p' "$0"; exit 0 ;;
    *)              echo "未知参数：$1（--help 看用法）" >&2; exit 2 ;;
  esac
done

ERRORS=()
WARNINGS=()
err()  { ERRORS+=("$*");   printf '[FAIL] %s\n' "$*"; }
warn() { WARNINGS+=("$*"); printf '[warn] %s\n' "$*"; }
note() { printf '%s\n' "$*"; }

# ---------------------------------------------------------------------------
# 1. 资源探测
# ---------------------------------------------------------------------------
cpu_quota_cores() {
  # cgroup v2：/sys/fs/cgroup/cpu.max 形如 "3000000 100000" 或 "max 100000"
  if [ -r /sys/fs/cgroup/cpu.max ]; then
    local q p
    read -r q p < /sys/fs/cgroup/cpu.max || true
    if [ "${q:-max}" != "max" ] && [ -n "${p:-}" ] && [ "$p" -gt 0 ]; then
      echo $(( q / p )); return 0
    fi
  fi
  # cgroup v1
  if [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_period_us ]; then
    local q p
    q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)
    p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
    if [ "$q" -gt 0 ] && [ "$p" -gt 0 ]; then
      echo $(( q / p )); return 0
    fi
  fi
  nproc
}

mem_limit_bytes() {
  local raw="" memtotal
  if [ -r /sys/fs/cgroup/memory.max ]; then raw=$(cat /sys/fs/cgroup/memory.max); fi
  if [ -z "$raw" ] && [ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then
    raw=$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes)
  fi
  if [ -z "$raw" ] || [ "$raw" = "max" ] || [ "$raw" -gt 1125899906842624 ] 2>/dev/null; then
    # 无 cgroup 限制（或 v1 用超大数表示无限）→ 回退 /proc/meminfo（可能是宿主机共享视图）
    memtotal=$(awk '/^MemTotal:/{print $2*1024}' /proc/meminfo)
    echo "$memtotal"; return 0
  fi
  echo "$raw"
}

mem_limit_source() {
  if [ -r /sys/fs/cgroup/memory.max ] && [ "$(cat /sys/fs/cgroup/memory.max)" != "max" ]; then
    echo "cgroup memory.max"; return 0
  fi
  if [ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then
    local raw; raw=$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes)
    if [ "$raw" -le 1125899906842624 ] 2>/dev/null; then echo "cgroup v1 memory.limit_in_bytes"; return 0; fi
  fi
  echo "无 cgroup 限制，回退 /proc/meminfo（可能是宿主机共享视图）"
}

has_container_swap() {
  # 只有 memory.swap.max 明确为 0 才断定"无 swap"；其余只看 /proc/swaps
  if [ -r /sys/fs/cgroup/memory.swap.max ]; then
    local s; s=$(cat /sys/fs/cgroup/memory.swap.max)
    if [ "$s" = "0" ]; then echo "无（memory.swap.max=0，超限直接 OOM Kill）"; return 0; fi
  fi
  if [ "$(wc -l < /proc/swaps)" -gt 1 ]; then echo "有（容器内可见 /proc/swaps）"; else echo "无"; fi
}

free_gib() {
  local target="$1"
  while [ ! -e "$target" ] && [ "$target" != "/" ]; do target="$(dirname "$target")"; done
  df -Pk "$target" 2>/dev/null | awk 'NR==2{printf "%d", $4/1048576}'
}

note "[1/6] 资源探测"
CPU_QUOTA="$(cpu_quota_cores)"
MEM_BYTES="$(mem_limit_bytes)"
MEM_GIB=$(( MEM_BYTES / 1073741824 ))
MEM_SRC="$(mem_limit_source)"
SWAP_DESC="$(has_container_swap)"
TOTAL_NPROC="$(nproc)"

note "    CPU：nproc=$TOTAL_NPROC，cgroup 配额=$CPU_QUOTA 核当量"
note "    内存：上限=${MEM_GIB} GiB（来自 $MEM_SRC）"
note "    swap：$SWAP_DESC"

# 建议并行度：单 worker 峰值内存来自实测 token 总量
#   ShareGPT  193M tokens，load_task 会把整份 jsonl 读成 dict（≈36 B/token）→ ~9 GiB
#   Bailian   258M tokens，array('q') 展开 → ~2.1 GiB
#   Heter-Mix 289M tokens，array('q') 展开 → ~2.3 GiB
#   → 含 ShareGPT 的 e1 按 10 GiB/worker 预算，仅 open-loop 的 e2/e3/e4 按 4 GiB/worker
#   CPU 只吃 66%（留余量防 CFS throttling），内存只吃 85%（无 swap，撞上限就是 OOM Kill）
WORKERS_OPEN=$(awk -v c="$CPU_QUOTA" -v m="$MEM_GIB" 'BEGIN{w=int(c*0.66); mw=int(m*0.85/4); if(mw<w)w=mw; if(w<1)w=1; if(w>24)w=24; print w}')
WORKERS_E1=$(awk -v c="$CPU_QUOTA" -v m="$MEM_GIB" 'BEGIN{w=int(c*0.66); mw=int(m*0.85/10); if(mw<w)w=mw; if(w<1)w=1; print w}')

TOTAL_DISK="$(free_gib /)"
TRACE_DISK="$(free_gib "$TRACE_ROOT")"
RECORDS_DISK="$(free_gib "$RECORDS_ROOT")"
note "    磁盘：/ 可用 ${TOTAL_DISK} GiB｜TRACE_ROOT($TRACE_ROOT) 可用 ${TRACE_DISK} GiB｜RECORDS_ROOT($RECORDS_ROOT) 可用 ${RECORDS_DISK} GiB"
note "    建议 WORKERS（CPU 66%、内存 85% 留余量）：e1（含 ShareGPT）=$WORKERS_E1；e2/e3/e4（仅 open-loop）=$WORKERS_OPEN"

# 大容量盘提示（不自动改 RECORDS_ROOT，避免往公共目录写脏数据）
for cand in /opt/conda/public "$HOME/outputs" "$HOME/userdata"; do
  if [ -d "$cand" ] && [ -w "$cand" ]; then
    note "    大容量候选（可写）：$cand 可用 $(free_gib "$cand") GiB"
  fi
done

if [ "$MEM_GIB" -lt 24 ]; then
  warn "内存上限仅 ${MEM_GIB} GiB：单 worker 峰值可达 9 GiB（ShareGPT），建议先跑 --max-requests 500 的 smoke 而非全量"
fi
case "$SWAP_DESC" in
  无*) warn "无 swap：内存超限直接 OOM Kill，WORKERS 不要超过上面建议值" ;;
esac
if [ "$RECORDS_DISK" -lt 15 ]; then
  warn "RECORDS_ROOT 所在盘仅剩 ${RECORDS_DISK} GiB：e1~e4 全量 records 约 5~8 GiB，建议 --records-root 指到更大的盘"
fi
if [ "$TRACE_DISK" -lt 6 ] && [ ! -s "$TRACE_ROOT/m2/processed/bailian_ab_mix.jsonl" ]; then
  warn "TRACE_ROOT 所在盘仅剩 ${TRACE_DISK} GiB：解压 trace 需要约 2.2 GiB，空间可能不足"
fi

# ---------------------------------------------------------------------------
# 2. 虚拟环境与 Python 依赖
# ---------------------------------------------------------------------------
note "[2/6] 虚拟环境与 Python 依赖"
UV_BIN=""
if [ "$USE_UV" -eq 1 ] && command -v uv >/dev/null 2>&1; then
  UV_BIN="$(command -v uv)"
fi

if [ "$USE_UV" -eq 1 ] && [ -n "$UV_BIN" ]; then
  if [ -x "$VENV_DIR/bin/python" ]; then
    note "    复用已有 venv：$VENV_DIR（$("$VENV_DIR/bin/python" -V 2>&1)）"
  elif [ "$DO_INSTALL" -eq 0 ]; then
    warn "venv 不存在：$VENV_DIR（--check-only / --no-install 不创建）→ 本次用 $PYTHON 自检"
  else
    note "    创建 venv：uv venv $VENV_DIR（$(uv --version)）"
    BASE_PY=""
    if [ -x "$PYTHON" ]; then
      BASE_PY="$PYTHON"
    elif command -v "$PYTHON" >/dev/null 2>&1; then
      BASE_PY="$(command -v "$PYTHON")"
    fi
    if [ -n "$BASE_PY" ] && "$BASE_PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' 2>/dev/null; then
      if ! uv venv "$VENV_DIR" --python "$BASE_PY"; then warn "uv venv 失败：$VENV_DIR"; fi
    else
      # 系统解释器缺或 < 3.10 → 让 uv 自己拉一个 3.12（需要网络）
      if ! uv venv "$VENV_DIR" --python 3.12; then warn "uv venv --python 3.12 失败（可能没网络）"; fi
    fi
  fi
  if [ -x "$VENV_DIR/bin/python" ]; then
    PYTHON="$VENV_DIR/bin/python"
    note "    venv 解释器：$PYTHON（$("$PYTHON" -V 2>&1)）"
  else
    warn "venv 不可用 → 退回系统解释器：$PYTHON"
    UV_BIN=""
  fi
elif [ "$USE_UV" -eq 1 ]; then
  warn "没装 uv：本次不建虚拟环境，用系统解释器 + pip。装 uv：curl -LsSf https://astral.sh/uv/install.sh | sh"
else
  note "    --no-uv：用系统解释器 $PYTHON + pip（不建虚拟环境）"
fi

if ! command -v "$PYTHON" >/dev/null 2>&1 && [ ! -x "$PYTHON" ]; then
  err "找不到解释器：$PYTHON（用 PYTHON=/path/to/python 指定）"
else
  PY_ABS="$("$PYTHON" -c 'import sys;print(sys.executable)')"
  PY_VER="$("$PYTHON" -c 'import sys;print("%d.%d.%d"%sys.version_info[:3])')"
  if "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)'; then
    note "    解释器：$PY_ABS（$PY_VER）"
  else
    err "Python 版本 $PY_VER 过低：需要 >= 3.10（sim 用到 PEP 604 的 X | Y 注解）"
  fi
fi

# 依赖分三档（在干净 venv 里逐个试出来的）：
#   运行必需：torch(CPU)、msgspec、numpy，加上 sglang 导入链拉的 13 个
#             （orjson psutil pybase64 requests packaging pillow starlette pyzmq
#              pydantic ipython tqdm aiohttp triton）—— 缺任何一个 python -m sim 就倒下
#   分析画图：matplotlib zstandard
#   测试：    pytest
CORE_DEPS=(torch msgspec numpy orjson psutil pybase64 requests packaging pillow \
           starlette pyzmq pydantic ipython tqdm aiohttp triton)
EXTRA_DEPS=(matplotlib zstandard pytest)

have_dist() {
  "$PYTHON" -c "import importlib.metadata as m; m.version('$1')" >/dev/null 2>&1
}

MISSING_PY=()
if [ -n "${PY_ABS:-}" ]; then
  for pkg in "${CORE_DEPS[@]}" "${EXTRA_DEPS[@]}"; do
    have_dist "$pkg" || MISSING_PY+=("$pkg")
  done
  if [ ${#MISSING_PY[@]} -eq 0 ]; then
    note "    依赖齐了（运行必需 ${#CORE_DEPS[@]} + 分析/测试 ${#EXTRA_DEPS[@]}）"
  elif [ "$DO_INSTALL" -eq 0 ]; then
    note "    缺：${MISSING_PY[*]}（--no-install/--check-only 跳过安装）"
    warn "缺 Python 包：${MISSING_PY[*]}"
  else
    note "    缺：${MISSING_PY[*]} → 安装中"
    USING_UV=0
    if [ "$USE_UV" -eq 1 ] && [ -n "${UV_BIN:-}" ] && [ -x "$VENV_DIR/bin/python" ]; then
      USING_UV=1
    elif ! "$PYTHON" -m pip --version >/dev/null 2>&1; then
      err "没有 pip：$PYTHON -m pip 不可用，请装 pip 或改用 uv 建 venv"
    fi
    for pkg in "${MISSING_PY[@]}"; do
      if [ "$pkg" = "torch" ]; then
        # 仿真只要 CPU tensor，装 CPU 轮子（CUDA 轮子多 ~2 GiB）
        if [ "$USING_UV" -eq 1 ]; then
          uv pip install --python "$PYTHON" torch \
            --default-index "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}" || \
            warn "torch CPU 轮子安装失败（网络/源问题）；可重试 TORCH_INDEX_URL=<镜像>"
        else
          "$PYTHON" -m pip install --no-cache-dir torch \
            --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}" || \
            warn "torch CPU 轮子安装失败（网络/源问题）；可重试 TORCH_INDEX_URL=<镜像>"
        fi
        continue
      fi
      if [ "$USING_UV" -eq 1 ]; then
        uv pip install --python "$PYTHON" "$pkg" || warn "uv pip install $pkg 失败"
      else
        "$PYTHON" -m pip install --no-cache-dir "$pkg" || warn "pip install $pkg 失败"
      fi
    done
    REMAIN=()
    for pkg in "${CORE_DEPS[@]}" "${EXTRA_DEPS[@]}"; do
      have_dist "$pkg" || REMAIN+=("$pkg")
    done
    if [ ${#REMAIN[@]} -eq 0 ]; then note "    依赖齐了"; else err "安装后仍缺：${REMAIN[*]}"; fi
  fi
fi

# ---------------------------------------------------------------------------
# 3. opt 臂的 C++ 工具链（native_hash 扩展）
# ---------------------------------------------------------------------------
note "[3/6] opt 臂工具链（native_hash C++ 扩展）"
HAVE_CXX=0; command -v g++ >/dev/null 2>&1 && HAVE_CXX=1
HAVE_NINJA=0; command -v ninja >/dev/null 2>&1 && HAVE_NINJA=1
HAVE_OPENSSL=0; [ -r /usr/include/openssl/sha.h ] && HAVE_OPENSSL=1

APT_PKGS=()
[ "$HAVE_CXX" -eq 0 ] && APT_PKGS+=(build-essential)
[ "$HAVE_OPENSSL" -eq 0 ] && APT_PKGS+=(libssl-dev)
[ "$HAVE_NINJA" -eq 0 ] && APT_PKGS+=(ninja-build)

if [ ${#APT_PKGS[@]} -gt 0 ] && [ "$DO_APT" -eq 1 ] && [ "$DO_INSTALL" -eq 1 ]; then
  note "    安装系统包：${APT_PKGS[*]}"
  if command -v apt-get >/dev/null 2>&1; then
    apt-get update -y >/dev/null 2>&1 || true
    if ! apt-get install -y "${APT_PKGS[@]}"; then warn "apt-get install 失败：${APT_PKGS[*]}"; fi
  else
    warn "无 apt-get，请手工安装：${APT_PKGS[*]}"
  fi
  HAVE_CXX=0; command -v g++ >/dev/null 2>&1 && HAVE_CXX=1
  HAVE_NINJA=0; command -v ninja >/dev/null 2>&1 && HAVE_NINJA=1
  HAVE_OPENSSL=0; [ -r /usr/include/openssl/sha.h ] && HAVE_OPENSSL=1
fi

if [ "$HAVE_CXX" -eq 1 ] && [ "$HAVE_OPENSSL" -eq 1 ] && [ -n "${PY_ABS:-}" ]; then
  NH_ERR="$(mktemp)"
  if PYTHONPATH="$REPO/python" "$PYTHON" -c \
      "from sglang.srt.mem_cache.cpp_utils.native_hash import get_native_hash; get_native_hash([1,2,3], None, 16)" \
      >/dev/null 2>"$NH_ERR"; then
    note "    native_hash 可用（首次会现场编译，编完缓存在 ~/.cache/torch_extensions/）→ opt 臂可跑"
  else
    warn "native_hash 编译/加载失败 → opt 臂不可用（其余 6 臂不受影响）。最后几行报错："
    tail -n 3 "$NH_ERR" | sed 's/^/           /'
  fi
  rm -f "$NH_ERR"
  [ "$HAVE_NINJA" -eq 0 ] && warn "没有 ninja：torch cpp_extension 会退回慢速构建（能编，但很慢）"
else
  if [ ${#APT_PKGS[@]} -gt 0 ]; then
    warn "opt 臂缺系统依赖：${APT_PKGS[*]} → 装法：apt-get install -y ${APT_PKGS[*]}，或加 --apt 重跑"
  fi
  note "    跳过 native_hash 预编译（缺工具链或解释器）"
fi

# ---------------------------------------------------------------------------
# 4. trace 数据
# ---------------------------------------------------------------------------
note "[4/6] 评测 trace"
TRACE_FILES=(
  "m2/processed/bailian_ab_mix.jsonl"
  "m2/processed/heter_omni_mix.jsonl"
  "SharedGPT-multi-turn/Qwen2.5-7B-Instruct/ShareGPT_cleaned_valid_deduplicated_session_data.jsonl"
)
MISSING_TRACE=0
for f in "${TRACE_FILES[@]}"; do
  [ -s "$TRACE_ROOT/$f" ] || MISSING_TRACE=1
done

if [ "$MISSING_TRACE" -eq 0 ]; then
  note "    已在 $TRACE_ROOT 就位（bailian / heter_omni_mix / ShareGPT）"
elif [ "$DO_TRACE" -eq 0 ]; then
  err "trace 缺失：$TRACE_ROOT 下找不到 ${TRACE_FILES[*]}"
else
  if [ ! -s "$TAR_PATH" ]; then
    err "找不到数据包：$TAR_PATH"
  else
    if [ "$(free_gib "$TRACE_ROOT")" -lt 4 ]; then
      err "解压预算不足：$TRACE_ROOT 所在盘可用 $(free_gib "$TRACE_ROOT") GiB，需要约 2.2 GiB"
    fi
    if command -v sha256sum >/dev/null 2>&1; then
      GOT_SHA="$(sha256sum "$TAR_PATH" | awk '{print $1}')"
      WANT_SHA="651eff1eb02168ea76268b5365646f138bd91db0cdfd1978e8a30a40f5aeb18e"
      if [ "$GOT_SHA" != "$WANT_SHA" ]; then
        warn "traces4.tar.gz SHA-256 与文档不一致（got ${GOT_SHA:0:8}…）：可能换了数据包，继续解压"
      fi
    fi
    mkdir -p "$TRACE_ROOT"
    note "    解压 $TAR_PATH → $TRACE_ROOT（约 2.2 GiB）"
    if tar xzf "$TAR_PATH" -C "$TRACE_ROOT"; then
      for f in "${TRACE_FILES[@]}"; do
        [ -s "$TRACE_ROOT/$f" ] || err "解压后缺文件：$TRACE_ROOT/$f"
      done
      note "    解压完成"
    else
      err "tar 解压失败：$TAR_PATH → $TRACE_ROOT"
    fi
  fi
fi

mkdir -p "$TRACE_ROOT" "$RECORDS_ROOT" "$OUT_ROOT" 2>/dev/null || true

# ---------------------------------------------------------------------------
# 5. 自检
# ---------------------------------------------------------------------------
note "[5/6] 自检"
if [ -n "${PY_ABS:-}" ] && "$PYTHON" -c "import torch" >/dev/null 2>&1; then
  SIM_OUT="$(mktemp)"
  if PYTHONPATH="$REPO:$REPO/python" PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 \
      "$PYTHON" -m sim >"$SIM_OUT" 2>&1; then
    if grep -q '^OK$' "$SIM_OUT"; then
      note "    python -m sim：OK（装载 / 最小回路 / 虚拟时钟边界）"
    else
      err "python -m sim 未打印 OK（看上面输出）"
      tail -n 5 "$SIM_OUT" | sed 's/^/           /'
    fi
    if grep -q 'stub *:' "$SIM_OUT"; then
      if grep -q "No module named 'transformers'" "$SIM_OUT"; then
        note "    （bootstrap 用了 memory_pool / metrics_collector 替身：venv 里没装 transformers，属预期）"
      else
        warn "sim 自检用了替身模块：装了 transformers 但 huggingface-hub 版本不兼容（>=1.0）"
        warn "  仿真仍能跑；建议 uv pip uninstall transformers 后重跑本脚本"
      fi
    fi
  else
    err "python -m sim 自检失败"
    tail -n 8 "$SIM_OUT" | sed 's/^/           /'
  fi
  rm -f "$SIM_OUT"
else
  warn "缺 torch 或解释器，跳过 python -m sim 自检"
fi

if [ "$DO_TESTS" -eq 1 ] && [ -n "${PY_ABS:-}" ] && "$PYTHON" -c "import pytest" >/dev/null 2>&1; then
  TEST_OUT="$(mktemp)"
  if PYTHONPATH="$REPO:$REPO/python" PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 \
      "$PYTHON" -m pytest -q "$SCRIPT_DIR/M2/tests/" >"$TEST_OUT" 2>&1; then
    note "    Heter-Bench/M2/tests：$(tail -n 1 "$TEST_OUT")"
  else
    err "Heter-Bench/M2/tests 失败（详见下方）"
    tail -n 10 "$TEST_OUT" | sed 's/^/           /'
  fi
  rm -f "$TEST_OUT"
else
  [ "$DO_TESTS" -eq 1 ] && note "    跳过 M2 单元测试（缺 pytest 或解释器）"
fi

# ---------------------------------------------------------------------------
# 6. 写环境文件 + 下一步
# ---------------------------------------------------------------------------
note "[6/6] 环境文件"
VENV_LINE='# 未使用虚拟环境（--no-uv 或 uv 缺失）'
if [ -x "$VENV_DIR/bin/python" ]; then
  VENV_LINE="export VIRTUAL_ENV=\"$VENV_DIR\""
fi
if [ "$WRITE_ENV" -eq 1 ] && [ ${#ERRORS[@]} -eq 0 ]; then
  cat > "$ENV_FILE" <<EOF
# 由 Heter-Bench/setup_env.sh 生成。source 它即可跑 run_enflame_suite.sh。
#   source $ENV_FILE
#   cd $SCRIPT_DIR/M2 && ./run_enflame_suite.sh pilot
$VENV_LINE
export PYTHON="${PY_ABS:-$PYTHON}"
export REPO="$REPO"
export PYTHONPATH="$REPO:$REPO/python"
export TRACE_ROOT="$TRACE_ROOT"
export RECORDS_ROOT="$RECORDS_ROOT"
export OUT_ROOT="$OUT_ROOT"
# e1 含 ShareGPT（单 worker 峰值 ~9 GiB）→ 用 $WORKERS_E1
# e2/e3/e4 仅 open-loop（单 worker ~3.5 GiB）→ 可 export WORKERS=$WORKERS_OPEN
export WORKERS="$WORKERS_E1"
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
EOF
  note "    已写 $ENV_FILE"
  note ""
  note "下一步："
  note "    source $ENV_FILE"
  note "    cd $SCRIPT_DIR/M2"
  note "    ./run_enflame_suite.sh pilot                      # 先测耗时"
  note "    ./run_enflame_suite.sh e1                         # 主表（WORKERS=$WORKERS_E1）"
  note "    WORKERS=$WORKERS_OPEN ./run_enflame_suite.sh e2   # 容量扫描"
  note "    WORKERS=$WORKERS_OPEN ./run_enflame_suite.sh e3   # 负载扫描"
  note "    WORKERS=$WORKERS_OPEN ./run_enflame_suite.sh e4   # 消融"
  note "    ./run_enflame_suite.sh plot"
elif [ "$WRITE_ENV" -eq 1 ]; then
  warn "存在 FAIL 项，未生成 $ENV_FILE"
fi

note ""
if [ ${#WARNINGS[@]} -gt 0 ]; then
  note "警告汇总（${#WARNINGS[@]} 条）："
  for w in "${WARNINGS[@]}"; do note "  - $w"; done
fi
if [ ${#ERRORS[@]} -gt 0 ]; then
  note "失败汇总（${#ERRORS[@]} 条）："
  for e in "${ERRORS[@]}"; do note "  - $e"; done
  exit 1
fi
note "全部通过。"
