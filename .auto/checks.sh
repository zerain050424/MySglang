#!/bin/bash
# S3-heter autoresearch 回归检查（远端 /root/MySglang/.auto/checks.sh 执行）。
# torch 在远端可用；全部为 torch-free / stub 加载的纯逻辑测试 + sim 自检。
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
PYTHONPATH=$PWD/python python3 test/manual/test_heter_ghost_v2.py 2>&1 | tail -1
PYTHONPATH=$PWD/python python3 test/manual/test_evict_loop.py 2>&1 | tail -1
PYTHONPATH=$PWD/python python3 -m pytest -q \
  test/manual/test_regret_gate.py test/manual/test_share_one_shot.py \
  2>&1 | tail -1
PYTHONPATH=$PWD/python python3 test/manual/test_reuse_count.py 2>&1 | tail -1
PYTHONPATH=$PWD python3 -m sim 2>&1 | tail -1
