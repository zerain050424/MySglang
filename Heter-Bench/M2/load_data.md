# M2 扩展异构工业 Trace 数据拉取执行手册（`load_data.md`）

> 本文档面向下游执行 Agent。请严格按以下路径、URL、校验标准与任务边界在远程服务器上执行，**仅完成数据下载、完整性校验与轻量 Schema 探查，不要修改仓库代码或启动仿真实验**。

---

## 一、 执行环境与硬性约束

1. **存储位置约束**：
   - 远程 `/` 系统盘剩余空间有限（约 3 GB），**禁止**将任何原始数据或临时解压文件写入 `/root/` 或 `/tmp/`；
   - 所有下载文件必须写入数据盘 `/root/autodl-tmp/TaskData/m2_traces/raw/`（剩余 ~33 GB，总需约 **2.84 GB**）。
2. **已有软链复用**：
   - 确认软链 `/root/MySglang/Heter-Bench/TaskData/m2 -> /root/autodl-tmp/TaskData/m2_traces` 存在（若缺失则补建）。
3. **下载通道防踩坑**：
   - 阿里百炼文件为 Git LFS 托管，**必须**使用 `https://media.githubusercontent.com/media/...`（严禁使用 `raw.githubusercontent.com`，否则只会下到 ~130 B 的 LFS 指针文件）；
   - Hugging Face 仓库在国内直连 `huggingface.co` 易超时，**必须**使用镜像 `https://hf-mirror.com/...`。
4. **任务边界**：
   - 本次仅需完成：**下载全部 9 个文件 → 校验精确字节数与格式合法性 → 轻量探查各数据集 Schema 与记录数 → 按末尾格式汇报**。

---

## 二、 目标数据集清单与输出路径（共 9 个文件，~2.84 GB）

| # | 数据集名称 | 目标输出路径 | 下载 URL | 预期精确字节数 |
|---|---|---|---|---:|
| 1 | **Qwen-Bailian Coder** (`qwen_coder`) | `/root/autodl-tmp/TaskData/m2_traces/raw/qwen_coder_blksz_16.jsonl` | `https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main/qwen_coder_blksz_16.jsonl` | `132,054,902` (~132.1 MB) |
| 2 | **Qwen-Bailian Thinking** (`qwen_thinking`) | `/root/autodl-tmp/TaskData/m2_traces/raw/qwen_thinking_blksz_16.jsonl` | `https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main/qwen_thinking_blksz_16.jsonl` | `27,901,454` (~27.9 MB) |
| 3 | **Harvard Madsys 2026 — FreeInference** (`coding & agent`) | `/root/autodl-tmp/TaskData/m2_traces/raw/harvard_2026_prefixcache/freeinference.lcp.zst` | `https://hf-mirror.com/datasets/harvardMadsys/2026_prefixcache/resolve/main/freeinference.lcp.zst` | ~76.0 MB |
| 4 | **Harvard Madsys 2026 — Chutes** (`chat & roleplay`) | `/root/autodl-tmp/TaskData/m2_traces/raw/harvard_2026_prefixcache/chutes.lcp.zst` | `https://hf-mirror.com/datasets/harvardMadsys/2026_prefixcache/resolve/main/chutes.lcp.zst` | ~232.3 MB |
| 5 | **LMCache Agentic Traces** (shard 0/5) | `/root/autodl-tmp/TaskData/m2_traces/raw/lmcache_agentic_traces/train-00000-of-00005.parquet` | `https://hf-mirror.com/datasets/zeelHz/lmcache-agentic-traces/resolve/main/data/train-00000-of-00005.parquet` | ~502.4 MB |
| 6 | **LMCache Agentic Traces** (shard 1/5) | `/root/autodl-tmp/TaskData/m2_traces/raw/lmcache_agentic_traces/train-00001-of-00005.parquet` | `https://hf-mirror.com/datasets/zeelHz/lmcache-agentic-traces/resolve/main/data/train-00001-of-00005.parquet` | ~555.8 MB |
| 7 | **LMCache Agentic Traces** (shard 2/5) | `/root/autodl-tmp/TaskData/m2_traces/raw/lmcache_agentic_traces/train-00002-of-00005.parquet` | `https://hf-mirror.com/datasets/zeelHz/lmcache-agentic-traces/resolve/main/data/train-00002-of-00005.parquet` | ~476.2 MB |
| 8 | **LMCache Agentic Traces** (shard 3/5) | `/root/autodl-tmp/TaskData/m2_traces/raw/lmcache_agentic_traces/train-00003-of-00005.parquet` | `https://hf-mirror.com/datasets/zeelHz/lmcache-agentic-traces/resolve/main/data/train-00003-of-00005.parquet` | ~437.7 MB |
| 9 | **LMCache Agentic Traces** (shard 4/5) | `/root/autodl-tmp/TaskData/m2_traces/raw/lmcache_agentic_traces/train-00004-of-00005.parquet` | `https://hf-mirror.com/datasets/zeelHz/lmcache-agentic-traces/resolve/main/data/train-00004-of-00005.parquet` | ~398.2 MB |

> 同时建议顺手拉取两个仓库的 `README.md` 便于查阅格式说明：
> - `https://hf-mirror.com/datasets/harvardMadsys/2026_prefixcache/resolve/main/README.md` → `raw/harvard_2026_prefixcache/README.md`
> - `https://hf-mirror.com/datasets/zeelHz/lmcache-agentic-traces/resolve/main/README.md` → `raw/lmcache_agentic_traces/README.md`

---

## 三、 分步执行命令

### Step 1：检查数据盘空间并建目录与软链

```bash
export PATH=/root/miniconda3/bin:/usr/local/bin:/usr/bin:/bin:$PATH

df -h /root/autodl-tmp

BASE_DIR="/root/autodl-tmp/TaskData/m2_traces"
RAW_DIR="${BASE_DIR}/raw"
mkdir -p \
  "${RAW_DIR}" \
  "${RAW_DIR}/harvard_2026_prefixcache" \
  "${RAW_DIR}/lmcache_agentic_traces"

ln -sfn "${BASE_DIR}" /root/MySglang/Heter-Bench/TaskData/m2
ls -ld /root/MySglang/Heter-Bench/TaskData/m2
```

### Step 2：幂等下载全部 9 个数据文件 + 2 个 README

> 支持断点续传（`-C -`）；若某文件小于 1 KB（疑似 LFS 指针或错误页）会自动删除重下。

```bash
download_file() {
  local url="$1"
  local dest="$2"
  local min_bytes="$3"
  local name
  name="$(basename "$dest")"

  if [ -f "$dest" ]; then
    local sz
    sz=$(wc -c < "$dest" | tr -d '[:space:]')
    if [ "$sz" -lt 1024 ]; then
      rm -f "$dest"
    fi
  fi

  echo "[download] ${name} -> ${dest}"
  if ! curl -fL --retry 5 --retry-delay 3 -C - -o "$dest" "$url"; then
    rm -f "$dest"
    curl -fL --retry 5 --retry-delay 3 -o "$dest" "$url"
  fi

  local final_sz
  final_sz=$(wc -c < "$dest" | tr -d '[:space:]')
  if [ "$final_sz" -lt "$min_bytes" ]; then
    echo "[ERROR] ${name} size too small: ${final_sz} < ${min_bytes}" >&2
    return 1
  fi
  echo "[OK] ${name}: ${final_sz} bytes"
}

RAW_DIR="/root/autodl-tmp/TaskData/m2_traces/raw"

# 1. Qwen-Bailian 新两源（Git LFS media URL）
download_file \
  "https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main/qwen_coder_blksz_16.jsonl" \
  "${RAW_DIR}/qwen_coder_blksz_16.jsonl" \
  132054902

download_file \
  "https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main/qwen_thinking_blksz_16.jsonl" \
  "${RAW_DIR}/qwen_thinking_blksz_16.jsonl" \
  27901454

# 2. Harvard Madsys 2026 Prefix-Cache Traces (hf-mirror)
curl -fL -s -o "${RAW_DIR}/harvard_2026_prefixcache/README.md" \
  "https://hf-mirror.com/datasets/harvardMadsys/2026_prefixcache/resolve/main/README.md" || true

download_file \
  "https://hf-mirror.com/datasets/harvardMadsys/2026_prefixcache/resolve/main/freeinference.lcp.zst" \
  "${RAW_DIR}/harvard_2026_prefixcache/freeinference.lcp.zst" \
  70000000

download_file \
  "https://hf-mirror.com/datasets/harvardMadsys/2026_prefixcache/resolve/main/chutes.lcp.zst" \
  "${RAW_DIR}/harvard_2026_prefixcache/chutes.lcp.zst" \
  220000000

# 3. LMCache Agentic Traces (hf-mirror, 5 Parquet shards)
curl -fL -s -o "${RAW_DIR}/lmcache_agentic_traces/README.md" \
  "https://hf-mirror.com/datasets/zeelHz/lmcache-agentic-traces/resolve/main/README.md" || true

for i in 0 1 2 3 4; do
  fname="train-0000${i}-of-00005.parquet"
  download_file \
    "https://hf-mirror.com/datasets/zeelHz/lmcache-agentic-traces/resolve/main/data/${fname}" \
    "${RAW_DIR}/lmcache_agentic_traces/${fname}" \
    350000000
done
```

### Step 3：完整性校验与轻量 Schema 探查

```bash
python3 - <<'PY'
import json, pathlib

raw = pathlib.Path("/root/autodl-tmp/TaskData/m2_traces/raw")

print("=== 1. Qwen-Bailian Coder & Thinking (JSONL) ===")
for name, expected in [
    ("qwen_coder_blksz_16.jsonl", 132054902),
    ("qwen_thinking_blksz_16.jsonl", 27901454),
]:
    p = raw / name
    sz = p.stat().st_size
    assert sz == expected, f"{name} size mismatch: {sz} != {expected}"
    n_lines = 0
    samples = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if n_lines < 2:
                obj = json.loads(line)
                # 截断 hash_ids 便于打印
                obj_preview = {k: (v[:6] if k == "hash_ids" and isinstance(v, list) else v) for k, v in obj.items()}
                samples.append(obj_preview)
            n_lines += 1
    print(f"[VERIFIED] {name}: {sz:,} bytes | {n_lines:,} rows")
    for idx, s in enumerate(samples):
        print(f"  sample[{idx}]: {s}")

print("\n=== 2. Harvard Madsys 2026 (.lcp.zst) ===")
# 校验 zstd 文件魔数 (28 b5 2f fd)，不解压落盘
for name in ("freeinference.lcp.zst", "chutes.lcp.zst"):
    p = raw / "harvard_2026_prefixcache" / name
    sz = p.stat().st_size
    magic = p.read_bytes()[:4]
    assert magic == b"\x28\xb5\x2f\xfd", f"{name} invalid zstd magic: {magic!r}"
    print(f"[VERIFIED] {name}: {sz:,} bytes | valid zstd magic")
readme_h = raw / "harvard_2026_prefixcache" / "README.md"
if readme_h.is_file():
    print("  README head:", readme_h.read_text(encoding="utf-8", errors="replace")[:400].replace("\n", " "))

print("\n=== 3. LMCache Agentic Traces (.parquet) ===")
parquet_dir = raw / "lmcache_agentic_traces"
shards = sorted(parquet_dir.glob("train-*.parquet"))
assert len(shards) == 5, f"Expected 5 shards, got {len(shards)}"
total_bytes = 0
for p in shards:
    sz = p.stat().st_size
    total_bytes += sz
    with p.open("rb") as f:
        head = f.read(4)
        f.seek(-4, 2)
        tail = f.read(4)
    assert head == b"PAR1" and tail == b"PAR1", f"{p.name} invalid parquet magic"
print(f"[VERIFIED] 5 parquet shards: {total_bytes:,} bytes total ({total_bytes / 1e9:.2f} GB)")

try:
    import pyarrow.parquet as pq
    total_rows = 0
    for p in shards:
        pf = pq.ParquetFile(p)
        total_rows += pf.metadata.num_rows
    pf0 = pq.ParquetFile(shards[0])
    print(f"  total_rows={total_rows:,} | schema={pf0.schema_arrow.names}")
    row0 = pf0.read_row_group(0).slice(0, 2).to_pylist()
    for idx, r in enumerate(row0):
        preview = {k: (str(v)[:120] + "..." if len(str(v)) > 120 else v) for k, v in r.items()}
        print(f"  sample[{idx}]: {preview}")
except ImportError:
    print("  (pyarrow 未安装，已完成 PAR1 文件头尾魔数校验；如需查看列名可 pip install pyarrow)")
PY
```

---

## 四、 完成验收与汇报模板

执行完成后，请确认：
- 全部 9 个文件均通过字节数与文件格式校验（无 LFS 指针、无截断）；
- 运行 `df -h /root/autodl-tmp` 确认数据盘仍有充足剩余空间；
- 按下表向用户汇报：

```markdown
### 数据拉取完成汇报
- **数据盘空间**：`/root/autodl-tmp` 已用 XX GB / 剩余 XX GB
- **软链状态**：`/root/MySglang/Heter-Bench/TaskData/m2 -> /root/autodl-tmp/TaskData/m2_traces`

| 数据集 | 本地/远程路径 | 文件数 | 总大小 | 记录数 / 校验状态 |
|---|---|---:|---:|---|
| Qwen-Bailian Coder | `.../raw/qwen_coder_blksz_16.jsonl` | 1 | 132.1 MB | `<行数>` / VERIFIED |
| Qwen-Bailian Thinking | `.../raw/qwen_thinking_blksz_16.jsonl` | 1 | 27.9 MB | `<行数>` / VERIFIED |
| Harvard Madsys 2026 | `.../raw/harvard_2026_prefixcache/` | 2 | ~308 MB | zstd 魔数 VERIFIED |
| LMCache Agentic Traces | `.../raw/lmcache_agentic_traces/` | 5 | ~2.37 GB | `<行数>` / PAR1 VERIFIED |

- **Schema 样本摘要**：贴出上述脚本输出的各数据集字段名与前 2 条样本预览。
```
