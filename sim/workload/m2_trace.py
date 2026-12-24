"""M2 紧凑 block-hash 生产 Trace 加载器（按需确定性展开为 Session/Turn）。"""

from __future__ import annotations

import json
import zlib
from array import array
from collections import defaultdict
from typing import Dict, List, Sequence

from sim.core.request import OUTPUT_SENTINEL_BASE
from sim.workload.trace import Session, Turn


def expand_hash_ids(
    hash_ids: Sequence[int],
    input_length: int,
    block_size: int,
) -> array:
    """将 block hash 序列确定性展开为长度严格等于 input_length 的 token 序列。

    每个 block i 展开为重复值 ``hash_ids[i] + 1``，保持 RadixCache 块级前缀完全等价，
    且保证所有 token ID 严格低于 ``OUTPUT_SENTINEL_BASE``（不与响应哨兵冲突）。
    """
    if input_length <= 0:
        return array("q")
    if block_size <= 0:
        raise ValueError(f"block_size 必须为正，got {block_size}")
    if not hash_ids:
        raise ValueError("hash_ids 不能为空")

    max_hid = max(hash_ids)
    if max_hid + 1 >= OUTPUT_SENTINEL_BASE:
        raise ValueError(
            f"hash_id+1 ({max_hid + 1}) 越界，必须小于 OUTPUT_SENTINEL_BASE ({OUTPUT_SENTINEL_BASE})"
        )

    out = array("q")
    remaining = int(input_length)
    for hid in hash_ids:
        if remaining <= 0:
            break
        seg = block_size if remaining >= block_size else remaining
        out.extend([int(hid) + 1] * seg)
        remaining -= seg

    if remaining > 0:
        # 若原始 trace 的 input_length 略大于 len(hash_ids) * block_size，用安全尾值补齐
        pad_val = min(int(hash_ids[-1]) + 1, OUTPUT_SENTINEL_BASE - 1)
        out.extend([pad_val] * remaining)

    return out


def load_m2_sessions(
    path: str,
    *,
    max_requests: int = -1,
    time_scale: float = 1.0,
    use_source_as_task: bool = True,
    session_downsample_k: int = 1,
    session_downsample_mod: int = 0,
) -> List[Session]:
    """从 M2 紧凑 JSONL 文件加载并按 session_id 聚合成 Session 列表。"""
    if session_downsample_k < 1:
        raise ValueError(f"session_downsample_k 必须 >= 1，got {session_downsample_k}")
    grouped: Dict[str, List[Turn]] = defaultdict(list)
    tasks: Dict[str, str] = {}

    with open(path, "r", encoding="utf-8") as fp:
        for idx, line in enumerate(fp):
            if max_requests > 0 and idx >= max_requests:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sid = str(row["session_id"])
            if session_downsample_k > 1:
                if (zlib.crc32(sid.encode("utf-8")) % session_downsample_k) != session_downsample_mod:
                    continue
            t = float(row["timestamp_s"]) * float(time_scale)
            prompt = expand_hash_ids(
                row["hash_ids"],
                int(row["input_length"]),
                int(row["block_size"]),
            )
            out_len = int(row.get("output_length", 0))
            if sid not in tasks:
                tasks[sid] = str(row.get("source", "")) if use_source_as_task else ""
            grouped[sid].append(
                Turn(
                    t=t,
                    prompt=prompt,
                    out=out_len,
                    tool_call=False,
                )
            )

    return [
        Session(session_id=sid, turns=tuple(turns), task_name=tasks[sid])
        for sid, turns in grouped.items()
    ]


__all__ = ["expand_hash_ids", "load_m2_sessions"]
