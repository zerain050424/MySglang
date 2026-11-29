#!/usr/bin/env python3
"""Harvard Madsys 2026 (.lcp.zst) 负载构成分析（struct/chat/agentic/trans 四轨）。

方法口径与 Qwen-Coder 分析一致：
- 会话键：trace 自带的 session_id（1..n_session，无需 parent_chat_id 还原）；
- 共享度按 session 去重：share_sessions(b) >= 2 → struct 成分；
- 私有块按所在 session 形态：单请求 session → trans；多请求 session 按
  中位轮间 gap（next.start - prev.complete）<10s → agentic，否则 → chat；
- P(reuse|f)：f = 块的历史到达次序（按 complete_time 事件序），与
  Frequence.md §2.2 同口径；reused = 该次访问之后还有下一次访问。
实现：lcp 二进制流式解析（zstandard），块 id 稠密 1..N，numpy 向量化，
窄 dtype（uint32/uint8/float32）控制 cgroup 内存。
"""
import json
import pathlib
import struct
import sys

import numpy as np
import zstandard

AGENTIC_GAP_S = 10.0
BLOCK_SIZE = 16
BUCKETS = [("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4-7", 4, 7),
           ("8-15", 8, 15), ("16-31", 16, 31), ("32+", 32, 10**18)]
REQ_FMT = struct.Struct("<5q3I4i")
ENTRY_DT = np.dtype([("bid", "<u8"), ("next", "<i8")])


def parse_lcp(path):
    dctx = zstandard.ZstdDecompressor()
    with open(path, "rb") as fh, dctx.stream_reader(fh) as r:
        header = r.read(8192)
        magic = struct.unpack_from("<Q", header, 0)[0]
        assert magic == 0x6C63700000000001, hex(magic)
        stat = struct.unpack_from("<11q", header, 16)
        (stat_ver, n_req, n_block, n_unique, n_session, n_user,
         max_blocks, t_first, t_last, blk_tokens, n_type) = stat
        type_names = []
        for i in range(n_type):
            raw = header[104 + 32 * i: 104 + 32 * (i + 1)]
            type_names.append(raw.split(b"\x00")[0].decode("utf-8", "replace"))

        meta = np.empty(n_req, dtype=np.dtype([
            ("start", "<i8"), ("complete", "<i8"), ("session", "<i4"),
            ("turn", "<i4"), ("n_blocks", "<i4"), ("type_id", "<i4"),
            ("input_len", "<i4"), ("output_len", "<i4")]))
        block_chunks = []
        for i in range(n_req):
            rec = r.read(REQ_FMT.size)
            (start, complete, _chat, _parent, _snext, session, _user,
             n_blocks, in_len, out_len, turn, type_id) = REQ_FMT.unpack(rec)
            meta[i] = (start, complete, session, turn, n_blocks, type_id, in_len, out_len)
            buf = r.read(16 * n_blocks)
            block_chunks.append(np.frombuffer(buf, dtype=ENTRY_DT)["bid"].copy())
            if (i + 1) % 100000 == 0:
                print(f"  parsed {i + 1}/{n_req} requests", flush=True)
        stat_dict = {
            "n_req": n_req, "n_block": n_block, "n_unique_block": n_unique,
            "n_session": n_session, "n_user": n_user,
            "block_size_tokens": blk_tokens, "type_names": type_names,
            "span_days": round((t_last - t_first) / 1e6 / 86400, 1),
        }
        return meta, block_chunks, stat_dict


def main():
    path, out_json = sys.argv[1], sys.argv[2]
    print(f"[parse] {path}", flush=True)
    meta, chunks, stat = parse_lcp(path)
    n_req = len(meta)
    n_session = stat["n_session"]
    n_unique = stat["n_unique_block"]
    print(f"[stat] {stat}", flush=True)

    bids = np.concatenate(chunks).astype(np.uint32)  # ids < 2^32
    del chunks
    n_events = len(bids)
    ev_time = np.repeat(meta["complete"], meta["n_blocks"])  # int64

    # ---- session morphology ----
    sess_count = np.bincount(meta["session"], minlength=n_session + 1)
    multi_mask = sess_count >= 2
    order = np.lexsort((meta["complete"], meta["session"]))
    s_sorted = meta["session"][order]
    start_sorted = meta["start"][order]
    comp_sorted = meta["complete"][order]
    same = s_sorted[1:] == s_sorted[:-1]
    gaps = (start_sorted[1:] - comp_sorted[:-1])[same] / 1e6
    gap_sess = s_sorted[1:][same]
    gap_lists = {}
    for sid, g in zip(gap_sess.tolist(), gaps.tolist()):
        gap_lists.setdefault(sid, []).append(g)
    med_gap = {sid: float(np.median(gl)) for sid, gl in gap_lists.items()}
    del order, s_sorted, start_sorted, comp_sorted, same, gaps, gap_sess

    # ---- block sharing (session-dedup) ----
    print("[share] unique pairs ...", flush=True)
    ev_sess = np.repeat(meta["session"], meta["n_blocks"]).astype(np.int64)
    key = bids.astype(np.int64) * (n_session + 1) + ev_sess
    del ev_sess
    ukey = np.unique(key)
    del key
    pair_block = ukey // (n_session + 1)
    pair_sess = (ukey % (n_session + 1)).astype(np.int32)
    nshare = np.bincount(pair_block, minlength=n_unique + 1).astype(np.int32)
    del pair_block
    ublock = (ukey // (n_session + 1)).astype(np.int32)
    sess_of_private = np.zeros(n_unique + 1, dtype=np.int32)
    only1 = nshare[ublock] == 1
    sess_of_private[ublock[only1]] = pair_sess[only1]
    del ukey, ublock, pair_sess

    # block_track: 0=struct, 1=trans, 2=chat, 3=agentic (uint8)
    chain_cls = np.ones(n_session + 1, dtype=np.uint8)  # default trans
    for sid in range(1, n_session + 1):
        if multi_mask[sid]:
            chain_cls[sid] = 3 if med_gap.get(sid, 1e9) < AGENTIC_GAP_S else 2
    block_track = np.where(nshare >= 2, np.uint8(0), chain_cls[sess_of_private]).astype(np.uint8)
    track_names = ["struct", "trans", "chat", "agentic"]
    ev_track = block_track[bids]  # uint8

    # ---- historical freq + reuse ----
    print("[freq] stable argsort ...", flush=True)
    total_cnt = np.bincount(bids, minlength=n_unique + 1).astype(np.int32)
    srt = np.argsort(bids, kind="stable")
    sb = bids[srt]
    boundaries = np.nonzero(np.diff(sb))[0] + 1
    grp_start = np.r_[0, boundaries]
    counts = np.diff(np.r_[grp_start, n_events])
    cum = np.arange(n_events, dtype=np.uint32)
    f_sorted = cum - np.repeat(grp_start, counts).astype(np.uint32) + 1
    f_all = np.empty(n_events, dtype=np.uint32)
    f_all[srt] = f_sorted
    del cum, f_sorted, grp_start, counts, boundaries
    reused_all = f_all < total_cnt[bids]
    st = ev_time[srt]
    del ev_time
    same_blk = np.r_[sb[1:] == sb[:-1], False]
    dt_sorted = np.full(n_events, np.nan, dtype=np.float32)
    dt_sorted[same_blk] = ((st[1:][same_blk[:-1]] - st[:-1][same_blk[:-1]]) / 1e6).astype(np.float32)
    dt_all = np.empty(n_events, dtype=np.float32)
    dt_all[srt] = dt_sorted
    del srt, sb, st, same_blk, dt_sorted, bids

    # ---- aggregate ----
    print("[aggregate]", flush=True)
    result = {
        "dataset": path, "block_size": stat["block_size_tokens"],
        "agentic_gap_threshold_s": AGENTIC_GAP_S, "stat": stat,
        "events": int(n_events),
        "sessions": {
            "total": int(n_session),
            "single_turn": int((sess_count[1:] == 1).sum()),
            "multi_turn": int(multi_mask[1:].sum()),
            "class": {
                "trans": int(((sess_count[1:] == 1)).sum()),
                "chat": int((chain_cls[1:] == 2).sum()),
                "agentic": int((chain_cls[1:] == 3).sum()),
            },
        },
        "gap_bands": {
            "<10s": int(sum(1 for v in med_gap.values() if v < 10)),
            "10-60s": int(sum(1 for v in med_gap.values() if 10 <= v < 60)),
            ">=60s": int(sum(1 for v in med_gap.values() if v >= 60)),
        },
        "tracks": {}, "reuse_by_freq": {},
    }
    for ti, tname in enumerate(track_names):
        m = ev_track == ti
        result["tracks"][tname] = {
            "block_events": int(m.sum()),
            "events_pct": round(100.0 * m.sum() / n_events, 1),
            "tokens_est": int(m.sum()) * BLOCK_SIZE,
            "unique_blocks": int((block_track[1:] == ti).sum()),
        }
        tbl = {}
        for bname, lo, hi in BUCKETS:
            mm = m & (f_all >= lo) & (f_all <= hi)
            tot = int(mm.sum())
            if tot == 0:
                tbl[bname] = {"events": 0, "reuse_pct": None, "dt_p50_s": None}
                continue
            rp = round(100.0 * float(reused_all[mm].mean()), 1)
            dts = dt_all[mm]
            dts = dts[~np.isnan(dts)]
            tbl[bname] = {
                "events": tot, "reuse_pct": rp,
                "dt_p50_s": round(float(np.median(dts)), 1) if len(dts) else None,
            }
        result["reuse_by_freq"][tname] = tbl

    pathlib.Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out_json).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print("[done]", flush=True)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
