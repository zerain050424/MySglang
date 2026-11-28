#!/usr/bin/env python3
"""Analyze FrequenceExp per-request records and generate a Markdown report."""
from __future__ import annotations

import argparse
import json
import pathlib
import re
from typing import Dict, List, Optional

HERE = pathlib.Path(__file__).resolve().parent
STRUCT_RE = re.compile(r"^struct-v(\d+)-")
ARM_ORDER = ["opt", "lru", "fifo", "lfu", "slru", "s3_fifo", "heter_cache", "tlru"]
FREQ_ARMS = ("lfu", "slru", "s3_fifo")


def _bucket_of(task_name: str) -> str:
    low = task_name.lower()
    if "struct" in low:
        return "struct"
    if "chat" in low or "sharegpt" in low:
        return "chat"
    if "agentic" in low or "alfred" in low:
        return "agentic"
    if "apps" in low or "code" in low:
        return "trans"
    return task_name or "unknown"


def _pct(xs: List[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(round(p / 100.0 * (len(s) - 1)))))]


def _ttft_ms(row: dict, rate: float) -> Optional[float]:
    dispatch, arrival = row.get("dispatch_t"), row.get("arrival_t")
    if dispatch is None or arrival is None:
        return None
    plen = int(row.get("prompt_len", 0) or 0)
    hit = int(row.get("hit", 0) or 0)
    return (max(0.0, float(dispatch) - float(arrival)) + max(0, plen - hit) / rate) * 1000.0


def _ordered_arms(arms: List[str]) -> List[str]:
    rank = {a: i for i, a in enumerate(ARM_ORDER)}
    return sorted(arms, key=lambda a: (rank.get(a, 999), a))


def analyze_arm(records_path: pathlib.Path, hot_k: int, rate: float) -> dict:
    overall = {"requests": 0, "prompt_tokens": 0, "hit_tokens": 0, "ttfts": []}
    buckets: Dict[str, dict] = {}
    tiers = {
        "hot_top20": {"requests": 0, "prompt_tokens": 0, "hit_tokens": 0, "ttfts": []},
        "cold_bot80": {"requests": 0, "prompt_tokens": 0, "hit_tokens": 0, "ttfts": []},
    }

    with records_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("skipped"):
                continue
            plen = int(row.get("prompt_len", 0) or 0)
            hit = int(row.get("hit", 0) or 0)
            ttft = _ttft_ms(row, rate)
            bname = _bucket_of(str(row.get("task_name") or ""))

            overall["requests"] += 1
            overall["prompt_tokens"] += plen
            overall["hit_tokens"] += hit
            if ttft is not None:
                overall["ttfts"].append(ttft)

            b = buckets.setdefault(bname, {
                "requests": 0, "prompt_tokens": 0, "hit_tokens": 0,
                "ttfts": [], "mt_turns": 0, "mt_whole_loss": 0,
            })
            b["requests"] += 1
            b["prompt_tokens"] += plen
            b["hit_tokens"] += hit
            if ttft is not None:
                b["ttfts"].append(ttft)
            if bname in ("chat", "agentic") and int(row.get("turn", -1)) > 0:
                b["mt_turns"] += 1
                if hit == 0:
                    b["mt_whole_loss"] += 1

            m = STRUCT_RE.match(str(row.get("session_id") or ""))
            if m:
                variant = int(m.group(1))
                tkey = "hot_top20" if variant < hot_k else "cold_bot80"
                t = tiers[tkey]
                t["requests"] += 1
                t["prompt_tokens"] += plen
                t["hit_tokens"] += hit
                if ttft is not None:
                    t["ttfts"].append(ttft)

    def _finish(stat: dict) -> dict:
        ptok = max(1, stat["prompt_tokens"])
        out = {
            "requests": stat["requests"],
            "prompt_tokens": stat["prompt_tokens"],
            "hit_rate_pct": round(stat["hit_tokens"] / ptok * 100.0, 2),
            "ttft_p50_ms": round(_pct(stat["ttfts"], 50), 1),
            "ttft_p90_ms": round(_pct(stat["ttfts"], 90), 1),
            "ttft_p99_ms": round(_pct(stat["ttfts"], 99), 1),
        }
        if stat.get("mt_turns", 0) > 0:
            out["whole_loss_pct"] = round(stat["mt_whole_loss"] / stat["mt_turns"] * 100.0, 2)
        return out

    return {
        "overall": _finish(overall),
        "buckets": {k: _finish(v) for k, v in buckets.items()},
        "struct_tiers": {k: _finish(v) for k, v in tiers.items()},
    }


def evaluate_gates(scen: str, manifest: dict, arm_data: Dict[str, dict]) -> dict:
    variants = manifest.get("variants")
    unique_hdrs = manifest.get("unique_prefix_headers")
    gate1 = (variants is not None and unique_hdrs == variants)

    opt_hit = arm_data.get("opt", {}).get("overall", {}).get("hit_rate_pct")
    lru_hit = arm_data.get("lru", {}).get("overall", {}).get("hit_rate_pct")
    if opt_hit is not None and lru_hit is not None:
        headroom = round(opt_hit - lru_hit, 2)
        gate2 = headroom >= 10.0
    else:
        headroom = None
        gate2 = None

    alpha = float(manifest.get("zipf_alpha", 1.0)) if manifest else 1.0
    best_freq_gain = None
    best_freq_arm = None
    gate3 = None
    if lru_hit is not None and (scen in ("A1", "A2") or (scen.startswith("sweep_") and alpha > 0.0)):
        lru_hot = arm_data.get("lru", {}).get("struct_tiers", {}).get("hot_top20", {}).get("hit_rate_pct")
        for fa in FREQ_ARMS:
            if fa not in arm_data:
                continue
            f_hit = arm_data[fa]["overall"]["hit_rate_pct"]
            gain = round(f_hit - lru_hit, 2)
            if best_freq_gain is None or gain > best_freq_gain:
                best_freq_gain = gain
                best_freq_arm = fa
            f_hot = arm_data[fa]["struct_tiers"]["hot_top20"]["hit_rate_pct"]
            if gain >= 5.0 and lru_hot is not None and f_hot > lru_hot:
                gate3 = True
        if gate3 is None and best_freq_gain is not None:
            gate3 = False

    return {
        "gate1_no_folding": gate1,
        "gate2_headroom_pp": headroom,
        "gate2_pass": gate2,
        "gate3_best_freq_arm": best_freq_arm,
        "gate3_gain_pp": best_freq_gain,
        "gate3_pass": gate3,
    }


def render_markdown(results: Dict[str, dict], manifests: Dict[str, dict], gates: Dict[str, dict]) -> str:
    lines: List[str] = ["# FrequenceExp 实验分析报告\n"]

    # 1. Overall & Hot/Cold per scenario
    lines.append("## 一、 各场景总体指标与 `struct` 热度分层\n")
    for scen, arms in results.items():
        m = manifests.get(scen, {})
        lines.append(
            f"### {scen} (`K={m.get('variants', '?')}`, `alpha={m.get('zipf_alpha', '?')}`, "
            f"`requests={m.get('requests', '?')}`)\n"
        )
        lines.append(
            "| 策略 | 总命中率 | TTFT P50 (ms) | TTFT P90 (ms) | TTFT P99 (ms) | "
            "`struct` Top-20% 热模板 | `struct` Bottom-80% 冷模板 |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for arm in _ordered_arms(list(arms.keys())):
            ov = arms[arm]["overall"]
            hot = arms[arm]["struct_tiers"]["hot_top20"]
            cold = arms[arm]["struct_tiers"]["cold_bot80"]
            lines.append(
                f"| `{arm}` | {ov['hit_rate_pct']:.2f}% | {ov['ttft_p50_ms']:.1f} | "
                f"{ov['ttft_p90_ms']:.1f} | {ov['ttft_p99_ms']:.1f} | "
                f"{hot['hit_rate_pct']:.2f}% ({hot['ttft_p90_ms']:.1f}ms) | "
                f"{cold['hit_rate_pct']:.2f}% ({cold['ttft_p90_ms']:.1f}ms) |"
            )
        lines.append("")

        # Bucket breakdown if >1 bucket
        all_buckets = sorted({b for a in arms.values() for b in a["buckets"]})
        if len(all_buckets) > 1:
            lines.append(f"#### {scen} 分桶明细（Hit% / TTFT P90 ms）\n")
            header = "| 策略 | " + " | ".join(f"`{b}`" for b in all_buckets) + " |"
            sep = "|---|" + "|".join("---" for _ in all_buckets) + "|"
            lines.extend([header, sep])
            for arm in _ordered_arms(list(arms.keys())):
                cells = []
                for b in all_buckets:
                    bd = arms[arm]["buckets"].get(b)
                    if bd is None:
                        cells.append("—")
                    elif "whole_loss_pct" in bd:
                        cells.append(f"{bd['hit_rate_pct']:.2f}% / {bd['ttft_p90_ms']:.1f}ms (loss {bd['whole_loss_pct']:.1f}%)")
                    else:
                        cells.append(f"{bd['hit_rate_pct']:.2f}% / {bd['ttft_p90_ms']:.1f}ms")
                lines.append(f"| `{arm}` | " + " | ".join(cells) + " |")
            lines.append("")

    # 2. Alpha sweep summary
    sweeps = [s for s in results if s.startswith("sweep_")]
    if sweeps:
        lines.append("## 二、 Zipf 偏斜度 $\\alpha$ 灵敏度扫描\n")
        lines.append("| 场景 | `alpha` | `opt` | `lru` | `lfu` | `slru` | `s3_fifo` | `heter_cache` | 最优频率增益 (`- lru`) |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for s in sorted(sweeps):
            arms = results[s]
            alpha = manifests.get(s, {}).get("zipf_alpha", "?")
            lru_h = arms.get("lru", {}).get("overall", {}).get("hit_rate_pct")
            best_f = max(
                (arms[a]["overall"]["hit_rate_pct"] for a in FREQ_ARMS if a in arms),
                default=None,
            )
            gain_s = f"{best_f - lru_h:+.2f}pp" if (best_f is not None and lru_h is not None) else "—"
            def _fmt(a: str) -> str:
                return f"{arms[a]['overall']['hit_rate_pct']:.2f}%" if a in arms else "—"
            lines.append(
                f"| `{s}` | {alpha} | {_fmt('opt')} | {_fmt('lru')} | {_fmt('lfu')} | "
                f"{_fmt('slru')} | {_fmt('s3_fifo')} | {_fmt('heter_cache')} | {gain_s} |"
            )
        lines.append("")

    # 3. Gates
    lines.append("## 三、 实验有效性自检（Gate）\n")
    lines.append("| 场景 | Gate 1: 无前缀折叠 | Gate 2: `OPT - LRU >= 10pp` | Gate 3: 频率策略在 A 组领先 `LRU >= 5pp` |")
    lines.append("|---|---|---|---|")
    for scen, g in gates.items():
        g1 = "PASS" if g["gate1_no_folding"] else "FAIL"
        g2 = "N/A" if g["gate2_pass"] is None else (f"PASS ({g['gate2_headroom_pp']:+.2f}pp)" if g["gate2_pass"] else f"FAIL ({g['gate2_headroom_pp']:+.2f}pp)")
        g3 = "N/A" if g["gate3_pass"] is None else (f"PASS ({g['gate3_best_freq_arm']}: {g['gate3_gain_pp']:+.2f}pp)" if g["gate3_pass"] else f"FAIL ({g['gate3_best_freq_arm']}: {g['gate3_gain_pp']:+.2f}pp)")
        lines.append(f"| `{scen}` | {g1} | {g2} | {g3} |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description="Analyze FrequenceExp records")
    p.add_argument("--records-dir", default=str(HERE / "result" / "records"))
    p.add_argument("--data-dir", default=str(HERE / "data"))
    p.add_argument("--rate", type=float, default=8319.6)
    p.add_argument("--out-md", default=str(HERE / "result" / "report.md"))
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    rec_root = pathlib.Path(args.records_dir)
    data_root = pathlib.Path(args.data_dir)
    if not rec_root.is_dir():
        raise SystemExit(f"Records directory not found: {rec_root}")

    results: Dict[str, dict] = {}
    manifests: Dict[str, dict] = {}
    gates: Dict[str, dict] = {}

    for scen_dir in sorted(d for d in rec_root.iterdir() if d.is_dir()):
        scen = scen_dir.name
        mpath = data_root / scen / "manifest.json"
        manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file() else {}
        manifests[scen] = manifest
        variants = int(manifest.get("variants") or 150)
        hot_k = max(1, int(round(0.2 * variants)))

        arm_data: Dict[str, dict] = {}
        for rfile in sorted(scen_dir.glob("*.records.jsonl")):
            arm = rfile.name[: -len(".records.jsonl")]
            arm_data[arm] = analyze_arm(rfile, hot_k=hot_k, rate=args.rate)
        if arm_data:
            results[scen] = arm_data
            gates[scen] = evaluate_gates(scen, manifest, arm_data)

    md = render_markdown(results, manifests, gates)
    out_md = pathlib.Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    print(f"Saved report -> {out_md}")

    if args.out_json:
        out_json = pathlib.Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps({"results": results, "gates": gates}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
