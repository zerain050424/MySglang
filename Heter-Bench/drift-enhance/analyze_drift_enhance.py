#!/usr/bin/env python3
"""Analyze drift-enhance records across Frequency (P1), Tail Latency (P2), and Recency/Drift (P3)."""
from __future__ import annotations

import argparse
import json
import pathlib
import re
from typing import Dict, List, Optional

HERE = pathlib.Path(__file__).resolve().parent
STRUCT_RE = re.compile(r"^struct-v(\d+)-")
ARM_ORDER = ["opt", "lru", "fifo", "lfu", "slru", "s3_fifo", "tlru", "heter_cache", "heter_rgate"]
FREQ_ARMS = ("lfu", "slru", "s3_fifo")
BG_DIR_RE = re.compile(r"^bg_([0-9.]+)_s(\d+)$")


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


def _bg_to_plan_name(bg_str: str) -> str:
    val = float(bg_str)
    if abs(val - 0.5) < 1e-6:
        return "bg_05.json"
    if abs(val - 1.0) < 1e-6:
        return "bg_10.json"
    if abs(val - 2.0) < 1e-6:
        return "bg_20.json"
    return f"bg_{int(round(val * 10)):02d}.json"


def _stat_finish(st: dict) -> dict:
    pt = max(1, st["prompt_tokens"])
    out = {
        "requests": st["requests"],
        "prompt_tokens": st["prompt_tokens"],
        "hit_rate_pct": round(st["hit_tokens"] / pt * 100.0, 2),
        "ttft_p50_ms": round(_pct(st["ttfts"], 50), 1),
        "ttft_p90_ms": round(_pct(st["ttfts"], 90), 1),
        "ttft_p99_ms": round(_pct(st["ttfts"], 99), 1),
    }
    if st.get("mt_turns", 0) > 0:
        out["whole_loss_pct"] = round(st["mt_whole_loss"] / st["mt_turns"] * 100.0, 2)
    if st.get("requests", 0) > 0:
        out["catastrophic_pct"] = round(st.get("catastrophic", 0) / st["requests"] * 100.0, 2)
    return out


def analyze_arm(records_path: pathlib.Path, plan: dict, hot_k: int, rate: float) -> dict:
    slices = plan.get("slices") or []

    def _new_stat() -> dict:
        return {
            "requests": 0, "prompt_tokens": 0, "hit_tokens": 0,
            "ttfts": [], "mt_turns": 0, "mt_whole_loss": 0, "catastrophic": 0,
        }

    overall = _new_stat()
    phases: Dict[str, dict] = {s["name"]: _new_stat() for s in slices}
    p1_struct = {"all": _new_stat(), "hot_top20": _new_stat(), "cold_bot80": _new_stat()}
    p2_classes: Dict[str, dict] = {}
    p3_agentic = _new_stat()
    recovery = {"p1_to_p2": [], "p2_to_p3": []}

    p2_win = next((s for s in slices if s["name"] == "p2"), None)
    p3_win = next((s for s in slices if s["name"] == "p3"), None)
    p1_to_p2_bins = [[0, 0] for _ in range(5)]
    p2_to_p3_bins = [[0, 0] for _ in range(5)]

    def _add(st: dict, plen: int, hit: int, ttft: Optional[float], is_mt_cont: bool = False) -> None:
        st["requests"] += 1
        st["prompt_tokens"] += plen
        st["hit_tokens"] += hit
        if ttft is not None:
            st["ttfts"].append(ttft)
        if plen - hit >= 4096:
            st["catastrophic"] += 1
        if is_mt_cont:
            st["mt_turns"] += 1
            if hit == 0:
                st["mt_whole_loss"] += 1

    with records_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("skipped"):
                continue
            t = float(row.get("t", 0.0))
            plen = int(row.get("prompt_len", 0) or 0)
            hit = int(row.get("hit", 0) or 0)
            ttft = _ttft_ms(row, rate)
            cls = str(row.get("task_name") or "").split("@")[0]
            is_mt_cont = cls in ("chat", "warm_chat", "agentic") and int(row.get("turn", -1)) > 0

            _add(overall, plen, hit, ttft, is_mt_cont)

            ph_name = None
            for s in slices:
                if s["start_s"] <= t < s["end_s"]:
                    ph_name = s["name"]
                    break
            if ph_name and ph_name in phases:
                _add(phases[ph_name], plen, hit, ttft, is_mt_cont)

            if ph_name == "p1" and cls == "struct":
                _add(p1_struct["all"], plen, hit, ttft)
                m = STRUCT_RE.match(str(row.get("session_id") or ""))
                if m:
                    tkey = "hot_top20" if int(m.group(1)) < hot_k else "cold_bot80"
                    _add(p1_struct[tkey], plen, hit, ttft)

            if ph_name == "p2":
                c_st = p2_classes.setdefault(cls, _new_stat())
                _add(c_st, plen, hit, ttft, is_mt_cont)

            if ph_name == "p3" and cls == "agentic":
                _add(p3_agentic, plen, hit, ttft, is_mt_cont)

            if p2_win and p2_win["start_s"] <= t < p2_win["start_s"] + 300.0:
                b = min(4, int((t - p2_win["start_s"]) // 60.0))
                p1_to_p2_bins[b][0] += hit
                p1_to_p2_bins[b][1] += plen
            if p3_win and p3_win["start_s"] <= t < p3_win["start_s"] + 300.0:
                b = min(4, int((t - p3_win["start_s"]) // 60.0))
                p2_to_p3_bins[b][0] += hit
                p2_to_p3_bins[b][1] += plen

    recovery["p1_to_p2"] = [round(h / max(1, p) * 100.0, 1) if p else None for h, p in p1_to_p2_bins]
    recovery["p2_to_p3"] = [round(h / max(1, p) * 100.0, 1) if p else None for h, p in p2_to_p3_bins]

    return {
        "overall": _stat_finish(overall),
        "phases": {k: _stat_finish(v) for k, v in phases.items() if v["requests"] > 0},
        "p1_struct": {k: _stat_finish(v) for k, v in p1_struct.items()},
        "p2_classes": {k: _stat_finish(v) for k, v in p2_classes.items()},
        "p3_agentic": _stat_finish(p3_agentic),
        "recovery_60s": recovery,
    }


def evaluate_gates(arm_data: Dict[str, dict], manifest: dict, reverse_entry: dict) -> dict:
    variants = manifest.get("variants")
    unique_hdrs = manifest.get("unique_prefix_headers")
    no_fold = (variants is not None and unique_hdrs == variants)

    # Gate 1: P1 Frequency
    p1_opt = arm_data.get("opt", {}).get("phases", {}).get("p1", {}).get("hit_rate_pct")
    p1_lru = arm_data.get("lru", {}).get("phases", {}).get("p1", {}).get("hit_rate_pct")
    best_freq = max(
        (arm_data[a]["phases"]["p1"]["hit_rate_pct"] for a in FREQ_ARMS if a in arm_data and "p1" in arm_data[a]["phases"]),
        default=None,
    )
    g1_headroom = round(p1_opt - p1_lru, 2) if (p1_opt is not None and p1_lru is not None) else None
    g1_freq_gain = round(best_freq - p1_lru, 2) if (best_freq is not None and p1_lru is not None) else None
    g1_pass = (no_fold and g1_headroom is not None and g1_headroom >= 10.0 and g1_freq_gain is not None and g1_freq_gain >= 5.0)

    # Gate 2: P2 Tail Latency
    p2_lru_p90 = arm_data.get("lru", {}).get("phases", {}).get("p2", {}).get("ttft_p90_ms")
    p2_opt_p90 = arm_data.get("opt", {}).get("phases", {}).get("p2", {}).get("ttft_p90_ms")
    p2_trans_p90 = arm_data.get("lru", {}).get("p2_classes", {}).get("trans", {}).get("ttft_p90_ms")
    ratio = round(p2_lru_p90 / max(0.1, p2_opt_p90), 2) if (p2_lru_p90 is not None and p2_opt_p90 is not None) else None
    g2_pass = (ratio is not None and ratio >= 2.5 and (p2_trans_p90 is None or p2_trans_p90 <= 300.0))

    # Gate 3: P1->P2 Drift Hazard
    p2_lru_hit = arm_data.get("lru", {}).get("phases", {}).get("p2", {}).get("hit_rate_pct")
    worst_freq_p2 = min(
        (arm_data[a]["phases"]["p2"]["hit_rate_pct"] for a in ("lfu", "slru") if a in arm_data and "p2" in arm_data[a]["phases"]),
        default=None,
    )
    g3_drop = round(worst_freq_p2 - p2_lru_hit, 2) if (worst_freq_p2 is not None and p2_lru_hit is not None) else None
    g3_pass = (g3_drop is not None and g3_drop < 0.0)

    # Gate 4: Reverse Symmetry
    g4_diff = None
    g4_pass = None
    if reverse_entry:
        diffs = []
        for a in ("lru", "heter_cache"):
            if a in reverse_entry and a in arm_data:
                fwd = arm_data[a]["overall"]["hit_rate_pct"]
                rev = round(reverse_entry[a]["hit_rate"] * 100.0, 2)
                diffs.append(abs(fwd - rev))
        if diffs:
            g4_diff = round(max(diffs), 2)
            g4_pass = g4_diff <= 1.0

    return {
        "gate1_pass": g1_pass, "g1_headroom": g1_headroom, "g1_freq_gain": g1_freq_gain,
        "gate2_pass": g2_pass, "g2_ratio": ratio, "g2_trans_p90": p2_trans_p90,
        "gate3_pass": g3_pass, "g3_drop": g3_drop,
        "gate4_pass": g4_pass, "g4_diff": g4_diff,
    }


def render_markdown(all_runs: Dict[str, dict], manifests: Dict[str, dict], gates: Dict[str, dict]) -> str:
    lines: List[str] = ["# Drift-Enhance 三轴加强漂移实验报告\n"]
    for run_name, arms in sorted(all_runs.items()):
        lines.append(f"## 场景 `{run_name}`\n")
        # 1. Overall & Phases
        lines.append("### 1. 全程与分相位命中率 / TTFT P90\n")
        lines.append("| 策略 | 全程 Hit% / P90 / P99 | P1 (`struct`) | P2 (`chat+warm`) | P3 (`agentic`) |")
        lines.append("|---|---|---|---|---|")
        for arm in _ordered_arms(list(arms.keys())):
            ov = arms[arm]["overall"]
            ph = arms[arm]["phases"]
            def _ph(p: str) -> str:
                if p not in ph:
                    return "—"
                return f"{ph[p]['hit_rate_pct']:.2f}% / {ph[p]['ttft_p90_ms']:.1f}ms"
            lines.append(
                f"| `{arm}` | {ov['hit_rate_pct']:.2f}% / {ov['ttft_p90_ms']:.1f}ms / {ov['ttft_p99_ms']:.1f}ms "
                f"| {_ph('p1')} | {_ph('p2')} | {_ph('p3')} |"
            )
        lines.append("")

        # 2. Axis 1: P1 Frequency
        lines.append("### 2. 频率轴（P1 `struct` Top-20% 热模板 vs Bottom-80% 冷模板）\n")
        lines.append("| 策略 | P1 `struct` 总体 | Top-20% 热模板 | Bottom-80% 冷模板 |")
        lines.append("|---|---|---|---|")
        for arm in _ordered_arms(list(arms.keys())):
            st = arms[arm]["p1_struct"]
            lines.append(
                f"| `{arm}` | {st['all']['hit_rate_pct']:.2f}% ({st['all']['ttft_p90_ms']:.1f}ms) | "
                f"{st['hot_top20']['hit_rate_pct']:.2f}% ({st['hot_top20']['ttft_p90_ms']:.1f}ms) | "
                f"{st['cold_bot80']['hit_rate_pct']:.2f}% ({st['cold_bot80']['ttft_p90_ms']:.1f}ms) |"
            )
        lines.append("")

        # 3. Axis 2: P2 Tail Latency
        lines.append("### 3. 尾延迟轴（P2 长链整链丢失与灾难重算占比）\n")
        lines.append("| 策略 | P2 灾难重算占比 (`>=4096 tok`) | `warm_chat` Hit% / P90 / 整链丢失 | `chat` Hit% / P90 / 整链丢失 | `trans` P90 (拥塞自检) |")
        lines.append("|---|---|---|---|---|")
        for arm in _ordered_arms(list(arms.keys())):
            p2 = arms[arm]["phases"].get("p2", {})
            c_map = arms[arm]["p2_classes"]
            def _c(k: str) -> str:
                if k not in c_map:
                    return "—"
                d = c_map[k]
                loss = f"{d['whole_loss_pct']:.1f}%" if "whole_loss_pct" in d else "—"
                return f"{d['hit_rate_pct']:.2f}% / {d['ttft_p90_ms']:.1f}ms / {loss}"
            tr_p90 = f"{c_map['trans']['ttft_p90_ms']:.1f}ms" if "trans" in c_map else "—"
            lines.append(
                f"| `{arm}` | {p2.get('catastrophic_pct', 0.0):.2f}% | {_c('warm_chat')} | {_c('chat')} | {tr_p90} |"
            )
        lines.append("")

        # 4. Axis 3: Recovery
        lines.append("### 4. 近期性与漂移恢复轴（边界后 0–300s 每 60s 命中率 %）\n")
        lines.append("| 策略 | P3 `agentic` Hit% / P90 | `P1 -> P2` 60s 分箱 (%) | `P2 -> P3` 60s 分箱 (%) |")
        lines.append("|---|---|---|---|")
        for arm in _ordered_arms(list(arms.keys())):
            p3a = arms[arm]["p3_agentic"]
            rec = arms[arm]["recovery_60s"]
            b12 = " / ".join(f"{x:.1f}" if x is not None else "—" for x in rec["p1_to_p2"])
            b23 = " / ".join(f"{x:.1f}" if x is not None else "—" for x in rec["p2_to_p3"])
            lines.append(f"| `{arm}` | {p3a['hit_rate_pct']:.2f}% / {p3a['ttft_p90_ms']:.1f}ms | {b12} | {b23} |")
        lines.append("")

        # 5. Gates
        g = gates[run_name]
        lines.append("### 5. 实验有效性自检（Gate）\n")
        lines.append(
            f"- **Gate 1 (P1 频率)**: {'PASS' if g['gate1_pass'] else 'FAIL'} "
            f"(OPT-LRU={g['g1_headroom']}pp, Freq-LRU={g['g1_freq_gain']}pp)\n"
            f"- **Gate 2 (P2 尾延迟)**: {'PASS' if g['gate2_pass'] else 'FAIL'} "
            f"(LRU/OPT P90={g['g2_ratio']}x, trans P90={g['g2_trans_p90']}ms)\n"
            f"- **Gate 3 (P1->P2 僵尸危害)**: {'PASS' if g['gate3_pass'] else 'FAIL'} "
            f"(min(LFU,SLRU)-LRU={g['g3_drop']}pp)\n"
            f"- **Gate 4 (逆序对称性)**: {'N/A' if g['gate4_pass'] is None else ('PASS' if g['gate4_pass'] else 'FAIL')} "
            f"(max diff={g['g4_diff']}pp)\n"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze drift-enhance records")
    ap.add_argument("--records-dir", default=str(HERE / "result" / "records"))
    ap.add_argument("--data-dir", default=str(HERE / "data"))
    ap.add_argument("--summary-dir", default=str(HERE / "result"))
    ap.add_argument("--rate", type=float, default=8319.6)
    ap.add_argument("--out-md", default=str(HERE / "result" / "report.md"))
    args = ap.parse_args()

    rec_root = pathlib.Path(args.records_dir)
    data_root = pathlib.Path(args.data_dir)
    sum_root = pathlib.Path(args.summary_dir)
    if not rec_root.is_dir():
        raise SystemExit(f"Records directory not found: {rec_root}")

    mpath = data_root / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file() else {}
    hot_k = max(1, int(round(0.2 * int(manifest.get("variants") or 150))))

    all_runs: Dict[str, dict] = {}
    manifests: Dict[str, dict] = {}
    gates: Dict[str, dict] = {}

    for rdir in sorted(d for d in rec_root.iterdir() if d.is_dir()):
        m = BG_DIR_RE.match(rdir.name)
        if not m:
            continue
        bg_str, seed_str = m.group(1), m.group(2)
        plan_path = data_root / _bg_to_plan_name(bg_str)
        plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file() else {}

        all_s_path = sum_root / f"all_s{seed_str}.json"
        rev_entry = {}
        if all_s_path.is_file():
            all_s = json.loads(all_s_path.read_text(encoding="utf-8"))
            rev_entry = all_s.get(f"bg_{bg_str}x_s{seed_str}", {}).get("reverse", {})

        arm_data = {}
        for rfile in sorted(rdir.glob("*.records.jsonl")):
            arm = rfile.name[: -len(".records.jsonl")]
            arm_data[arm] = analyze_arm(rfile, plan, hot_k=hot_k, rate=args.rate)
        if arm_data:
            all_runs[rdir.name] = arm_data
            manifests[rdir.name] = manifest
            gates[rdir.name] = evaluate_gates(arm_data, manifest, rev_entry)

    out_md = pathlib.Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(all_runs, manifests, gates), encoding="utf-8")
    print(f"Saved report -> {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
