#!/usr/bin/env python3
"""Plot Heter-Mix (heter_omni_mix, affinity) pooled evaluation figures.

Emits per-model 2x2 figure `fig_eval_omni_{14b,32b}.{pdf,png}`:
  (a) Token Hit Ratio (%) with +/-std error bars when multi-shard
  (b) P90 TTFT (truthful auto-unit: ms when max < 2000 ms, else s)
  (c) Multi-Threshold SLO Goodput Curve (200 ms - 5 s) incl. Belady OPT
  (d) Hit Ratio by Turn Depth (T1, 2-3, 4-7, 8-15, 16+)
plus a clean Compute-Savings Ratio (CSR%) comparison figure `fig_eval_omni_csr.{pdf,png}`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List, Optional, Tuple

_HERE = pathlib.Path(__file__).resolve()
_M2_DIR = _HERE.parent
_BENCH_DIR = _M2_DIR.parent
if str(_M2_DIR) not in sys.path:
    sys.path.insert(0, str(_M2_DIR))

from plot_style import (  # noqa: E402
    ARM_STYLES,
    TACO_TEXTWIDTH_IN,
    add_shared_legend,
    apply_taco_style,
    bar_kwargs,
    line_kwargs,
    save_taco_fig,
    style_ax,
)

OMNI_ARMS: Tuple[str, ...] = ("lru", "fifo", "tlru", "slru", "lfu", "heter_cache", "opt")
TURN_BUCKETS: Tuple[str, ...] = ("1", "2-3", "4-7", "8-15", "16+")
SLO_MS: Tuple[int, ...] = (200, 500, 1000, 2000, 5000)
SLO_LABELS: Tuple[str, ...] = ("200ms", "500ms", "1s", "2s", "5s")
PROFILE_STEMS: Dict[str, str] = {
    "h100_qwen25_14b_fp8": "14b",
    "h100_qwen25_32b_fp8": "32b",
    "rtx5090_qwen25_7b_fp8": "5090",
}
PROFILE_TITLES: Dict[str, str] = {
    "h100_qwen25_14b_fp8": "H100 + Qwen2.5-14B",
    "h100_qwen25_32b_fp8": "H100 + Qwen2.5-32B",
    "rtx5090_qwen25_7b_fp8": "RTX 5090 + Qwen2.5-7B",
}


def _load_json(e1_dir: pathlib.Path, preferred: str, fallback: str) -> Dict[str, Any]:
    p1 = e1_dir / preferred
    p2 = e1_dir / fallback
    return json.loads((p1 if p1.is_file() else p2).read_text(encoding="utf-8"))


def _auto_latency(vals_ms: List[float], stds_ms: List[float]) -> Tuple[List[float], List[float], str, str]:
    if max(vals_ms, default=0.0) < 2000.0:
        return vals_ms, stds_ms, "ms", "{:.1f}"
    fmt = "{:.2f}" if max(vals_ms) < 20000.0 else "{:.1f}"
    return [v / 1000.0 for v in vals_ms], [s / 1000.0 for s in stds_ms], "s", fmt


def _get_std(entry: Dict[str, Any], key: str) -> float:
    ss = entry.get("shard_stats", {})
    if ss.get("n_shards", 1) <= 1:
        return 0.0
    return float(ss.get("std", {}).get(key, 0.0))


def _draw_bar_panel(
    ax: Any,
    arms: List[str],
    vals: List[float],
    errs: Optional[List[float]],
    *,
    title: str,
    ylabel: str,
    fmt: str,
) -> None:
    import numpy as np

    xs = np.arange(len(arms))
    has_err = errs is not None and any(e > 0 for e in errs)
    for idx, arm in enumerate(arms):
        yerr = errs[idx] if has_err and errs is not None else None
        ax.bar(
            xs[idx],
            vals[idx],
            width=0.62,
            yerr=yerr,
            capsize=2.0 if has_err else 0.0,
            error_kw={"elinewidth": 0.6, "ecolor": "#333333"},
            **bar_kwargs(arm),
        )

    hi = max((v + (errs[i] if has_err and errs is not None else 0.0) for i, v in enumerate(vals)), default=1.0)
    ylim = (0.0, max(hi * 1.22, 1e-6))
    y_span = ylim[1] - ylim[0]
    for idx, arm in enumerate(arms):
        is_hero = arm == "heter_cache"
        top = vals[idx] + (errs[idx] if has_err and errs is not None else 0.0)
        ax.text(
            xs[idx],
            top + 0.018 * y_span,
            fmt.format(vals[idx]),
            ha="center",
            va="bottom",
            fontsize=5.8,
            fontweight="bold" if is_hero else "normal",
            color="#004C77" if is_hero else "#222222",
        )

    ax.set_title(title, pad=6)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.set_xticks(xs)
    ax.set_xticklabels([ARM_STYLES[a]["label"] for a in arms], rotation=24, ha="right")
    style_ax(ax, grid_axis="y")


def _draw_slo_panel(ax: Any, cell_summary: Dict[str, Any], arms: List[str], *, title: str) -> None:
    import numpy as np

    xs = np.arange(len(SLO_MS))
    all_ys: List[float] = []
    for arm in arms:
        gp = cell_summary[arm].get("goodput_pct", {})
        ys = [float(gp.get(str(s), 0.0)) for s in SLO_MS]
        all_ys.extend(ys)
        ax.plot(xs, ys, **line_kwargs(arm, show_markers=True))

    lo = max(0.0, min(all_ys, default=0.0) - 5.0)
    hi = min(102.0, max(all_ys, default=100.0) + 4.0)
    ax.set_title(title, pad=6)
    ax.set_ylabel("Goodput (%)")
    ax.set_xlabel("TTFT SLO Threshold")
    ax.set_ylim(lo, hi)
    ax.set_xticks(xs)
    ax.set_xticklabels(SLO_LABELS)
    style_ax(ax, grid_axis="y")


def _draw_turn_panel(ax: Any, cell_buckets: Dict[str, Any], arms: List[str], *, title: str) -> None:
    import numpy as np

    xs = np.arange(len(TURN_BUCKETS))
    for arm in arms:
        arm_b = cell_buckets[arm]
        tb = arm_b.get("by_deep_turn") or arm_b.get("by_turn") or arm_b
        ys = [float(tb.get(b, {}).get("hit_rate_pct", 0.0)) for b in TURN_BUCKETS]
        ax.plot(xs, ys, **line_kwargs(arm, show_markers=True))

    ax.set_title(title, pad=6)
    ax.set_ylabel("Hit Ratio (%)")
    ax.set_xlabel("Turn Depth")
    ax.set_ylim(0.0, 105.0)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(xs)
    ax.set_xticklabels([f"T{b}" if b == "1" else b for b in TURN_BUCKETS])
    style_ax(ax, grid_axis="y")


def _plot_profile(
    cell_summary: Dict[str, Any],
    cell_buckets: Dict[str, Any],
    *,
    out_dir: pathlib.Path,
    out_stem: str,
    panel_labels: Tuple[str, str, str, str],
) -> pathlib.Path:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    arms = [a for a in OMNI_ARMS if a in cell_summary]
    hits = [float(cell_summary[a]["hit_rate_pct"]) for a in arms]
    hit_errs = [_get_std(cell_summary[a], "hit_rate_pct") for a in arms]
    p90_raw = [float(cell_summary[a]["ttft_p90_ms"]) for a in arms]
    p90_raw_err = [_get_std(cell_summary[a], "ttft_p90_ms") for a in arms]
    p90_vals, p90_errs, p90_unit, p90_fmt = _auto_latency(p90_raw, p90_raw_err)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(TACO_TEXTWIDTH_IN, 3.55),
        gridspec_kw={"wspace": 0.28, "hspace": 0.52},
    )

    _draw_bar_panel(
        axes[0, 0],
        arms,
        hits,
        hit_errs,
        title=f"{panel_labels[0]} Token Hit Ratio (%)",
        ylabel="Hit Ratio (%)",
        fmt="{:.1f}",
    )
    _draw_bar_panel(
        axes[0, 1],
        arms,
        p90_vals,
        p90_errs,
        title=f"{panel_labels[1]} TTFT P90 ({p90_unit})",
        ylabel=f"P90 TTFT ({p90_unit})",
        fmt=p90_fmt,
    )
    _draw_slo_panel(axes[1, 0], cell_summary, arms, title=f"{panel_labels[2]} SLO Goodput Curve (%)")
    _draw_turn_panel(axes[1, 1], cell_buckets, arms, title=f"{panel_labels[3]} Hit Ratio by Turn Depth (%)")

    handles = [
        Patch(
            facecolor=ARM_STYLES[a]["color"],
            edgecolor=ARM_STYLES[a]["edgecolor"],
            hatch=ARM_STYLES[a]["hatch"],
            linewidth=0.7,
        )
        for a in arms
    ]
    labels = [ARM_STYLES[a]["label"] for a in arms]
    add_shared_legend(fig, handles, labels, ncol=4, y=1.04, fontsize=6.8)

    out_pdf = save_taco_fig(fig, out_dir / f"{out_stem}.pdf", png_preview=True)
    plt.close(fig)
    return out_pdf


def _plot_csr_summary(
    summary: Dict[str, Any],
    profiles: List[str],
    out_dir: pathlib.Path,
) -> pathlib.Path:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, len(profiles), figsize=(TACO_TEXTWIDTH_IN, 2.05))
    if len(profiles) == 1:
        axes = [axes]
    fig.subplots_adjust(left=0.09, right=0.99, top=0.73, bottom=0.23, wspace=0.16)

    arms_legend: List[str] = []
    for idx, pid in enumerate(profiles):
        cell_id = f"{pid}__heter_omni_mix__affinity"
        cell = summary[cell_id]
        arms = [a for a in OMNI_ARMS if a in cell]
        if len(arms) > len(arms_legend):
            arms_legend = arms
        vals = [float(cell[a].get("compute_savings_ratio_pct", 0.0)) for a in arms]
        errs = [_get_std(cell[a], "compute_savings_ratio_pct") for a in arms]
        label = chr(ord("a") + idx)
        _draw_bar_panel(
            axes[idx],
            arms,
            vals,
            errs,
            title=f"({label}) {PROFILE_TITLES.get(pid, pid)}",
            ylabel="Compute Savings (%)" if idx == 0 else "",
            fmt="{:.1f}",
        )

    handles = [
        Patch(
            facecolor=ARM_STYLES[a]["color"],
            edgecolor=ARM_STYLES[a]["edgecolor"],
            hatch=ARM_STYLES[a]["hatch"],
            linewidth=0.7,
        )
        for a in arms_legend
    ]
    add_shared_legend(fig, handles, [ARM_STYLES[a]["label"] for a in arms_legend], ncol=4, y=1.03, fontsize=6.8)
    out_pdf = save_taco_fig(fig, out_dir / "fig_eval_omni_csr.pdf", png_preview=True)
    plt.close(fig)
    return out_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Heter-Mix pooled evaluation figures.")
    parser.add_argument("--results-root", type=pathlib.Path, default=_BENCH_DIR / "RealGPU_Results_v2")
    parser.add_argument("--profiles", default="h100_qwen25_14b_fp8,h100_qwen25_32b_fp8")
    parser.add_argument("--out-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or (args.results_root / "figures")
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    e1_dir = args.results_root / "e1_main"

    apply_taco_style()
    summary = _load_json(e1_dir, "summary_pooled.json", "summary.json")
    buckets = _load_json(e1_dir, "buckets_pooled.json", "buckets.json")

    for idx, pid in enumerate(profiles):
        cell_id = f"{pid}__heter_omni_mix__affinity"
        stem = f"fig_eval_omni_{PROFILE_STEMS.get(pid, pid)}"
        base = idx * 4
        plabels = tuple(f"({chr(ord('a') + base + j)})" for j in range(4))
        out = _plot_profile(summary[cell_id], buckets[cell_id], out_dir=out_dir, out_stem=stem, panel_labels=plabels)
        print(f"GENERATED: {out}")

    csr_out = _plot_csr_summary(summary, profiles, out_dir)
    print(f"GENERATED: {csr_out}")


if __name__ == "__main__":
    main()
