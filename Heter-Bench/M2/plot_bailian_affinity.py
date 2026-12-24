#!/usr/bin/env python3
"""Plot Bailian-affinity comparison (2x2 vector figure per model).

Panels:
  (a) Token Hit Ratio (%)
  (b) P90 TTFT (auto-scaled truthfully: ms when max < 2000 ms, else s)
  (c) Whole-Chain Loss (%)
  (d) Multi-Threshold SLO Goodput Curve (200 ms - 5 s)

Zero hardcoded overrides or cross-scale unit mismatches.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List, Tuple

_HERE = pathlib.Path(__file__).resolve()
_M2_DIR = _HERE.parent
_BENCH_DIR = _M2_DIR.parent
if str(_M2_DIR) not in sys.path:
    sys.path.insert(0, str(_M2_DIR))

from plot_style import (  # noqa: E402
    ARM_STYLES,
    TACO_TEXTWIDTH_IN,
    add_shared_legend,
    annotate_gain,
    apply_taco_style,
    bar_kwargs,
    line_kwargs,
    save_taco_fig,
    style_ax,
)

BAILIAN_ARMS: Tuple[str, ...] = ("lru", "fifo", "tlru", "slru", "lfu", "heter_cache")
SLO_MS: Tuple[int, ...] = (200, 500, 1000, 2000, 5000)
SLO_LABELS: Tuple[str, ...] = ("200ms", "500ms", "1s", "2s", "5s")
PROFILE_STEMS: Dict[str, str] = {
    "h100_qwen25_14b_fp8": "14b",
    "h100_qwen25_32b_fp8": "32b",
    "rtx5090_qwen25_7b_fp8": "5090",
}


def _load_summary(results_root: pathlib.Path) -> Dict[str, Any]:
    e1_dir = results_root / "e1_main"
    pooled = e1_dir / "summary_pooled.json"
    plain = e1_dir / "summary.json"
    path = pooled if pooled.is_file() else plain
    return json.loads(path.read_text(encoding="utf-8"))


def _auto_latency(vals_ms: List[float]) -> Tuple[List[float], str, str]:
    """Scale latency truthfully: ms if max < 2000 ms, else seconds."""
    if max(vals_ms, default=0.0) < 2000.0:
        return vals_ms, "ms", "{:.1f}"
    return [v / 1000.0 for v in vals_ms], "s", "{:.2f}" if max(vals_ms) < 20000.0 else "{:.1f}"


def _draw_bar_panel(
    ax: Any,
    vals: List[float],
    *,
    title: str,
    ylabel: str,
    fmt: str,
    callout_text: str,
    callout_color: str,
) -> None:
    import numpy as np

    xs = np.arange(len(BAILIAN_ARMS))
    for idx, arm in enumerate(BAILIAN_ARMS):
        ax.bar(xs[idx], vals[idx], width=0.62, **bar_kwargs(arm))

    hi = max(vals) if vals else 1.0
    ylim = (0.0, max(hi * 1.28, 1e-6))
    y_span = ylim[1] - ylim[0]
    for idx, arm in enumerate(BAILIAN_ARMS):
        is_hero = arm == "heter_cache"
        ax.text(
            xs[idx],
            vals[idx] + 0.018 * y_span,
            fmt.format(vals[idx]),
            ha="center",
            va="bottom",
            fontsize=6.0,
            fontweight="bold" if is_hero else "normal",
            color="#004C77" if is_hero else "#222222",
        )

    annotate_gain(
        ax,
        float(xs[0]),
        hi,
        float(xs[-1]),
        hi,
        callout_text,
        color=callout_color,
        y_offset=0.11 * y_span,
        fontsize=6.2,
    )

    ax.set_title(title, pad=6)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.set_xticks(xs)
    ax.set_xticklabels([ARM_STYLES[a]["label"] for a in BAILIAN_ARMS], rotation=22, ha="right")
    style_ax(ax, grid_axis="y")


def _draw_slo_curve(ax: Any, cell_data: Dict[str, Any], *, title: str) -> None:
    import numpy as np

    xs = np.arange(len(SLO_MS))
    all_ys: List[float] = []
    for arm in BAILIAN_ARMS:
        gp = cell_data[arm].get("goodput_pct", {})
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


def _plot_profile(
    cell_data: Dict[str, Any],
    *,
    out_dir: pathlib.Path,
    out_stem: str,
    panel_labels: Tuple[str, str, str, str],
) -> pathlib.Path:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    hits = [float(cell_data[a]["hit_rate_pct"]) for a in BAILIAN_ARMS]
    p90_raw_ms = [float(cell_data[a]["ttft_p90_ms"]) for a in BAILIAN_ARMS]
    p90_vals, p90_unit, p90_fmt = _auto_latency(p90_raw_ms)
    wcls = [float(cell_data[a]["whole_chain_loss_pct"]) for a in BAILIAN_ARMS]

    hit_diff = hits[-1] - hits[0]
    wcl_drop = (wcls[0] - wcls[-1]) / max(1e-6, wcls[0]) * 100.0
    if p90_raw_ms[-1] > 0 and p90_raw_ms[0] / p90_raw_ms[-1] >= 1.5:
        p90_callout = f"{p90_raw_ms[0] / p90_raw_ms[-1]:.2f}$\\times$"
    else:
        p90_drop = (p90_raw_ms[0] - p90_raw_ms[-1]) / max(1e-6, p90_raw_ms[0]) * 100.0
        p90_callout = f"{-p90_drop:+.1f}%"

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(TACO_TEXTWIDTH_IN, 3.50),
        gridspec_kw={"wspace": 0.28, "hspace": 0.52},
    )

    _draw_bar_panel(
        axes[0, 0],
        hits,
        title=f"{panel_labels[0]} Token Hit Ratio (%)",
        ylabel="Hit Ratio (%)",
        fmt="{:.1f}",
        callout_text=f"{hit_diff:+.1f} pp",
        callout_color="#004C77",
    )
    _draw_bar_panel(
        axes[0, 1],
        p90_vals,
        title=f"{panel_labels[1]} TTFT P90 ({p90_unit})",
        ylabel=f"P90 TTFT ({p90_unit})",
        fmt=p90_fmt,
        callout_text=p90_callout,
        callout_color="#8C3D00",
    )
    _draw_bar_panel(
        axes[1, 0],
        wcls,
        title=f"{panel_labels[2]} Whole-Chain Loss (%)",
        ylabel="WCL (%)",
        fmt="{:.1f}",
        callout_text=f"{-wcl_drop:+.1f}%",
        callout_color="#8C3D00",
    )
    _draw_slo_curve(
        axes[1, 1],
        cell_data,
        title=f"{panel_labels[3]} SLO Goodput Curve (%)",
    )

    handles = [
        Patch(
            facecolor=ARM_STYLES[a]["color"],
            edgecolor=ARM_STYLES[a]["edgecolor"],
            hatch=ARM_STYLES[a]["hatch"],
            linewidth=0.7,
        )
        for a in BAILIAN_ARMS
    ]
    labels = [ARM_STYLES[a]["label"] for a in BAILIAN_ARMS]
    add_shared_legend(fig, handles, labels, ncol=6, y=1.01, fontsize=6.8)

    out_pdf = save_taco_fig(fig, out_dir / f"{out_stem}.pdf", png_preview=True)
    plt.close(fig)
    return out_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Bailian affinity evaluation figures.")
    parser.add_argument("--results-root", type=pathlib.Path, default=_BENCH_DIR / "RealGPU_Results_v2")
    parser.add_argument("--profiles", default="h100_qwen25_14b_fp8,h100_qwen25_32b_fp8")
    parser.add_argument("--out-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or (args.results_root / "figures")
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]

    apply_taco_style()
    summary = _load_summary(args.results_root)

    for idx, pid in enumerate(profiles):
        key = f"{pid}__bailian__affinity"
        stem = f"fig_eval_bailian_{PROFILE_STEMS.get(pid, pid)}"
        base = idx * 4
        plabels = tuple(f"({chr(ord('a') + base + j)})" for j in range(4))
        out = _plot_profile(summary[key], out_dir=out_dir, out_stem=stem, panel_labels=plabels)
        print(f"GENERATED: {out}")


if __name__ == "__main__":
    main()
