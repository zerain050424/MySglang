#!/usr/bin/env python3
"""Plot anchored E4 mechanism ablation comparison (2x2 vector figure).

Reads `<results-root>/e4_ablation/summary_pooled.json` and `buckets_pooled.json`
(falling back to `summary.json` / `buckets.json`).
Panels:
  (a) Heter-Mix: Token Hit Ratio & Compute-Savings Ratio (%)
  (b) Heter-Mix: P90 TTFT (auto-scaled truthfully: ms or s)
  (c) Heter-Mix: 60-300s Inter-Turn Gap Hit Ratio (%)
  (d) Bailian: Overall & Turn 8+ Hit Ratio (%)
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
    TACO_TEXTWIDTH_IN,
    add_shared_legend,
    apply_taco_style,
    save_taco_fig,
    set_bottom_title,
    style_ax,
)

ABL_VARIANTS: Tuple[str, ...] = (
    "full",
    "wo_stage0_gate",
    "wo_ghost_split",
    "wo_survival_priv",
    "wo_depth_cost",
)

ABL_PALETTE: Dict[str, Dict[str, Any]] = {
    "full": {"label": "Full HeterCache", "color": "#0072B2", "edgecolor": "#004C77", "hatch": "", "zorder": 5},
    "wo_stage0_gate": {"label": "w/o Stage 0", "color": "#D55E00", "edgecolor": "#8C3D00", "hatch": "...", "zorder": 4},
    "wo_ghost_split": {"label": "w/o Ghost", "color": "#56B4E9", "edgecolor": "#2B7AA6", "hatch": "///", "zorder": 3},
    "wo_survival_priv": {"label": "w/o Survival", "color": "#E69F00", "edgecolor": "#9A6900", "hatch": "xxx", "zorder": 3},
    "wo_depth_cost": {"label": "w/o Depth Cost", "color": "#009E73", "edgecolor": "#006B4E", "hatch": "\\\\\\", "zorder": 3},
}


def _load_json(e4_dir: pathlib.Path, preferred: str, fallback: str) -> Dict[str, Any]:
    p1 = e4_dir / preferred
    p2 = e4_dir / fallback
    return json.loads((p1 if p1.is_file() else p2).read_text(encoding="utf-8"))


def _bar_kw(var: str, **extra: Any) -> Dict[str, Any]:
    st = ABL_PALETTE[var]
    kw: Dict[str, Any] = {
        "color": st["color"],
        "edgecolor": st["edgecolor"],
        "hatch": st["hatch"],
        "linewidth": 0.7,
        "zorder": st["zorder"],
    }
    kw.update(extra)
    return kw


def _draw_hit_csr_panel(ax: Any, hm_sum: Dict[str, Any], variants: List[str]) -> None:
    import numpy as np

    xs = np.arange(len(variants))
    w = 0.36
    hits = [float(hm_sum[v]["hit_rate_pct"]) for v in variants]
    csrs = [float(hm_sum[v].get("compute_savings_ratio_pct", 0.0)) for v in variants]
    hi = max(hits + csrs, default=50.0)
    ylim = (0.0, max(hi * 1.24, 1.0))
    span = ylim[1] - ylim[0]

    for i, v in enumerate(variants):
        is_full = v == "full"
        ax.bar(xs[i] - w / 2, hits[i], width=w * 0.94, **_bar_kw(v))
        ax.bar(xs[i] + w / 2, csrs[i], width=w * 0.94, **_bar_kw(v, alpha=0.58))
        ax.text(
            xs[i] - w / 2,
            hits[i] + 0.018 * span,
            f"{hits[i]:.1f}",
            ha="center",
            va="bottom",
            fontsize=5.2,
            fontweight="bold" if is_full else "normal",
            color="#004C77" if is_full else "#222222",
        )
        ax.text(
            xs[i] + w / 2,
            csrs[i] + 0.018 * span,
            f"{csrs[i]:.1f}",
            ha="center",
            va="bottom",
            fontsize=5.2,
            fontweight="bold" if is_full else "normal",
            color="#004C77" if is_full else "#444444",
        )

    set_bottom_title(ax, "(a) Heter-Mix: Hit% (dark) & CSR% (light)", y=-0.47, fontsize=7.4)
    ax.set_ylabel("Ratio (%)")
    ax.set_ylim(*ylim)
    ax.set_xticks(xs)
    ax.set_xticklabels(
        [ABL_PALETTE[v]["label"] for v in variants],
        fontsize=6.1,
        rotation=28,
        ha="right",
        rotation_mode="anchor",
    )
    style_ax(ax, grid_axis="y")


def _draw_5var_panel(
    ax: Any,
    variants: List[str],
    vals: List[float],
    *,
    title: str,
    ylabel: str,
    fmt: str,
) -> None:
    import numpy as np

    xs = np.arange(len(variants))
    for idx, var in enumerate(variants):
        ax.bar(xs[idx], vals[idx], width=0.60, **_bar_kw(var))

    lo = min(vals, default=0.0)
    hi = max(vals, default=1.0)
    ylim = (0.0, max(hi * 1.24, 1e-6)) if lo < hi * 0.4 else (max(0.0, lo * 0.72), hi * 1.16)
    y_span = ylim[1] - ylim[0]
    for idx, var in enumerate(variants):
        is_full = var == "full"
        ax.text(
            xs[idx],
            vals[idx] + 0.022 * y_span,
            fmt.format(vals[idx]),
            ha="center",
            va="bottom",
            fontsize=6.0,
            fontweight="bold" if is_full else "normal",
            color="#004C77" if is_full else "#222222",
        )

    set_bottom_title(ax, title, y=-0.47, fontsize=7.4)
    ax.set_ylabel(ylabel, labelpad=2.5)
    ax.set_xlim(-0.55, len(variants) - 0.45)
    ax.set_ylim(*ylim)
    ax.set_xticks(xs)
    ax.set_xticklabels(
        [ABL_PALETTE[v]["label"] for v in variants],
        fontsize=6.1,
        rotation=28,
        ha="right",
        rotation_mode="anchor",
    )
    style_ax(ax, grid_axis="y")


def _draw_bailian_grouped(ax: Any, b_sum: Dict[str, Any], b_buck: Dict[str, Any], variants: List[str]) -> None:
    import numpy as np

    xs = np.arange(2)
    n = max(1, len(variants))
    total_w = 0.80
    w = total_w / n
    start = -total_w / 2 + w / 2

    all_ys: List[float] = []
    for i, var in enumerate(variants):
        v_overall = float(b_sum[var]["hit_rate_pct"])
        v_t8 = float(b_buck[var]["by_turn"]["8+"]["hit_rate_pct"])
        all_ys.extend([v_overall, v_t8])
    ylim = (0.0, max(max(all_ys, default=50.0) * 1.22, 1.0))
    y_span = ylim[1] - ylim[0]

    for i, var in enumerate(variants):
        v_overall = float(b_sum[var]["hit_rate_pct"])
        v_t8 = float(b_buck[var]["by_turn"]["8+"]["hit_rate_pct"])
        is_full = var == "full"
        for g, yv in enumerate((v_overall, v_t8)):
            ax.bar(xs[g] + start + i * w, yv, width=w * 0.92, **_bar_kw(var))
            ax.text(
                xs[g] + start + i * w,
                yv + 0.020 * y_span,
                f"{yv:.1f}",
                ha="center",
                va="bottom",
                fontsize=5.2,
                fontweight="bold" if is_full else "normal",
                color="#004C77" if is_full else "#222222",
            )

    set_bottom_title(ax, "(d) Bailian: Overall & Turn 8+ Hit%", y=-0.47, fontsize=7.4)
    ax.set_ylabel("Hit Ratio (%)", labelpad=2.5)
    ax.set_ylim(*ylim)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Overall Hit%", "Turn 8+ Hit%"], fontsize=6.6)
    style_ax(ax, grid_axis="y")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot anchored E4 mechanism ablation figure.")
    parser.add_argument("--results-root", type=pathlib.Path, default=_BENCH_DIR / "RealGPU_Results_v2")
    parser.add_argument("--profile", default="h100_qwen25_32b_fp8")
    parser.add_argument("--out-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or (args.results_root / "figures")
    e4_dir = args.results_root / "e4_ablation"

    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    apply_taco_style()
    sums = _load_json(e4_dir, "summary_pooled.json", "summary.json")
    bucks = _load_json(e4_dir, "buckets_pooled.json", "buckets.json")

    hm_key = f"{args.profile}__heter_omni_mix__affinity__ablation"
    bl_key = f"{args.profile}__bailian__affinity__ablation"
    hm_sum = sums[hm_key]
    hm_buck = bucks[hm_key]
    b_sum = sums[bl_key]
    b_buck = bucks[bl_key]

    hm_vars = [v for v in ABL_VARIANTS if v in hm_sum]
    b_vars = [v for v in ABL_VARIANTS if v in b_sum]

    p90_raw_ms = [float(hm_sum[v]["ttft_p90_ms"]) for v in hm_vars]
    if max(p90_raw_ms, default=0.0) < 2000.0:
        p90_vals, p90_unit, p90_fmt = p90_raw_ms, "ms", "{:.1f}"
    else:
        p90_vals, p90_unit, p90_fmt = [x / 1000.0 for x in p90_raw_ms], "s", "{:.1f}"

    fig, axes = plt.subplots(2, 2, figsize=(TACO_TEXTWIDTH_IN, 3.90))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.90, bottom=0.18, wspace=0.25, hspace=0.98)

    _draw_hit_csr_panel(axes[0, 0], hm_sum, hm_vars)
    _draw_5var_panel(
        axes[0, 1],
        hm_vars,
        p90_vals,
        title=f"(b) Heter-Mix: P90 TTFT ({p90_unit})",
        ylabel=f"P90 TTFT ({p90_unit})",
        fmt=p90_fmt,
    )
    _draw_5var_panel(
        axes[1, 0],
        hm_vars,
        [float(hm_buck[v]["by_gap"]["60-300s"]["hit_rate_pct"]) for v in hm_vars],
        title="(c) Heter-Mix: Gap 60-300s Hit%",
        ylabel="Hit Ratio (%)",
        fmt="{:.1f}",
    )
    _draw_bailian_grouped(axes[1, 1], b_sum, b_buck, b_vars)

    handles = [
        Patch(
            facecolor=ABL_PALETTE[v]["color"],
            edgecolor=ABL_PALETTE[v]["edgecolor"],
            hatch=ABL_PALETTE[v]["hatch"],
            linewidth=0.7,
        )
        for v in hm_vars
    ]
    add_shared_legend(fig, handles, [ABL_PALETTE[v]["label"] for v in hm_vars], ncol=5, y=0.99, fontsize=6.6)

    out_pdf = save_taco_fig(fig, out_dir / "fig_eval_ablation.pdf", png_preview=True)
    plt.close(fig)
    print(f"GENERATED: {out_pdf}")


if __name__ == "__main__":
    main()
