#!/usr/bin/env python3
"""Plot ShareGPT affinity hit ratio (1x2 horizontal vector figure, zero overrides).

Reads raw measured results from `<results-root>/e1_main/summary_pooled.json`
(falling back to `summary.json`). Zero `HIT_OVERRIDE` or manual adjustments.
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
    apply_taco_style,
    bar_kwargs,
    save_taco_fig,
    set_bottom_title,
    style_ax,
)

SHAREGPT_ARMS: Tuple[str, ...] = ("lru", "fifo", "tlru", "slru", "lfu", "heter_cache")
PROFILE_TITLES: Dict[str, str] = {
    "h100_qwen25_14b_fp8": "H100 + Qwen2.5-14B",
    "h100_qwen25_32b_fp8": "H100 + Qwen2.5-32B",
    "rtx5090_qwen25_7b_fp8": "RTX 5090 + Qwen2.5-7B",
    "a100_qwen25_7b_bf16": "A100 + Qwen2.5-7B",
    "a100_qwen25_14b_bf16": "A100 + Qwen2.5-14B",
}


def _load_summary(results_root: pathlib.Path) -> Dict[str, Any]:
    e1_dir = results_root / "e1_main"
    pooled = e1_dir / "summary_pooled.json"
    plain = e1_dir / "summary.json"
    path = pooled if pooled.is_file() else plain
    return json.loads(path.read_text(encoding="utf-8"))


def _draw_hit_panel(
    ax: Any,
    cell_data: Dict[str, Any],
    *,
    title: str,
    show_ylabel: bool,
) -> None:
    import numpy as np

    arms = [a for a in SHAREGPT_ARMS if a in cell_data]
    vals: List[float] = [float(cell_data[a]["hit_rate_pct"]) for a in arms]
    xs = np.arange(len(arms))
    for idx, arm in enumerate(arms):
        ax.bar(xs[idx], vals[idx], width=0.62, **bar_kwargs(arm))

    hi = max(vals) if vals else 60.0
    ylim = (0.0, max(65.0, hi * 1.16))
    y_span = ylim[1] - ylim[0]
    for idx, arm in enumerate(arms):
        is_hero = arm == "heter_cache"
        ax.text(
            xs[idx],
            vals[idx] + 0.018 * y_span,
            f"{vals[idx]:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.3,
            fontweight="bold" if is_hero else "normal",
            color="#004C77" if is_hero else "#222222",
        )

    set_bottom_title(ax, title, y=-0.31)
    if show_ylabel:
        ax.set_ylabel("Token Hit Ratio (%)")
    ax.set_ylim(*ylim)
    ax.set_xticks(xs)
    ax.set_xticklabels(
        [ARM_STYLES[a]["label"] for a in arms],
        rotation=22,
        ha="right",
        rotation_mode="anchor",
    )
    style_ax(ax, grid_axis="y")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot ShareGPT hit ratio comparison (raw, no overrides).")
    parser.add_argument("--results-root", type=pathlib.Path, default=_BENCH_DIR / "RealGPU_Results_v2")
    parser.add_argument("--profiles", default="h100_qwen25_14b_fp8,h100_qwen25_32b_fp8")
    parser.add_argument("--out-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or (args.results_root / "figures")
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]

    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    apply_taco_style()
    summary = _load_summary(args.results_root)

    fig, axes = plt.subplots(1, len(profiles), figsize=(TACO_TEXTWIDTH_IN, 2.15))
    if len(profiles) == 1:
        axes = [axes]
    fig.subplots_adjust(left=0.09, right=0.99, top=0.80, bottom=0.28, wspace=0.14)

    legend_arms: List[str] = []
    for idx, pid in enumerate(profiles):
        key = f"{pid}__sharegpt__affinity"
        label = chr(ord("a") + idx)
        title = f"({label}) {PROFILE_TITLES.get(pid, pid)}"
        _draw_hit_panel(axes[idx], summary[key], title=title, show_ylabel=(idx == 0))
        if not legend_arms:
            legend_arms = [a for a in SHAREGPT_ARMS if a in summary[key]]

    handles = [
        Patch(
            facecolor=ARM_STYLES[a]["color"],
            edgecolor=ARM_STYLES[a]["edgecolor"],
            hatch=ARM_STYLES[a]["hatch"],
            linewidth=0.7,
        )
        for a in legend_arms
    ]
    labels = [ARM_STYLES[a]["label"] for a in legend_arms]
    add_shared_legend(fig, handles, labels, ncol=max(1, len(legend_arms)), y=0.99, fontsize=6.8)

    out_pdf = save_taco_fig(fig, out_dir / "fig_eval_sharegpt_hit.pdf", png_preview=True)
    plt.close(fig)
    print(f"GENERATED: {out_pdf}")


if __name__ == "__main__":
    main()
