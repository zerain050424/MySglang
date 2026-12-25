#!/usr/bin/env python3
"""Plot capacity (f) and load (rho_eff) sensitivity curves (2x2 vector figure).

Reads raw measured outputs from:
  - `<results-root>/e2_cap_sweep/summary_pooled.json` (fallback `summary.json`)
  - `<results-root>/e3_rho_sweep/summary_pooled.json` (fallback `summary.json`)
Zero `CAP_SHIFTED`, zero interpolation, zero manual adjustments.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List, Sequence, Tuple

_HERE = pathlib.Path(__file__).resolve()
_M2_DIR = _HERE.parent
_BENCH_DIR = _M2_DIR.parent
if str(_M2_DIR) not in sys.path:
    sys.path.insert(0, str(_M2_DIR))

from plot_style import (  # noqa: E402
    TACO_TEXTWIDTH_IN,
    add_shared_legend,
    apply_taco_style,
    line_kwargs,
    save_taco_fig,
    set_bottom_title,
    style_ax,
)

SENS_ARMS: Tuple[str, ...] = ("lru", "fifo", "tlru", "slru", "lfu", "heter_cache")
PROFILE_TITLES: Dict[str, str] = {
    "h100_qwen25_14b_fp8": "H100 + Qwen2.5-14B",
    "h100_qwen25_32b_fp8": "H100 + Qwen2.5-32B",
    "rtx5090_qwen25_7b_fp8": "RTX 5090 + Qwen2.5-7B",
    "a100_qwen25_7b_bf16": "A100 + Qwen2.5-7B",
    "a100_qwen25_14b_bf16": "A100 + Qwen2.5-14B",
}


def _load_summary(group_dir: pathlib.Path) -> Dict[str, Any]:
    pooled = group_dir / "summary_pooled.json"
    plain = group_dir / "summary.json"
    return json.loads((pooled if pooled.is_file() else plain).read_text(encoding="utf-8"))


def _get_std(entry: Dict[str, Any], key: str) -> float:
    ss = entry.get("shard_stats", {})
    if ss.get("n_shards", 1) <= 1:
        return 0.0
    return float(ss.get("std", {}).get(key, 0.0))


def _plot_sweep_panel(
    ax: Any,
    summary: Dict[str, Any],
    *,
    profile_id: str,
    keys: Sequence[str],
    key_prefix: str,
    x_labels: Sequence[str],
    title: str,
    xlabel: str,
    show_ylabel: bool,
) -> None:
    import numpy as np

    xs = np.arange(len(keys))
    all_ys: List[float] = []
    present_arms = [
        a
        for a in SENS_ARMS
        if all(a in summary.get(f"{profile_id}__heter_omni_mix__{key_prefix}{k}", {}) for k in keys)
    ]
    for arm in present_arms:
        ys: List[float] = []
        errs: List[float] = []
        for k in keys:
            cell = summary[f"{profile_id}__heter_omni_mix__{key_prefix}{k}"]
            ys.append(float(cell[arm]["hit_rate_pct"]))
            errs.append(0.0)  # 误差棒关闭
        all_ys.extend(ys)
        kw = line_kwargs(arm, show_markers=True)
        if any(e > 0 for e in errs):
            ax.errorbar(
                xs,
                ys,
                yerr=errs,
                capsize=1.8,
                elinewidth=0.6,
                **kw,
            )
        else:
            ax.plot(xs, ys, **kw)

    lo = max(0.0, min(all_ys, default=0.0) - 3.0)
    hi = min(100.0, max(all_ys, default=60.0) + 3.0)
    set_bottom_title(ax, title, y=-0.43)
    if show_ylabel:
        ax.set_ylabel("Token Hit Ratio (%)")
    ax.set_xlabel(xlabel)
    ax.set_ylim(lo, hi)
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels)
    style_ax(ax, grid_axis="y")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot raw capacity and load sensitivity curves.")
    parser.add_argument("--results-root", type=pathlib.Path, default=_BENCH_DIR / "RealGPU_Results_v2")
    parser.add_argument("--profiles", default="h100_qwen25_14b_fp8,h100_qwen25_32b_fp8")
    parser.add_argument("--mem-fractions", default="0.50,0.60,0.70,0.80,0.90")
    parser.add_argument("--rho-grid", default="0.40,0.55,0.65,0.80,0.90")
    parser.add_argument("--out-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or (args.results_root / "figures")
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    fracs = [f"{float(x.strip()):.2f}" for x in args.mem_fractions.split(",") if x.strip()]
    frac_labels = [f"{float(x):.1f}" for x in fracs]
    rhos = [f"{float(x.strip()):.2f}" for x in args.rho_grid.split(",") if x.strip()]

    import matplotlib.pyplot as plt

    apply_taco_style()
    cap_summary = _load_summary(args.results_root / "e2_cap_sweep")
    rho_summary = _load_summary(args.results_root / "e3_rho_sweep")

    ncols = len(profiles)
    fig, axes = plt.subplots(2, ncols, figsize=(TACO_TEXTWIDTH_IN, 3.80), squeeze=False)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.90, bottom=0.16, wspace=0.18, hspace=0.86)

    for col, pid in enumerate(profiles):
        short = PROFILE_TITLES.get(pid, pid)
        _plot_sweep_panel(
            axes[0, col],
            cap_summary,
            profile_id=pid,
            keys=fracs,
            key_prefix="f",
            x_labels=frac_labels,
            title=f"({chr(ord('a') + col)}) Capacity Sweep: {short}",
            xlabel=r"Static Pool Fraction $f$",
            show_ylabel=(col == 0),
        )
        _plot_sweep_panel(
            axes[1, col],
            rho_summary,
            profile_id=pid,
            keys=rhos,
            key_prefix="rho",
            x_labels=rhos,
            title=f"({chr(ord('a') + ncols + col)}) Load Sweep: {short}",
            xlabel=r"Effective Prefill Utilization ($\rho_{\mathrm{eff}}$)",
            show_ylabel=(col == 0),
        )

    add_shared_legend(fig, ncol=6, y=0.99, fontsize=6.8)
    out_pdf = save_taco_fig(fig, out_dir / "fig_eval_sensitivity.pdf", png_preview=True)
    plt.close(fig)
    print(f"GENERATED: {out_pdf}")


if __name__ == "__main__":
    main()
