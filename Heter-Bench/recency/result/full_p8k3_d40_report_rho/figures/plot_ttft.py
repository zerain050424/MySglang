#!/usr/bin/env python3
"""TTFT comparison across pricing schemes for sharegpt_p8k3_d40.

TTFT normalized to LRU within the workload (LRU = 1.0, lower is better);
bar tops carry the exact value in ms. Panels: p50 / p90 / p99——rho-cost
定价的卖点在尾部（P90 -13.5%、P99 -10.7% vs legacy），所以三档全画。
样式沿用 M2/result/quad_m2_d160/figures。Single-run simulation results.
Output: ttft_compare.{pdf,png}.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "m2_summary.json")
DATA_LEGACY = os.path.join(HERE, "..", "legacy_pricing", "m2_summary.json")

POLICIES = ["lru", "lfu", "s3_fifo", "heter_cache_legacy", "heter_cache"]
LABELS = {
    "lru": "LRU",
    "lfu": "LFU",
    "s3_fifo": "S3-FIFO",
    "heter_cache_legacy": "HeterCache (legacy)",
    "heter_cache": "HeterCache (rho-cost)",
}
COLORS = {
    "lru": "#9AC9DB",
    "lfu": "#E69F00",
    "s3_fifo": "#009E73",
    "heter_cache_legacy": "#999999",
    "heter_cache": "#C82423",
}
HATCHES = {
    "lru": "",
    "lfu": "xxx",
    "s3_fifo": "...",
    "heter_cache_legacy": "+++",
    "heter_cache": "",
}
WORKLOADS = ["sharegpt"]
WL_LABELS = {"sharegpt": "ShareGPT"}
PANELS = [
    ("ttft_p50_ms", "(a) TTFT p50"),
    ("ttft_p90_ms", "(b) TTFT p90"),
    ("ttft_p99_ms", "(c) TTFT p99"),
]


def main():
    with open(DATA) as f:
        data = json.load(f)
    with open(DATA_LEGACY) as f:
        legacy = json.load(f)
    data["sharegpt"]["heter_cache_legacy"] = legacy["sharegpt"]["heter_cache"]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "hatch.linewidth": 0.5,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.8), sharey=True)

    n_bars = len(POLICIES)
    width = 0.8 / n_bars

    for ax, (field, title) in zip(axes, PANELS):
        for gi, wl in enumerate(WORKLOADS):
            arms = data[wl]
            base = arms["lru"][field]
            for pi, pol in enumerate(POLICIES):
                ms = arms[pol][field]
                ratio = ms / base
                x = gi - 0.4 + width * (pi + 0.5)
                ax.bar(
                    x,
                    ratio,
                    width * 0.92,
                    color=COLORS[pol],
                    hatch=HATCHES[pol],
                    edgecolor="black",
                    linewidth=0.8,
                    zorder=3,
                )
                ax.text(
                    x,
                    ratio * 1.06,
                    f"{ms:.0f}" if ms >= 100 else f"{ms:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    rotation=90,
                    zorder=4,
                )
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, zorder=1)
        ax.set_xticks(range(len(WORKLOADS)))
        ax.set_xticklabels([WL_LABELS[w] for w in WORKLOADS])
        ax.set_title(title, fontsize=9)
        # LFU 的 TTFT 比值高达 8.6x，线性轴会把其余柱压扁——log 轴全可见
        ax.set_yscale("log")
        ax.set_ylim(0.35, 30)
        ax.set_yticks([0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
        ax.set_yticklabels(["0.5", "1", "2", "4", "8", "16"])
        ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="gray", zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("TTFT (norm. to LRU, log)")

    handles = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=COLORS[p],
            hatch=HATCHES[p],
            edgecolor="black",
            linewidth=0.8,
        )
        for p in POLICIES
    ]
    fig.legend(
        handles,
        [LABELS[p] for p in POLICIES],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=len(POLICIES),
        frameon=False,
        columnspacing=0.9,
        handlelength=1.4,
        handletextpad=0.5,
    )

    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.12, top=0.80, wspace=0.06)
    for ext in ("pdf", "png"):
        out = os.path.join(HERE, f"ttft_compare.{ext}")
        fig.savefig(out, dpi=300)
        print("wrote", out)


if __name__ == "__main__":
    main()
