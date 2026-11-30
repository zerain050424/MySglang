#!/usr/bin/env python3
"""Cache hit-rate comparison for sharegpt_p8k3_d40（recost-density 定价换血对照）.

臂：三基线（lru/lfu/s3_fifo）+ HeterCache 两种 Stage 1 定价——
legacy（时间轴+罚项链形定价，964636f）vs rho（λ×重算代价密度，e1b02c2）。
样式沿用 M2/result/quad_m2_d160/figures（配色/hatch/TrueType 42/300 DPI）。
Data: ../m2_summary.json（新）与 ../legacy_pricing/m2_summary.json（旧）。
Output: hit_rate_freq.{pdf,png}.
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


def main():
    with open(DATA) as f:
        data = json.load(f)
    with open(DATA_LEGACY) as f:
        legacy = json.load(f)
    # 旧定价 heter_cache 挂成第五臂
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

    fig, ax = plt.subplots(figsize=(7.0, 2.5))

    n_groups = len(WORKLOADS)
    n_bars = len(POLICIES)
    width = 0.8 / n_bars

    for gi, wl in enumerate(WORKLOADS):
        arms = data[wl]
        lru_hr = arms["lru"]["hit_rate_pct"]
        for pi, pol in enumerate(POLICIES):
            hr = arms[pol]["hit_rate_pct"]
            x = gi - 0.4 + width * (pi + 0.5)
            ax.bar(
                x,
                hr,
                width * 0.92,
                color=COLORS[pol],
                hatch=HATCHES[pol],
                edgecolor="black",
                linewidth=0.8,
                zorder=3,
            )
            label = f"{hr:.1f}"
            if pol in ("heter_cache", "heter_cache_legacy"):
                label += f"\n(+{hr - lru_hr:.1f}pp)"
            ax.text(
                x,
                hr + 1.2,
                label,
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
                zorder=4,
            )

    ax.set_xticks(range(n_groups))
    ax.set_xticklabels([WL_LABELS[w] for w in WORKLOADS])
    ax.set_ylabel("Cache Hit Rate (%)")
    ax.set_ylim(0, 115)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="gray", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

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
    ax.legend(
        handles,
        [LABELS[p] for p in POLICIES],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=len(POLICIES),
        frameon=False,
        columnspacing=0.9,
        handlelength=1.4,
        handletextpad=0.5,
    )

    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = os.path.join(HERE, f"hit_rate_freq.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print("wrote", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
