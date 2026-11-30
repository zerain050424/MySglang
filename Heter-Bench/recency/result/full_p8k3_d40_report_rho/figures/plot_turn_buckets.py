#!/usr/bin/env python3
"""Hit rate by turn bucket / inter-turn gap bucket for sharegpt_p8k3_d40.

Two panels: (a) by turn bucket（会话轮次），(b) by gap bucket（轮间空窗）——
rho-cost 的 λ 估计直接作用于 gap 维度：临近回访（10-60s）与深轮次（4+）
命中全面上涨。Only HeterCache bars carry value labels to avoid clutter.
样式沿用 M2/result/quad_m2_d160/figures。Single-run simulation results.
Output: hit_rate_by_turn.{pdf,png}.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "m2_buckets.json")
DATA_LEGACY = os.path.join(HERE, "..", "legacy_pricing", "m2_buckets.json")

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
WORKLOAD = "sharegpt"
PANELS = [("by_turn", "(a) By turn bucket"), ("by_gap", "(b) By inter-turn gap bucket")]


def main():
    with open(DATA) as f:
        data = json.load(f)
    with open(DATA_LEGACY) as f:
        legacy = json.load(f)
    data[WORKLOAD]["heter_cache_legacy"] = legacy[WORKLOAD]["heter_cache"]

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

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)

    arms = data[WORKLOAD]
    n_bars = len(POLICIES)
    width = 0.8 / n_bars

    for ax, (group, title) in zip(axes, PANELS):
        buckets = list(arms["lru"][group].keys())
        for gi, bucket in enumerate(buckets):
            for pi, pol in enumerate(POLICIES):
                cell = arms[pol][group].get(bucket)
                if cell is None or not cell["requests"]:
                    continue
                hr = cell["hit_rate_pct"]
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
                if pol in ("heter_cache", "heter_cache_legacy"):
                    ax.text(
                        x,
                        hr + 1.0,
                        f"{hr:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.5,
                        rotation=90,
                        zorder=4,
                    )
        ax.set_xticks(range(len(buckets)))
        ax.set_xticklabels(buckets, fontsize=7)
        ax.set_xlabel("Bucket")
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 100)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="gray", zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Cache Hit Rate (%)")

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
        out = os.path.join(HERE, f"hit_rate_by_turn.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print("wrote", out)


if __name__ == "__main__":
    main()
