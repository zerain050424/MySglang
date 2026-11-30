#!/usr/bin/env python3
"""mooncake_gx2_cap7m（轮间隔 x2 + cap 7M）四臂对比图——到达模型调优后的
TTFT 差距最大化配置：LRU P90 3227 -> HeterCache 2882（-10.7%）、
P99 8258 -> 7087（-14.2%）、Goodput@1s 61.4 -> 65.0（+3.6pp）。

样式沿用 M2/result/quad_m2_d160/figures。
Output: ttft_compare.{pdf,png} / hit_rate_by_gap.{pdf,png}.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "m2_summary.json")
BUCKETS = os.path.join(HERE, "..", "m2_buckets.json")

POLICIES = ["lru", "lfu", "s3_fifo", "heter_cache"]
LABELS = {
    "lru": "LRU",
    "lfu": "LFU",
    "s3_fifo": "S3-FIFO",
    "heter_cache": "HeterCache",
}
COLORS = {
    "lru": "#9AC9DB",
    "lfu": "#E69F00",
    "s3_fifo": "#009E73",
    "heter_cache": "#C82423",
}
HATCHES = {
    "lru": "",
    "lfu": "xxx",
    "s3_fifo": "...",
    "heter_cache": "",
}
WL = "mooncake_gx2_cap7m"
WL_LABEL = "Mooncake (gap x2, cap 7M)"


def _rc():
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


def _legend(fig_or_ax, ncol):
    handles = [
        plt.Rectangle(
            (0, 0), 1, 1,
            facecolor=COLORS[p], hatch=HATCHES[p],
            edgecolor="black", linewidth=0.8,
        )
        for p in POLICIES
    ]
    fig_or_ax.legend(
        handles, [LABELS[p] for p in POLICIES],
        loc="upper center", bbox_to_anchor=(0.5, 0.99),
        ncol=ncol, frameon=False, columnspacing=0.9,
        handlelength=1.4, handletextpad=0.5,
    )


def ttft():
    with open(DATA) as f:
        data = json.load(f)
    arms = data[WL]
    _rc()
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.8), sharey=True)
    width = 0.8 / len(POLICIES)
    panels = [
        ("ttft_p50_ms", "(a) TTFT p50"),
        ("ttft_p90_ms", "(b) TTFT p90"),
        ("ttft_p99_ms", "(c) TTFT p99"),
    ]
    for ax, (field, title) in zip(axes, panels):
        base = arms["lru"][field]
        for pi, pol in enumerate(POLICIES):
            ms = arms[pol][field]
            x = -0.4 + width * (pi + 0.5)
            ax.bar(x, ms / base, width * 0.92, color=COLORS[pol],
                   hatch=HATCHES[pol], edgecolor="black", linewidth=0.8, zorder=3)
            ax.text(x, (ms / base) * 1.03, f"{ms:.0f}" if ms >= 100 else f"{ms:.1f}",
                    ha="center", va="bottom", fontsize=6.5, rotation=90, zorder=4)
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, zorder=1)
        ax.set_xticks([0])
        ax.set_xticklabels([WL_LABEL], fontsize=7)
        ax.set_title(title, fontsize=9)
        ax.set_yscale("log")
        ax.set_ylim(0.42, 1.8)
        ax.set_yticks([0.5, 0.7, 0.9, 1.0, 1.2, 1.5])
        ax.set_yticklabels(["0.5", "0.7", "0.9", "1.0", "1.2", "1.5"])
        ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="gray", zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("TTFT (norm. to LRU, log)")
    _legend(fig, len(POLICIES))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.12, top=0.80, wspace=0.06)
    for ext in ("pdf", "png"):
        out = os.path.join(HERE, f"ttft_compare.{ext}")
        fig.savefig(out, dpi=300)
        print("wrote", out)


def buckets():
    with open(BUCKETS) as f:
        data = json.load(f)
    arms = data[WL]
    _rc()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    width = 0.8 / len(POLICIES)
    panels = [("by_turn", "(a) By turn bucket"), ("by_gap", "(b) By inter-turn gap bucket")]
    for ax, (group, title) in zip(axes, panels):
        buckets = list(arms["lru"][group].keys())
        for gi, bucket in enumerate(buckets):
            for pi, pol in enumerate(POLICIES):
                cell = arms[pol][group].get(bucket)
                if cell is None or not cell["requests"]:
                    continue
                hr = cell["hit_rate_pct"]
                x = gi - 0.4 + width * (pi + 0.5)
                ax.bar(x, hr, width * 0.92, color=COLORS[pol],
                       hatch=HATCHES[pol], edgecolor="black", linewidth=0.8, zorder=3)
                if pol == "heter_cache":
                    ax.text(x, hr + 1.5, f"{hr:.1f}", ha="center", va="bottom",
                            fontsize=6.5, rotation=90, zorder=4)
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
    _legend(fig, len(POLICIES))
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.14, top=0.78, wspace=0.08)
    for ext in ("pdf", "png"):
        out = os.path.join(HERE, f"hit_rate_by_turn.{ext}")
        fig.savefig(out, dpi=300)
        print("wrote", out)


if __name__ == "__main__":
    ttft()
    buckets()
