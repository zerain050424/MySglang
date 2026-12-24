#!/usr/bin/env python3
"""Mooncake tuned (gx2_cap7m) 七臂三图，结构对齐 M2/result/quad_lmcache_report/figures。

ttft_compare：1x3，TTFT p50/p90/p99 绝对毫秒值（log 轴），柱顶标毫秒值；
hit_rate_by_turn：1x2，turn 桶 + gap 桶命中率（仅 HeterCache/OPT 标值）；
goodput_source：1x2，Goodput@SLO 折线（1000ms 处 LRU vs Heter 标注）
+ source 桶命中率。
OPT 是离线 Belady 上界（LRU 种子 + 3 轮定点迭代），灰柱/虚线参考。
Output: ttft_compare / hit_rate_by_turn / goodput_source .{pdf,png}.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "report", "m2_summary.json")
BUCKETS = os.path.join(HERE, "..", "report", "m2_buckets.json")

WL = "mooncake_gx2_cap7m"
WL_LABEL = "Mooncake gx2 cap7m"
POLICIES = ["lru", "tlru", "lfu", "slru", "s3_fifo", "heter_cache", "opt"]
LABELS = {
    "lru": "LRU",
    "tlru": "TLRU",
    "lfu": "LFU",
    "slru": "SLRU",
    "s3_fifo": "S3-FIFO",
    "heter_cache": "HeterCache",
    "opt": "OPT (offline)",
}
COLORS = {
    "lru": "#9AC9DB",
    "tlru": "#8C564B",
    "lfu": "#E69F00",
    "slru": "#CC79A7",
    "s3_fifo": "#009E73",
    "heter_cache": "#C82423",
    "opt": "#DDDDDD",
}
HATCHES = {
    "lru": "",
    "tlru": "///",
    "lfu": "xxx",
    "slru": "+++",
    "s3_fifo": "...",
    "heter_cache": "",
    "opt": "xx",
}
SLO_KEYS = ["200", "500", "1000", "2000", "5000"]
SOURCES = ["conversation", "toolagent"]
LABEL_ARMS = ("heter_cache", "opt")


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


def _bar(ax, x, height, pol, width):
    ax.bar(
        x,
        height,
        width * 0.92,
        color=COLORS[pol],
        hatch=HATCHES[pol],
        edgecolor="black",
        linewidth=0.8,
        zorder=3,
    )


def _grid(ax):
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="gray", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _legend(fig, ncol):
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
        ncol=ncol,
        frameon=False,
        columnspacing=0.9,
        handlelength=1.4,
        handletextpad=0.5,
    )


def _save(fig, name, **adjust):
    fig.subplots_adjust(**adjust)
    for ext in ("pdf", "png"):
        out = os.path.join(HERE, f"{name}.{ext}")
        fig.savefig(out, dpi=300)
        print("wrote", out)


def ttft_compare():
    with open(DATA) as f:
        arms = json.load(f)[WL]
    _rc()

    panels = [
        ("ttft_p50_ms", "(a) TTFT p50"),
        ("ttft_p90_ms", "(b) TTFT p90"),
        ("ttft_p99_ms", "(c) TTFT p99"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.8), sharey=True)
    width = 0.8 / len(POLICIES)

    for ax, (field, title) in zip(axes, panels):
        for pi, pol in enumerate(POLICIES):
            ms = arms[pol][field]
            x = -0.4 + width * (pi + 0.5)
            _bar(ax, x, ms, pol, width)
            ax.text(
                x,
                ms * 1.06,
                f"{ms:.0f}" if ms >= 100 else f"{ms:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
                zorder=4,
            )
        ax.set_xticks([0])
        ax.set_xticklabels([WL_LABEL])
        ax.set_title(title, fontsize=9)
        ax.set_yscale("log")
        ax.set_ylim(40, 15000)
        ax.set_yticks([100, 1000, 5000])
        ax.set_yticklabels(["100", "1000", "5000"])
        _grid(ax)

    axes[0].set_ylabel("TTFT (ms, log)")
    _legend(fig, ncol=7)
    _save(fig, "ttft_compare", left=0.06, right=0.99, bottom=0.12, top=0.80,
          wspace=0.06)


def hit_rate_by_turn():
    with open(BUCKETS) as f:
        arms = json.load(f)[WL]
    _rc()

    panels = [("by_turn", "(a) By turn bucket"), ("by_gap", "(b) By inter-turn gap bucket")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    width = 0.8 / len(POLICIES)

    for ax, (group, title) in zip(axes, panels):
        buckets = list(arms["lru"][group].keys())
        for gi, bucket in enumerate(buckets):
            for pi, pol in enumerate(POLICIES):
                cell = arms[pol][group].get(bucket)
                if cell is None or not cell["requests"]:
                    continue
                hr = cell["hit_rate_pct"]
                x = gi - 0.4 + width * (pi + 0.5)
                _bar(ax, x, hr, pol, width)
                if pol in LABEL_ARMS:
                    ax.text(
                        x,
                        hr + 1.5,
                        f"{hr:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=6,
                        rotation=90,
                        zorder=4,
                    )
        ax.set_xticks(range(len(buckets)))
        ax.set_xticklabels(buckets, fontsize=7)
        ax.set_xlabel("Bucket")
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 100)
        _grid(ax)

    axes[0].set_ylabel("Cache Hit Rate (%)")
    _legend(fig, ncol=4)
    _save(fig, "hit_rate_by_turn", left=0.08, right=0.99, bottom=0.14, top=0.74,
          wspace=0.08)


def goodput_source():
    with open(DATA) as f:
        arms = json.load(f)[WL]
    with open(BUCKETS) as f:
        src_arms = json.load(f)[WL]
    _rc()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8))

    # (a) Goodput@SLO 扫描（折线，OPT 虚线表离线界）
    for pol in POLICIES:
        gp = arms[pol]["goodput_pct"]
        ys = [gp[k] for k in SLO_KEYS]
        ax1.plot(
            range(len(SLO_KEYS)),
            ys,
            marker="o",
            markersize=4,
            linewidth=1.4,
            linestyle=":" if pol == "opt" else "-",
            color=COLORS[pol],
            label=LABELS[pol],
            zorder=3,
        )
    ax1.axhline(100.0, color="gray", linestyle="--", linewidth=0.8, zorder=1)
    ax1.set_xticks(range(len(SLO_KEYS)))
    ax1.set_xticklabels(SLO_KEYS)
    ax1.set_xlabel("TTFT SLO threshold [ms]")
    ax1.set_title("(a) Goodput@SLO (%)", fontsize=9)
    ax1.set_ylim(30, 105)
    ax1.set_ylabel("Requests within SLO (%)")
    _grid(ax1)
    ax1.annotate(
        f"LRU {arms['lru']['goodput_pct']['1000']:.1f}%\nvs Heter {arms['heter_cache']['goodput_pct']['1000']:.1f}%",
        xy=(2, arms["lru"]["goodput_pct"]["1000"]),
        xytext=(2.15, 36),
        fontsize=6.5,
        arrowprops=dict(arrowstyle="-", color="gray", lw=0.6),
    )

    # (b) By source 命中率（仅 HeterCache/OPT 标值，七臂全标会叠字）
    width = 0.8 / len(POLICIES)
    for gi, src in enumerate(SOURCES):
        for pi, pol in enumerate(POLICIES):
            hr = src_arms[pol]["by_source"][src]["hit_rate_pct"]
            x = gi - 0.4 + width * (pi + 0.5)
            _bar(ax2, x, hr, pol, width)
            if pol in LABEL_ARMS:
                ax2.text(
                    x,
                    hr + 1.2,
                    f"{hr:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6,
                    rotation=90,
                    zorder=4,
                )
    ax2.set_xticks(range(len(SOURCES)))
    ax2.set_xticklabels([s.capitalize() for s in SOURCES])
    ax2.set_title("(b) Hit rate by source (%)", fontsize=9)
    ax2.set_ylim(0, 60)
    ax2.set_ylabel("Token Hit Rate (%)")
    _grid(ax2)

    _legend(fig, ncol=4)
    _save(fig, "goodput_source", left=0.08, right=0.99, bottom=0.14, top=0.74,
          wspace=0.22)


if __name__ == "__main__":
    ttft_compare()
    hit_rate_by_turn()
    goodput_source()
