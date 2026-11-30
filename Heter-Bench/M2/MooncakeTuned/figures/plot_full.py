#!/usr/bin/env python3
"""Mooncake tuned (gx2_cap7m) 七臂全景图。

(a) hit% 与 (b) TTFT P50/P90/P99 归一 LRU（log 轴）——OPT 是离线 Belady
上界（LRU 种子 + 3 轮定点迭代），灰柱参考；(c) Goodput@SLO 扫描折线；
(d) 轮间空窗桶命中（LRU 级联删除的暴露区）。
样式沿用 M2/result/quad_m2_d160/figures。
Output: seven_arm_overview.{pdf,png} / by_gap_full.{pdf,png}.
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


def _rc():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.labelsize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "hatch.linewidth": 0.5,
        }
    )


def _bar(ax, x, height, pol, **kw):
    ax.bar(
        x, height, kw.pop("w", 0.9),
        color=COLORS[pol], hatch=HATCHES[pol],
        edgecolor="black", linewidth=0.8, zorder=3, **kw,
    )


def _legend(fig):
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=COLORS[p], hatch=HATCHES[p],
                      edgecolor="black", linewidth=0.8)
        for p in POLICIES
    ]
    fig.legend(
        handles, [LABELS[p] for p in POLICIES],
        loc="upper center", bbox_to_anchor=(0.5, 0.99),
        ncol=7, frameon=False, columnspacing=0.7,
        handlelength=1.2, handletextpad=0.4,
    )


def overview():
    with open(DATA) as f:
        data = json.load(f)
    with open(BUCKETS) as f:
        buckets = json.load(f)
    arms = data[WL]
    _rc()

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.6))
    ax_hit, ax_ttft, ax_gp, ax_gap = axes[0][0], axes[0][1], axes[1][0], axes[1][1]
    width = 0.8 / len(POLICIES)

    # (a) hit%
    for pi, pol in enumerate(POLICIES):
        hr = arms[pol]["hit_rate_pct"]
        x = -0.4 + width * (pi + 0.5)
        _bar(ax_hit, x, hr, pol)
        ax_hit.text(x, hr + 1.0, f"{hr:.1f}", ha="center", va="bottom",
                    fontsize=6.5, rotation=90, zorder=4)
    ax_hit.set_xticks([])
    ax_hit.set_title("(a) Cache hit rate (%)", fontsize=9)
    ax_hit.set_ylim(0, 55)
    ax_hit.set_ylabel("Token Hit Rate (%)")

    # (b) TTFT P50/P90/P99 归一 LRU（log）
    for pi, pol in enumerate(POLICIES):
        for fi, field in enumerate(("ttft_p50_ms", "ttft_p90_ms", "ttft_p99_ms")):
            ratio = arms[pol][field] / arms["lru"][field]
            x = fi - 0.5 + width * (pi + 0.5)
            _bar(ax_ttft, x, ratio, pol)
    for fi in range(3):
        ax_ttft.axhline(1.0, color="gray", linestyle="--", linewidth=0.8,
                        xmin=fi / 3, xmax=(fi + 1) / 3, zorder=1)
    ax_ttft.set_yscale("log")
    ax_ttft.set_ylim(0.06, 2.2)
    ax_ttft.set_yticks([0.1, 0.2, 0.5, 1.0, 2.0])
    ax_ttft.set_yticklabels(["0.1", "0.2", "0.5", "1.0", "2.0"])
    ax_ttft.set_xticks([0 - 0.2, 1 - 0.2, 2 - 0.2])
    ax_ttft.set_xticklabels(["p50 / p90 / p99", "", ""])
    ax_ttft.set_title("(b) TTFT norm. to LRU (log)", fontsize=9)

    # (c) Goodput@SLO 扫描
    for pol in POLICIES:
        gp = arms[pol]["goodput_pct"]
        ys = [gp[k] for k in SLO_KEYS]
        ls = ":" if pol == "opt" else "-"
        ax_gp.plot(range(len(SLO_KEYS)), ys, marker="o", markersize=4,
                   linewidth=1.3, linestyle=ls, color=COLORS[pol],
                   label=LABELS[pol], zorder=3)
    ax_gp.axhline(100.0, color="gray", linestyle="--", linewidth=0.8, zorder=1)
    ax_gp.set_xticks(range(len(SLO_KEYS)))
    ax_gp.set_xticklabels(SLO_KEYS)
    ax_gp.set_xlabel("TTFT SLO threshold [ms]")
    ax_gp.set_title("(c) Goodput@SLO (%)", fontsize=9)
    ax_gp.set_ylim(50, 80)
    ax_gp.yaxis.grid(True, linestyle="--", alpha=0.4, color="gray", zorder=0)
    ax_gp.set_axisbelow(True)
    ax_gp.spines["top"].set_visible(False)
    ax_gp.spines["right"].set_visible(False)

    # (d) 轮间空窗桶命中（by_gap 在 buckets 文件里，不在 summary）
    b_arms = buckets[WL]
    gaps = list(b_arms["lru"]["by_gap"].keys())
    for gi, bucket in enumerate(gaps):
        for pi, pol in enumerate(POLICIES):
            cell = b_arms[pol]["by_gap"].get(bucket)
            if cell is None or not cell["requests"]:
                continue
            hr = cell["hit_rate_pct"]
            x = gi - 0.5 + width * (pi + 0.5)
            _bar(ax_gap, x, hr, pol)
    ax_gap.set_xticks(range(len(gaps)))
    ax_gap.set_xticklabels(gaps)
    ax_gap.set_xlabel("Inter-turn gap bucket")
    ax_gap.set_title("(d) Hit rate by gap bucket (%)", fontsize=9)
    ax_gap.set_ylim(0, 100)
    ax_gap.yaxis.grid(True, linestyle="--", alpha=0.4, color="gray", zorder=0)
    ax_gap.set_axisbelow(True)
    ax_gap.spines["top"].set_visible(False)
    ax_gap.spines["right"].set_visible(False)

    for ax in (ax_hit, ax_gap):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    _legend(fig)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.08, top=0.90,
                        hspace=0.30, wspace=0.18)
    for ext in ("pdf", "png"):
        out = os.path.join(HERE, f"seven_arm_overview.{ext}")
        fig.savefig(out, dpi=300)
        print("wrote", out)


def by_gap_full():
    """轮间空窗桶七臂大图（ heter vs LRU 的级联删除暴露区）。"""
    with open(BUCKETS) as f:
        data = json.load(f)
    arms = data[WL]
    _rc()
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    gaps = list(arms["lru"]["by_gap"].keys())
    width = 0.8 / len(POLICIES)
    for gi, bucket in enumerate(gaps):
        for pi, pol in enumerate(POLICIES):
            cell = arms[pol]["by_gap"].get(bucket)
            if cell is None or not cell["requests"]:
                continue
            hr = cell["hit_rate_pct"]
            x = gi - 0.5 + width * (pi + 0.5)
            _bar(ax, x, hr, pol)
            if pol in ("heter_cache", "opt"):
                ax.text(x, hr + 1.5, f"{hr:.1f}", ha="center", va="bottom",
                        fontsize=6, rotation=90, zorder=4)
    ax.set_xticks(range(len(gaps)))
    ax.set_xticklabels(gaps)
    ax.set_xlabel("Inter-turn gap bucket")
    ax.set_ylabel("Cache Hit Rate (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="gray", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _legend(fig)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.14, top=0.80)
    for ext in ("pdf", "png"):
        out = os.path.join(HERE, f"by_gap_full.{ext}")
        fig.savefig(out, dpi=300)
        print("wrote", out)


if __name__ == "__main__":
    overview()
    by_gap_full()
