#!/usr/bin/env python3
"""最终结论定稿图：三个场景 × 四/五臂 TTFT 尾部对比（P90/P99 归一 LRU）。

(a) ShareGPT p8k3_d40（慢口径，重算主导）：rho-cost vs legacy 定价 vs 三基线
    —— P90 -13.5% / P99 -10.7% vs legacy 的重算敏感优势。
(b) Mooncake 原口径（工业到达强度，cap 4M）：排队主导下 heter 全档最低。
(c) Mooncake gx2_cap7m（到达模型调优后）：P90 -10.7% / P99 -14.2% vs LRU，
    且对最强基线 s3_fifo 保持 P90/P99 双最低。
样式沿用 M2/result/quad_m2_d160/figures。
Output: final_compare.{pdf,png}.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_RESULT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
DATA_SHAREGPT = "/home/rain/MySglang/Heter-Bench/recency/result/sharegpt_p8k3_d40_report/m2_summary.json"
DATA_SHAREGPT_LEGACY = os.path.normpath(os.path.join(
    HERE, "..", "..", "..", "..",
    "recency", "result", "full_p8k3_d40_report_rho", "legacy_pricing", "m2_summary.json",
))
LEGACY_SRC_KEY = "heter_cache"
DATA_MOONCAKE = os.path.join(HERE, "..", "..", "quad_lmcache_report", "m2_summary.json")
DATA_MOONCAKE_GX = os.path.join(HERE, "..", "..", "quad_gx2_cap7m_report", "m2_summary.json")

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
LABELS = {
    "lru": "LRU",
    "lfu": "LFU",
    "s3_fifo": "S3-FIFO",
    "heter_cache_legacy": "HeterCache (legacy)",
    "heter_cache": "HeterCache (rho-cost)",
}

PANELS = [
    ("sharegpt", "ShareGPT (recompute-bound)", ["lru", "lfu", "s3_fifo", "heter_cache_legacy", "heter_cache"], DATA_SHAREGPT, {"heter_cache_legacy": (DATA_SHAREGPT_LEGACY, LEGACY_SRC_KEY)}),
    ("mooncake", "Mooncake (queue-bound, cap 4M)", ["lru", "lfu", "s3_fifo", "heter_cache"], DATA_MOONCAKE, {}),
    ("mooncake_gx2_cap7m", "Mooncake tuned (gap x2, cap 7M)", ["lru", "lfu", "s3_fifo", "heter_cache"], DATA_MOONCAKE_GX, {}),
]


def main():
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

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.9))

    n_bars = 5  # 最多的臂数（sharegpt 含 legacy）
    width = 0.8 / n_bars

    for ax, (wl, title, policies, data_path, extra) in zip(axes, PANELS):
        with open(data_path) as f:
            data = json.load(f)
        arms = dict(data[wl])
        for pol, (path, src_key) in extra.items():
            with open(path) as f:
                arms[pol] = json.load(f)[wl][src_key]

        for pi, pol in enumerate(policies):
            ms = arms[pol]["ttft_p90_ms"]
            mp = arms[pol]["ttft_p99_ms"]
            x90 = -0.5 + width * (pi + 0.5)
            x99 = 0.5 - width * (1 - (pi + 0.5))
            x99 = 0.5 - width + width * (pi + 0.5)
            ax.bar(x90, ms / arms["lru"]["ttft_p90_ms"], width * 0.9,
                   color=COLORS[pol], hatch=HATCHES[pol], edgecolor="black",
                   linewidth=0.8, zorder=3)
            ax.bar(x99, mp / arms["lru"]["ttft_p99_ms"], width * 0.9,
                   color=COLORS[pol], hatch=HATCHES[pol], edgecolor="black",
                   linewidth=0.8, zorder=3, alpha=0.55)
            for x, v, raw in ((x90, ms / arms["lru"]["ttft_p90_ms"], ms),
                              (x99, mp / arms["lru"]["ttft_p99_ms"], mp)):
                ax.text(x, v * 1.02, f"{raw:.0f}" if raw >= 100 else f"{raw:.1f}",
                        ha="center", va="bottom", fontsize=5.8, rotation=90, zorder=4)

        ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, zorder=1)
        ax.set_xticks([-0.25, 0.25])
        ax.set_xticklabels(["p90", "p99"])
        ax.set_title(title, fontsize=8.5)
        ax.set_yscale("log")
        max_ratio = max(
            arms[pol][f] / arms["lru"][f]
            for pol in policies for f in ("ttft_p90_ms", "ttft_p99_ms")
        )
        ax.set_ylim(0.05, max(2.5, max_ratio * 1.15))
        ax.set_yticks([0.1, 0.2, 0.5, 1.0, 2.0])
        ax.set_yticklabels(["0.1", "0.2", "0.5", "1.0", "2.0"])
        ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="gray", zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("TTFT (norm. to LRU, log)")
    axes[0].text(
        0.02, 0.94, "solid = p90   faded = p99",
        transform=axes[0].transAxes, fontsize=6.5, color="dimgray",
    )

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=COLORS[p], hatch=HATCHES[p],
                      edgecolor="black", linewidth=0.8)
        for p in ("lru", "lfu", "s3_fifo", "heter_cache_legacy", "heter_cache")
    ]
    fig.legend(
        handles,
        [LABELS[p] for p in ("lru", "lfu", "s3_fifo", "heter_cache_legacy", "heter_cache")],
        loc="upper center", bbox_to_anchor=(0.5, 0.99),
        ncol=5, frameon=False, columnspacing=0.9,
        handlelength=1.4, handletextpad=0.5,
    )

    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.11, top=0.80, wspace=0.10)
    for ext in ("pdf", "png"):
        out = os.path.join(HERE, f"final_compare.{ext}")
        fig.savefig(out, dpi=300)
        print("wrote", out)


if __name__ == "__main__":
    main()
