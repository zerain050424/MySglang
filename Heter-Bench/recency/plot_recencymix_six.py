#!/usr/bin/env python3
"""recency_dominated 六张单图（样式对齐 MIXSCALETRACE/heter_omni_mix_report/figures）。

数据源：Heter-Bench/recency/result/recencymix.json（远端 run_m2 的 summary/buckets 聚合）。
输出：result/figures/{recency_hit_rate,recency_ttft,recency_goodput_slo,
        recency_hit_by_turn,recency_whole_chain_loss,recency_hit_by_source}.{pdf,png}

跑法：
    MPLBACKEND=Agg python3 Heter-Bench/recency/plot_recencymix_six.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "result", "recencymix.json")
OUTDIR = os.path.join(HERE, "result", "figures")

POLICIES = ["lru", "tlru", "lfu", "slru", "s3_fifo", "heter_cache", "opt"]
LABELS = {
    "lru": "LRU",
    "tlru": "TLRU",
    "lfu": "LFU",
    "slru": "SLRU",
    "s3_fifo": "S3-FIFO",
    "heter_cache": "HeterCache",
    "opt": "OPT",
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
    "opt": "",
}
SLO_KEYS = ["200", "500", "1000", "2000", "5000"]


def _fmt_ttft(ms: float) -> str:
    if ms >= 1000.0:
        return f"{ms / 1000.0:.1f}s"
    return f"{ms:.0f}" if ms >= 100 else f"{ms:.1f}"


def _setup():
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


def _legend(fig):
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=COLORS[p], hatch=HATCHES[p],
                      edgecolor="black", linewidth=0.8)
        for p in POLICIES
    ]
    fig.legend(
        handles, [LABELS[p] for p in POLICIES], loc="upper center",
        bbox_to_anchor=(0.5, 0.99), ncol=len(POLICIES), frameon=False,
        columnspacing=0.9, handlelength=1.4, handletextpad=0.5,
    )


def _despine(ax):
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="gray", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save(fig, name, *, left=0.10, right=0.99, bottom=0.16, top=0.76):
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    os.makedirs(OUTDIR, exist_ok=True)
    for ext in ("pdf", "png"):
        out = os.path.join(OUTDIR, f"{name}.{ext}")
        fig.savefig(out, dpi=300)
        print("wrote", out)
    plt.close(fig)


def fig_hit_rate(summ, meta):
    fig, ax = plt.subplots(figsize=(5.6, 2.85))
    x = range(len(POLICIES))
    for i, p in enumerate(POLICIES):
        v = summ[p]["hit_rate_pct"]
        ax.bar(i, v, 0.72, color=COLORS[p], hatch=HATCHES[p], edgecolor="black",
               linewidth=0.8, zorder=3)
        ax.text(i, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5,
                rotation=90, zorder=4)
    ax.set_xticks(list(x))
    ax.set_xticklabels([LABELS[p] for p in POLICIES])
    ax.set_ylabel("Token Hit Rate (%)")
    ax.set_title("Token hit rate (%)", fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    _despine(ax)
    _legend(fig)
    _save(fig, "recency_hit_rate")


def fig_ttft(summ, meta):
    panels = [("ttft_p50_ms", "TTFT p50", 0), ("ttft_p90_ms", "TTFT p90", 1),
              ("ttft_p99_ms", "TTFT p99", 2)]
    fig, ax = plt.subplots(figsize=(5.8, 2.85))
    n_bars = len(POLICIES)
    width = 0.8 / n_bars
    for gi, (field, _title, _i) in enumerate(panels):
        base = summ["lru"][field]
        for pi, p in enumerate(POLICIES):
            ms = summ[p][field]
            ratio = ms / base
            xx = gi - 0.4 + width * (pi + 0.5)
            ax.bar(xx, ratio, width * 0.92, color=COLORS[p], hatch=HATCHES[p],
                   edgecolor="black", linewidth=0.8, zorder=3)
            ax.text(xx, ratio * 1.12, _fmt_ttft(ms), ha="center", va="bottom",
                    fontsize=6.5, rotation=90, zorder=4)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, zorder=1)
    ax.set_xticks(range(len(panels)))
    ax.set_xticklabels([t for _f, t, _i in panels])
    ax.set_ylabel("TTFT (norm. to LRU, log)")
    ax.set_title("TTFT percentiles (ms, annotated; bar = ratio to LRU)", fontsize=9)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 30)
    ax.set_yticks([0.5, 1.0, 2.0, 5.0, 10.0])
    ax.set_yticklabels(["0.5", "1.0", "2.0", "5.0", "10.0"])
    _despine(ax)
    _legend(fig)
    _save(fig, "recency_ttft")


def fig_goodput(summ, meta):
    fig, ax = plt.subplots(figsize=(5.6, 2.85))
    for p in POLICIES:
        gp = summ[p]["goodput_pct"]
        ax.plot(range(len(SLO_KEYS)), [gp[k] for k in SLO_KEYS], marker="o",
                markersize=4, linewidth=1.4, color=COLORS[p], label=LABELS[p],
                zorder=3)
    ax.set_xticks(range(len(SLO_KEYS)))
    ax.set_xticklabels(SLO_KEYS)
    ax.set_xlabel("TTFT SLO threshold [ms]")
    ax.set_ylabel("Requests within SLO (%)")
    ax.set_title("Goodput@SLO (%)", fontsize=9)
    ax.set_ylim(55, 101)
    _despine(ax)
    ax.annotate(
        f"@200ms LRU {summ['lru']['goodput_pct']['200']:.1f}%\n"
        f"vs Heter {summ['heter_cache']['goodput_pct']['200']:.1f}%",
        xy=(0, summ["heter_cache"]["goodput_pct"]["200"]),
        xytext=(1.35, 62.5), fontsize=6.5,
        arrowprops=dict(arrowstyle="-", color="gray", lw=0.6),
    )
    _legend(fig)
    _save(fig, "recency_goodput_slo")


def fig_by_turn(buckets, meta):
    fig, ax = plt.subplots(figsize=(5.8, 2.85))
    keys = list(buckets["lru"]["by_turn"].keys())
    n_bars = len(POLICIES)
    width = 0.8 / n_bars
    for gi, k in enumerate(keys):
        for pi, p in enumerate(POLICIES):
            cell = buckets[p]["by_turn"][k]
            hr = cell["hit_rate_pct"]
            xx = gi - 0.4 + width * (pi + 0.5)
            ax.bar(xx, hr, width * 0.92, color=COLORS[p], hatch=HATCHES[p],
                   edgecolor="black", linewidth=0.8, zorder=3)
            if p == "heter_cache" and hr > 0:
                ax.text(xx, hr + 1.5, f"{hr:.1f}", ha="center", va="bottom",
                        fontsize=6.5, rotation=90, zorder=4)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([f"turn {k}" for k in keys], fontsize=7)
    ax.set_xlabel("Turn bucket")
    ax.set_ylabel("Cache Hit Rate (%)")
    ax.set_title("Hit rate by turn bucket (%)", fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    _despine(ax)
    _legend(fig)
    _save(fig, "recency_hit_by_turn")


def fig_loss(summ, meta):
    fig, ax = plt.subplots(figsize=(5.6, 2.85))
    metrics = ["Whole-chain loss %", "Recompute share %"]
    vals = {
        metrics[0]: {p: summ[p]["whole_chain_loss_pct"] for p in POLICIES},
        metrics[1]: {
            p: 100.0 * summ[p]["recompute_tokens"] / max(1, summ[p]["prompt_tokens"])
            for p in POLICIES
        },
    }
    n_bars = len(POLICIES)
    width = 0.8 / n_bars
    for gi, m in enumerate(metrics):
        for pi, p in enumerate(POLICIES):
            v = vals[m][p]
            xx = gi - 0.4 + width * (pi + 0.5)
            ax.bar(xx, v, width * 0.92, color=COLORS[p], hatch=HATCHES[p],
                   edgecolor="black", linewidth=0.8, zorder=3)
            ax.text(xx, v + 0.5, f"{v:.1f}", ha="center", va="bottom",
                    fontsize=6.5, rotation=90, zorder=4)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metrics, fontsize=7)
    ax.set_ylabel("Percent (%)")
    ax.set_title("Whole-chain loss / recompute share (%)", fontsize=9)
    ax.set_ylim(0, 36)
    _despine(ax)
    _legend(fig)
    _save(fig, "recency_whole_chain_loss")


def fig_by_source(buckets, meta):
    fig, ax = plt.subplots(figsize=(5.8, 2.85))
    keys = list(buckets["lru"]["by_source"].keys())
    n_bars = len(POLICIES)
    width = 0.8 / n_bars
    for gi, k in enumerate(keys):
        for pi, p in enumerate(POLICIES):
            hr = buckets[p]["by_source"][k]["hit_rate_pct"]
            xx = gi - 0.4 + width * (pi + 0.5)
            ax.bar(xx, hr, width * 0.92, color=COLORS[p], hatch=HATCHES[p],
                   edgecolor="black", linewidth=0.8, zorder=3)
            if p == "heter_cache":
                ax.text(xx, hr + 1.5, f"{hr:.1f}", ha="center", va="bottom",
                        fontsize=6.5, rotation=90, zorder=4)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys, fontsize=8)
    ax.set_xlabel("Workload source")
    ax.set_ylabel("Token Hit Rate (%)")
    ax.set_title("Hit rate by workload source (%)", fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    _despine(ax)
    _legend(fig)
    _save(fig, "recency_hit_by_source")


def main():
    with open(DATA, encoding="utf-8") as f:
        data = json.load(f)
    _setup()
    summ, buckets, meta = data["summary"], data["buckets"], data
    fig_hit_rate(summ, meta)
    fig_ttft(summ, meta)
    fig_goodput(summ, meta)
    fig_by_turn(buckets, meta)
    fig_loss(summ, meta)
    fig_by_source(buckets, meta)


if __name__ == "__main__":
    main()
