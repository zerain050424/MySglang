"""recencymix 对比图：recency_dominated 数据集 6 臂对照。

数据源：本目录 result/recencymix.json（由远端 run_m2.py 的 m2_summary/m2_buckets 聚合）。
跑法：
    MPLBACKEND=Agg python3 Heter-Bench/recency/plot_recencymix.py
输出：result/recencymix_compare.png
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.join(_HERE, "result", "recencymix.json")
_OUT = os.path.join(_HERE, "result", "recencymix_compare.png")

for fp in ("/home/rain/.fonts/simhei.ttf",):
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ARM_COLOR = {
    "lru": "#7f7f7f",
    "slru": "#ff7f0e",
    "lfu": "#8c564b",
    "s3_fifo": "#9467bd",
    "tlru": "#17becf",
    "heter_cache": "#d62728",
}
ARM_LABEL = {
    "lru": "LRU", "slru": "SLRU", "lfu": "LFU",
    "s3_fifo": "S3-FIFO", "tlru": "TLRU", "heter_cache": "HeterCache",
}


def main() -> None:
    data = json.load(open(_DATA, encoding="utf-8"))
    arms = [a for a in data["arm_order"] if a in data["summary"]]
    summ = data["summary"]
    buckets = data["buckets"]
    cfg = data["config"]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0), dpi=130)
    fig.suptitle(
        f"{data['dataset']} · {len(summ[arms[0]]) and summ[arms[0]]['total_requests']} 请求 · "
        f"cap={cfg['capacity']//1000}k tok · page={cfg['page_size']} · "
        f"prefill={cfg['prefill_tokens_per_s']/1000:.0f}k tok/s",
        fontsize=13, fontweight="bold",
    )
    x = np.arange(len(arms))
    colors = [ARM_COLOR[a] for a in arms]

    # [1] 命中率
    ax = axes[0][0]
    hits = [summ[a]["hit_rate_pct"] for a in arms]
    bars = ax.bar(x, hits, color=colors, width=0.62)
    for b, v in zip(bars, hits):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f}", ha="center", fontsize=8.5)
    ax.set_title("Token 命中率（%）", fontsize=10.5)
    ax.set_ylim(60, max(hits) + 4)
    ax.set_xticks(x, [ARM_LABEL[a] for a in arms], fontsize=8.5, rotation=18)

    # [2] TTFT P50/P90/P99（对数轴）
    ax = axes[0][1]
    w = 0.26
    for i, (key, label) in enumerate(
        (("ttft_p50_ms", "P50"), ("ttft_p90_ms", "P90"), ("ttft_p99_ms", "P99"))
    ):
        vals = [summ[a][key] for a in arms]
        pos = x + (i - 1) * w
        ax.bar(pos, vals, width=w, label=label, color=["#9ecae1", "#4292c6", "#08519c"][i])
        for px, v in zip(pos, vals):
            ax.text(px, v * 1.08, f"{v:.0f}", ha="center", fontsize=7.2, rotation=90)
    ax.set_yscale("log")
    ax.set_title("TTFT 分位（ms，对数轴）", fontsize=10.5)
    ax.set_xticks(x, [ARM_LABEL[a] for a in arms], fontsize=8.5, rotation=18)
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    ax.set_ylim(10, 3000)

    # [3] Goodput vs SLO 阈值
    ax = axes[0][2]
    ths = ["200", "500", "1000", "2000", "5000"]
    for a in arms:
        ys = [summ[a]["goodput_pct"][t] for t in ths]
        ax.plot(range(len(ths)), ys, marker="o", ms=4.5, lw=1.6,
                color=ARM_COLOR[a], label=ARM_LABEL[a])
    ax.set_title("Goodput（TTFT ≤ 阈值 的请求占比 %）", fontsize=10.5)
    ax.set_xticks(range(len(ths)), [f"{t}ms" for t in ths], fontsize=8.5)
    ax.set_ylim(55, 101)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, ncol=2, loc="lower right")

    # [4] 分轮次命中率（横轴=臂，颜色=轮次桶）
    ax = axes[1][0]
    turn_keys = list(next(iter(buckets.values()))["by_turn"].keys())
    turn_palette = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]
    w = 0.14
    for j, k in enumerate(turn_keys):
        vals = [buckets[a]["by_turn"][k]["hit_rate_pct"] for a in arms]
        pos = x + (j - (len(turn_keys) - 1) / 2) * w
        ax.bar(pos, vals, width=w, color=turn_palette[j % len(turn_palette)],
               label=f"turn {k}")
    ax.set_title("按轮次分桶命中率（%）", fontsize=10.5)
    ax.set_xticks(x, [ARM_LABEL[a] for a in arms], fontsize=8.5, rotation=18)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=7.5, ncol=4, loc="upper left")

    # [5] 整链丢失 + 重算 token 占比
    ax = axes[1][1]
    loss = [summ[a]["whole_chain_loss_pct"] for a in arms]
    recompute = [100.0 * summ[a]["recompute_tokens"] / max(1, summ[a]["prompt_tokens"])
                 for a in arms]
    w = 0.38
    b1 = ax.bar(x - w / 2, loss, width=w, color="#d62728", label="整链丢失 %")
    b2 = ax.bar(x + w / 2, recompute, width=w, color="#f2a900", label="重算 token 占 prompt %")
    for bs, vals in ((b1, loss), (b2, recompute)):
        for b, v in zip(bs, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_title("整链丢失 / 重算占比（越低越好）", fontsize=10.5)
    ax.set_xticks(x, [ARM_LABEL[a] for a in arms], fontsize=8.5, rotation=18)
    ax.set_ylim(0, max(max(loss), max(recompute)) * 1.25)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=8)

    # [6] 按来源（gaia/coder/swebench）
    ax = axes[1][2]
    srcs = list(next(iter(buckets.values()))["by_source"].keys())
    src_palette = ["#fdae6b", "#e6550d", "#7f2704"]
    w = 0.18
    for j, s in enumerate(srcs):
        vals = [buckets[a]["by_source"][s]["hit_rate_pct"] for a in arms]
        pos = x + (j - (len(srcs) - 1) / 2) * w
        ax.bar(pos, vals, width=w, color=src_palette[j % len(src_palette)], label=s)
    ax.set_title("按来源分桶命中率（%）", fontsize=10.5)
    ax.set_xticks(x, [ARM_LABEL[a] for a in arms], fontsize=8.5, rotation=18)
    ax.set_ylim(40, 100)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=7.5, ncol=3, loc="upper left")

    # heter 的会话分类附注
    st = summ["heter_cache"].get("session_types", {})
    fig.text(0.995, 0.008,
             "HeterCache 盲测会话分类: " + " / ".join(f"{k}={v}" for k, v in st.items()),
             ha="right", fontsize=8, color="#555555")

    fig.tight_layout(rect=(0, 0.015, 1, 0.965))
    fig.savefig(_OUT, facecolor="white")
    plt.close(fig)
    print("saved:", _OUT)


if __name__ == "__main__":
    main()
