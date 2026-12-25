#!/usr/bin/env python3
"""ACM TACO (acmsmall) / 顶会风格 Evaluation 统一绘图样式与配色库。

对齐 `/home/rain/write/taco-paper/figs/figstyle.mplstyle` 与 `FIGURE_PIPELINE.md`：
- 版心物理尺寸：单栏 `5.48 in` (`395.82 pt`)，半栏约 `2.68 in`；按最终物理尺寸成图，保证 8 pt / 7 pt 字号所见即所得。
- 字体规范：Linux Libertine O 衬线体 + Type-42 TrueType 嵌入（无 Type-3 位图字体）。
- 视觉层级：Hero + Muted-Baseline（突出 `HeterCache` 与 `Belady OPT`），Okabe-Ito 色盲安全色板 + 独立线型/标记/柱状斜纹，保证 TACO 纸质版灰度印刷可辨。
- 双盲合规：导出 PDF 时清空 `Author` / `Creator` / `Title` 元数据。
"""
from __future__ import annotations

import pathlib
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 1. ACM TACO (acmsmall) 物理尺寸预设
# ---------------------------------------------------------------------------
TACO_TEXTWIDTH_IN: float = 5.48
TACO_HALFWIDTH_IN: float = 2.68

FIGSIZE_1X1: Tuple[float, float] = (3.40, 2.20)
FIGSIZE_1X2: Tuple[float, float] = (5.48, 2.15)
FIGSIZE_1X3: Tuple[float, float] = (5.48, 1.95)
FIGSIZE_2X2: Tuple[float, float] = (5.48, 3.60)
FIGSIZE_2X3: Tuple[float, float] = (5.48, 3.45)

DEFAULT_MPLSTYLE_PATH = pathlib.Path("/home/rain/write/taco-paper/figs/figstyle.mplstyle")

# 与 figs/figstyle.mplstyle 完全对齐的兜底 rcParams
TACO_RCPARAMS: Dict[str, Any] = {
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "lines.linewidth": 1.2,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "grid.linewidth": 0.4,
    "font.family": "serif",
    "font.serif": ["Linux Libertine O", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "custom",
    "mathtext.it": "Linux Libertine O:italic",
    "mathtext.rm": "Linux Libertine O",
    "mathtext.bf": "Linux Libertine O:bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "legend.frameon": False,
    "axes.grid": True,
    "grid.alpha": 0.35,
}

# ---------------------------------------------------------------------------
# 2. 7 策略臂视觉编码表（Hero + Muted-Baseline，Okabe-Ito + 灰度双编码）
# ---------------------------------------------------------------------------
ARM_ORDER: Tuple[str, ...] = (
    "heter_cache",
    "opt",
    "lru",
    "slru",
    "lfu",
    "tlru",
    "fifo",
)

ARM_STYLES: Dict[str, Dict[str, Any]] = {
    "heter_cache": {
        "label": "HeterCache",
        "color": "#0072B2",
        "edgecolor": "#004C77",
        "linestyle": "-",
        "linewidth": 1.8,
        "marker": "o",
        "markersize": 4.2,
        "markerfacecolor": "#0072B2",
        "markeredgecolor": "#004C77",
        "hatch": "",
        "alpha": 1.0,
        "zorder": 5,
    },
    "opt": {
        "label": "Belady OPT",
        "color": "#222222",
        "edgecolor": "#111111",
        "linestyle": "--",
        "linewidth": 1.3,
        "marker": "D",
        "markersize": 3.6,
        "markerfacecolor": "white",
        "markeredgecolor": "#222222",
        "hatch": "..",
        "alpha": 0.95,
        "zorder": 4,
    },
    "lru": {
        "label": "LRU",
        "color": "#D55E00",
        "edgecolor": "#8C3D00",
        "linestyle": "-",
        "linewidth": 1.2,
        "marker": "s",
        "markersize": 3.6,
        "markerfacecolor": "white",
        "markeredgecolor": "#D55E00",
        "hatch": "///",
        "alpha": 0.92,
        "zorder": 3,
    },
    "slru": {
        "label": "SLRU",
        "color": "#009E73",
        "edgecolor": "#006B4E",
        "linestyle": "-.",
        "linewidth": 1.1,
        "marker": "^",
        "markersize": 3.8,
        "markerfacecolor": "white",
        "markeredgecolor": "#009E73",
        "hatch": "\\\\\\",
        "alpha": 0.90,
        "zorder": 2,
    },
    "lfu": {
        "label": "LFU",
        "color": "#E69F00",
        "edgecolor": "#9A6900",
        "linestyle": ":",
        "linewidth": 1.2,
        "marker": "v",
        "markersize": 3.8,
        "markerfacecolor": "white",
        "markeredgecolor": "#E69F00",
        "hatch": "xxx",
        "alpha": 0.90,
        "zorder": 2,
    },
    "tlru": {
        "label": "T-LRU",
        "color": "#CC79A7",
        "edgecolor": "#8A4B6E",
        "linestyle": (0, (3, 1, 1, 1)),
        "linewidth": 1.1,
        "marker": "P",
        "markersize": 3.8,
        "markerfacecolor": "white",
        "markeredgecolor": "#CC79A7",
        "hatch": "---",
        "alpha": 0.90,
        "zorder": 2,
    },
    "fifo": {
        "label": "FIFO",
        "color": "#56B4E9",
        "edgecolor": "#2B7AA6",
        "linestyle": (0, (4, 2)),
        "linewidth": 1.0,
        "marker": "X",
        "markersize": 3.6,
        "markerfacecolor": "white",
        "markeredgecolor": "#56B4E9",
        "hatch": "+++",
        "alpha": 0.88,
        "zorder": 2,
    },
}

# ---------------------------------------------------------------------------
# 3. 消融实验（Fig 11）与微观机理遥测（Fig 12）专用色板
# ---------------------------------------------------------------------------
ABLATION_ORDER: Tuple[str, ...] = (
    "full",
    "wo_ghost_split",
    "wo_depth_cost",
    "wo_survival_priv",
    "wo_dynamic_revocation",
)

ABLATION_STYLES: Dict[str, Dict[str, Any]] = {
    "full": {
        "label": "Full HeterCache",
        "color": "#0072B2",
        "edgecolor": "#004C77",
        "hatch": "",
        "zorder": 4,
    },
    "wo_ghost_split": {
        "label": "w/o Ghost Split",
        "color": "#56B4E9",
        "edgecolor": "#2B7AA6",
        "hatch": "///",
        "zorder": 3,
    },
    "wo_depth_cost": {
        "label": "w/o Depth Cost",
        "color": "#009E73",
        "edgecolor": "#006B4E",
        "hatch": "\\\\\\",
        "zorder": 3,
    },
    "wo_survival_priv": {
        "label": "w/o Survival Priv.",
        "color": "#E69F00",
        "edgecolor": "#9A6900",
        "hatch": "xxx",
        "zorder": 3,
    },
    "wo_dynamic_revocation": {
        "label": "w/o Dyn. Revoc.",
        "color": "#D55E00",
        "edgecolor": "#8C3D00",
        "hatch": "...",
        "zorder": 3,
    },
}

TELEMETRY_STYLES: Dict[str, Dict[str, Any]] = {
    "stage0_trans": {
        "label": "Stage 0: Transient",
        "color": "#56B4E9",
        "edgecolor": "#2B7AA6",
        "hatch": "///",
    },
    "stage0_aged": {
        "label": "Stage 0: Aged/Expired",
        "color": "#999999",
        "edgecolor": "#444444",
        "hatch": "...",
    },
    "stage1_priv": {
        "label": "Stage 1: Private",
        "color": "#0072B2",
        "edgecolor": "#004C77",
        "hatch": "",
    },
    "stage1_shared": {
        "label": "Stage 1: Shared",
        "color": "#009E73",
        "edgecolor": "#006B4E",
        "hatch": "\\\\\\",
    },
    "ghost_promoted": {
        "label": "Ghost: Promoted",
        "color": "#D55E00",
        "edgecolor": "#8C3D00",
        "hatch": "",
    },
    "ghost_kept_trans": {
        "label": "Ghost: Kept Transient",
        "color": "#E69F00",
        "edgecolor": "#9A6900",
        "hatch": "xxx",
    },
}


# ---------------------------------------------------------------------------
# 4. Matplotlib 辅助函数（延迟导入 matplotlib，纯 Python 环境亦可安全导入本模块）
# ---------------------------------------------------------------------------
def apply_taco_style(mplstyle_path: Optional[pathlib.Path] = None) -> None:
    """加载 `figstyle.mplstyle`；若路径不存在则回退到内置 `TACO_RCPARAMS`。"""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    path = pathlib.Path(mplstyle_path) if mplstyle_path is not None else DEFAULT_MPLSTYLE_PATH
    if path.is_file():
        plt.style.use(str(path))
    else:
        mpl.rcParams.update(TACO_RCPARAMS)


def style_ax(ax: Any, *, grid_axis: Optional[str] = "y", despine: bool = True) -> Any:
    """统一坐标轴样式：去顶/右边框、浅色虚线网格、细刻度线。"""
    if despine:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(axis="both", which="major", direction="out", width=0.6, length=3.0)

    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.4, alpha=0.30, zorder=0)
        if grid_axis == "y":
            ax.grid(False, axis="x")
        elif grid_axis == "x":
            ax.grid(False, axis="y")
    else:
        ax.grid(False)
    return ax


def line_kwargs(arm: str, *, show_markers: bool = True, **overrides: Any) -> Dict[str, Any]:
    """返回可直接解包传给 `ax.plot(...)` 的样式参数字典。"""
    st = ARM_STYLES[arm]
    kw: Dict[str, Any] = {
        "label": st["label"],
        "color": st["color"],
        "linestyle": st["linestyle"],
        "linewidth": st["linewidth"],
        "alpha": st["alpha"],
        "zorder": st["zorder"],
    }
    if show_markers:
        kw.update(
            {
                "marker": st["marker"],
                "markersize": st["markersize"],
                "markerfacecolor": st["markerfacecolor"],
                "markeredgecolor": st["markeredgecolor"],
                "markeredgewidth": 0.8,
            }
        )
    kw.update(overrides)
    return kw


def bar_kwargs(arm: str, **overrides: Any) -> Dict[str, Any]:
    """返回可直接解包传给 `ax.bar(...)` 的样式参数字典（含灰度印刷纹理）。"""
    st = ARM_STYLES[arm]
    kw: Dict[str, Any] = {
        "label": st["label"],
        "color": st["color"],
        "edgecolor": st["edgecolor"],
        "linewidth": 0.7,
        "hatch": st["hatch"],
        "alpha": st["alpha"],
        "zorder": st["zorder"],
    }
    kw.update(overrides)
    return kw


def add_shared_legend(
    fig: Any,
    handles: Optional[Sequence[Any]] = None,
    labels: Optional[Sequence[str]] = None,
    *,
    ncol: int = 4,
    y: float = 1.02,
    fontsize: float = 7.0,
) -> Any:
    """在多子图顶部居中放置无边框共享图例。"""
    if handles is None or labels is None:
        axes = fig.get_axes()
        if not axes:
            return None
        handles, labels = axes[0].get_legend_handles_labels()
    return fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        fontsize=fontsize,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.1,
        handletextpad=0.45,
    )


def annotate_gain(
    ax: Any,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    text: str,
    *,
    color: str = "#004C77",
    y_offset: float = 0.0,
    fontsize: float = 6.5,
) -> None:
    """绘制双向箭头差值标注（如 `+5.7 pp` 或 `4.4×`），对齐 Fig 3 风格。"""
    y_mid = max(y1, y2) + y_offset
    ax.annotate(
        "",
        xy=(x2, y_mid),
        xytext=(x1, y_mid),
        arrowprops={"arrowstyle": "<->", "color": color, "lw": 0.8},
        zorder=6,
    )
    ax.text(
        0.5 * (x1 + x2),
        y_mid,
        text,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        fontweight="bold",
        color=color,
        zorder=6,
    )


def set_bottom_title(ax: Any, title: str, *, y: float = -0.32, fontsize: float = 7.6) -> Any:
    """将子图标题放在子图正下方（居中于 x 轴/标签下方）。"""
    return ax.text(
        0.5,
        y,
        title,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=fontsize,
    )


def save_taco_fig(
    fig: Any,
    pdf_path: str | pathlib.Path,
    *,
    png_preview: bool = False,
) -> pathlib.Path:
    """导出符合 ACM TACO 双盲与矢量印刷要求的 PDF（清空 Author/Creator 元数据）。"""
    out = pathlib.Path(pdf_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        str(out),
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.02,
        metadata={"Creator": "", "Producer": "", "Title": "", "Author": ""},
    )
    if png_preview:
        fig.savefig(
            str(out.with_suffix(".png")),
            format="png",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.02,
        )
    return out
