"""보고서용 정적 그림의 공통 양식.

색은 역할에 따라 쓴다. 범주는 고정 순서의 색, 크기는 한 색상의 밝기 단계, 양·음은 파랑↔빨강.
글자는 본문 색으로 쓰고 계열 색을 입히지 않는다. 축은 그림마다 하나만 쓴다.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#9c9c9c"
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_br", ["#1b64be", "#84b9f3", "#efefef", "#f29a9a", "#dc3c3d"])
# run 종류(고정): Baseline / 시료 / 예비
KIND_COLOR = {"BASELINE": SERIES[1], "MAIN": SERIES[0], "PILOT": SERIES[2]}
KIND_KO = {"BASELINE": "Baseline(빈판)", "MAIN": "시료 run", "PILOT": "예비실험"}
# 변형 계열(고정)
FAMILY_COLOR = {"원시 레벨": NEUTRAL, "가산(차)": SERIES[0], "상대(비)": SERIES[1], "상태 내 표준화": SERIES[2],
                "후보 전용": SERIES[4]}


def setup() -> None:
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((n for n in ("Noto Sans CJK KR", "NanumGothic", "Noto Sans CJK JP") if n in names), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": family, "axes.unicode_minus": False, "figure.dpi": 110, "savefig.dpi": 170,
        "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white",
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
        "legend.frameon": False, "lines.linewidth": 2.0, "lines.markersize": 4,
    })


def new_figure(width: float, height: float, ncols: int = 1, nrows: int = 1, **kw):
    return plt.subplots(nrows, ncols, figsize=(width, height), layout="constrained", **kw)


def top_legend(ax, title: str, ncol: int = 3, handles=None, labels=None, **kw) -> None:
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    rows = max(1, -(-len(handles) // ncol))
    ax.set_title(title, pad=10 + 16 * rows)
    ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=ncol, borderaxespad=0.2,
              columnspacing=1.4, handletextpad=0.5, **kw)


def caption(fig, text: str) -> None:
    fig.text(0.01, -0.02, text, ha="left", va="top", fontsize=7.5, color=INK2, wrap=True)


def save(fig, path) -> None:
    fig.savefig(path)
    plt.close(fig)
