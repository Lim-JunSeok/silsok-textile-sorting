"""보고서용 정적 그림의 공통 양식.

색은 역할에 따라 쓴다. 범주(소재)는 고정 순서의 색을 항상 같은 소재에 배정하고, 크기(혼동행렬 등)는
한 색상의 밝기 단계만 쓴다. 글자는 본문 색으로 쓰고 계열 색을 입히지 않는다.
"""
from __future__ import annotations

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
# 범주 색(고정 순서). 소재 -> 색 대응은 모든 그림에서 같다.
CLASS_COLOR = {
    'cotton': '#257de0', 'polyester': '#f47230', 'nylon': '#00b894', 'cotton_nylon': '#f2a600', 'cotton_polyester': '#ee7fac',
    'natural': '#257de0', 'synthetic': '#f47230', 'blend': '#00b894',
}
CLASS_KO = {'cotton': '면', 'polyester': '폴리', 'nylon': '나일론', 'cotton_nylon': '면·나일론', 'cotton_polyester': '면·폴리',
            'natural': '천연(면)', 'synthetic': '단일 합성', 'blend': '혼방'}
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
SEQ = LinearSegmentedColormap.from_list('seq_blue', ['#ffffff', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])


def setup() -> None:
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((n for n in ('Noto Sans CJK KR', 'NanumGothic', 'Noto Sans CJK JP') if n in names), 'DejaVu Sans')
    plt.rcParams.update({
        'font.family': family, 'axes.unicode_minus': False, 'figure.dpi': 110, 'savefig.dpi': 200,
        'savefig.bbox': 'tight', 'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
        'axes.edgecolor': AXIS, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
        'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
        'axes.labelsize': 9, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5,
        'legend.frameon': False, 'lines.linewidth': 2.0, 'lines.markersize': 4,
    })


def new_figure(width: float, height: float, ncols: int = 1, nrows: int = 1, **kw):
    """축 이름이 그림 안에 들어오도록 constrained layout을 쓴다."""
    return plt.subplots(nrows, ncols, figsize=(width, height), layout='constrained', **kw)


def top_legend(ax, title: str, ncol: int = 3, **kw) -> None:
    """제목 아래·그림 위에 범례를 둔다(아래쪽 축 이름·주석과 겹치지 않게)."""
    handles, _ = ax.get_legend_handles_labels()
    rows = max(1, -(-len(handles) // ncol))
    ax.set_title(title, pad=10 + 16 * rows)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=ncol, borderaxespad=0.2, columnspacing=1.4, **kw)


def caption(fig, text: str) -> None:
    """그림 아래에 한계·출처를 적는다(그림과 함께 이동해야 하는 주의 사항)."""
    fig.text(0.01, -0.03, text, ha='left', va='top', fontsize=7.5, color=INK2, wrap=True)


def save(fig, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def save_all(fig, path, data=None, dpi: int = 300) -> None:
    """발표·백서용 저장: PNG(고해상도)와 PDF(벡터)를 같은 이름으로 쓰고, 그림의 원본 수치(data: DataFrame)를 CSV로 함께 둔다.
    path는 확장자 .png인 경로다. data가 있으면 `<이름>__data.csv`로 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    fig.savefig(path.with_suffix('.pdf'))
    if data is not None:
        data.to_csv(path.with_name(path.stem + '__data.csv'), index=False, encoding='utf-8-sig')
    plt.close(fig)
