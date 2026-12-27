"""Editable figure source for Physics-to-P&L blog post."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[3]
OUT = REPO / 'img/2026/12/27'
EXPORTS = ROOT / 'exports'
BUILD = ROOT / 'build'
for p in (OUT, EXPORTS, BUILD):
    p.mkdir(parents=True, exist_ok=True)

FONT_CANDIDATES = [
    Path('/System/Library/Fonts/STHeiti Medium.ttc'),
    Path('/System/Library/Fonts/STHeiti Light.ttc'),
    Path('/System/Library/Fonts/PingFang.ttc'),
    Path('/Library/Fonts/Arial Unicode.ttf'),
]
font_file = next((p for p in FONT_CANDIDATES if p.exists()), None)
if font_file is None:
    raise RuntimeError('No CJK font found in FONT_CANDIDATES.')
fm.fontManager.addfont(str(font_file))
FONT = fm.FontProperties(fname=str(font_file))

plt.rcParams.update({
    'font.family': FONT.get_name(),
    'font.size': 11.5,
    'axes.unicode_minus': False,
    'svg.fonttype': 'path',
    'pdf.fonttype': 42,
    'figure.facecolor': 'white',
    'savefig.facecolor': 'white',
    'axes.edgecolor': '#cbd2d8',
    'axes.linewidth': 1.0,
})

DARK = '#182b3a'
MUTED = '#536473'
TEAL = '#087f5b'
TEAL_LIGHT = '#e5f5ec'
BLUE = '#255b91'
BLUE_LIGHT = '#eaf2fb'
ORANGE = '#c26a19'
ORANGE_LIGHT = '#fff2dc'
RED = '#bb4a44'
RED_LIGHT = '#fdecea'
GRAY_BG = '#f6f8fa'
GRID = '#e3e8ee'


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=200, facecolor='white', bbox_inches='tight', pad_inches=0.22)
    fig.savefig(EXPORTS / f'{name}.svg', facecolor='white', bbox_inches='tight', pad_inches=0.22)
    fig.savefig(EXPORTS / f'{name}.pdf', facecolor='white', bbox_inches='tight', pad_inches=0.22)
    plt.close(fig)


def make_wafer_and_packaging():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6), gridspec_kw={'width_ratios': [1.12, 1.0]})
    fig.subplots_adjust(wspace=0.34)

    # --- Left Panel: Die Area vs Murphy Yield & Good Die Cost ---
    R_eff = 147.0
    D0 = 0.08  # /cm^2
    C_wafer = 18000.0
    areas_mm2 = np.linspace(120, 858, 300)
    areas_cm2 = areas_mm2 / 100.0
    n_die = (np.pi * R_eff**2) / areas_mm2 - (np.pi * 2 * R_eff) / np.sqrt(2 * areas_mm2)
    x = D0 * areas_cm2
    y_murphy = ((1.0 - np.exp(-x)) / x) ** 2
    cost_die = C_wafer / (n_die * y_murphy)

    ax1.set_facecolor('white')
    ax1.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax1.set_axisbelow(True)

    l1, = ax1.plot(areas_mm2, y_murphy * 100, color=BLUE, lw=2.5, label='Murphy 晶圆良率（左轴，%）', zorder=3)
    ax1.set_xlabel('单颗裸片面积（mm²）', fontproperties=FONT, fontsize=11.5, color=DARK, labelpad=8)
    ax1.set_ylabel('晶圆良率（%）', fontproperties=FONT, fontsize=11.5, color=BLUE, labelpad=6)
    ax1.set_xlim(100, 910)
    ax1.set_ylim(40, 100)
    ax1.tick_params(axis='y', colors=BLUE)
    ax1.tick_params(axis='x', colors=DARK)

    ax1_r = ax1.twinx()
    l2, = ax1_r.plot(areas_mm2, cost_die, color=ORANGE, lw=2.5, ls='--', label='单颗良品裸片成本（右轴，美元）', zorder=3)
    ax1_r.set_ylabel('单颗逻辑好片成本（美元）', fontproperties=FONT, fontsize=11.5, color=ORANGE, labelpad=8)
    ax1_r.set_ylim(0, 720)
    ax1_r.tick_params(axis='y', colors=ORANGE)
    ax1_r.spines['top'].set_visible(False)
    ax1.spines['top'].set_visible(False)

    # Reticle limit
    ax1.axvline(858, color=RED, lw=1.3, ls=':', zorder=2)
    ax1.text(850, 96.5, '光罩上限\n~858 mm²', fontproperties=FONT, fontsize=9.5, color=RED, ha='right', va='top')

    # Key anchor points: 400 mm^2 and 800 mm^2
    for area, y_val, c_val, tag, y_off, c_off in [
        (400, 73.2, 179, '400 mm² Chiplet\n良率 73.2%\n179 美元/颗 (×2=359)', (400, 82.0), (430, 105)),
        (800, 54.6, 540, '800 mm² 满光罩\n良率 54.6%\n540 美元/颗', (635, 50.0), (610, 615)),
    ]:
        ax1.axvline(area, color='#b8c4d0', lw=1.0, ls='--', zorder=1)
        ax1.scatter([area], [y_val], color=BLUE, s=52, zorder=5, edgecolor='white', lw=1.2)
        ax1_r.scatter([area], [c_val], color=ORANGE, s=52, zorder=5, edgecolor='white', lw=1.2)

    ax1.annotate(
        '400 mm² Chiplet\n良率 73.2%｜179 美元/颗\n（2 颗合计 359 美元）',
        xy=(400, 73.2), xytext=(125, 57),
        fontproperties=FONT, fontsize=9.3, color=DARK,
        bbox=dict(boxstyle='round,pad=0.35', fc=BLUE_LIGHT, ec=BLUE, lw=1.0),
        arrowprops=dict(arrowstyle='->', color=BLUE, lw=1.2, connectionstyle='arc3,rad=0.14'),
        zorder=6,
    )
    ax1_r.annotate(
        '800 mm² 满光罩大芯片\n良率 54.6%｜540 美元/颗\n（硅片成本高出约 50%）',
        xy=(800, 540), xytext=(445, 560),
        fontproperties=FONT, fontsize=9.3, color=DARK,
        bbox=dict(boxstyle='round,pad=0.35', fc=ORANGE_LIGHT, ec=ORANGE, lw=1.0),
        arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1.2, connectionstyle='arc3,rad=-0.12'),
        zorder=6,
    )

    ax1.set_title('晶圆面积对良率与逻辑硅成本的非线性影响\n（示意算例：300 mm 晶圆，18,000 美元/片，D0 = 0.08 /cm²）',
                  fontproperties=FONT, fontsize=11.8, color=DARK, pad=12, fontweight='bold')
    ax1.legend([l1, l2], [l1.get_label(), l2.get_label()], loc='upper left', frameon=True,
               facecolor='white', edgecolor=GRID, prop=fm.FontProperties(fname=str(font_file), size=9.5))

    # --- Right Panel: Packaging Yield Multiplier Effect ---
    labels = ['成熟量产\nY_pkg = 95%', '良率波动\nY_pkg = 85%', 'CoWoS-L 翘曲受阻\nY_pkg = 70%']
    x_pos = np.arange(len(labels))
    logic = np.array([1080, 1080, 1080])
    hbm = np.array([2800, 2800, 2800])
    pkg_raw = np.array([800, 800, 800])
    raw_total = logic + hbm + pkg_raw  # 4680
    yields = np.array([0.95, 0.85, 0.70])
    final_cost = raw_total / yields
    scrap = final_cost - raw_total

    w = 0.50
    ax2.grid(True, axis='y', color=GRID, linewidth=0.8, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    ax2.bar(x_pos, logic, width=w, color=BLUE, label='2× 逻辑好片（1,080 美元）', zorder=3)
    ax2.bar(x_pos, hbm, width=w, bottom=logic, color=TEAL, label='8× HBM3e 堆叠（2,800 美元）', zorder=3)
    ax2.bar(x_pos, pkg_raw, width=w, bottom=logic + hbm, color='#7b93a8', label='CoWoS-L / 载板 / 测试（800 美元）', zorder=3)
    ax2.bar(x_pos, scrap, width=w, bottom=raw_total, color=RED, alpha=0.88, label='封装良率报废损耗（连带报废已贴芯片）', zorder=3)

    for i, (tot, sc) in enumerate(zip(final_cost, scrap)):
        ax2.text(x_pos[i], tot + 140, f'{tot:,.0f} 美元\n（损耗 +{sc:,.0f}）',
                 fontproperties=FONT, fontsize=10, color=RED if i == 2 else DARK,
                 ha='center', va='bottom', fontweight='bold')

    ax2.annotate(
        '良率跌 25 pct，单颗多烧 ~1,760 美元\n（连带报废已贴装 HBM 与双大芯片）',
        xy=(1.76, 5850), xytext=(-0.38, 6650),
        fontproperties=FONT, fontsize=9.3, color=RED,
        bbox=dict(boxstyle='round,pad=0.35', fc=RED_LIGHT, ec=RED, lw=1.0),
        arrowprops=dict(arrowstyle='->', color=RED, lw=1.3, connectionstyle='arc3,rad=-0.08'),
        zorder=6,
    )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontproperties=FONT, fontsize=10.5, color=DARK)
    ax2.set_ylabel('单颗良品模组 BOM 成本（美元）', fontproperties=FONT, fontsize=11.5, color=DARK)
    ax2.set_ylim(0, 9500)
    ax2.set_title('先进封装的良率乘法惩罚（原始 BOM = 4,680 美元）\n（公式：C_module = 原始 BOM / Y_pkg）',
                  fontproperties=FONT, fontsize=11.8, color=DARK, pad=12, fontweight='bold')
    ax2.legend(loc='upper center', ncol=2, frameon=True, facecolor='white', edgecolor=GRID,
               prop=fm.FontProperties(fname=str(font_file), size=8.6))

    save(fig, 'wafer-yield-packaging-cost')


def make_b200_roofline():
    fig, ax = plt.subplots(figsize=(11.8, 5.8))
    ax.set_facecolor('white')
    ax.grid(True, which='major', color=GRID, linewidth=0.85, zorder=0)
    ax.grid(True, which='minor', color='#f1f4f7', linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    I = np.logspace(0, 3.6, 500)  # 1 to ~4000 FLOPs/Byte
    B_hbm = 8.0  # TB/s -> 8 TFLOPS per (FLOP/Byte)
    P_dense = 4500.0
    P_sparse = 9000.0
    I_ridge_dense = P_dense / B_hbm   # 562.5
    I_ridge_sparse = P_sparse / B_hbm # 1125.0

    perf_dense = np.minimum(P_dense, B_hbm * I)
    perf_sparse = np.minimum(P_sparse, B_hbm * I)

    # Shaded regions
    ax.axvspan(1, I_ridge_dense, color=BLUE_LIGHT, alpha=0.40, zorder=1)
    ax.axvspan(I_ridge_dense, 4000, color=TEAL_LIGHT, alpha=0.35, zorder=1)
    ax.fill_between(I, perf_dense, perf_sparse, where=(I >= I_ridge_dense),
                    color=ORANGE_LIGHT, alpha=0.65, zorder=2, label='2:4 稀疏纸面翻倍区（9,000 TFLOPS，Decode 不可达）')

    # Main curves
    ax.loglog(I, perf_sparse, color=ORANGE, lw=2.0, ls='--', zorder=3, label='2:4 稀疏营销屋顶（9,000 TFLOPS，拐点 I* = 1,125）')
    ax.loglog(I, perf_dense, color=BLUE, lw=3.0, zorder=4, label='B200 FP8 稠密屋顶（4,500 TFLOPS，HBM 8 TB/s）')

    # Ridge points
    ax.axvline(I_ridge_dense, color=TEAL, lw=1.3, ls=':', zorder=3)
    ax.scatter([I_ridge_dense], [P_dense], color=TEAL, s=75, zorder=6, edgecolor='white', lw=1.5)
    ax.annotate(
        '稠密拐点 I* = 562.5 FLOPs/Byte\nFP8 线性层需有效并发 B ≈ 282 才能吃满',
        xy=(I_ridge_dense, P_dense), xytext=(90, 6200),
        fontproperties=FONT, fontsize=10, color=DARK,
        bbox=dict(boxstyle='round,pad=0.38', fc=TEAL_LIGHT, ec=TEAL, lw=1.1),
        arrowprops=dict(arrowstyle='->', color=TEAL, lw=1.4, connectionstyle='arc3,rad=-0.10'),
        zorder=7,
    )

    # Operating points along memory-bound slope
    pts = [
        (2.0, 16.0, RED, 'B = 1 单流 Decode\nI = 2｜仅 16 TFLOPS\n（不足峰值 0.4%）', (4.8, 12.5)),
        (64.0, 512.0, ORANGE, 'B = 32 中并发 Decode\nI = 64｜512 TFLOPS\n（仍被 HBM 带宽锁死）', (12.0, 950.0)),
    ]
    for px, py, col, txt, txy in pts:
        ax.scatter([px], [py], color=col, s=70, zorder=6, edgecolor='white', lw=1.4)
        ax.annotate(
            txt, xy=(px, py), xytext=txy,
            fontproperties=FONT, fontsize=9.8, color=DARK,
            bbox=dict(boxstyle='round,pad=0.35', fc='white', ec=col, lw=1.1),
            arrowprops=dict(arrowstyle='->', color=col, lw=1.3, connectionstyle='arc3,rad=0.10'),
            zorder=7,
        )

    # Region labels
    ax.text(1.45, 11800, '显存带宽受限区（Memory-bound）\n算力翻倍对地板毫无作用',
            fontproperties=FONT, fontsize=10.5, color=BLUE, fontweight='bold', va='top')
    ax.text(1450, 140, '算力受限区\n（Compute-bound）\nPrefill / 超大并发',
            fontproperties=FONT, fontsize=10.5, color=TEAL, fontweight='bold', ha='center', va='center')

    # Bottom directional arrow showing MLA / Wide-EP push
    ax.annotate(
        '', xy=(480, 28), xytext=(32, 28),
        arrowprops=dict(arrowstyle='->', color=DARK, lw=2.0), zorder=6
    )
    ax.text(130, 36, 'MLA 压缩 KV / Wide-EP 提升有效并发：把负载向右推近拐点',
            fontproperties=FONT, fontsize=9.8, color=DARK, ha='center', va='bottom',
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=GRID, alpha=0.92))

    # Slope label
    ax.text(9.5, 110, '斜率 = HBM3e 带宽（8 TB/s）', fontproperties=FONT, fontsize=9.8,
            color=BLUE, rotation=27, ha='left', va='bottom')

    ax.set_xlim(1, 4000)
    ax.set_ylim(8, 16000)
    ax.set_xlabel('算术强度 I（FLOPs / Byte，对数坐标）', fontproperties=FONT, fontsize=11.5, color=DARK, labelpad=8)
    ax.set_ylabel('可达算力 P_actual（TFLOPS，对数坐标）', fontproperties=FONT, fontsize=11.5, color=DARK, labelpad=8)
    ax.set_title('NVIDIA B200（FP8）Roofline 屋顶线：为什么低并发 Decode 吃不到“营销算力”',
                 fontproperties=FONT, fontsize=13, color=DARK, pad=14, fontweight='bold')
    ax.legend(loc='lower right', frameon=True, facecolor='white', edgecolor=GRID,
              prop=fm.FontProperties(fname=str(font_file), size=9.5))

    save(fig, 'b200-fp8-roofline')


if __name__ == '__main__':
    make_wafer_and_packaging()
    make_b200_roofline()
    print('Rendered Physics-to-P&L figures successfully.')
