"""Editable figure source for TCO & Goodput blog post."""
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
GRID = '#e3e8ee'


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=200, facecolor='white', bbox_inches='tight', pad_inches=0.22)
    fig.savefig(EXPORTS / f'{name}.svg', facecolor='white', bbox_inches='tight', pad_inches=0.22)
    fig.savefig(EXPORTS / f'{name}.pdf', facecolor='white', bbox_inches='tight', pad_inches=0.22)
    plt.close(fig)


def make_tco_reversal():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={'width_ratios': [1.0, 1.08]})
    fig.subplots_adjust(wspace=0.28)

    # --- Left Panel: Hourly Cost (Numerator) ---
    cats = ['A 卡\n（高端旗舰）', 'B 卡\n（硬件便宜 40%）']
    x = np.arange(len(cats))
    rigid = np.array([1.35, 1.35])       # power + DC infra + ops + rigid network share
    hw_dep = np.array([2.15, 1.05])      # GPU & dedicated HW capex/financing
    totals = rigid + hw_dep              # 3.50 vs 2.40

    ax1.grid(True, axis='y', color=GRID, lw=0.8, zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    w = 0.46
    ax1.bar(x, rigid, width=w, color='#7b93a8', label='刚性成本：电力/机房配电/运维/通用网络（1.35 美元）', zorder=3)
    ax1.bar(x, hw_dep, width=w, bottom=rigid, color=BLUE, label='芯片与专属硬件折旧/资金成本', zorder=3)

    for i, (r, h, tot) in enumerate(zip(rigid, hw_dep, totals)):
        ax1.text(x[i], r / 2, f'{r:.2f}', fontproperties=FONT, fontsize=10.5, color='white', ha='center', va='center', fontweight='bold')
        ax1.text(x[i], r + h / 2, f'{h:.2f}', fontproperties=FONT, fontsize=10.5, color='white', ha='center', va='center', fontweight='bold')
        tag = f'{tot:.2f} 美元/小时' if i == 0 else f'{tot:.2f} 美元/小时\n（仅便宜 31.4%）'
        ax1.text(x[i], tot + 0.12, tag, fontproperties=FONT, fontsize=10.5, color=DARK, ha='center', va='bottom', fontweight='bold')

    ax1.annotate(
        '非芯片成本刚性：\n硬件打六折，总小时成本\n并未同步降 40%',
        xy=(0.77, 0.88), xytext=(0.45, 3.25),
        fontproperties=FONT, fontsize=9.3, color=DARK,
        bbox=dict(boxstyle='round,pad=0.35', fc=BLUE_LIGHT, ec=BLUE, lw=1.0),
        arrowprops=dict(arrowstyle='->', color=BLUE, lw=1.2, connectionstyle='arc3,rad=0.12'),
        zorder=6,
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontproperties=FONT, fontsize=11, color=DARK)
    ax1.set_ylabel('全口径每小时成本 C_GPU-hr（美元/小时）', fontproperties=FONT, fontsize=11, color=DARK)
    ax1.set_ylim(0, 5.25)
    ax1.set_title('① 分子：全口径每卡每小时成本\n（硬件降价红利被外围刚性成本稀释）',
                  fontproperties=FONT, fontsize=12, color=DARK, pad=12, fontweight='bold')
    ax1.legend(loc='upper center', frameon=True, facecolor='white', edgecolor=GRID,
               prop=fm.FontProperties(fname=str(font_file), size=8.8))

    # --- Right Panel: Cost per 1M Effective Tokens (Reversal!) ---
    cats2 = ['A 卡\n4,000 tps/GPU\n（100% 基准）', 'B 卡（盈亏平衡点）\n需 ≥ 2,744 tps/GPU\n（A 卡的 68.6%）', 'B 卡（实际软件折损）\n2,200 tps/GPU\n（A 卡的 55.0%）']
    x2 = np.arange(len(cats2))
    costs_m = [0.347, 0.347, 0.433]
    colors2 = [TEAL, '#9fb3c8', RED]

    ax2.grid(True, axis='y', color=GRID, lw=0.8, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    bars = ax2.bar(x2, costs_m, width=0.48, color=colors2, zorder=3)
    bars[1].set_hatch('//')
    bars[1].set_edgecolor(DARK)
    bars[1].set_linewidth(1.0)

    ax2.axhline(0.347, color=TEAL, lw=1.3, ls='--', zorder=2)

    labels_top = ['0.347 美元/M\n（基准）', '0.347 美元/M\n（打平门槛）', '0.433 美元/M\n（反贵 +24.7%）']
    for i, (val, txt) in enumerate(zip(costs_m, labels_top)):
        ax2.text(x2[i], val + 0.014, txt, fontproperties=FONT, fontsize=10.2,
                 color=RED if i == 2 else DARK, ha='center', va='bottom', fontweight='bold')

    ax2.annotate(
        '吞吐折损吃光价格折扣：\n便宜 40% 的 B 卡每百万 Token\n反而比 A 卡多花近 25%',
        xy=(1.76, 0.425), xytext=(0.05, 0.515),
        fontproperties=FONT, fontsize=9.5, color=RED,
        bbox=dict(boxstyle='round,pad=0.38', fc=RED_LIGHT, ec=RED, lw=1.1),
        arrowprops=dict(arrowstyle='->', color=RED, lw=1.4, connectionstyle='arc3,rad=-0.08'),
        zorder=6,
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats2, fontproperties=FONT, fontsize=9.8, color=DARK)
    ax2.set_ylabel('每百万有效 Token 成本（美元，越低越好）', fontproperties=FONT, fontsize=11, color=DARK)
    ax2.set_ylim(0, 0.63)
    ax2.set_title('② 分母叠加后反转：每百万有效 Token 真实成本\n（同一目标 SLA、全天峰谷利用率 U_traffic = 70%）',
                  fontproperties=FONT, fontsize=12, color=DARK, pad=12, fontweight='bold')

    save(fig, 'tco-goodput-cost-reversal')


def make_mtbf_goodput():
    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    ax.set_facecolor('white')
    ax.grid(True, color=GRID, lw=0.85, zorder=0)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    mtbf = np.linspace(0.5, 24.0, 400)
    eta_std = (mtbf / (mtbf + 0.75)) * 100.0   # 15m recovery + 30m rollback = 0.75h
    eta_fast = (mtbf / (mtbf + 0.25)) * 100.0  # async checkpoint / fast failover = 0.25h

    ax.plot(mtbf, eta_fast, color=TEAL, lw=2.2, ls='--', zorder=3,
            label='异步快存盘 + 自动快恢复（单次损耗 0.25 小时）')
    ax.plot(mtbf, eta_std, color=BLUE, lw=3.0, zorder=4,
            label='常规恢复口径（15 min 切节点 + 30 min 回滚 = 0.75 小时）')

    # Highlight MTBF=2h (72.7%) and MTBF=6h (88.9%)
    p2_x, p2_y = 2.0, (2.0 / 2.75) * 100.0
    p6_x, p6_y = 6.0, (6.0 / 6.75) * 100.0

    ax.scatter([p2_x], [p2_y], color=RED, s=80, zorder=6, edgecolor='white', lw=1.5)
    ax.scatter([p6_x], [p6_y], color=BLUE, s=80, zorder=6, edgecolor='white', lw=1.5)
    ax.vlines([p2_x, p6_x], 40, [p2_y, p6_y], colors=[RED, BLUE], linestyles=':', lw=1.3, zorder=2)
    ax.hlines([p2_y, p6_y], 0, [p2_x, p6_x], colors=[RED, BLUE], linestyles=':', lw=1.1, zorder=2)

    ax.annotate(
        'MTBF = 2 小时｜有效率 72.7%\n（光模块/驱动不稳时的典型损耗区）',
        xy=(p2_x, p2_y), xytext=(4.2, 57.5),
        fontproperties=FONT, fontsize=9.8, color=RED,
        bbox=dict(boxstyle='round,pad=0.35', fc=RED_LIGHT, ec=RED, lw=1.1),
        arrowprops=dict(arrowstyle='->', color=RED, lw=1.3, connectionstyle='arc3,rad=-0.12'),
        zorder=7,
    )
    ax.annotate(
        'MTBF = 6 小时｜有效率 88.9%\n（成熟运维集群基准）',
        xy=(p6_x, p6_y), xytext=(10.2, 74.5),
        fontproperties=FONT, fontsize=9.8, color=DARK,
        bbox=dict(boxstyle='round,pad=0.35', fc=BLUE_LIGHT, ec=BLUE, lw=1.1),
        arrowprops=dict(arrowstyle='->', color=BLUE, lw=1.3, connectionstyle='arc3,rad=-0.14'),
        zorder=7,
    )

    # Vertical double arrow showing the 16.2 pct drop
    ax.annotate(
        '', xy=(2.0, p6_y), xytext=(2.0, p2_y),
        arrowprops=dict(arrowstyle='<->', color=ORANGE, lw=2.0), zorder=6
    )
    ax.text(2.35, (p2_y + p6_y) / 2 + 0.8, '相差 16.2 个百分点\n≈ 万卡集群凭空损失 1,620 张 GPU',
            fontproperties=FONT, fontsize=9.5, color=ORANGE, va='center', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', fc=ORANGE_LIGHT, ec=ORANGE, lw=1.0), zorder=7)

    ax.set_xlim(0, 24.5)
    ax.set_ylim(40, 102)
    ax.set_xticks([0, 2, 4, 6, 8, 12, 16, 20, 24])
    ax.set_xlabel('集群平均故障间隔 MTBF（小时）', fontproperties=FONT, fontsize=11.5, color=DARK, labelpad=8)
    ax.set_ylabel('集群有效训练时间占比 η_cluster（%）', fontproperties=FONT, fontsize=11.5, color=DARK, labelpad=8)
    ax.set_title('万卡同步训练的稳定性账本：MTBF 掉到 2 小时，相当于直接烧掉 1,620 张卡',
                 fontproperties=FONT, fontsize=12.8, color=DARK, pad=14, fontweight='bold')
    ax.legend(loc='lower right', frameon=True, facecolor='white', edgecolor=GRID,
              prop=fm.FontProperties(fname=str(font_file), size=9.8))

    save(fig, 'cluster-mtbf-goodput-curve')


if __name__ == '__main__':
    make_tco_reversal()
    make_mtbf_goodput()
    print('Rendered TCO & Goodput figures successfully.')
