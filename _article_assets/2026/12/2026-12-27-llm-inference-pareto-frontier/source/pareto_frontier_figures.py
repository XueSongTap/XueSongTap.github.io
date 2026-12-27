"""Editable figure source for LLM Inference Pareto Frontier blog post."""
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


def make_pareto_frontier():
    fig, ax = plt.subplots(figsize=(12.4, 6.4))
    ax.set_facecolor('white')
    ax.grid(True, color=GRID, lw=0.85, zorder=0)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Exact baseline model from the blog post:
    # B_hbm = 8000 GB/s, W = 40 GB, KV = 0.5 GB/user, t_comm = 0.001 s
    B_cont = np.logspace(0, 2.75, 400)  # B from 1 to ~562
    t_base = (40.0 + 0.5 * B_cont) / 8000.0 + 0.001
    v_base = 1.0 / t_base
    tput_base = B_cont / t_base

    # Upgraded frontier (e.g., FP4 / MLA compressed KV + supernode EP64):
    # W_eff = 26 GB, KV_eff = 0.25 GB/user, t_comm = 0.0008 s
    B_up = np.logspace(0, 2.85, 400)
    t_up = (26.0 + 0.25 * B_up) / 8000.0 + 0.0008
    v_up = 1.0 / t_up
    tput_up = B_up / t_up

    # Plot curves
    ax.plot(v_base, tput_base, color=BLUE, lw=3.0, zorder=4,
            label='基准帕累托前沿（文中手算：W=40 GB, KV=0.5 GB, HBM 8 TB/s）')
    ax.plot(v_up, tput_up, color=TEAL, lw=2.8, ls='--', zorder=4,
            label='升级后前沿（示意：FP4 / MLA 压缩 KV / 超节点 EP64 整条外推）')

    # Fill gain region between curves where overlapping in x
    ax.fill_between(v_base, 0, tput_base, color=BLUE_LIGHT, alpha=0.25, zorder=1)

    # Dominated interior points (strictly suboptimal configs)
    dom_pts = np.array([
        [35, 6200], [52, 5400], [68, 4600], [82, 3400], [92, 2300],
        [48, 8100], [76, 6200], [105, 2900], [116, 2300], [60, 2900]
    ])
    ax.scatter(dom_pts[:, 0], dom_pts[:, 1], color='#9aa8b6', s=42, alpha=0.85, zorder=3,
               label='被帕累托支配的劣质配置（Dominated）')
    ax.text(58, 3650, '内部劣质区（被前沿严格支配）\n总能在右上方找到既更快又更省的配置',
            fontproperties=FONT, fontsize=9.5, color=MUTED, ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.3', fc='#f6f8fa', ec='#cbd2d8', lw=0.9), zorder=5)

    # Exact table anchor points on baseline curve
    B_pts = [1, 8, 32, 64, 128, 256]
    offsets = {
        1:   (165, 165,  (-5, 1100),  'B=1\n165 tps/user\n165 tps/GPU'),
        8:   (153.8, 1231, (14, 700), 'B=8'),
        32:  (125.0, 4000, (12, 350), 'B=32'),
        64:  (100.0, 6400, (11, 550), 'B=64\n100 / 6,400'),
        128: (71.4, 9143,  (10, 650), 'B=128'),
        256: (45.5, 11636, (10, 500), 'B=256'),
    }
    for b in B_pts:
        tb = (40.0 + 0.5 * b) / 8000.0 + 0.001
        vb, tp = 1.0 / tb, b / tb
        ax.scatter([vb], [tp], color=BLUE, s=62, zorder=6, edgecolor='white', lw=1.4)
        if b in (8, 32, 128, 256):
            dx, dy = offsets[b][2]
            ax.text(vb + dx * 0.45, tp + dy, f'B={b}', fontproperties=FONT, fontsize=9.5,
                    color=BLUE, fontweight='bold', ha='left', va='bottom', zorder=6)

    # SLA vertical cut lines
    sla_off = 25.0
    sla_rt = 100.0
    ax.axvline(sla_off, color=ORANGE, lw=1.5, ls=':', zorder=2)
    ax.axvline(sla_rt, color=RED, lw=1.6, ls=':', zorder=2)

    ax.text(sla_off + 2.5, 17100, '离线批处理 SLA 红线\n（≥ 25 tps/user）',
            fontproperties=FONT, fontsize=9.5, color=ORANGE, ha='left', va='top',
            bbox=dict(boxstyle='round,pad=0.28', fc=ORANGE_LIGHT, ec=ORANGE, lw=0.9), zorder=6)
    ax.text(sla_rt + 2.5, 17100, '实时 Agent / 编程 SLA 红线\n（≥ 100 tps/user）',
            fontproperties=FONT, fontsize=9.5, color=RED, ha='left', va='top',
            bbox=dict(boxstyle='round,pad=0.28', fc=RED_LIGHT, ec=RED, lw=0.9), zorder=6)

    # Intersections at x = 100 tps/user
    # For baseline: v = 100 -> t = 0.01 -> (40 + 0.5B)/8000 + 0.001 = 0.01 -> 40+0.5B=72 -> B=64 -> T=6400
    # For upgraded: v = 100 -> t = 0.01 -> (26 + 0.25B)/8000 + 0.0008 = 0.01 -> 26+0.25B=73.6 -> B=190.4 -> T=19040 (capped below)
    # Let's check exact upgraded intersection at v=100: B = (0.0092*8000 - 26)/0.25 = (73.6 - 26)/0.25 = 190.4 -> T = 19040!
    # Wait: let's make upgraded curve sit nicely inside y<=18500: e.g. W_eff=30, KV_eff=0.35, t_comm=0.00085 -> at v=100, t=0.01, (0.00915*8000-30)/0.35 = (73.2-30)/0.35 = 123.4 -> T = 12,343!
    # Let's redraw upgraded curve cleanly with W_eff=30, KV_eff=0.35, t_comm=0.00085!
    plt.close(fig)

    # Re-create figure with cleanly balanced upgraded frontier
    fig, ax = plt.subplots(figsize=(12.4, 6.4))
    ax.set_facecolor('white')
    ax.grid(True, color=GRID, lw=0.85, zorder=0)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    t_up = (30.0 + 0.35 * B_up) / 8000.0 + 0.00085
    v_up = 1.0 / t_up
    tput_up = B_up / t_up

    ax.plot(v_base, tput_base, color=BLUE, lw=3.0, zorder=4,
            label='基准帕累托前沿（文中手算：W = 40 GB, KV = 0.5 GB, HBM 8 TB/s）')
    ax.plot(v_up, tput_up, color=TEAL, lw=2.8, ls='--', zorder=4,
            label='升级后前沿（示意：FP4 / MLA 压缩 KV / 超节点 EP64 整条外推）')
    ax.fill_between(v_base, 0, tput_base, color=BLUE_LIGHT, alpha=0.22, zorder=1)

    ax.scatter(dom_pts[:, 0], dom_pts[:, 1], color='#9aa8b6', s=42, alpha=0.85, zorder=3,
               label='被帕累托支配的劣质配置（Dominated）')
    ax.text(56, 3300, '内部劣质区（被前沿严格支配）\n总能在右上方找到既更快又更省的配置',
            fontproperties=FONT, fontsize=9.5, color=MUTED, ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.3', fc='#f6f8fa', ec='#cbd2d8', lw=0.9), zorder=5)

    for b in B_pts:
        tb = (40.0 + 0.5 * b) / 8000.0 + 0.001
        vb, tp = 1.0 / tb, b / tb
        ax.scatter([vb], [tp], color=BLUE, s=64, zorder=6, edgecolor='white', lw=1.4)
        if b == 8:
            ax.text(vb + 3, tp + 220, 'B=8', fontproperties=FONT, fontsize=9.5, color=BLUE, fontweight='bold')
        elif b == 32:
            ax.text(vb + 3, tp + 250, 'B=32', fontproperties=FONT, fontsize=9.5, color=BLUE, fontweight='bold')
        elif b == 64:
            ax.text(vb + 3, tp + 250, 'B=64\n(100, 6,400)', fontproperties=FONT, fontsize=9.5, color=BLUE, fontweight='bold')
        elif b == 128:
            ax.text(vb + 3, tp + 250, 'B=128', fontproperties=FONT, fontsize=9.5, color=BLUE, fontweight='bold')
        elif b == 256:
            ax.text(vb - 12, tp - 1050, 'B=256', fontproperties=FONT, fontsize=9.5, color=BLUE, fontweight='bold')

    # SLA cut lines
    ax.axvline(sla_off, color=ORANGE, lw=1.5, ls=':', zorder=2)
    ax.axvline(sla_rt, color=RED, lw=1.6, ls=':', zorder=2)

    ax.text(sla_off + 2.5, 19800, '离线批处理 SLA 红线\n（≥ 25 tps/user）',
            fontproperties=FONT, fontsize=9.5, color=ORANGE, ha='left', va='top',
            bbox=dict(boxstyle='round,pad=0.28', fc=ORANGE_LIGHT, ec=ORANGE, lw=0.9), zorder=6)
    ax.text(sla_rt + 2.5, 19800, '实时 Agent / 编程 SLA 红线\n（≥ 100 tps/user）',
            fontproperties=FONT, fontsize=9.5, color=RED, ha='left', va='top',
            bbox=dict(boxstyle='round,pad=0.28', fc=RED_LIGHT, ec=RED, lw=0.9), zorder=6)

    # Highlight intersection gain along x = 100
    t_int_up = 12343.0
    t_int_base = 6400.0
    ax.scatter([100.0], [t_int_up], color=TEAL, s=75, zorder=7, edgecolor='white', lw=1.5)
    ax.annotate(
        '', xy=(100.0, t_int_up - 250), xytext=(100.0, t_int_base + 250),
        arrowprops=dict(arrowstyle='<->', color=TEAL, lw=2.2), zorder=6
    )
    ax.text(103.5, 9200, '同一 SLA 垂线上：\n吞吐直接拉升近 2×\n（真优化 = 前沿外推）',
            fontproperties=FONT, fontsize=9.3, color=TEAL, fontweight='bold', va='center',
            bbox=dict(boxstyle='round,pad=0.32', fc=TEAL_LIGHT, ec=TEAL, lw=1.1), zorder=7)

    # "Sliding along curve" vs "Outward shift" arrows
    ax.annotate(
        '调大 Batch 只是沿曲线滑行\n（拿单用户速度换机房吞吐）',
        xy=(58, 10450), xytext=(30, 14500),
        fontproperties=FONT, fontsize=9.4, color=DARK,
        bbox=dict(boxstyle='round,pad=0.32', fc='white', ec=BLUE, lw=1.0),
        arrowprops=dict(arrowstyle='->', color=BLUE, lw=1.4, connectionstyle='arc3,rad=0.14'),
        zorder=7,
    )

    # Marketing cheat endpoint callouts
    ax.annotate(
        '单点作弊端点（B=1）\n只报 165 tps/user，隐藏极低吞吐',
        xy=(163.2, 200.0), xytext=(96.0, 750.0),
        fontproperties=FONT, fontsize=9.1, color=RED,
        bbox=dict(boxstyle='round,pad=0.30', fc=RED_LIGHT, ec=RED, lw=0.9),
        arrowprops=dict(arrowstyle='->', color=RED, lw=1.2, connectionstyle='arc3,rad=0.12'),
        zorder=7,
    )

    ax.set_xlim(10, 225)
    ax.set_ylim(0, 21000)
    ax.set_xlabel('单用户生成速度 Interactivity（tokens/s/user = 1 / TPOT，越往右越流畅）',
                  fontproperties=FONT, fontsize=11.5, color=DARK, labelpad=8)
    ax.set_ylabel('单卡总吞吐 Throughput（tokens/s/GPU，越往上越省钱）',
                  fontproperties=FONT, fontsize=11.5, color=DARK, labelpad=8)
    ax.set_title('大模型 Decode 推理帕累托前沿：如何用二维曲线做 SLA 选型与识别“真优化”',
                 fontproperties=FONT, fontsize=13, color=DARK, pad=14, fontweight='bold')
    ax.legend(loc='upper right', bbox_to_anchor=(0.99, 0.84), frameon=True, facecolor='white',
              edgecolor=GRID, prop=fm.FontProperties(fname=str(font_file), size=9.3))

    save(fig, 'decode-pareto-frontier-sla')


if __name__ == '__main__':
    make_pareto_frontier()
    print('Rendered Pareto Frontier figure successfully.')
