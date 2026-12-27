# Physics-to-P&L 文章配图说明

- 对应文章：`../../../../_posts/2026/12/2026-12-27-physics-to-pnl-ai-chip-cost-and-bottlenecks.md`
- 输出白底 PNG：`../../../../img/2026/12/27/`
  - `wafer-yield-packaging-cost.png`：300 mm 晶圆面积—良率—硅成本曲线（含 400 mm² Chiplet vs 800 mm² 满光罩算例）与先进封装良率乘法惩罚对比图
  - `b200-fp8-roofline.png`：NVIDIA B200 FP8 Roofline 屋顶线示意图（含稠密 4,500 TFLOPS、2:4 稀疏 9,000 TFLOPS 虚线、拐点 $I^*=562.5$ 与 $B=1$ Decode 位置）
- 可复用导出：`exports/*.svg`、`exports/*.pdf`
- 唯一源码：`source/physics_to_pnl_figures.py`

## 重建命令

```bash
uv run --with matplotlib --with numpy --with pillow python3 render.py
```
