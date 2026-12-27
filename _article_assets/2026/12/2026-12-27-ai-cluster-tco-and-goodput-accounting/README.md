# TCO 与 Goodput 文章配图说明

- 对应文章：`../../../../_posts/2026/12/2026-12-27-ai-cluster-tco-and-goodput-accounting.md`
- 输出白底 PNG：`../../../../img/2026/12/27/`
  - `tco-goodput-cost-reversal.png`：A 卡 vs 硬件便宜 40% 的 B 卡在全口径小时成本（分子）与每百万有效 Token 成本（分母叠加后反转）对比图
  - `cluster-mtbf-goodput-curve.png`：万卡集群平均故障间隔（MTBF）与集群有效运行率 $\eta_{\text{cluster}}$ 关系曲线（对比 0.75 小时 vs 0.25 小时单次恢复耗时）
- 可复用导出：`exports/*.svg`、`exports/*.pdf`
- 唯一源码：`source/tco_goodput_figures.py`

## 重建命令

```bash
uv run --with matplotlib --with numpy --with pillow python3 render.py
```
