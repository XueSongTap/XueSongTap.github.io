# 帕累托前沿文章配图说明

- 对应文章：`../../../../_posts/2026/12/2026-12-27-llm-inference-pareto-frontier.md`
- 输出白底 PNG：`../../../../img/2026/12/27/`
  - `decode-pareto-frontier-sla.png`：大模型 Decode 帕累托前沿示意图（含文中 $B=1 \to 256$ 手算轨迹、内部被支配配置、实时 Agent / 离线批处理两条 SLA 垂线，以及“调 Batch 沿曲线滑行”vs“架构升级整条前沿右上外推”的对比）
- 可复用导出：`exports/*.svg`、`exports/*.pdf`
- 唯一源码：`source/pareto_frontier_figures.py`

## 重建命令

```bash
uv run --with matplotlib --with numpy --with pillow python3 render.py
```
