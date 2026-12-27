/*
 * Diffusion & Flow Matching — Interactive Presentation (Screen 3 & Screen 4)
 * Zero-dependency plain-JS IIFE (compatible with both http:// and file://).
 *
 * Mounts:
 *   #screen-3 — 欧拉法采样与 ODE vs SDE 多步积分沙盒 (§3.1 – §3.2)
 *   #screen-4 — Reflow 轨迹拉直 & 读论文 5 步快速对齐工作台 (§3.2 延伸 & §4)
 *
 * Consumes window.DFMEngine (from math-engine.js) and listens to `dfm:screenchange`.
 */
(function () {
  'use strict';

  /* ========================================================================
     1. Shared Helpers & Scoped Styles
     ======================================================================== */

  function escapeHtml(str) {
    return String(str == null ? '' : str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function fmtNum(v, digits) {
    if (typeof v !== 'number' || !isFinite(v)) return '—';
    return v.toFixed(digits == null ? 3 : digits);
  }

  function fmtPct(ratio) {
    if (typeof ratio !== 'number' || !isFinite(ratio)) return '—';
    return (ratio * 100).toFixed(1) + '%';
  }

  function setupHiDpiCanvas(canvas, cssW, cssH) {
    var dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    var w = Math.max(120, Math.round(cssW));
    var h = Math.max(120, Math.round(cssH));
    var targetW = Math.round(w * dpr);
    var targetH = Math.round(h * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    var ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h, dpr: dpr };
  }

  function getCanvasSize(wrapEl, fallbackW, fallbackH) {
    if (!wrapEl) return { w: fallbackW, h: fallbackH };
    var rect = wrapEl.getBoundingClientRect();
    var w = rect.width > 40 ? rect.width : fallbackW;
    var h = rect.height > 40 ? rect.height : fallbackH;
    return { w: w, h: h };
  }

  function drawRoundedRect(ctx, x, y, w, h, r) {
    if (w <= 0 || h <= 0) return;
    var rr = Math.max(0, Math.min(r, w / 2, h / 2));
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.lineTo(x + w - rr, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
    ctx.lineTo(x + w, y + h - rr);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
    ctx.lineTo(x + rr, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rr);
    ctx.lineTo(x, y + rr);
    ctx.quadraticCurveTo(x, y, x + rr, y);
    ctx.closePath();
  }

  function drawArrowHead(ctx, x1, y1, x2, y2, size, color) {
    var angle = Math.atan2(y2 - y1, x2 - x1);
    ctx.save();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - size * Math.cos(angle - Math.PI / 6), y2 - size * Math.sin(angle - Math.PI / 6));
    ctx.lineTo(x2 - size * Math.cos(angle + Math.PI / 6), y2 - size * Math.sin(angle + Math.PI / 6));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function injectScopedStyles() {
    if (document.getElementById('dfm-s34-styles')) return;
    var style = document.createElement('style');
    style.id = 'dfm-s34-styles';
    style.textContent = [
      /* ---------------- Screen 3: ODE/SDE Sandbox & Toy Euler ---------------- */
      '#screen-3 .s3-ctrl-stack { display: flex; flex-direction: column; gap: 8px; margin-bottom: 10px; }',
      '#screen-3 .s3-ctrl-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; padding: 7px 10px; border-radius: var(--radius-sm); background: var(--surface-soft); border: 1px solid var(--border); }',
      '#screen-3 .s3-ctrl-group { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }',
      '#screen-3 .s3-ctrl-label { font-size: 11.5px; font-weight: 700; color: var(--muted); white-space: nowrap; }',

      '#screen-3 .s3-sde-bar { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; padding: 7px 11px; border-radius: var(--radius-sm); background: var(--purple-soft); border: 1px solid var(--purple-border); transition: background 180ms ease, border-color 180ms ease, opacity 180ms ease; }',
      '#screen-3 .s3-sde-bar.is-dimmed { background: var(--surface-subtle); border-color: var(--border); opacity: 0.78; }',
      '#screen-3 .s3-sde-bar.is-warning { background: var(--red-soft); border-color: var(--red-border); }',
      '#screen-3 .s3-sde-slider { flex: 1 1 170px; max-width: 260px; }',
      '#screen-3 .s3-sde-tag { font-family: var(--font-mono); font-size: 11px; font-weight: 700; }',

      '#screen-3 .s3-sim-canvas-wrap { height: 354px; }',
      '#screen-3 .s3-sim-canvas-wrap canvas { width: 100%; height: 100%; display: block; }',
      '#screen-3 .s3-stat-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin-top: 9px; }',
      '#screen-3 .s3-insight { margin-top: 9px; padding: 8px 11px; border-radius: var(--radius-sm); background: var(--surface-subtle); border: 1px solid var(--border); border-left: 3px solid var(--accent); font-size: 12px; line-height: 1.48; color: var(--ink-secondary); }',
      '#screen-3 .s3-insight.is-warn { border-left-color: var(--red); background: var(--red-soft); border-color: var(--red-border); }',
      '#screen-3 .s3-insight.is-pass { border-left-color: var(--green); background: var(--green-soft); border-color: var(--green-border); }',

      '#screen-3 .s3-toy-presets { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; margin-bottom: 8px; }',
      '#screen-3 .s3-toy-canvas-wrap { height: 222px; margin-top: 8px; }',
      '#screen-3 .s3-toy-canvas-wrap canvas { width: 100%; height: 100%; display: block; }',
      '#screen-3 .s3-toy-stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; margin-top: 9px; }',
      '#screen-3 .s3-toy-table { margin-top: 9px; }',
      '#screen-3 .s3-toy-table tbody tr { cursor: pointer; transition: background 120ms ease; }',
      '#screen-3 .s3-toy-table tbody tr:hover { background: var(--surface-subtle); }',
      '#screen-3 .s3-toy-table tbody tr.is-active { background: var(--accent-soft); font-weight: 650; }',
      '#screen-3 .s3-simfree-callout { margin-top: 10px; }',
      '#screen-3 .s3-ext-link { display: inline-flex; align-items: center; gap: 6px; margin-top: 7px; padding: 4px 10px; border-radius: var(--radius-pill); background: var(--surface); border: 1px solid var(--amber-border); color: #92400e; font-size: 11.5px; font-weight: 650; text-decoration: none; transition: background 130ms ease, border-color 130ms ease, color 130ms ease; }',
      '#screen-3 .s3-ext-link:hover { background: var(--accent-soft); border-color: var(--accent-border); color: var(--accent); }',

      /* ---------------- Screen 4: Reflow Twin Canvases & 5-Step Matrix ---------------- */
      '#screen-4 .s4-reflow-bar { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; padding: 8px 11px; border-radius: var(--radius-sm); background: var(--surface-soft); border: 1px solid var(--border); margin-bottom: 10px; }',
      '#screen-4 .s4-twin-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }',
      '#screen-4 .s4-subpanel { display: flex; flex-direction: column; gap: 7px; padding: 11px 12px; border-radius: var(--radius-md); background: var(--surface-subtle); border: 1px solid var(--border); min-width: 0; }',
      '#screen-4 .s4-subpanel.is-reflow { border-color: var(--green-border); background: #fafdfb; }',
      '#screen-4 .s4-subpanel-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }',
      '#screen-4 .s4-subpanel-title { font-size: 13px; font-weight: 700; color: var(--ink); display: flex; align-items: center; gap: 6px; }',
      '#screen-4 .s4-reflow-canvas-wrap { height: 242px; }',
      '#screen-4 .s4-reflow-canvas-wrap canvas { width: 100%; height: 100%; display: block; }',
      '#screen-4 .s4-compare-strip { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin-top: 10px; }',

      '#screen-4 .s4-align-bar { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; padding: 9px 12px; border-radius: var(--radius-sm); background: var(--surface-soft); border: 1px solid var(--border); margin-bottom: 10px; }',
      '#screen-4 .s4-paper-pickers { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }',
      '#screen-4 .s4-picker-group { display: inline-flex; align-items: center; gap: 6px; }',
      '#screen-4 .s4-picker-dot { width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }',
      '#screen-4 .s4-snr-box { display: flex; align-items: center; gap: 10px; flex: 1 1 310px; max-width: 470px; flex-wrap: wrap; }',
      '#screen-4 .s4-snr-slider { flex: 1 1 150px; }',
      '#screen-4 .s4-pair-presets { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; }',

      '#screen-4 .s4-matrix-table th, #screen-4 .s4-matrix-table td { padding: 8px 10px; vertical-align: top; line-height: 1.48; }',
      '#screen-4 .s4-step-cell { width: 185px; min-width: 165px; }',
      '#screen-4 .s4-step-title { display: flex; align-items: center; gap: 6px; font-weight: 700; color: var(--ink); font-size: 12.5px; }',
      '#screen-4 .s4-step-num { display: inline-flex; align-items: center; justify-content: center; width: 19px; height: 19px; border-radius: 50%; background: var(--accent-soft); color: var(--accent); border: 1px solid var(--accent-border); font-family: var(--font-mono); font-size: 11px; font-weight: 750; flex-shrink: 0; }',
      '#screen-4 .s4-step-q { font-size: 11px; color: var(--muted); margin-top: 2px; padding-left: 25px; }',
      '#screen-4 .s4-paper-col { min-width: 220px; }',
      '#screen-4 .s4-note-col { min-width: 210px; color: var(--muted); font-size: 11.5px; }',
      '#screen-4 .s4-cell-main { font-size: 12px; color: var(--ink); font-weight: 500; }',
      '#screen-4 .s4-cell-sub { margin-top: 4px; display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }',
      '#screen-4 .s4-scale-banner { margin-top: 10px; display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; padding: 8px 12px; border-radius: var(--radius-sm); background: var(--accent-soft); border: 1px solid var(--accent-border); font-size: 12px; color: var(--ink-secondary); }',

      /* Responsive tweaks at 1200px & below */
      '@media (max-width: 1240px) {',
      '  #screen-3 .s3-sim-canvas-wrap { height: 326px; }',
      '  #screen-3 .s3-toy-canvas-wrap { height: 206px; }',
      '  #screen-4 .s4-reflow-canvas-wrap { height: 224px; }',
      '  #screen-4 .s4-step-cell { width: 158px; min-width: 145px; }',
      '  #screen-4 .s4-paper-col { min-width: 180px; }',
      '  #screen-4 .s4-note-col { min-width: 175px; }',
      '}',
      '@media (max-width: 1100px) {',
      '  #screen-3 .s3-stat-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }',
      '  #screen-4 .s4-twin-grid { grid-template-columns: 1fr; }',
      '  #screen-4 .s4-compare-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }',
      '}'
    ].join('\n');
    document.head.appendChild(style);
  }

  /* ========================================================================
     2. Screen 3 — Euler Sampling & ODE vs SDE Sandbox (§3.1 – §3.2)
     ======================================================================== */

  function mountScreen3(engine) {
    var root = document.getElementById('screen-3');
    if (!root) return null;

    var NFE_CHOICES = [2, 4, 8, 16, 32];
    var TOY_PRESETS = [
      { n: 4, label: 'n = 4 → 0.316', note: '实际边走边减速，一直用起点速度导致走过头' },
      { n: 10, label: 'n = 10 → 0.349', note: '步长缩小，截断误差明显收敛' },
      { n: 100, label: 'n = 100 → 0.366', note: '已非常接近真实解析值 0.368' }
    ];

    var state = {
      mode: 'ode', // 'ode' | 'sde' | 'both'
      scheduleId: 'condot', // 'condot' | 'vp'
      steps: 16,
      count: 56,
      sdeNoiseScale: 1.0,
      includeScoreCorrection: true,
      seed: 42,
      currentStep: 16,
      playing: false,
      playTimer: null,
      simData: null,
      toyN: 4
    };

    root.innerHTML = [
      '<div class="screen-head">',
      '  <div class="screen-head-main">',
      '    <div class="screen-kicker">第 3 步 · 学会方向后，怎么把雪花噪点一步步走成图？</div>',
      '    <h1 class="screen-title">欧拉法一步步走回原图：稳步走（ODE）vs 边抖边走（SDE）</h1>',
      '    <p class="screen-subtitle">模型只告诉你每一步该往哪走，不直接吐出成品图——所以生成时要从一团纯噪点出发，按“位移 = 速度 × 步长”一步步往前推。</p>',
      '  </div>',
      '  <div class="screen-head-right">',
      '    <span class="pill pill-accent mono">ODE：只按方向走</span>',
      '    <span class="pill pill-purple mono">SDE：边抖边往回拉</span>',
      '  </div>',
      '</div>',

      '<div class="grid-12">',
      '  <!-- Left Hero Card: 2D Particle Transport Sandbox -->',
      '  <div class="card col-span-7">',
      '    <div class="card-header">',
      '      <div>',
      '        <h2 class="card-title">噪点走回目标动画：稳步走 vs 边抖边走</h2>',
      '        <p class="card-subtitle">56 个随机噪点从中间出发，一步步走向“猫”和“狗”两团目标。试着切到 SDE 再关掉“往回拉的纠偏力”看看会发生什么！</p>',
      '      </div>',
      '      <span class="badge-info" id="s3-mode-badge">稳步走 (ODE)</span>',
      '    </div>',

      '    <div class="s3-ctrl-stack">',
      '      <div class="s3-ctrl-row">',
      '        <div class="segmented" id="s3-mode-seg" role="group" aria-label="采样模式">',
      '          <button type="button" class="seg-btn is-active" data-mode="ode">稳步走 ODE (流模型)</button>',
      '          <button type="button" class="seg-btn" data-mode="sde">边抖边走 SDE (扩散)</button>',
      '          <button type="button" class="seg-btn" data-mode="both">两种叠加对比</button>',
      '        </div>',
      '        <div class="segmented" id="s3-sched-seg" role="group" aria-label="路径形状">',
      '          <button type="button" class="seg-btn is-active" data-sched="condot">直线路线 (CondOT)</button>',
      '          <button type="button" class="seg-btn" data-sched="vp">弯曲路线 (VP)</button>',
      '        </div>',
      '      </div>',

      '      <div class="s3-ctrl-row">',
      '        <div class="s3-ctrl-group">',
      '          <span class="s3-ctrl-label">生成步数</span>',
      '          <div class="segmented" id="s3-nfe-seg" role="group" aria-label="生成步数">',
      NFE_CHOICES.map(function (n) {
        return '<button type="button" class="seg-btn' + (n === state.steps ? ' is-active' : '') + '" data-nfe="' + n + '">' + n + ' 步</button>';
      }).join(''),
      '          </div>',
      '        </div>',
      '        <div class="s3-ctrl-group">',
      '          <button type="button" class="btn btn-sm btn-primary" id="s3-play-btn">▶ 播放动画</button>',
      '          <button type="button" class="btn btn-sm" id="s3-step-btn">走 1 步</button>',
      '          <button type="button" class="btn btn-sm" id="s3-reseed-btn">换一批起点</button>',
      '          <button type="button" class="btn btn-sm btn-ghost" id="s3-reset-btn">重置</button>',
      '        </div>',
      '      </div>',

      '      <div class="s3-sde-bar is-dimmed" id="s3-sde-bar">',
      '        <div class="slider-row s3-sde-slider">',
      '          <label for="s3-gt-slider">每步抖动幅度 gₜ</label>',
      '          <input type="range" id="s3-gt-slider" min="0.2" max="1.8" step="0.1" value="1.0">',
      '          <span class="slider-val" id="s3-gt-val">1.0×</span>',
      '        </div>',
      '        <label class="toggle-switch" for="s3-score-toggle">',
      '          <input type="checkbox" id="s3-score-toggle" checked>',
      '          <span class="toggle-track" aria-hidden="true"></span>',
      '          <span>往回拉的纠偏力 <span class="mono">+½g²·s</span></span>',
      '        </label>',
      '        <span class="s3-sde-tag badge-neutral" id="s3-sde-status">切到 SDE 生效</span>',
      '      </div>',
      '    </div>',

      '    <div class="canvas-frame s3-sim-canvas-wrap" id="s3-sim-wrap">',
      '      <canvas id="s3-sim-canvas" aria-label="2D 粒子 ODE 与 SDE 采样积分画布"></canvas>',
      '    </div>',

      '    <div class="canvas-legend">',
      '      <div class="legend-items" id="s3-legend-items"></div>',
      '      <span class="mono" id="s3-seed-readout">seed = 42 · N = 56 个噪点</span>',
      '    </div>',

      '    <div class="s3-stat-grid">',
      '      <div class="stat-box">',
      '        <div class="stat-label">已走步数 / 总步数</div>',
      '        <div class="stat-value" id="s3-stat-step">16 / 16</div>',
      '        <div class="stat-note mono" id="s3-stat-t">t = 1.000 · h = 0.0625</div>',
      '      </div>',
      '      <div class="stat-box">',
      '        <div class="stat-label">走到目标的比例</div>',
      '        <div class="stat-value" id="s3-stat-hit">—</div>',
      '        <div class="stat-note" id="s3-stat-hit-note">落入目标圈内</div>',
      '      </div>',
      '      <div class="stat-box">',
      '        <div class="stat-label">离目标平均多远</div>',
      '        <div class="stat-value" id="s3-stat-dist">—</div>',
      '        <div class="stat-note" id="s3-stat-dist-note">越小越精准</div>',
      '      </div>',
      '      <div class="stat-box">',
      '        <div class="stat-label">绕路程度</div>',
      '        <div class="stat-value" id="s3-stat-curve">—</div>',
      '        <div class="stat-note">1.00× = 完全走直线</div>',
      '      </div>',
      '    </div>',

      '    <div class="s3-insight" id="s3-insight"></div>',
      '  </div>',

      '  <!-- Right Card: §3.1 Hand-Calculated Euler Toy Example + §3.2 Simulation-Free Callout -->',
      '  <div class="card col-span-5">',
      '    <div class="card-header">',
      '      <div>',
      '        <h2 class="card-title">小算例看懂“步子太大为什么会走歪”</h2>',
      '        <p class="card-subtitle">假设越靠近 0 走得越慢（速度 u = −x），从 1 出发走完后真答案是 0.368</p>',
      '      </div>',
      '      <span class="pill pill-green mono">真答案 0.3679</span>',
      '    </div>',

      '    <div class="s3-toy-presets" id="s3-toy-presets">',
      TOY_PRESETS.map(function (p) {
        return '<button type="button" class="btn btn-sm' + (p.n === state.toyN ? ' btn-active' : '') + '" data-toy-n="' + p.n + '">' + p.label + '</button>';
      }).join(''),
      '    </div>',

      '    <div class="slider-row">',
      '      <label for="s3-toy-slider">分几步走完（n）</label>',
      '      <input type="range" id="s3-toy-slider" min="2" max="100" step="1" value="' + state.toyN + '">',
      '      <span class="slider-val" id="s3-toy-val">n = 4</span>',
      '    </div>',

      '    <div class="canvas-frame s3-toy-canvas-wrap" id="s3-toy-wrap">',
      '      <canvas id="s3-toy-canvas" aria-label="1D 欧拉法步长误差对比曲线"></canvas>',
      '    </div>',

      '    <div class="s3-toy-stats">',
      '      <div class="stat-box">',
      '        <div class="stat-label">每步跨度 h</div>',
      '        <div class="stat-value" id="s3-toy-h">0.2500</div>',
      '        <div class="stat-note mono" id="s3-toy-n-note">一共走 4 步</div>',
      '      </div>',
      '      <div class="stat-box">',
      '        <div class="stat-label">欧拉法落点</div>',
      '        <div class="stat-value" id="s3-toy-x1" style="color: var(--accent);">0.3164</div>',
      '        <div class="stat-note mono">真答案 0.3679</div>',
      '      </div>',
      '      <div class="stat-box">',
      '        <div class="stat-label">走歪了多少</div>',
      '        <div class="stat-value" id="s3-toy-err" style="color: var(--red);">0.0515</div>',
      '        <div class="stat-note mono" id="s3-toy-rel">偏了 14.0%</div>',
      '      </div>',
      '    </div>',

      '    <div class="data-table-wrap s3-toy-table">',
      '      <table class="data-table" id="s3-toy-ref-table">',
      '        <thead>',
      '          <tr><th>步数 n</th><th class="num">每步跨度</th><th class="num">最终落点</th><th>为什么会偏？（点击切换）</th></tr>',
      '        </thead>',
      '        <tbody>',
      '          <tr data-toy-row="4" class="is-active"><td class="mono">4</td><td class="num">0.25</td><td class="num">0.316</td><td>实际边走边减速，一直用起点速度就刹不住车</td></tr>',
      '          <tr data-toy-row="10"><td class="mono">10</td><td class="num">0.10</td><td class="num">0.349</td><td>步子改小一点，立刻准了很多</td></tr>',
      '          <tr data-toy-row="100"><td class="mono">100</td><td class="num">0.01</td><td class="num">0.366</td><td>分 100 小步走，几乎和真答案 0.368 重合</td></tr>',
      '        </tbody>',
      '      </table>',
      '    </div>',

      '    <div class="callout callout-warn s3-simfree-callout">',
      '      <div><strong>最容易搞混的一点：训练时不用跑这个循环！只有画图生成时才一步步循环走。</strong></div>',
      '      <div style="margin-top: 3px; font-size: 12px;">训练时每次随机挑一个时间点，直接教模型这一步该往哪走（论文叫 <span class="mono">simulation-free</span>）；平时在生图软件里选的 “20 steps / 50 steps”，就是生成时把这套循环跑 20 或 50 遍。</div>',
      '      <a class="s3-ext-link" href="/2026/11/10/video-dit-acceleration.html">延伸阅读：视频 DiT 怎么把几十步推理变快？ →</a>',
      '    </div>',
      '  </div>',
      '</div>'
    ].join('\n');

    // DOM refs
    var modeSeg = root.querySelector('#s3-mode-seg');
    var schedSeg = root.querySelector('#s3-sched-seg');
    var nfeSeg = root.querySelector('#s3-nfe-seg');
    var playBtn = root.querySelector('#s3-play-btn');
    var stepBtn = root.querySelector('#s3-step-btn');
    var reseedBtn = root.querySelector('#s3-reseed-btn');
    var resetBtn = root.querySelector('#s3-reset-btn');
    var sdeBar = root.querySelector('#s3-sde-bar');
    var gtSlider = root.querySelector('#s3-gt-slider');
    var gtVal = root.querySelector('#s3-gt-val');
    var scoreToggle = root.querySelector('#s3-score-toggle');
    var sdeStatus = root.querySelector('#s3-sde-status');
    var modeBadge = root.querySelector('#s3-mode-badge');

    var simWrap = root.querySelector('#s3-sim-wrap');
    var simCanvas = root.querySelector('#s3-sim-canvas');
    var legendItems = root.querySelector('#s3-legend-items');
    var seedReadout = root.querySelector('#s3-seed-readout');
    var statStep = root.querySelector('#s3-stat-step');
    var statT = root.querySelector('#s3-stat-t');
    var statHit = root.querySelector('#s3-stat-hit');
    var statHitNote = root.querySelector('#s3-stat-hit-note');
    var statDist = root.querySelector('#s3-stat-dist');
    var statDistNote = root.querySelector('#s3-stat-dist-note');
    var statCurve = root.querySelector('#s3-stat-curve');
    var insightEl = root.querySelector('#s3-insight');

    var toyPresets = root.querySelector('#s3-toy-presets');
    var toySlider = root.querySelector('#s3-toy-slider');
    var toyVal = root.querySelector('#s3-toy-val');
    var toyWrap = root.querySelector('#s3-toy-wrap');
    var toyCanvas = root.querySelector('#s3-toy-canvas');
    var toyH = root.querySelector('#s3-toy-h');
    var toyNNote = root.querySelector('#s3-toy-n-note');
    var toyX1 = root.querySelector('#s3-toy-x1');
    var toyErr = root.querySelector('#s3-toy-err');
    var toyRel = root.querySelector('#s3-toy-rel');
    var toyTable = root.querySelector('#s3-toy-ref-table');

    function stopPlayback() {
      state.playing = false;
      if (state.playTimer !== null) {
        window.clearInterval(state.playTimer);
        state.playTimer = null;
      }
      playBtn.textContent = '▶ 播放动画';
    }

    function recomputeSimulation(resetToEnd) {
      state.simData = engine.simulateParticles({
        count: state.count,
        steps: state.steps,
        mode: state.mode,
        scheduleId: state.scheduleId,
        sdeNoiseScale: state.sdeNoiseScale,
        includeScoreCorrection: state.includeScoreCorrection,
        seed: state.seed
      });
      if (resetToEnd) {
        state.currentStep = state.steps;
      } else {
        state.currentStep = clamp(state.currentStep, 0, state.steps);
      }
    }

    function computeStepMetrics(particles, modes, stepIdx) {
      var hitRadius = 0.8;
      var hitCount = 0;
      var sumDist = 0;
      var sumStraight = 0;
      var n = particles.length;
      for (var i = 0; i < n; i++) {
        var path = particles[i].path;
        var idx = Math.min(stepIdx, path.length - 1);
        var pt = path[idx];
        var bestD = Infinity;
        for (var m = 0; m < modes.length; m++) {
          var d = Math.hypot(pt.x - modes[m].x, pt.y - modes[m].y);
          if (d < bestD) bestD = d;
        }
        if (bestD <= hitRadius) hitCount++;
        sumDist += bestD;

        if (idx === 0) {
          sumStraight += 1;
        } else {
          var arc = 0;
          for (var s = 0; s < idx; s++) {
            arc += Math.hypot(path[s + 1].x - path[s].x, path[s + 1].y - path[s].y);
          }
          var chord = Math.hypot(pt.x - path[0].x, pt.y - path[0].y);
          sumStraight += chord > 1e-5 ? arc / chord : 1;
        }
      }
      return {
        hitCount: hitCount,
        hitRate: hitCount / n,
        meanDist: sumDist / n,
        meanStraight: sumStraight / n
      };
    }

    function updateSdeControlsUI() {
      var sdeActive = state.mode === 'sde' || state.mode === 'both';
      gtVal.textContent = state.sdeNoiseScale.toFixed(1) + '×';
      scoreToggle.checked = state.includeScoreCorrection;

      sdeBar.classList.remove('is-dimmed', 'is-warning');
      if (!sdeActive) {
        sdeBar.classList.add('is-dimmed');
        sdeStatus.className = 's3-sde-tag badge-neutral';
        sdeStatus.textContent = '切到 SDE 时生效';
      } else if (!state.includeScoreCorrection) {
        sdeBar.classList.add('is-warning');
        sdeStatus.className = 's3-sde-tag badge-fail';
        sdeStatus.textContent = '⚠ 关了纠偏 · 点云抖散';
      } else {
        sdeStatus.className = 's3-sde-tag badge-pass';
        sdeStatus.textContent = '✓ 一抖一拉正好抵消';
      }

      if (state.mode === 'ode') {
        modeBadge.className = 'badge-info';
        modeBadge.textContent = '稳步走 ODE (' + (state.scheduleId === 'condot' ? '直线' : '弯曲') + ')';
      } else if (state.mode === 'sde') {
        modeBadge.className = state.includeScoreCorrection ? 'badge-purple' : 'badge-fail';
        modeBadge.textContent = state.includeScoreCorrection ? '边抖边走 SDE (带纠偏)' : '边抖边走 SDE (无纠偏会散)';
      } else {
        modeBadge.className = state.includeScoreCorrection ? 'badge-pass' : 'badge-warn';
        modeBadge.textContent = state.includeScoreCorrection ? '稳步走 vs 边抖边走' : 'ODE vs 没纠偏的 SDE';
      }

      // Sync segmented button states
      var modeBtns = modeSeg.querySelectorAll('.seg-btn');
      for (var i = 0; i < modeBtns.length; i++) {
        modeBtns[i].classList.toggle('is-active', modeBtns[i].getAttribute('data-mode') === state.mode);
      }
      var schedBtns = schedSeg.querySelectorAll('.seg-btn');
      for (var j = 0; j < schedBtns.length; j++) {
        schedBtns[j].classList.toggle('is-active', schedBtns[j].getAttribute('data-sched') === state.scheduleId);
      }
      var nfeBtns = nfeSeg.querySelectorAll('.seg-btn');
      for (var k = 0; k < nfeBtns.length; k++) {
        nfeBtns[k].classList.toggle('is-active', Number(nfeBtns[k].getAttribute('data-nfe')) === state.steps);
      }
    }

    function updateSimStatsAndLegend() {
      var data = state.simData;
      if (!data) return;
      var k = state.currentStep;
      var n = state.steps;
      var t = k / n;
      var h = 1 / n;

      statStep.textContent = k + ' / ' + n;
      statT.textContent = 't = ' + t.toFixed(3) + ' · h = ' + h.toFixed(4);
      seedReadout.textContent = 'seed = ' + state.seed + ' · N = ' + state.count + ' 粒子';

      var modes = data.modes;
      var sdeColor = state.includeScoreCorrection ? '#7c3aed' : '#dc2626';

      if (state.mode === 'both') {
        var mOde = computeStepMetrics(data.ode.particles, modes, k);
        var mSde = computeStepMetrics(data.sde.particles, modes, k);

        statHit.innerHTML =
          '<span style="color:var(--accent)">' + Math.round(mOde.hitRate * 100) + '%</span>' +
          ' <span style="color:var(--muted);font-size:12px;">vs</span> ' +
          '<span style="color:' + sdeColor + '">' + Math.round(mSde.hitRate * 100) + '%</span>';
        statHitNote.textContent = 'ODE ' + mOde.hitCount + '/' + state.count + ' · SDE ' + mSde.hitCount + '/' + state.count;

        statDist.innerHTML =
          '<span style="color:var(--accent)">' + mOde.meanDist.toFixed(2) + '</span>' +
          ' <span style="color:var(--muted);font-size:12px;">vs</span> ' +
          '<span style="color:' + sdeColor + '">' + mSde.meanDist.toFixed(2) + '</span>';
        statDistNote.textContent = 'ODE 均值 vs SDE 均值';

        statCurve.innerHTML =
          '<span style="color:var(--accent)">' + mOde.meanStraight.toFixed(2) + '×</span>' +
          ' <span style="color:var(--muted);font-size:12px;">/</span> ' +
          '<span style="color:' + sdeColor + '">' + mSde.meanStraight.toFixed(2) + '×</span>';

        legendItems.innerHTML = [
          '<span class="legend-item"><span class="legend-line" style="border-color:#2563eb;"></span>ODE 确定性轨迹</span>',
          '<span class="legend-item"><span class="legend-line" style="border-color:' + sdeColor + ';"></span>SDE 随机轨迹' + (state.includeScoreCorrection ? '' : '（无修正）') + '</span>',
          '<span class="legend-item"><span class="legend-swatch" style="background:#2563eb;"></span>猫 z₁</span>',
          '<span class="legend-item"><span class="legend-swatch" style="background:#d97706;"></span>狗 z₂</span>'
        ].join('');
      } else {
        var activeRun = state.mode === 'ode' ? data.ode : data.sde;
        var m = computeStepMetrics(activeRun.particles, modes, k);
        var hitColor = k < n ? 'var(--ink)' : m.hitRate >= 0.9 ? 'var(--green)' : m.hitRate >= 0.72 ? 'var(--amber)' : 'var(--red)';

        statHit.innerHTML = '<span style="color:' + hitColor + '">' + fmtPct(m.hitRate) + '</span>';
        statHitNote.textContent = m.hitCount + ' / ' + state.count + ' 落入目标半径';
        statDist.textContent = m.meanDist.toFixed(3);
        statDistNote.textContent = k === n ? '终点距最近模态均距' : '当前时刻距模态均距';
        statCurve.textContent = m.meanStraight.toFixed(2) + '×';

        if (state.mode === 'ode') {
          legendItems.innerHTML = [
            '<span class="legend-item"><span class="legend-line" style="border-color:#2563eb;"></span>去往猫 z₁ 的 ODE 轨迹</span>',
            '<span class="legend-item"><span class="legend-line" style="border-color:#d97706;"></span>去往狗 z₂ 的 ODE 轨迹</span>',
            '<span class="legend-item"><span class="legend-swatch" style="background:#94a3b8;"></span>起点 X₀</span>'
          ].join('');
        } else {
          legendItems.innerHTML = [
            '<span class="legend-item"><span class="legend-line" style="border-color:' + sdeColor + ';"></span>SDE 欧拉–丸山随机路径</span>',
            '<span class="legend-item"><span class="legend-swatch" style="background:#2563eb;"></span>猫 z₁ 目标区</span>',
            '<span class="legend-item"><span class="legend-swatch" style="background:#d97706;"></span>狗 z₂ 目标区</span>'
          ].join('');
        }
      }

      // Dynamic editorial insight
      insightEl.className = 's3-insight';
      if ((state.mode === 'sde' || state.mode === 'both') && !state.includeScoreCorrection) {
        insightEl.classList.add('is-warn');
        insightEl.innerHTML =
          '<strong>你看！关掉“往回拉的纠偏力”后点云散掉了：</strong>每一步硬塞的随机抖动没人往回拉，最后很多点飘在目标外面。重新打开开关，点云就会立刻收紧回到猫和狗上。';
      } else if (state.mode === 'both') {
        insightEl.classList.add('is-pass');
        insightEl.innerHTML =
          '<strong>同一批起点，两种走法：</strong>蓝线（ODE）稳稳滑过去；紫线（SDE）一路左右晃，但靠“往回拉的纠偏力”兜住，最终落点和蓝线一样准。';
      } else if (state.mode === 'sde') {
        insightEl.innerHTML =
          '<strong>扩散模型为什么边抖还能走准？</strong>每步加噪把点“抖散”，同时加一份向高概率区拉回的力（<span class="mono">+½g²·s</span>），一抖一拉刚好抵消！试着关掉上面开关看看效果。';
      } else if (state.scheduleId === 'vp') {
        insightEl.innerHTML =
          '<strong>弯曲路线（VP）：</strong>路本身比较弯，步数少时（试着点 <span class="mono">2 步 / 4 步</span>）每步走直线切线就容易甩飞；切回“直线路线”对比一下差距。';
      } else {
        insightEl.innerHTML =
          '<strong>直线路线（CondOT）：</strong>路更顺直、几乎不绕弯，所以不用走很多步也能稳稳走到“猫”和“狗”两个目标区——这就是 Flux / SD3 更省步数的原因。';
      }
    }

    function drawSimCanvas() {
      var data = state.simData;
      if (!data) return;
      var size = getCanvasSize(simWrap, 720, 354);
      var setup = setupHiDpiCanvas(simCanvas, size.w, size.h);
      var ctx = setup.ctx;
      var w = setup.w;
      var h = setup.h;

      ctx.clearRect(0, 0, w, h);

      // Background warm paper gradient
      var bgGrad = ctx.createLinearGradient(0, 0, 0, h);
      bgGrad.addColorStop(0, '#fcfbf9');
      bgGrad.addColorStop(1, '#f6f4ee');
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, w, h);

      // Aspect-preserving world -> canvas transform
      var pad = { left: 32, right: 20, top: 24, bottom: 26 };
      var plotW = w - pad.left - pad.right;
      var plotH = h - pad.top - pad.bottom;
      var worldHalfX = 3.55;
      var worldHalfY = 2.65;
      var scale = Math.min(plotW / (2 * worldHalfX), plotH / (2 * worldHalfY));
      var cx0 = pad.left + plotW / 2;
      var cy0 = pad.top + plotH / 2;

      function toX(wx) { return cx0 + wx * scale; }
      function toY(wy) { return cy0 - wy * scale; }

      var k = state.currentStep;
      var t = k / state.steps;

      // Subtle grid lines
      ctx.save();
      ctx.strokeStyle = 'rgba(20, 24, 31, 0.055)';
      ctx.lineWidth = 1;
      for (var gx = -3; gx <= 3; gx++) {
        var px = toX(gx);
        ctx.beginPath();
        ctx.moveTo(px, pad.top);
        ctx.lineTo(px, h - pad.bottom);
        ctx.stroke();
      }
      for (var gy = -2; gy <= 2; gy++) {
        var py = toY(gy);
        ctx.beginPath();
        ctx.moveTo(pad.left, py);
        ctx.lineTo(w - pad.right, py);
        ctx.stroke();
      }

      // Origin axes
      ctx.strokeStyle = 'rgba(20, 24, 31, 0.14)';
      ctx.beginPath();
      ctx.moveTo(pad.left, cy0);
      ctx.lineTo(w - pad.right, cy0);
      ctx.moveTo(cx0, pad.top);
      ctx.lineTo(cx0, h - pad.bottom);
      ctx.stroke();

      // Axis ticks
      ctx.fillStyle = '#8b95a5';
      ctx.font = '10px "JetBrains Mono", Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      for (var tx = -3; tx <= 3; tx += 1) {
        if (tx === 0) continue;
        ctx.fillText(String(tx), toX(tx), h - pad.bottom + 6);
      }
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (var ty = -2; ty <= 2; ty += 1) {
        if (ty === 0) continue;
        ctx.fillText(String(ty), pad.left - 6, toY(ty));
      }
      ctx.restore();

      // Initial N(0, I) reference rings (1-sigma and 2-sigma)
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(100, 116, 139, 0.25)';
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.arc(cx0, cy0, 1.0 * scale, 0, Math.PI * 2);
      ctx.stroke();
      ctx.strokeStyle = 'rgba(100, 116, 139, 0.14)';
      ctx.beginPath();
      ctx.arc(cx0, cy0, 2.0 * scale, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(90, 100, 117, 0.72)';
      ctx.font = '600 10.5px "JetBrains Mono", Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText('X₀ ~ N(0, I)', cx0, cy0 - 1.0 * scale - 4);
      ctx.restore();

      // Subtle background vector field at current t
      var fieldT = clamp(t, 0.03, 0.96);
      var gridPts = engine.sampleVectorFieldGrid(fieldT, data.modes, state.scheduleId, {
        cols: 11,
        rows: 8,
        xMin: -3.2,
        xMax: 3.2,
        yMin: -2.3,
        yMax: 2.3,
        modeStd: 0.25
      });
      ctx.save();
      ctx.strokeStyle = 'rgba(100, 116, 139, 0.18)';
      ctx.lineWidth = 1;
      for (var gi = 0; gi < gridPts.length; gi++) {
        var gp = gridPts[gi];
        var mag = gp.mag;
        if (mag < 1e-4) continue;
        var lenPx = Math.min(15, 4 + mag * 3.1);
        var uxN = gp.ux / mag;
        var uyN = gp.uy / mag;
        var sx = toX(gp.x);
        var sy = toY(gp.y);
        var ex = sx + uxN * lenPx;
        var ey = sy - uyN * lenPx;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(ex, ey);
        ctx.stroke();
        drawArrowHead(ctx, sx, sy, ex, ey, 3.6, 'rgba(100, 116, 139, 0.24)');
      }
      ctx.restore();

      // Target modes halos & crisp centers
      for (var m = 0; m < data.modes.length; m++) {
        var mode = data.modes[m];
        var mx = toX(mode.x);
        var my = toY(mode.y);
        var hitR = 0.8 * scale;

        ctx.save();
        var halo = ctx.createRadialGradient(mx, my, 4, mx, my, hitR);
        halo.addColorStop(0, mode.id === 'cat' ? 'rgba(37, 99, 235, 0.20)' : 'rgba(217, 119, 6, 0.20)');
        halo.addColorStop(1, mode.id === 'cat' ? 'rgba(37, 99, 235, 0.02)' : 'rgba(217, 119, 6, 0.02)');
        ctx.fillStyle = halo;
        ctx.beginPath();
        ctx.arc(mx, my, hitR, 0, Math.PI * 2);
        ctx.fill();

        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = mode.id === 'cat' ? 'rgba(37, 99, 235, 0.45)' : 'rgba(217, 119, 6, 0.45)';
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.arc(mx, my, hitR, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);

        // Center star/crosshair
        ctx.fillStyle = '#ffffff';
        ctx.strokeStyle = mode.color;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(mx, my, 5.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        // Clean mode pill label positioned to the outer left/right of the halo so it never overlaps top HUD chips
        var labelText = mode.label;
        ctx.font = '700 11.5px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
        var tw = ctx.measureText(labelText).width;
        var pillW = tw + 14;
        var pillH = 20;
        var lx = mode.x < 0 ? mx - hitR - pillW - 6 : mx + hitR + 6;
        var ly = my - pillH / 2;
        if (lx < pad.left + 4) {
          lx = mx - pillW / 2;
          ly = my + hitR + 6;
        } else if (lx + pillW > w - pad.right - 4) {
          lx = mx - pillW / 2;
          ly = my - hitR - pillH - 6;
        }
        lx = clamp(lx, pad.left + 4, w - pad.right - pillW - 4);
        ly = clamp(ly, pad.top + 30, h - pad.bottom - pillH - 4);

        drawRoundedRect(ctx, lx, ly, pillW, pillH, 10);
        ctx.fillStyle = 'rgba(255, 255, 255, 0.94)';
        ctx.fill();
        ctx.strokeStyle = mode.color;
        ctx.lineWidth = 1.2;
        ctx.stroke();
        ctx.fillStyle = mode.color;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(labelText, lx + pillW / 2, ly + pillH / 2 + 0.5);
        ctx.restore();
      }

      // Helper to render a particle ensemble
      function drawEnsemble(particles, styleMode) {
        for (var i = 0; i < particles.length; i++) {
          var p = particles[i];
          var path = p.path;
          var maxIdx = Math.min(k, path.length - 1);

          var strokeColor;
          var dotColor;
          if (styleMode === 'ode-colored') {
            strokeColor = p.nearestModeId === 'cat' ? 'rgba(37, 99, 235, 0.34)' : 'rgba(217, 119, 6, 0.34)';
            dotColor = p.nearestModeId === 'cat' ? '#2563eb' : '#d97706';
          } else if (styleMode === 'ode-both') {
            strokeColor = 'rgba(37, 99, 235, 0.28)';
            dotColor = '#2563eb';
          } else {
            // SDE
            if (state.includeScoreCorrection) {
              strokeColor = styleMode === 'sde-both' ? 'rgba(124, 58, 237, 0.26)' : 'rgba(124, 58, 237, 0.32)';
              dotColor = '#7c3aed';
            } else {
              strokeColor = styleMode === 'sde-both' ? 'rgba(220, 38, 38, 0.28)' : 'rgba(220, 38, 38, 0.34)';
              dotColor = '#dc2626';
            }
          }

          // Origin dot
          if (styleMode !== 'sde-both') {
            ctx.fillStyle = 'rgba(148, 163, 184, 0.45)';
            ctx.beginPath();
            ctx.arc(toX(path[0].x), toY(path[0].y), 2.1, 0, Math.PI * 2);
            ctx.fill();
          }

          // Trajectory polyline up to maxIdx
          if (maxIdx > 0) {
            ctx.beginPath();
            ctx.moveTo(toX(path[0].x), toY(path[0].y));
            for (var s = 1; s <= maxIdx; s++) {
              ctx.lineTo(toX(path[s].x), toY(path[s].y));
            }
            ctx.strokeStyle = strokeColor;
            ctx.lineWidth = styleMode === 'ode-colored' ? 1.35 : 1.2;
            ctx.stroke();
          }

          // Current particle dot
          var cur = path[maxIdx];
          var px = toX(cur.x);
          var py = toY(cur.y);
          // Only draw particles within generous visible bounds
          if (px > -12 && px < w + 12 && py > -12 && py < h + 12) {
            ctx.fillStyle = dotColor;
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.arc(px, py, styleMode === 'sde-both' || styleMode === 'ode-both' ? 3.4 : 3.9, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
          }
        }
      }

      if (state.mode === 'ode') {
        drawEnsemble(data.ode.particles, 'ode-colored');
      } else if (state.mode === 'sde') {
        drawEnsemble(data.sde.particles, 'sde-only');
      } else {
        drawEnsemble(data.sde.particles, 'sde-both');
        drawEnsemble(data.ode.particles, 'ode-both');
      }

      // Top-left crisp formula badge inside canvas
      var formulaText;
      var badgeStroke = '#cbd5e1';
      var badgeTextCol = '#1e293b';
      if (state.mode === 'ode') {
        formulaText = 'ODE: Xₜ₊ₕ = Xₜ + h·uₜ(Xₜ)';
        badgeStroke = '#bfdbfe';
        badgeTextCol = '#1d4ed8';
      } else if (state.mode === 'sde') {
        formulaText = state.includeScoreCorrection
          ? 'SDE: Xₜ₊ₕ = Xₜ + h(uₜ + ½g²sₜ) + g√h·ε'
          : 'SDE (无修正): Xₜ₊ₕ = Xₜ + h·uₜ + g√h·ε';
        badgeStroke = state.includeScoreCorrection ? '#ddd6fe' : '#fecaca';
        badgeTextCol = state.includeScoreCorrection ? '#6d28d9' : '#b91c1c';
      } else {
        formulaText = state.includeScoreCorrection
          ? '对照: 蓝 ODE vs 紫 SDE (+½g²sₜ)'
          : '对照: 蓝 ODE vs 红 SDE (无分数修正)';
        badgeStroke = state.includeScoreCorrection ? '#a7f3d0' : '#fecaca';
        badgeTextCol = state.includeScoreCorrection ? '#047857' : '#b91c1c';
      }

      ctx.save();
      ctx.font = '600 11px "JetBrains Mono", Menlo, monospace';
      var fw = ctx.measureText(formulaText).width + 16;
      drawRoundedRect(ctx, pad.left + 6, pad.top + 2, fw, 22, 6);
      ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
      ctx.fill();
      ctx.strokeStyle = badgeStroke;
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = badgeTextCol;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(formulaText, pad.left + 14, pad.top + 13);

      // Top-right t progress chip
      var tChip = 'step ' + k + '/' + state.steps + ' · t=' + t.toFixed(2);
      var tw2 = ctx.measureText(tChip).width + 14;
      drawRoundedRect(ctx, w - pad.right - tw2 - 4, pad.top + 2, tw2, 22, 6);
      ctx.fillStyle = 'rgba(255, 255, 255, 0.90)';
      ctx.fill();
      ctx.strokeStyle = '#e2e8f0';
      ctx.stroke();
      ctx.fillStyle = '#475569';
      ctx.textAlign = 'center';
      ctx.fillText(tChip, w - pad.right - tw2 / 2 - 4, pad.top + 13);
      ctx.restore();
    }

    function drawToyEuler() {
      var res = engine.simulateToyEuler(state.toyN);
      toyVal.textContent = 'n = ' + res.n;
      toySlider.value = String(res.n);
      toyH.textContent = res.h.toFixed(4);
      toyNNote.textContent = '共 ' + res.n + ' 步递推';
      toyX1.textContent = res.finalEuler.toFixed(4);
      toyErr.textContent = res.absError.toFixed(4);
      toyRel.textContent = '相对误差 ' + (res.relError * 100).toFixed(2) + '%';

      // Sync preset buttons & table rows
      var pBtns = toyPresets.querySelectorAll('[data-toy-n]');
      for (var i = 0; i < pBtns.length; i++) {
        pBtns[i].classList.toggle('btn-active', Number(pBtns[i].getAttribute('data-toy-n')) === res.n);
      }
      var rows = toyTable.querySelectorAll('tbody tr');
      for (var r = 0; r < rows.length; r++) {
        rows[r].classList.toggle('is-active', Number(rows[r].getAttribute('data-toy-row')) === res.n);
      }

      var size = getCanvasSize(toyWrap, 460, 222);
      var setup = setupHiDpiCanvas(toyCanvas, size.w, size.h);
      var ctx = setup.ctx;
      var w = setup.w;
      var h = setup.h;

      ctx.clearRect(0, 0, w, h);

      var bgGrad = ctx.createLinearGradient(0, 0, 0, h);
      bgGrad.addColorStop(0, '#fcfbf9');
      bgGrad.addColorStop(1, '#f6f4ee');
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, w, h);

      var pad = { left: 42, right: 18, top: 20, bottom: 28 };
      var plotW = w - pad.left - pad.right;
      var plotH = h - pad.top - pad.bottom;

      function toX(tv) { return pad.left + tv * plotW; }
      function toY(xv) { return pad.top + (1.06 - xv) / 1.06 * plotH; }

      // Grid lines
      ctx.save();
      ctx.strokeStyle = 'rgba(20, 24, 31, 0.065)';
      ctx.lineWidth = 1;
      var yTicks = [0, 0.25, 0.5, 0.75, 1.0];
      for (var yi = 0; yi < yTicks.length; yi++) {
        var py = toY(yTicks[yi]);
        ctx.beginPath();
        ctx.moveTo(pad.left, py);
        ctx.lineTo(w - pad.right, py);
        ctx.stroke();

        ctx.fillStyle = '#64748b';
        ctx.font = '10px "JetBrains Mono", Menlo, monospace';
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(yTicks[yi].toFixed(2), pad.left - 6, py);
      }

      var xTicks = [0, 0.25, 0.5, 0.75, 1.0];
      for (var xi = 0; xi < xTicks.length; xi++) {
        var px = toX(xTicks[xi]);
        ctx.beginPath();
        ctx.moveTo(px, pad.top);
        ctx.lineTo(px, toY(0));
        ctx.stroke();

        ctx.fillStyle = '#64748b';
        ctx.font = '10px "JetBrains Mono", Menlo, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.fillText('t=' + xTicks[xi].toFixed(2).replace(/\.00$/, ''), px, toY(0) + 6);
      }

      // Axes border
      ctx.strokeStyle = 'rgba(20, 24, 31, 0.18)';
      ctx.beginPath();
      ctx.moveTo(pad.left, pad.top);
      ctx.lineTo(pad.left, toY(0));
      ctx.lineTo(w - pad.right, toY(0));
      ctx.stroke();
      ctx.restore();

      // Shaded truncation error area between exact e^-t and Euler piecewise line
      ctx.save();
      ctx.beginPath();
      for (var ei = 0; ei < res.exactCurve.length; ei++) {
        var ep = res.exactCurve[ei];
        if (ei === 0) ctx.moveTo(toX(ep.t), toY(ep.x));
        else ctx.lineTo(toX(ep.t), toY(ep.x));
      }
      for (var ri = res.points.length - 1; ri >= 0; ri--) {
        var rp = res.points[ri];
        ctx.lineTo(toX(rp.t), toY(rp.eulerX));
      }
      ctx.closePath();
      ctx.fillStyle = 'rgba(220, 38, 38, 0.10)';
      ctx.fill();
      ctx.restore();

      // Exact curve: X_t = e^(-t)
      ctx.save();
      ctx.beginPath();
      for (var c = 0; c < res.exactCurve.length; c++) {
        var cp = res.exactCurve[c];
        if (c === 0) ctx.moveTo(toX(cp.t), toY(cp.x));
        else ctx.lineTo(toX(cp.t), toY(cp.x));
      }
      ctx.strokeStyle = '#0f9d68';
      ctx.lineWidth = 2.4;
      ctx.stroke();
      ctx.restore();

      // Euler piecewise-linear curve
      ctx.save();
      ctx.beginPath();
      for (var p = 0; p < res.points.length; p++) {
        var pp = res.points[p];
        if (p === 0) ctx.moveTo(toX(pp.t), toY(pp.eulerX));
        else ctx.lineTo(toX(pp.t), toY(pp.eulerX));
      }
      ctx.strokeStyle = '#2563eb';
      ctx.lineWidth = 2.1;
      ctx.stroke();

      // Step vertices when n <= 20
      if (res.n <= 20) {
        for (var v = 0; v < res.points.length; v++) {
          var vp = res.points[v];
          ctx.fillStyle = '#ffffff';
          ctx.strokeStyle = '#2563eb';
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.arc(toX(vp.t), toY(vp.eulerX), 3.3, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }
      ctx.restore();

      // Endpoint markers & vertical error gap at t = 1
      var endX = toX(1);
      var exactEndY = toY(res.exactFinal);
      var eulerEndY = toY(res.finalEuler);

      ctx.save();
      if (Math.abs(eulerEndY - exactEndY) > 2) {
        ctx.strokeStyle = '#dc2626';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(endX, exactEndY);
        ctx.lineTo(endX, eulerEndY);
        ctx.stroke();
      }

      ctx.fillStyle = '#0f9d68';
      ctx.beginPath();
      ctx.arc(endX, exactEndY, 4.2, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#2563eb';
      ctx.beginPath();
      ctx.arc(endX, eulerEndY, 4.2, 0, Math.PI * 2);
      ctx.fill();

      // Non-overlapping endpoint callout pills
      ctx.font = '600 10.5px "JetBrains Mono", Menlo, monospace';
      var lblExact = '真实 e⁻¹ = ' + res.exactFinal.toFixed(3);
      var lblEuler = 'Euler(n=' + res.n + ') = ' + res.finalEuler.toFixed(3);
      var wExact = ctx.measureText(lblExact).width + 12;
      var wEuler = ctx.measureText(lblEuler).width + 12;
      var pillH = 19;

      var yExactBox = clamp(exactEndY - pillH - 6, pad.top + 4, toY(0) - pillH * 2 - 10);
      var yEulerBox = Math.max(yExactBox + pillH + 6, Math.min(eulerEndY + 5, toY(0) - pillH - 4));

      // Exact pill
      var xExactBox = endX - wExact - 8;
      drawRoundedRect(ctx, xExactBox, yExactBox, wExact, pillH, 5);
      ctx.fillStyle = 'rgba(236, 253, 245, 0.96)';
      ctx.fill();
      ctx.strokeStyle = '#a7f3d0';
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = '#047857';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(lblExact, xExactBox + wExact / 2, yExactBox + pillH / 2 + 0.5);

      // Euler pill
      var xEulerBox = endX - wEuler - 8;
      drawRoundedRect(ctx, xEulerBox, yEulerBox, wEuler, pillH, 5);
      ctx.fillStyle = 'rgba(239, 246, 255, 0.96)';
      ctx.fill();
      ctx.strokeStyle = '#bfdbfe';
      ctx.stroke();
      ctx.fillStyle = '#1d4ed8';
      ctx.fillText(lblEuler, xEulerBox + wEuler / 2, yEulerBox + pillH / 2 + 0.5);

      // Top-right mini legend inside plot
      var lgX = pad.left + plotW - 156;
      var lgY = pad.top + 6;
      drawRoundedRect(ctx, lgX, lgY, 150, 38, 6);
      ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
      ctx.fill();
      ctx.strokeStyle = '#e2e8f0';
      ctx.stroke();

      ctx.strokeStyle = '#0f9d68';
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(lgX + 9, lgY + 13);
      ctx.lineTo(lgX + 25, lgY + 13);
      ctx.stroke();
      ctx.fillStyle = '#334155';
      ctx.font = '600 10.5px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText('解析解 Xₜ = e⁻ᵗ', lgX + 31, lgY + 13.5);

      ctx.strokeStyle = '#2563eb';
      ctx.beginPath();
      ctx.moveTo(lgX + 9, lgY + 27);
      ctx.lineTo(lgX + 25, lgY + 27);
      ctx.stroke();
      ctx.fillText('欧拉折线（步长 h）', lgX + 31, lgY + 27.5);
      ctx.restore();
    }

    function renderAll() {
      updateSdeControlsUI();
      updateSimStatsAndLegend();
      drawSimCanvas();
      drawToyEuler();
    }

    // Event bindings
    modeSeg.addEventListener('click', function (e) {
      var btn = e.target.closest('[data-mode]');
      if (!btn) return;
      stopPlayback();
      state.mode = btn.getAttribute('data-mode');
      recomputeSimulation(true);
      renderAll();
    });

    schedSeg.addEventListener('click', function (e) {
      var btn = e.target.closest('[data-sched]');
      if (!btn) return;
      stopPlayback();
      state.scheduleId = btn.getAttribute('data-sched');
      recomputeSimulation(true);
      renderAll();
    });

    nfeSeg.addEventListener('click', function (e) {
      var btn = e.target.closest('[data-nfe]');
      if (!btn) return;
      stopPlayback();
      state.steps = Number(btn.getAttribute('data-nfe'));
      recomputeSimulation(true);
      renderAll();
    });

    gtSlider.addEventListener('input', function () {
      state.sdeNoiseScale = parseFloat(gtSlider.value);
      if (state.mode === 'ode') {
        state.mode = 'sde';
      }
      recomputeSimulation(false);
      renderAll();
    });

    scoreToggle.addEventListener('change', function () {
      state.includeScoreCorrection = scoreToggle.checked;
      if (state.mode === 'ode') {
        state.mode = 'sde';
      }
      recomputeSimulation(false);
      renderAll();
    });

    playBtn.addEventListener('click', function () {
      if (state.playing) {
        stopPlayback();
        return;
      }
      if (state.currentStep >= state.steps) {
        state.currentStep = 0;
      }
      state.playing = true;
      playBtn.textContent = '⏸ 暂停动画';
      var intervalMs = Math.max(70, Math.round(1450 / state.steps));
      updateSimStatsAndLegend();
      drawSimCanvas();

      state.playTimer = window.setInterval(function () {
        if (state.currentStep < state.steps) {
          state.currentStep += 1;
          updateSimStatsAndLegend();
          drawSimCanvas();
        } else {
          stopPlayback();
        }
      }, intervalMs);
    });

    stepBtn.addEventListener('click', function () {
      stopPlayback();
      if (state.currentStep >= state.steps) {
        state.currentStep = 0;
      } else {
        state.currentStep += 1;
      }
      updateSimStatsAndLegend();
      drawSimCanvas();
    });

    reseedBtn.addEventListener('click', function () {
      stopPlayback();
      state.seed = (state.seed + 17) % 997 + 1;
      recomputeSimulation(true);
      renderAll();
    });

    resetBtn.addEventListener('click', function () {
      stopPlayback();
      state.currentStep = 0;
      updateSimStatsAndLegend();
      drawSimCanvas();
    });

    toyPresets.addEventListener('click', function (e) {
      var btn = e.target.closest('[data-toy-n]');
      if (!btn) return;
      state.toyN = Number(btn.getAttribute('data-toy-n'));
      drawToyEuler();
    });

    toySlider.addEventListener('input', function () {
      state.toyN = Number(toySlider.value);
      drawToyEuler();
    });

    toyTable.addEventListener('click', function (e) {
      var tr = e.target.closest('tr[data-toy-row]');
      if (!tr) return;
      state.toyN = Number(tr.getAttribute('data-toy-row'));
      drawToyEuler();
    });

    // Initial simulation & render
    recomputeSimulation(true);
    renderAll();

    return {
      redraw: function () {
        drawSimCanvas();
        drawToyEuler();
      },
      pause: stopPlayback
    };
  }

  /* ========================================================================
     3. Screen 4 — Reflow Straightening & 5-Step Paper Alignment (§3.2 & §4)
     ======================================================================== */

  function mountScreen4(engine) {
    var root = document.getElementById('screen-4');
    if (!root) return null;

    var REFLOW_NFES = [1, 2, 4, 16];
    var PAPER_OPTIONS = [
      { id: 'condot', label: 'MIT 6.S184 CondOT' },
      { id: 'sd3', label: 'SD3 / Flux' },
      { id: 'ddpm', label: 'DDPM' },
      { id: 'vpsde', label: 'VP SDE' },
      { id: 'edm', label: 'VE SDE / EDM' }
    ];
    var PAIR_PRESETS = [
      { a: 'condot', b: 'ddpm', label: 'CondOT vs DDPM' },
      { a: 'condot', b: 'sd3', label: 'CondOT vs SD3（时间反向）' },
      { a: 'vpsde', b: 'edm', label: 'VP SDE vs EDM' },
      { a: 'sd3', b: 'edm', label: 'SD3 vs EDM' }
    ];

    var state = {
      steps: 2,
      seed: 42,
      showCouplings: true,
      showMarginal: true,
      reflowData: null,
      paperA: 'condot',
      paperB: 'ddpm',
      logSnr: 0.0
    };

    function buildPaperOptionsHtml(selectedId) {
      return PAPER_OPTIONS.map(function (opt) {
        return '<option value="' + opt.id + '"' + (opt.id === selectedId ? ' selected' : '') + '>' + escapeHtml(opt.label) + '</option>';
      }).join('');
    }

    root.innerHTML = [
      '<div class="screen-head">',
      '  <div class="screen-head-main">',
      '    <div class="screen-kicker">第 4 步 · 怎样 1–2 步就出图？以及读新论文怎么不被符号绕晕</div>',
      '    <h1 class="screen-title">Reflow 把弯路拉直 &amp; 读论文 5 步快速换算表</h1>',
      '    <p class="screen-subtitle">先看懂为什么“两点拉直线”在半路还是会拐弯、Reflow 怎么把它彻底拉直；下面附一个读论文万能换算器，任选两家符号直接对照。</p>',
      '  </div>',
      '  <div class="screen-head-right">',
      '    <span class="pill pill-green">1–2 步直达目标</span>',
      '    <span class="pill pill-accent">读论文 5 步防晕</span>',
      '  </div>',
      '</div>',

      '<div class="stack-lg">',
      '  <!-- Top Panel: 1-RF Crossing vs Reflow Straightening -->',
      '  <div class="card">',
      '    <div class="card-header">',
      '      <div>',
      '        <h2 class="card-title">为什么随机配对会拐弯？Reflow 重新配对怎么把路拉直？</h2>',
      '        <p class="card-subtitle">左边：随机乱配对导致路线在中间打架交叉，走到路口必须拐弯，步数少了就冲偏；右边：Reflow 重新配对消除交叉，路线笔直，1–2 步直达！</p>',
      '      </div>',
      '      <span class="badge-pass" id="s4-reflow-summary-badge">2 步对比</span>',
      '    </div>',

      '    <div class="s4-reflow-bar">',
      '      <div class="row-wrap">',
      '        <span style="font-size:12px;font-weight:700;color:var(--muted);">两边都走几步</span>',
      '        <div class="segmented" id="s4-nfe-seg" role="group" aria-label="生成步数">',
      REFLOW_NFES.map(function (n) {
        return '<button type="button" class="seg-btn' + (n === state.steps ? ' is-active' : '') + '" data-reflow-nfe="' + n + '">' + n + ' 步</button>';
      }).join(''),
      '        </div>',
      '        <button type="button" class="btn btn-sm" id="s4-reseed-btn">换一批起点</button>',
      '      </div>',

      '      <div class="row-wrap">',
      '        <label class="toggle-switch" for="s4-toggle-couplings">',
      '          <input type="checkbox" id="s4-toggle-couplings" checked>',
      '          <span class="toggle-track" aria-hidden="true"></span>',
      '          <span>显示配对连线</span>',
      '        </label>',
      '        <label class="toggle-switch" for="s4-toggle-marginal">',
      '          <input type="checkbox" id="s4-toggle-marginal" checked>',
      '          <span class="toggle-track" aria-hidden="true"></span>',
      '          <span>显示实际路线</span>',
      '        </label>',
      '      </div>',
      '    </div>',

      '    <div class="s4-twin-grid">',
      '      <div class="s4-subpanel">',
      '        <div class="s4-subpanel-head">',
      '          <div class="s4-subpanel-title">直接随机配对（1-Rectified Flow，半路交叉拐弯）</div>',
      '          <span class="badge-warn" id="s4-left-badge">误差 — · 命中 —</span>',
      '        </div>',
      '        <div class="canvas-frame s4-reflow-canvas-wrap" id="s4-left-wrap">',
      '          <canvas id="s4-left-canvas" aria-label="随机配对与交叉轨迹画布"></canvas>',
      '        </div>',
      '      </div>',

      '      <div class="s4-subpanel is-reflow">',
      '        <div class="s4-subpanel-head">',
      '          <div class="s4-subpanel-title">Reflow 重新配对（消除交叉，路线笔直）</div>',
      '          <span class="badge-pass" id="s4-right-badge">误差 — · 命中 —</span>',
      '        </div>',
      '        <div class="canvas-frame s4-reflow-canvas-wrap" id="s4-right-wrap">',
      '          <canvas id="s4-right-canvas" aria-label="Reflow 重配对拉直轨迹画布"></canvas>',
      '        </div>',
      '      </div>',
      '    </div>',

      '    <div class="canvas-legend">',
      '      <div class="legend-items">',
      '        <span class="legend-item"><span class="legend-line" style="border-color:rgba(220,38,38,0.45);"></span>打架交叉的配对线</span>',
      '        <span class="legend-item"><span class="legend-line is-dashed" style="border-color:rgba(37,99,235,0.65);"></span>理想路线</span>',
      '        <span class="legend-item"><span class="legend-line" style="border-color:#0f9d68;"></span>实走结果（走到目标）</span>',
      '        <span class="legend-item"><span class="legend-line" style="border-color:#dc2626;"></span>实走结果（冲偏了）</span>',
      '      </div>',
      '      <span class="mono" id="s4-reflow-tip">步数越少，路够不够直就越致命</span>',
      '    </div>',

      '    <div class="s4-compare-strip">',
      '      <div class="stat-box">',
      '        <div class="stat-label">随机配对平均走偏</div>',
      '        <div class="stat-value" id="s4-err-1rf" style="color:var(--red);">—</div>',
      '        <div class="stat-note" id="s4-hit-1rf">走到目标 —</div>',
      '      </div>',
      '      <div class="stat-box">',
      '        <div class="stat-label">Reflow 平均走偏</div>',
      '        <div class="stat-value" id="s4-err-reflow" style="color:var(--green);">—</div>',
      '        <div class="stat-note" id="s4-hit-reflow">走到目标 —</div>',
      '      </div>',
      '      <div class="stat-box">',
      '        <div class="stat-label">精准度提升倍数</div>',
      '        <div class="stat-value" id="s4-err-ratio" style="color:var(--accent);">—</div>',
      '        <div class="stat-note">同样步数下少偏这么多</div>',
      '      </div>',
      '      <div class="stat-box">',
      '        <div class="stat-label">路线有多弯</div>',
      '        <div class="stat-value" id="s4-straight-cmp">—</div>',
      '        <div class="stat-note">随机配对 vs Reflow（0 = 笔直）</div>',
      '      </div>',
      '    </div>',
      '  </div>',

      '  <!-- Bottom Panel: 5-Step Paper Alignment Checker (§4) -->',
      '  <div class="card">',
      '    <div class="card-header">',
      '      <div>',
      '        <h2 class="card-title">读新论文 5 步快速对齐表（告别符号打架）</h2>',
      '        <p class="card-subtitle">以后看任何两篇 Diffusion / Flow 论文，选好下面两家并拖动“画面清晰度”，5 个问题一眼帮你换算明白</p>',
      '      </div>',
      '      <span class="badge-info mono" id="s4-snr-summary">log-SNR = 0.00 · σ = 1.000</span>',
      '    </div>',

      '    <div class="s4-align-bar">',
      '      <div class="s4-paper-pickers">',
      '        <div class="s4-picker-group">',
      '          <span class="s4-picker-dot" id="s4-dot-a"></span>',
      '          <label for="s4-paper-a" style="font-size:12px;font-weight:700;color:var(--muted);">论文 A</label>',
      '          <select id="s4-paper-a" class="select-input">' + buildPaperOptionsHtml(state.paperA) + '</select>',
      '        </div>',
      '        <button type="button" class="btn btn-sm btn-ghost" id="s4-swap-btn" title="互换论文 A 与论文 B">⇄ 互换</button>',
      '        <div class="s4-picker-group">',
      '          <span class="s4-picker-dot" id="s4-dot-b"></span>',
      '          <label for="s4-paper-b" style="font-size:12px;font-weight:700;color:var(--muted);">论文 B</label>',
      '          <select id="s4-paper-b" class="select-input">' + buildPaperOptionsHtml(state.paperB) + '</select>',
      '        </div>',
      '      </div>',

      '      <div class="s4-snr-box">',
      '        <div class="slider-row s4-snr-slider">',
      '          <label for="s4-snr-slider">画面清晰度 (log-SNR)</label>',
      '          <input type="range" id="s4-snr-slider" min="-5" max="5" step="0.1" value="0">',
      '          <span class="slider-val" id="s4-snr-val">0.0</span>',
      '        </div>',
      '        <div class="row" id="s4-snr-quick">',
      '          <button type="button" class="btn btn-sm" data-snr="-4">全是噪点</button>',
      '          <button type="button" class="btn btn-sm btn-active" data-snr="0">一半清晰</button>',
      '          <button type="button" class="btn btn-sm" data-snr="4">接近原图</button>',
      '        </div>',
      '      </div>',
      '    </div>',

      '    <div class="s4-pair-presets" id="s4-pair-presets">',
      '      <span style="font-size:11.5px;font-weight:700;color:var(--muted);">常见对比组合：</span>',
      PAIR_PRESETS.map(function (pr) {
        var active = pr.a === state.paperA && pr.b === state.paperB;
        return '<button type="button" class="btn btn-sm' + (active ? ' btn-active' : '') + '" data-pair-a="' + pr.a + '" data-pair-b="' + pr.b + '">' + pr.label + '</button>';
      }).join(''),
      '    </div>',

      '    <div class="data-table-wrap">',
      '      <table class="data-table s4-matrix-table">',
      '        <thead>',
      '          <tr>',
      '            <th class="s4-step-cell">5 个核对问题</th>',
      '            <th class="s4-paper-col" id="s4-th-a">论文 A</th>',
      '            <th class="s4-paper-col" id="s4-th-b">论文 B</th>',
      '            <th class="s4-note-col">一句话避坑结论</th>',
      '          </tr>',
      '        </thead>',
      '        <tbody id="s4-matrix-body"></tbody>',
      '      </table>',
      '    </div>',

      '    <div class="s4-scale-banner" id="s4-scale-banner"></div>',
      '  </div>',
      '</div>'
    ].join('\n');

    // DOM refs
    var nfeSeg = root.querySelector('#s4-nfe-seg');
    var reseedBtn = root.querySelector('#s4-reseed-btn');
    var toggleCouplings = root.querySelector('#s4-toggle-couplings');
    var toggleMarginal = root.querySelector('#s4-toggle-marginal');
    var reflowSummaryBadge = root.querySelector('#s4-reflow-summary-badge');
    var leftBadge = root.querySelector('#s4-left-badge');
    var rightBadge = root.querySelector('#s4-right-badge');
    var leftWrap = root.querySelector('#s4-left-wrap');
    var leftCanvas = root.querySelector('#s4-left-canvas');
    var rightWrap = root.querySelector('#s4-right-wrap');
    var rightCanvas = root.querySelector('#s4-right-canvas');
    var reflowTip = root.querySelector('#s4-reflow-tip');
    var err1rf = root.querySelector('#s4-err-1rf');
    var hit1rf = root.querySelector('#s4-hit-1rf');
    var errReflow = root.querySelector('#s4-err-reflow');
    var hitReflow = root.querySelector('#s4-hit-reflow');
    var errRatio = root.querySelector('#s4-err-ratio');
    var straightCmp = root.querySelector('#s4-straight-cmp');

    var selectA = root.querySelector('#s4-paper-a');
    var selectB = root.querySelector('#s4-paper-b');
    var swapBtn = root.querySelector('#s4-swap-btn');
    var dotA = root.querySelector('#s4-dot-a');
    var dotB = root.querySelector('#s4-dot-b');
    var snrSlider = root.querySelector('#s4-snr-slider');
    var snrVal = root.querySelector('#s4-snr-val');
    var snrQuick = root.querySelector('#s4-snr-quick');
    var snrSummary = root.querySelector('#s4-snr-summary');
    var pairPresets = root.querySelector('#s4-pair-presets');
    var thA = root.querySelector('#s4-th-a');
    var thB = root.querySelector('#s4-th-b');
    var matrixBody = root.querySelector('#s4-matrix-body');
    var scaleBanner = root.querySelector('#s4-scale-banner');

    function recomputeReflow() {
      state.reflowData = engine.simulateReflowComparison({
        steps: state.steps,
        seed: state.seed,
        numCouplings: 24,
        numTestParticles: 16
      });
    }

    function drawReflowSide(canvas, wrap, sideData, isReflow) {
      var data = state.reflowData;
      if (!data) return;
      var size = getCanvasSize(wrap, 620, 242);
      var setup = setupHiDpiCanvas(canvas, size.w, size.h);
      var ctx = setup.ctx;
      var w = setup.w;
      var h = setup.h;

      ctx.clearRect(0, 0, w, h);

      // Background
      var bgGrad = ctx.createLinearGradient(0, 0, 0, h);
      bgGrad.addColorStop(0, isReflow ? '#fafdfb' : '#fcfbf9');
      bgGrad.addColorStop(1, isReflow ? '#f2f9f5' : '#f7f4ef');
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, w, h);

      var pad = { left: 46, right: 48, top: 20, bottom: 26 };
      var plotW = w - pad.left - pad.right;
      var plotH = h - pad.top - pad.bottom;
      var xMin = data.xRange[0]; // -3.2
      var xMax = data.xRange[1]; // +3.2

      function toX(tv) { return pad.left + tv * plotW; }
      function toY(xv) { return pad.top + ((xMax - xv) / (xMax - xMin)) * plotH; }

      // Target bimodal bands (+2.0 and -2.0)
      var bandHalf = 0.55;
      ctx.save();
      var upperTop = toY(2.0 + bandHalf);
      var upperBot = toY(2.0 - bandHalf);
      ctx.fillStyle = 'rgba(37, 99, 235, 0.08)';
      ctx.fillRect(pad.left, upperTop, plotW, upperBot - upperTop);

      var lowerTop = toY(-2.0 + bandHalf);
      var lowerBot = toY(-2.0 - bandHalf);
      ctx.fillStyle = 'rgba(217, 119, 6, 0.09)';
      ctx.fillRect(pad.left, lowerTop, plotW, lowerBot - lowerTop);

      // Centerline x = 0
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(100, 116, 139, 0.25)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.left, toY(0));
      ctx.lineTo(w - pad.right, toY(0));
      ctx.stroke();
      ctx.setLineDash([]);

      // Vertical time grid (t = 0, 0.25, 0.5, 0.75, 1)
      ctx.strokeStyle = 'rgba(20, 24, 31, 0.06)';
      var tTicks = [0, 0.25, 0.5, 0.75, 1];
      for (var ti = 0; ti < tTicks.length; ti++) {
        var px = toX(tTicks[ti]);
        ctx.beginPath();
        ctx.moveTo(px, pad.top);
        ctx.lineTo(px, h - pad.bottom);
        ctx.stroke();

        ctx.fillStyle = '#64748b';
        ctx.font = '10px "JetBrains Mono", Menlo, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        var tLbl = tTicks[ti] === 0 ? 't=0 (噪声)' : tTicks[ti] === 1 ? 't=1 (目标)' : 't=' + tTicks[ti];
        ctx.fillText(tLbl, px, h - pad.bottom + 7);
      }

      // Left marginal N(0,1) bell silhouette at t=0
      ctx.beginPath();
      var bellW = 26;
      for (var bi = 0; bi <= 60; bi++) {
        var xv = xMin + (bi / 60) * (xMax - xMin);
        var dens = Math.exp(-0.5 * xv * xv);
        var bx = pad.left - dens * bellW;
        var by = toY(xv);
        if (bi === 0) ctx.moveTo(pad.left, by);
        ctx.lineTo(bx, by);
      }
      ctx.lineTo(pad.left, toY(xMax));
      ctx.closePath();
      ctx.fillStyle = 'rgba(100, 116, 139, 0.14)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(100, 116, 139, 0.40)';
      ctx.lineWidth = 1;
      ctx.stroke();

      // Right bimodal target density silhouette at t=1
      ctx.beginPath();
      var rBellW = 28;
      for (var ri = 0; ri <= 80; ri++) {
        var rxv = xMin + (ri / 80) * (xMax - xMin);
        var d1 = Math.exp(-0.5 * Math.pow((rxv - 2.0) / 0.28, 2));
        var d2 = Math.exp(-0.5 * Math.pow((rxv + 2.0) / 0.28, 2));
        var rx = w - pad.right + (d1 + d2) * rBellW;
        var ry = toY(rxv);
        if (ri === 0) ctx.moveTo(w - pad.right, ry);
        ctx.lineTo(rx, ry);
      }
      ctx.lineTo(w - pad.right, toY(xMax));
      ctx.closePath();
      ctx.fillStyle = isReflow ? 'rgba(15, 157, 104, 0.16)' : 'rgba(37, 99, 235, 0.14)';
      ctx.fill();
      ctx.strokeStyle = isReflow ? 'rgba(15, 157, 104, 0.48)' : 'rgba(37, 99, 235, 0.42)';
      ctx.stroke();
      ctx.restore();

      // Layer 1: Conditional coupling straight lines (faint backdrop)
      if (state.showCouplings) {
        ctx.save();
        for (var c = 0; c < sideData.couplings.length; c++) {
          var cp = sideData.couplings[c];
          ctx.beginPath();
          ctx.moveTo(toX(0), toY(cp.x0));
          ctx.lineTo(toX(1), toY(cp.z1));
          if (!isReflow && cp.crossesMid) {
            ctx.strokeStyle = 'rgba(220, 38, 38, 0.22)';
            ctx.lineWidth = 1.1;
          } else if (isReflow) {
            ctx.strokeStyle = 'rgba(15, 157, 104, 0.17)';
            ctx.lineWidth = 1;
          } else {
            ctx.strokeStyle = 'rgba(100, 116, 139, 0.15)';
            ctx.lineWidth = 1;
          }
          ctx.stroke();
        }
        ctx.restore();
      }

      // Layer 2: Smooth exact marginal ODE trajectories
      if (state.showMarginal) {
        ctx.save();
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = isReflow ? 'rgba(15, 157, 104, 0.42)' : 'rgba(37, 99, 235, 0.42)';
        ctx.lineWidth = 1.35;
        for (var o = 0; o < sideData.exactOdeTrajectories.length; o++) {
          var traj = sideData.exactOdeTrajectories[o].points;
          ctx.beginPath();
          for (var oj = 0; oj < traj.length; oj++) {
            var pxO = toX(traj[oj].t);
            var pyO = toY(clamp(traj[oj].x, xMin, xMax));
            if (oj === 0) ctx.moveTo(pxO, pyO);
            else ctx.lineTo(pxO, pyO);
          }
          ctx.stroke();
        }
        ctx.setLineDash([]);
        ctx.restore();
      }

      // Layer 3: Euler trajectories & endpoints
      ctx.save();
      for (var e = 0; e < sideData.eulerTrajectories.length; e++) {
        var et = sideData.eulerTrajectories[e];
        var pts = et.points;
        var hit = et.hitMode;
        var col = hit ? (isReflow ? '#0f9d68' : '#2563eb') : '#dc2626';

        ctx.beginPath();
        for (var ej = 0; ej < pts.length; ej++) {
          var pex = toX(pts[ej].t);
          var pey = toY(clamp(pts[ej].x, xMin, xMax));
          if (ej === 0) ctx.moveTo(pex, pey);
          else ctx.lineTo(pex, pey);
        }
        ctx.strokeStyle = hit
          ? (isReflow ? 'rgba(15, 157, 104, 0.80)' : 'rgba(37, 99, 235, 0.78)')
          : 'rgba(220, 38, 38, 0.82)';
        ctx.lineWidth = 1.7;
        ctx.stroke();

        // Start dot at t=0
        ctx.fillStyle = '#64748b';
        ctx.beginPath();
        ctx.arc(toX(0), toY(et.x0), 2.4, 0, Math.PI * 2);
        ctx.fill();

        // Intermediate Euler step nodes when steps <= 4
        if (state.steps <= 4) {
          for (var nodeIdx = 1; nodeIdx < pts.length - 1; nodeIdx++) {
            ctx.fillStyle = '#ffffff';
            ctx.strokeStyle = col;
            ctx.lineWidth = 1.4;
            ctx.beginPath();
            ctx.arc(toX(pts[nodeIdx].t), toY(clamp(pts[nodeIdx].x, xMin, xMax)), 2.6, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
          }
        }

        // Endpoint dot at t=1
        var endY = toY(clamp(et.eulerFinalX, xMin, xMax));
        ctx.fillStyle = hit ? col : '#ffffff';
        ctx.strokeStyle = hit ? '#ffffff' : '#dc2626';
        ctx.lineWidth = hit ? 1.3 : 2;
        ctx.beginPath();
        ctx.arc(toX(1), endY, 4.0, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
      ctx.restore();

      // Clean annotation chip inside top-left of canvas
      var chipText = !isReflow
        ? (state.steps === 1
          ? '只走 1 步：起点全往中间挤，全部撞在 0 附近！'
          : state.steps === 2
            ? '只走 2 步：路太弯刹不住，大半冲偏目标'
            : '走 ' + state.steps + ' 步：步数变多后才勉强拐回目标')
        : 'Reflow 路线笔直：' + state.steps + ' 步直接命中目标';

      ctx.save();
      ctx.font = '600 10.5px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
      var cw = ctx.measureText(chipText).width + 14;
      drawRoundedRect(ctx, pad.left + 6, pad.top + 4, Math.min(cw, plotW - 12), 20, 5);
      ctx.fillStyle = isReflow ? 'rgba(236, 253, 245, 0.94)' : 'rgba(255, 255, 255, 0.93)';
      ctx.fill();
      ctx.strokeStyle = isReflow ? '#a7f3d0' : (sideData.metrics.modeHitRate < 0.7 ? '#fecaca' : '#e2e8f0');
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = isReflow ? '#047857' : (sideData.metrics.modeHitRate < 0.7 ? '#b91c1c' : '#334155');
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(chipText, pad.left + 13, pad.top + 14.5);

      // Foreground mode pills drawn AFTER Layer 3 with crisp white pills offset outside endpoint clusters
      var modeBadges = [
        { text: '目标 +2.0', yCenter: clamp(upperTop - 10, pad.top + 10, h - pad.bottom - 10), color: '#2563eb', border: '#bfdbfe' },
        { text: '目标 −2.0', yCenter: clamp(lowerBot + 10, pad.top + 10, h - pad.bottom - 10), color: '#b45309', border: '#fde68a' }
      ];
      ctx.font = '700 10px "JetBrains Mono", Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      for (var mb = 0; mb < modeBadges.length; mb++) {
        var b = modeBadges[mb];
        var bw = ctx.measureText(b.text).width + 12;
        var bh = 16;
        var bx = w - pad.right - bw - 6;
        var by = b.yCenter - bh / 2;
        drawRoundedRect(ctx, bx, by, bw, bh, 8);
        ctx.fillStyle = 'rgba(255, 255, 255, 0.95)';
        ctx.fill();
        ctx.strokeStyle = b.border;
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = b.color;
        ctx.fillText(b.text, bx + bw / 2, by + bh / 2 + 0.5);
      }
      ctx.restore();
    }

    function renderReflow() {
      var data = state.reflowData;
      if (!data) return;

      var nfeBtns = nfeSeg.querySelectorAll('[data-reflow-nfe]');
      for (var i = 0; i < nfeBtns.length; i++) {
        nfeBtns[i].classList.toggle('is-active', Number(nfeBtns[i].getAttribute('data-reflow-nfe')) === state.steps);
      }

      var m1 = data.oneRF.metrics;
      var m2 = data.reflow.metrics;

      leftBadge.className = m1.modeHitRate >= 0.9 ? 'badge-info' : m1.modeHitRate >= 0.4 ? 'badge-warn' : 'badge-fail';
      leftBadge.textContent = '误差 ' + m1.meanEndpointError.toFixed(3) + ' · 命中 ' + Math.round(m1.modeHitRate * 100) + '%';

      rightBadge.className = 'badge-pass';
      rightBadge.textContent = '误差 ' + m2.meanEndpointError.toFixed(4) + ' · 命中 ' + Math.round(m2.modeHitRate * 100) + '%';

      reflowSummaryBadge.textContent = state.steps + ' 步欧拉：1-RF 命中 ' + Math.round(m1.modeHitRate * 100) + '% vs Reflow 命中 ' + Math.round(m2.modeHitRate * 100) + '%';

      err1rf.textContent = m1.meanEndpointError.toFixed(4);
      err1rf.style.color = m1.meanEndpointError > 0.2 ? 'var(--red)' : m1.meanEndpointError > 0.05 ? 'var(--amber)' : 'var(--ink)';
      hit1rf.textContent = '命中 ' + m1.hitCount + '/' + m1.totalParticles + '（' + fmtPct(m1.modeHitRate) + '）';

      errReflow.textContent = m2.meanEndpointError.toFixed(4);
      hitReflow.textContent = '命中 ' + m2.hitCount + '/' + m2.totalParticles + '（' + fmtPct(m2.modeHitRate) + '）';

      var ratio = m1.meanEndpointError / Math.max(m2.meanEndpointError, 1e-6);
      errRatio.textContent = ratio >= 100 ? Math.round(ratio) + '×' : ratio.toFixed(1) + '×';
      straightCmp.innerHTML =
        '<span style="color:var(--amber);">' + m1.straightnessError.toFixed(2) + '</span>' +
        ' <span style="color:var(--muted);font-size:12px;">vs</span> ' +
        '<span style="color:var(--green);">' + m2.straightnessError.toFixed(4) + '</span>';

      reflowTip.textContent = state.steps <= 2
        ? '只走 ' + state.steps + ' 步时，路够不够直直接决定画得准不准'
        : '多走几步（' + state.steps + ' 步）能补救弯路，但生成慢好几倍';

      drawReflowSide(leftCanvas, leftWrap, data.oneRF, false);
      drawReflowSide(rightCanvas, rightWrap, data.reflow, true);
    }

    function renderPaperAlignment() {
      var cmp = engine.comparePapers(state.paperA, state.paperB, state.logSnr);
      var profA = cmp.paperA.profile;
      var profB = cmp.paperB.profile;
      var alA = cmp.paperA.aligned;
      var alB = cmp.paperB.aligned;

      selectA.value = state.paperA;
      selectB.value = state.paperB;
      dotA.style.background = profA.color;
      dotB.style.background = profB.color;

      snrSlider.value = String(state.logSnr);
      snrVal.textContent = (state.logSnr >= 0 ? '+' : '') + state.logSnr.toFixed(1);
      snrSummary.textContent =
        'log-SNR = ' + (cmp.logSnr >= 0 ? '+' : '') + cmp.logSnr.toFixed(2) +
        ' · SNR = ' + (cmp.snr >= 100 ? cmp.snr.toFixed(1) : cmp.snr >= 1 ? cmp.snr.toFixed(2) : cmp.snr.toFixed(4)) +
        ' · σ_eq = ' + cmp.sigmaEq.toFixed(3);

      // Update quick SNR buttons
      var qBtns = snrQuick.querySelectorAll('[data-snr]');
      for (var q = 0; q < qBtns.length; q++) {
        qBtns[q].classList.toggle('btn-active', Math.abs(Number(qBtns[q].getAttribute('data-snr')) - state.logSnr) < 0.05);
      }

      // Update pair preset buttons
      var pBtns = pairPresets.querySelectorAll('[data-pair-a]');
      for (var p = 0; p < pBtns.length; p++) {
        var pa = pBtns[p].getAttribute('data-pair-a');
        var pb = pBtns[p].getAttribute('data-pair-b');
        pBtns[p].classList.toggle('btn-active', pa === state.paperA && pb === state.paperB);
      }

      // Table headers with color indicators
      thA.innerHTML =
        '<span class="row" style="gap:6px;"><span class="legend-swatch" style="background:' + profA.color + ';"></span>' +
        '<span>论文 A：' + escapeHtml(profA.shortName) + '</span></span>';
      thB.innerHTML =
        '<span class="row" style="gap:6px;"><span class="legend-swatch" style="background:' + profB.color + ';"></span>' +
        '<span>论文 B：' + escapeHtml(profB.shortName) + '</span></span>';

      // Build 5-step aligned rows
      var rowsHtml = cmp.steps.map(function (st) {
        var extraA = '';
        var extraB = '';
        var extraNote = '';

        if (st.step === 1) {
          extraA = '<div class="s4-cell-sub"><span class="pill mono">数据端 ' + escapeHtml(profA.dataEnd) + '</span><span class="pill mono">噪声端 ' + escapeHtml(profA.noiseEnd) + '</span></div>';
          extraB = '<div class="s4-cell-sub"><span class="pill mono">数据端 ' + escapeHtml(profB.dataEnd) + '</span><span class="pill mono">噪声端 ' + escapeHtml(profB.noiseEnd) + '</span></div>';
          extraNote = cmp.sameTimeDirection
            ? '<div style="margin-bottom:4px;"><span class="badge-pass">✓ 时间方向一致</span></div>'
            : '<div style="margin-bottom:4px;"><span class="badge-fail">⚠ 时间方向相反</span></div>';
        } else if (st.step === 2) {
          extraA = '<div class="s4-cell-sub"><span class="pill pill-accent mono">α = ' + alA.alpha.toFixed(3) + '</span><span class="pill mono">β = ' + alA.beta.toFixed(3) + '</span></div>';
          extraB = '<div class="s4-cell-sub"><span class="pill pill-purple mono">α = ' + alB.alpha.toFixed(3) + '</span><span class="pill mono">β = ' + alB.beta.toFixed(3) + '</span></div>';
        } else if (st.step === 5) {
          extraA =
            '<div class="s4-cell-sub">' +
            '<span class="badge-info mono">' + escapeHtml(alA.paramFormatted) + '</span>' +
            '<span class="pill mono">÷α = ×' + alA.inputScaleToVE.toFixed(3) + '</span>' +
            '</div>';
          extraB =
            '<div class="s4-cell-sub">' +
            '<span class="badge-purple mono">' + escapeHtml(alB.paramFormatted) + '</span>' +
            '<span class="pill mono">÷α = ×' + alB.inputScaleToVE.toFixed(3) + '</span>' +
            '</div>';
          extraNote =
            '<div style="margin-bottom:4px;"><span class="badge-pass mono">x_B = ' + cmp.inputScaleAtoB.toFixed(4) + ' · x_A</span></div>';
        }

        return [
          '<tr>',
          '  <td class="s4-step-cell">',
          '    <div class="s4-step-title"><span class="s4-step-num">' + st.step + '</span><span>' + escapeHtml(st.title) + '</span></div>',
          '    <div class="s4-step-q">' + escapeHtml(st.question) + '</div>',
          '  </td>',
          '  <td class="s4-paper-col"><div class="s4-cell-main">' + escapeHtml(st.valueA) + '</div>' + extraA + '</td>',
          '  <td class="s4-paper-col"><div class="s4-cell-main">' + escapeHtml(st.valueB) + '</div>' + extraB + '</td>',
          '  <td class="s4-note-col">' + extraNote + escapeHtml(st.note) + '</td>',
          '</tr>'
        ].join('');
      }).join('');

      matrixBody.innerHTML = rowsHtml;

      scaleBanner.innerHTML = [
        '<div><strong>实算对齐结论：</strong>在 <span class="mono">log-SNR = ' + (cmp.logSnr >= 0 ? '+' : '') + cmp.logSnr.toFixed(2) + '</span>（等价 VE 噪声 <span class="mono">σ_eq = ' + cmp.sigmaEq.toFixed(3) + '</span>）处，' +
          '<strong>' + escapeHtml(profA.shortName) + '</strong> 的 <span class="math-inline">' + escapeHtml(alA.paramFormatted) + '</span> 与 ' +
          '<strong>' + escapeHtml(profB.shortName) + '</strong> 的 <span class="math-inline">' + escapeHtml(alB.paramFormatted) + '</span> 噪声强度严格相等。</div>',
        '<div class="mono" style="font-weight:700;color:var(--accent);white-space:nowrap;">输入缩放：x_B = ' + cmp.inputScaleAtoB.toFixed(4) + ' × x_A</div>'
      ].join('');
    }

    // Event bindings
    nfeSeg.addEventListener('click', function (e) {
      var btn = e.target.closest('[data-reflow-nfe]');
      if (!btn) return;
      state.steps = Number(btn.getAttribute('data-reflow-nfe'));
      recomputeReflow();
      renderReflow();
    });

    reseedBtn.addEventListener('click', function () {
      state.seed = (state.seed + 19) % 997 + 1;
      recomputeReflow();
      renderReflow();
    });

    toggleCouplings.addEventListener('change', function () {
      state.showCouplings = toggleCouplings.checked;
      drawReflowSide(leftCanvas, leftWrap, state.reflowData.oneRF, false);
      drawReflowSide(rightCanvas, rightWrap, state.reflowData.reflow, true);
    });

    toggleMarginal.addEventListener('change', function () {
      state.showMarginal = toggleMarginal.checked;
      drawReflowSide(leftCanvas, leftWrap, state.reflowData.oneRF, false);
      drawReflowSide(rightCanvas, rightWrap, state.reflowData.reflow, true);
    });

    selectA.addEventListener('change', function () {
      state.paperA = selectA.value;
      renderPaperAlignment();
    });

    selectB.addEventListener('change', function () {
      state.paperB = selectB.value;
      renderPaperAlignment();
    });

    swapBtn.addEventListener('click', function () {
      var tmp = state.paperA;
      state.paperA = state.paperB;
      state.paperB = tmp;
      renderPaperAlignment();
    });

    snrSlider.addEventListener('input', function () {
      state.logSnr = parseFloat(snrSlider.value);
      renderPaperAlignment();
    });

    snrQuick.addEventListener('click', function (e) {
      var btn = e.target.closest('[data-snr]');
      if (!btn) return;
      state.logSnr = parseFloat(btn.getAttribute('data-snr'));
      renderPaperAlignment();
    });

    pairPresets.addEventListener('click', function (e) {
      var btn = e.target.closest('[data-pair-a]');
      if (!btn) return;
      state.paperA = btn.getAttribute('data-pair-a');
      state.paperB = btn.getAttribute('data-pair-b');
      renderPaperAlignment();
    });

    // Initial render
    recomputeReflow();
    renderReflow();
    renderPaperAlignment();

    return {
      redraw: function () {
        renderReflow();
      }
    };
  }

  /* ========================================================================
     4. Bootstrap on DOMContentLoaded + Resize & Screen Change Hooks
     ======================================================================== */

  function init() {
    var engine = window.DFMEngine;
    if (!engine) {
      return;
    }

    injectScopedStyles();
    var s3 = mountScreen3(engine);
    var s4 = mountScreen4(engine);

    function redrawActiveScreen(screenNum) {
      var cur = screenNum;
      if (!cur && window.DFMApp && typeof window.DFMApp.currentScreen === 'function') {
        cur = window.DFMApp.currentScreen();
      }
      if (cur === 3 && s3) {
        s3.redraw();
      } else if (cur === 4 && s4) {
        s4.redraw();
      }
    }

    window.addEventListener('dfm:screenchange', function (e) {
      var detail = (e && e.detail) || {};
      if (detail.screen !== 3 && s3) {
        s3.pause();
      }
      window.requestAnimationFrame(function () {
        redrawActiveScreen(detail.screen);
      });
    });

    var resizeTimer = null;
    window.addEventListener('resize', function () {
      if (resizeTimer !== null) window.clearTimeout(resizeTimer);
      resizeTimer = window.setTimeout(function () {
        resizeTimer = null;
        redrawActiveScreen();
      }, 90);
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
