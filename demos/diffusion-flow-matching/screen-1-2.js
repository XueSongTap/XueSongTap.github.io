/* ==========================================================================
   Diffusion & Flow Matching — Shell Controller + Screen 1 & Screen 2
   Zero external dependencies, plain-JS IIFE (http:// & file:// compatible)
   Consumes window.DFMEngine
   ========================================================================== */
(function () {
  'use strict';

  /* ========================================================================
     Shared Utilities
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
    var d = digits === undefined ? 3 : digits;
    var n = Number(v);
    if (!isFinite(n)) return '—';
    if (Math.abs(n) < 0.5 * Math.pow(10, -d)) n = 0;
    return n.toFixed(d);
  }

  function fmtSigned(v, digits) {
    var d = digits === undefined ? 2 : digits;
    var n = Number(v);
    if (!isFinite(n)) return '—';
    if (Math.abs(n) < 0.5 * Math.pow(10, -d)) n = 0;
    return (n > 0 ? '+' : '') + n.toFixed(d);
  }

  function fmtCompact(v) {
    var n = Number(v);
    if (!isFinite(n)) return '—';
    var a = Math.abs(n);
    if (a === 0) return '0.00';
    if (a >= 100) return n.toFixed(1);
    if (a >= 10) return n.toFixed(2);
    if (a >= 0.01) return n.toFixed(3);
    return n.toExponential(1);
  }

  function fmtPct(w) {
    var n = Number(w);
    if (!isFinite(n) || n <= 0) return '0.0%';
    return (n * 100).toFixed(1) + '%';
  }

  function setupHiDPICanvas(canvas) {
    if (!canvas) return null;
    var rect = canvas.getBoundingClientRect();
    var cssW = Math.floor(rect.width);
    var cssH = Math.floor(rect.height);
    if (cssW < 20 || cssH < 20) return null;
    var dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    var targetW = Math.round(cssW * dpr);
    var targetH = Math.round(cssH * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    var ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: cssW, h: cssH, dpr: dpr };
  }

  function drawRoundedRect(ctx, x, y, w, h, r) {
    if (w <= 0 || h <= 0) return;
    var rr = Math.max(0, Math.min(r || 0, w / 2, h / 2));
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  function drawArrow(ctx, x1, y1, x2, y2, opts) {
    var cfg = opts || {};
    var dx = x2 - x1;
    var dy = y2 - y1;
    var len = Math.hypot(dx, dy);
    if (len < 2) return;

    var headLen = cfg.headLen || 9;
    var headAngle = cfg.headAngle || 0.44;
    var angle = Math.atan2(dy, dx);
    var shaftEndX = x2 - Math.cos(angle) * Math.min(headLen * 0.72, len * 0.4);
    var shaftEndY = y2 - Math.sin(angle) * Math.min(headLen * 0.72, len * 0.4);

    ctx.save();
    ctx.strokeStyle = cfg.color || '#2563eb';
    ctx.fillStyle = cfg.color || '#2563eb';
    ctx.lineWidth = cfg.width || 2;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    if (cfg.dash) ctx.setLineDash(cfg.dash);

    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(shaftEndX, shaftEndY);
    ctx.stroke();

    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - headLen * Math.cos(angle - headAngle), y2 - headLen * Math.sin(angle - headAngle));
    ctx.lineTo(x2 - headLen * Math.cos(angle + headAngle), y2 - headLen * Math.sin(angle + headAngle));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  /* ========================================================================
     Presentation Shell & Navigation Controller (window.DFMApp)
     ======================================================================== */

  var activeScreen = 1;
  var stopScreen1PlayHook = null;

  function goToScreen(n) {
    var target = parseInt(n, 10);
    if (isNaN(target) || target < 1 || target > 4) return activeScreen;
    var prev = activeScreen;
    activeScreen = target;

    if (prev === 1 && target !== 1 && typeof stopScreen1PlayHook === 'function') {
      stopScreen1PlayHook();
    }

    var screens = document.querySelectorAll('.screen[data-screen]');
    for (var i = 0; i < screens.length; i++) {
      var el = screens[i];
      var num = parseInt(el.getAttribute('data-screen'), 10);
      var isNow = num === target;
      el.classList.toggle('is-active', isNow);
      el.setAttribute('aria-hidden', isNow ? 'false' : 'true');
    }

    var tabs = document.querySelectorAll('.chapter-tab[data-target]');
    for (var j = 0; j < tabs.length; j++) {
      var tab = tabs[j];
      var tNum = parseInt(tab.getAttribute('data-target'), 10);
      var isSel = tNum === target;
      tab.classList.toggle('is-active', isSel);
      tab.setAttribute('aria-selected', isSel ? 'true' : 'false');
    }

    try {
      if (window.location.hash !== '#screen-' + target && window.history && window.history.replaceState) {
        window.history.replaceState(null, '', '#screen-' + target);
      }
    } catch (_) {
      // Ignore hash restrictions under file://
    }

    if (typeof window.scrollTo === 'function') {
      window.scrollTo({ top: 0, behavior: 'auto' });
    }

    window.dispatchEvent(
      new CustomEvent('dfm:screenchange', {
        detail: { screen: target, prev: prev }
      })
    );

    return activeScreen;
  }

  function currentScreen() {
    return activeScreen;
  }

  window.DFMApp = {
    goToScreen: goToScreen,
    currentScreen: currentScreen
  };

  function bindNavigation() {
    var tabs = document.querySelectorAll('.chapter-tab[data-target]');
    for (var i = 0; i < tabs.length; i++) {
      tabs[i].addEventListener('click', function () {
        var target = parseInt(this.getAttribute('data-target'), 10);
        goToScreen(target);
      });
    }

    document.addEventListener('keydown', function (e) {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      var tag = e.target && e.target.tagName ? e.target.tagName.toUpperCase() : '';
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.target && e.target.isContentEditable) return;

      if (e.key === 'ArrowRight') {
        if (activeScreen < 4) {
          e.preventDefault();
          goToScreen(activeScreen + 1);
        }
      } else if (e.key === 'ArrowLeft') {
        if (activeScreen > 1) {
          e.preventDefault();
          goToScreen(activeScreen - 1);
        }
      }
    });

    var hash = window.location.hash || '';
    var m = hash.match(/^#(?:screen-)?([1-4])$/);
    if (m) {
      goToScreen(parseInt(m[1], 10));
    }
  }

  /* ========================================================================
     Screen 1: 加噪的三种写法 & 通用坐标 SNR
     ======================================================================== */

  function mountScreen1(engine) {
    var root = document.getElementById('screen-1');
    if (!root) return;

    var state = {
      t: 0.42,           // Forward time: t=0 data z -> t=1 pure noise eps
      seed: 42,
      schedule: 'condot', // 'condot' | 'vpsde'
      playing: false,
      rafId: null,
      lastTs: 0,
      logSnr: 0.0,
      views: null
    };

    function rebuildViews() {
      state.views = engine.generateForwardViews(state.seed, 90, {
        schedule: state.schedule,
        z: 1.55,
        bundleCount: 6
      });
    }

    rebuildViews();

    root.innerHTML =
      '<div class="screen-head">' +
        '<div class="screen-head-main">' +
          '<div class="screen-kicker">第 1 步 · 把原图一步步变成雪花噪点</div>' +
          '<h1 class="screen-title">加噪的三种写法，其实在说同一件事</h1>' +
          '<p class="screen-subtitle">不管论文写的是扩散（SDE）、直线插值还是概率分布，只要停在任意一个进度 <span class="math-inline">t</span> 看，造出来的带噪图分布 <span class="math-inline">𝒩(αₜz, βₜ²I)</span> 完全一样；区别只在把每一步连起来时，走的是弯路还是直线。</p>' +
        '</div>' +
        '<div class="screen-head-right">' +
          '<span class="pill pill-accent">停在某一刻：完全一样</span>' +
          '<span class="pill">连起来看：走法不同</span>' +
        '</div>' +
      '</div>' +

      '<div class="grid-12">' +
        /* LEFT HERO CARD: 3 Synchronized Views */
        '<div class="card col-span-7 stack">' +
          '<div class="card-header" style="margin-bottom:0">' +
            '<div>' +
              '<h2 class="card-title">三种加噪走法同屏对比 <span class="pill pill-accent">同一张图 z · 同一个噪点 ε</span></h2>' +
              '<p class="card-subtitle">拖动下面滑块（左边原图 z → 右边纯噪点 ε），注意看最右边三个“钟形分布”永远一模一样。</p>' +
            '</div>' +
            '<div class="segmented" id="s1-sched-seg" role="group" aria-label="加噪节奏切换">' +
              '<button type="button" class="seg-btn is-active" data-sched="condot">直线混合 (CondOT)</button>' +
              '<button type="button" class="seg-btn" data-sched="vpsde">保方差混合 (VP)</button>' +
            '</div>' +
          '</div>' +

          '<div class="control-strip">' +
            '<div class="slider-row" style="flex:1; min-width:210px;">' +
              '<label for="s1-t-slider">加噪进度 t</label>' +
              '<input type="range" id="s1-t-slider" min="0" max="1" step="0.01" value="' + state.t.toFixed(2) + '">' +
              '<span class="slider-val" id="s1-t-val">' + state.t.toFixed(2) + '</span>' +
            '</div>' +
            '<div class="row">' +
              '<button type="button" class="btn btn-sm btn-primary" id="s1-play-btn">▶ 播放</button>' +
              '<button type="button" class="btn btn-sm" id="s1-reseed-btn">↻ 换一组随机噪点</button>' +
            '</div>' +
          '</div>' +

          '<div class="s1-slice-banner" id="s1-slice-banner"></div>' +

          '<div class="canvas-frame s1-canvas-wrap">' +
            '<canvas id="s1-views-canvas" aria-label="三种加噪走法同屏对比画布"></canvas>' +
          '</div>' +

          '<div class="canvas-legend" style="margin-top:0">' +
            '<div class="legend-items">' +
              '<span class="legend-item"><span class="legend-line" style="border-color:var(--amber)"></span>① 每步加新噪点（走弯路）</span>' +
              '<span class="legend-item"><span class="legend-line" style="border-color:var(--accent)"></span>② 共用一个噪点（走直线）</span>' +
              '<span class="legend-item"><span class="legend-swatch" style="background:rgba(15,157,104,0.35); border:1px solid var(--green)"></span>③ 只看分布范围（不管怎么走）</span>' +
              '<span class="legend-item"><span class="legend-line is-dashed" style="border-color:var(--ink)"></span>当前进度切片</span>' +
            '</div>' +
            '<span class="mono" id="s1-seed-chip" style="font-size:11px; color:var(--muted)"></span>' +
          '</div>' +
        '</div>' +

        /* RIGHT COLUMN: log-SNR Unifier + 4 Targets + §1.4 Boundary */
        '<div class="col-span-5 stack">' +
          '<div class="card stack">' +
            '<div class="card-header" style="margin-bottom:0">' +
              '<div>' +
                '<h2 class="card-title">不同论文的“噪点进度条”怎么对齐？</h2>' +
                '<p class="card-subtitle">各家论文对时间 t 规定不同，但只要看“图有多清晰”（信噪比 log-SNR），就能直接互相换算。</p>' +
              '</div>' +
              '<span class="badge-info">统一刻度</span>' +
            '</div>' +

            '<div class="snr-control-box">' +
              '<div class="snr-preset-row">' +
                '<span style="font-size:11.5px; font-weight:650; color:var(--muted)">快速切换画面清晰度：</span>' +
                '<div class="row" id="s1-snr-presets">' +
                  '<button type="button" class="btn btn-sm" data-logsnr="-5">全是噪点</button>' +
                  '<button type="button" class="btn btn-sm btn-active" data-logsnr="0">一半清晰</button>' +
                  '<button type="button" class="btn btn-sm" data-logsnr="5">接近原图</button>' +
                '</div>' +
              '</div>' +
              '<div class="slider-row">' +
                '<label for="s1-snr-slider">画面清晰度 (log-SNR)</label>' +
                '<input type="range" id="s1-snr-slider" min="-6" max="6" step="0.1" value="0">' +
                '<span class="slider-val" id="s1-snr-val">0.0</span>' +
              '</div>' +
              '<div class="snr-readout-pills" id="s1-snr-readout"></div>' +
            '</div>' +

            '<div class="data-table-wrap">' +
              '<table class="data-table" aria-label="五种论文调度统一换算表">' +
                '<thead>' +
                  '<tr>' +
                    '<th>论文流派（原图在哪端）</th>' +
                    '<th class="num">对应进度</th>' +
                    '<th class="num">原图占比 α</th>' +
                    '<th class="num">噪点占比 β</th>' +
                    '<th class="num">噪点强度 σ</th>' +
                  '</tr>' +
                '</thead>' +
                '<tbody id="s1-snr-tbody"></tbody>' +
              '</table>' +
            '</div>' +
          '</div>' +

          '<div class="card stack-sm">' +
            '<div class="card-header" style="margin-bottom:2px">' +
              '<div>' +
                '<h2 class="card-title">模型猜噪声、猜原图、猜方向，其实能互相算出来 <span class="pill pill-green" id="s1-conv-badge">完全等价</span></h2>' +
                '<p class="card-subtitle" id="s1-targets-sub">只要猜对其中任意一个，另外三个直接套加减乘除就能换算出来。</p>' +
              '</div>' +
            '</div>' +

            '<div class="target-grid" id="s1-targets-grid"></div>' +

            '<div class="callout callout-warn" style="margin-top:4px; font-size:12px;">' +
              '<strong>什么情况下不再通用？</strong>上面这套大一统依赖“起点是纯高斯白噪声、加噪过程是线性的”。如果改成<strong>低清图直接变高清图</strong>（起点不是高斯噪声），或者加噪规则带非线性，三者就不能随便互换了。' +
            '</div>' +
          '</div>' +
        '</div>' +
      '</div>';

    var schedSeg = root.querySelector('#s1-sched-seg');
    var tSlider = root.querySelector('#s1-t-slider');
    var tValEl = root.querySelector('#s1-t-val');
    var playBtn = root.querySelector('#s1-play-btn');
    var reseedBtn = root.querySelector('#s1-reseed-btn');
    var sliceBanner = root.querySelector('#s1-slice-banner');
    var seedChip = root.querySelector('#s1-seed-chip');
    var viewsCanvas = root.querySelector('#s1-views-canvas');

    var snrSlider = root.querySelector('#s1-snr-slider');
    var snrValEl = root.querySelector('#s1-snr-val');
    var snrPresets = root.querySelector('#s1-snr-presets');
    var snrReadout = root.querySelector('#s1-snr-readout');
    var snrTbody = root.querySelector('#s1-snr-tbody');

    var targetsSub = root.querySelector('#s1-targets-sub');
    var targetsGrid = root.querySelector('#s1-targets-grid');
    var convBadge = root.querySelector('#s1-conv-badge');

    function renderSnrTable() {
      var aligned = engine.alignByLogSNR(state.logSnr);
      snrValEl.textContent = fmtSigned(aligned.logSnr, 1);

      snrReadout.innerHTML =
        '<span class="pill pill-accent mono">信噪比 SNR = ' + fmtCompact(aligned.snr) + '</span>' +
        '<span class="pill pill-green mono">统一噪点强度 σ = ' + fmtCompact(aligned.sigmaEq) + '</span>' +
        '<span class="pill mono">缩放对齐：xₜ ÷ α</span>';

      var presetBtns = snrPresets.querySelectorAll('button[data-logsnr]');
      for (var i = 0; i < presetBtns.length; i++) {
        var pv = parseFloat(presetBtns[i].getAttribute('data-logsnr'));
        presetBtns[i].classList.toggle('btn-active', Math.abs(pv - state.logSnr) < 0.15);
      }

      var rowsHtml = '';
      for (var j = 0; j < aligned.schemes.length; j++) {
        var s = aligned.schemes[j];
        var paramText;
        if (s.schemeId === 'ddpm') {
          paramText = 'n=' + Math.round(s.param);
        } else if (s.schemeId === 'edm') {
          paramText = 'σ=' + fmtCompact(s.param);
        } else {
          paramText = 't=' + s.param.toFixed(3);
        }
        rowsHtml +=
          '<tr class="' + (j === 0 ? 'scheme-row-highlight' : '') + '">' +
            '<td class="scheme-name-cell">' +
              '<span class="legend-swatch" style="background:' + s.color + '; margin-right:6px; vertical-align:middle;"></span>' +
              escapeHtml(s.shortName) +
              '<span class="scheme-dir-tag">' + escapeHtml(s.dataEnd) + '</span>' +
            '</td>' +
            '<td class="num" style="font-weight:700; color:var(--ink)">' + escapeHtml(paramText) + '</td>' +
            '<td class="num">' + s.alpha.toFixed(3) + '</td>' +
            '<td class="num">' + s.beta.toFixed(3) + '</td>' +
            '<td class="num" style="color:var(--accent); font-weight:650">' + fmtCompact(s.sigmaEq) + '</td>' +
          '</tr>';
      }
      snrTbody.innerHTML = rowsHtml;
    }

    function renderFourTargets() {
      var v = state.views;
      // Convert forward t (0=data, 1=noise) to MIT t (0=noise, 1=data), clamped safely for division
      var mitT = clamp(1 - state.t, 0.05, 0.95);
      var schedForTargets = state.schedule === 'vpsde' ? 'vp' : 'condot';
      var res = engine.computeFourTargets(v.z, v.eps, mitT, schedForTargets);

      targetsSub.innerHTML =
        '当前进度（<span class="mono">t_MIT = ' + mitT.toFixed(2) + '</span>，带噪值 <span class="mono">xₜ = ' + fmtSigned(res.xt, 2) + '</span>）：' +
        '四个目标互相换算误差仅 <span class="mono">' +
        res.conversions.maxConversionError.toExponential(0) + '</span>';

      convBadge.textContent = res.conversions.maxConversionError < 1e-10 ? '精确可互换' : '已对齐';

      var velFormula = schedForTargets === 'condot' ? 'z − ε' : 'α̇ₜz + β̇ₜε';
      targetsGrid.innerHTML =
        '<div class="target-card">' +
          '<div class="target-head">' +
            '<span class="target-name">① 猜噪点 ε</span>' +
            '<span class="target-formula">(xₜ − αₜz)/βₜ</span>' +
          '</div>' +
          '<div class="target-val">' + fmtSigned(res.eps, 3) + '</div>' +
          '<div class="target-sub">DDPM 做法：猜刚才加了啥噪点</div>' +
        '</div>' +
        '<div class="target-card">' +
          '<div class="target-head">' +
            '<span class="target-name">② 猜原图 z</span>' +
            '<span class="target-formula">(xₜ − βₜε)/αₜ</span>' +
          '</div>' +
          '<div class="target-val" style="color:var(--green)">' + fmtSigned(res.z, 3) + '</div>' +
          '<div class="target-sub">x₀ 做法：直接猜干净原图长啥样</div>' +
        '</div>' +
        '<div class="target-card">' +
          '<div class="target-head">' +
            '<span class="target-name">③ 猜“高概率方向”</span>' +
            '<span class="target-formula">Score = −ε / βₜ</span>' +
          '</div>' +
          '<div class="target-val" style="color:var(--amber)">' + fmtSigned(res.score, 3) + '</div>' +
          '<div class="target-sub">分数模型：往噪点反方向走</div>' +
        '</div>' +
        '<div class="target-card">' +
          '<div class="target-head">' +
            '<span class="target-name">④ 猜前进速度 uₜ</span>' +
            '<span class="target-formula">' + velFormula + '</span>' +
          '</div>' +
          '<div class="target-val" style="color:var(--purple)">' + fmtSigned(res.velocity, 3) + '</div>' +
          '<div class="target-sub">流匹配：猜从噪点走向原图的速度</div>' +
        '</div>';
    }

    function drawForwardViewsCanvas() {
      if (activeScreen !== 1) return;
      var setup = setupHiDPICanvas(viewsCanvas);
      if (!setup) return;
      var ctx = setup.ctx;
      var W = setup.w;
      var H = setup.h;
      var v = state.views;
      var slice = v.evalSlice(state.t);

      // Update live slice banner & seed chip
      tValEl.textContent = state.t.toFixed(2);
      var snrText = isFinite(slice.logSnr) && Math.abs(slice.logSnr) < 18
        ? fmtSigned(slice.logSnr, 2)
        : (slice.alpha > slice.beta ? '+∞' : '−∞');
      sliceBanner.innerHTML =
        '<span>当前这一刻的噪点分布 <strong class="mono">中心 μ=' + fmtSigned(slice.mean, 2) + ', 宽度 σ=' + slice.std.toFixed(2) + '</strong></span>' +
        '<span class="mono">原图 α=' + slice.alpha.toFixed(2) + ' · 噪点 β=' + slice.beta.toFixed(2) + '</span>';
      seedChip.textContent = 'z=' + fmtSigned(v.z, 2) + ', ε=' + fmtSigned(v.eps, 2) + ' (seed ' + state.seed + ')';

      // Layout geometry: 3 stacked rows + right shared density column + bottom time axis
      var padL = 44;
      var padR = 14;
      var padTop = 22;
      var padBot = 28;
      var gapY = 10;
      var densityColW = Math.max(96, Math.min(132, Math.round(W * 0.21)));
      var colGap = 14;
      var trajX0 = padL;
      var trajW = W - padL - padR - densityColW - colGap;
      var densX0 = trajX0 + trajW + colGap;

      var availH = H - padTop - padBot - gapY * 2;
      var rowH = availH / 3;
      if (trajW < 40 || rowH < 30 || H < 120) return;

      ctx.clearRect(0, 0, W, H);

      var yMinVal = -3.1;
      var yMaxVal = 3.1;

      function mapT(tVal) {
        return trajX0 + tVal * trajW;
      }

      function mapY(rowIdx, xVal) {
        var top = padTop + rowIdx * (rowH + gapY);
        var innerTop = top + 24;
        var innerBot = top + rowH - 8;
        var frac = (clamp(xVal, yMinVal, yMaxVal) - yMinVal) / (yMaxVal - yMinVal);
        return innerBot - frac * (innerBot - innerTop);
      }

      // Column headers
      ctx.save();
      ctx.font = '600 11px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
      ctx.fillStyle = '#5a6475';
      ctx.textAlign = 'left';
      ctx.fillText('把每一步连起来看（左边原图 z → 右边纯噪点 ε）', trajX0, 14);
      ctx.textAlign = 'center';
      ctx.fillText('停在 t 刻的分布', densX0 + densityColW * 0.5, 14);
      ctx.restore();

      var panelDefs = [
        {
          title: '① 前向 SDE（每走一小步都加新噪点）',
          sub: '像醉汉乱晃走弯路',
          accent: '#d97706',
          soft: 'rgba(217, 119, 6, 0.14)',
          kind: 'sde'
        },
        {
          title: '② 随机插值 / CondOT（全程共用一个 ε）',
          sub: state.schedule === 'condot' ? '两点拉直线' : '确定光滑曲线',
          accent: '#2563eb',
          soft: 'rgba(37, 99, 235, 0.14)',
          kind: 'interp'
        },
        {
          title: '③ 概率路径（只管分布范围，不管怎么连）',
          sub: '不画具体路线',
          accent: '#0f9d68',
          soft: 'rgba(15, 157, 104, 0.16)',
          kind: 'marginal'
        }
      ];

      var slicePxX = mapT(state.t);

      for (var r = 0; r < 3; r++) {
        var def = panelDefs[r];
        var boxTop = padTop + r * (rowH + gapY);

        // Panel background cards (trajectory + density slice)
        ctx.save();
        drawRoundedRect(ctx, trajX0, boxTop, trajW, rowH, 8);
        ctx.fillStyle = '#ffffff';
        ctx.fill();
        ctx.strokeStyle = '#e3e5ea';
        ctx.lineWidth = 1;
        ctx.stroke();

        drawRoundedRect(ctx, densX0, boxTop, densityColW, rowH, 8);
        ctx.fillStyle = '#ffffff';
        ctx.fill();
        ctx.strokeStyle = '#e3e5ea';
        ctx.lineWidth = 1;
        ctx.stroke();

        // Horizontal zero line & ±2 guide lines
        var yZero = mapY(r, 0);
        ctx.strokeStyle = '#eef0f4';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(trajX0 + 1, yZero);
        ctx.lineTo(trajX0 + trajW - 1, yZero);
        ctx.moveTo(densX0 + 1, yZero);
        ctx.lineTo(densX0 + densityColW - 1, yZero);
        ctx.stroke();

        // Y-axis tick labels on left
        ctx.font = '500 10px "SF Mono", Menlo, monospace';
        ctx.fillStyle = '#8b94a5';
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText('+2', trajX0 - 6, mapY(r, 2));
        ctx.fillText('0', trajX0 - 6, yZero);
        ctx.fillText('−2', trajX0 - 6, mapY(r, -2));

        // Clip trajectory area inside panel
        ctx.save();
        drawRoundedRect(ctx, trajX0 + 1, boxTop + 22, trajW - 2, rowH - 23, 6);
        ctx.clip();

        // Draw ±2σ and ±1σ Gaussian envelope in all 3 panels (richer in panel 3)
        var slices = v.marginalSlices;
        var alpha2 = def.kind === 'marginal' ? 0.13 : 0.05;
        var alpha1 = def.kind === 'marginal' ? 0.24 : 0.09;

        // ±2σ band
        ctx.beginPath();
        for (var i2 = 0; i2 < slices.length; i2++) {
          var px2 = mapT(slices[i2].t);
          var py2Hi = mapY(r, slices[i2].band2Hi);
          if (i2 === 0) ctx.moveTo(px2, py2Hi);
          else ctx.lineTo(px2, py2Hi);
        }
        for (var i2b = slices.length - 1; i2b >= 0; i2b--) {
          ctx.lineTo(mapT(slices[i2b].t), mapY(r, slices[i2b].band2Lo));
        }
        ctx.closePath();
        ctx.fillStyle = 'rgba(15, 157, 104, ' + alpha2 + ')';
        ctx.fill();

        // ±1σ band
        ctx.beginPath();
        for (var i1 = 0; i1 < slices.length; i1++) {
          var px1 = mapT(slices[i1].t);
          var py1Hi = mapY(r, slices[i1].band1Hi);
          if (i1 === 0) ctx.moveTo(px1, py1Hi);
          else ctx.lineTo(px1, py1Hi);
        }
        for (var i1b = slices.length - 1; i1b >= 0; i1b--) {
          ctx.lineTo(mapT(slices[i1b].t), mapY(r, slices[i1b].band1Lo));
        }
        ctx.closePath();
        ctx.fillStyle = 'rgba(15, 157, 104, ' + alpha1 + ')';
        ctx.fill();

        // Mean dashed line αₜ z
        ctx.beginPath();
        for (var im = 0; im < slices.length; im++) {
          var pxm = mapT(slices[im].t);
          var pym = mapY(r, slices[im].mean);
          if (im === 0) ctx.moveTo(pxm, pym);
          else ctx.lineTo(pxm, pym);
        }
        ctx.strokeStyle = def.kind === 'marginal' ? '#0f9d68' : 'rgba(90, 100, 117, 0.35)';
        ctx.lineWidth = def.kind === 'marginal' ? 1.8 : 1.1;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);

        if (def.kind === 'sde') {
          // Faint ensemble SDE bundle
          for (var b = 1; b < v.sdeBundle.length; b++) {
            var bPath = v.sdeBundle[b];
            ctx.beginPath();
            for (var k = 0; k < bPath.length; k++) {
              var bx = mapT(bPath[k].t);
              var by = mapY(r, bPath[k].x);
              if (k === 0) ctx.moveTo(bx, by);
              else ctx.lineTo(bx, by);
            }
            ctx.strokeStyle = 'rgba(217, 119, 6, 0.22)';
            ctx.lineWidth = 1;
            ctx.stroke();
          }
          // Primary jagged SDE path
          ctx.beginPath();
          for (var k1 = 0; k1 < v.sdePath.length; k1++) {
            var sx = mapT(v.sdePath[k1].t);
            var sy = mapY(r, v.sdePath[k1].x);
            if (k1 === 0) ctx.moveTo(sx, sy);
            else ctx.lineTo(sx, sy);
          }
          ctx.strokeStyle = '#d97706';
          ctx.lineWidth = 2.1;
          ctx.lineJoin = 'round';
          ctx.stroke();
        } else if (def.kind === 'interp') {
          // Faint ensemble interpolants
          for (var bi = 1; bi < v.interpBundle.length; bi++) {
            var ip = v.interpBundle[bi];
            ctx.beginPath();
            for (var ki = 0; ki < ip.length; ki++) {
              var ix = mapT(ip[ki].t);
              var iy = mapY(r, ip[ki].x);
              if (ki === 0) ctx.moveTo(ix, iy);
              else ctx.lineTo(ix, iy);
            }
            ctx.strokeStyle = 'rgba(37, 99, 235, 0.22)';
            ctx.lineWidth = 1;
            ctx.stroke();
          }
          // Primary interpolant curve
          ctx.beginPath();
          for (var k2 = 0; k2 < v.interpPath.length; k2++) {
            var px = mapT(v.interpPath[k2].t);
            var py = mapY(r, v.interpPath[k2].x);
            if (k2 === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.strokeStyle = '#2563eb';
          ctx.lineWidth = 2.3;
          ctx.stroke();
        } else {
          // Panel 3: Probability Path — discrete vertical Gaussian slice profiles
          var ticks = [0.2, 0.4, 0.6, 0.8];
          for (var tk = 0; tk < ticks.length; tk++) {
            var sl = v.evalSlice(ticks[tk]);
            var basePx = mapT(ticks[tk]);
            var maxBellW = 24;
            var sEff = Math.max(sl.std, 0.08);
            var peak = 1 / (Math.sqrt(2 * Math.PI) * sEff);

            ctx.beginPath();
            var samples = 44;
            for (var si = 0; si <= samples; si++) {
              var xv = yMinVal + (si / samples) * (yMaxVal - yMinVal);
              var d = Math.exp(-0.5 * Math.pow((xv - sl.mean) / sEff, 2)) / (Math.sqrt(2 * Math.PI) * sEff);
              var wPx = (d / peak) * maxBellW;
              var pyS = mapY(r, xv);
              if (si === 0) ctx.moveTo(basePx, pyS);
              ctx.lineTo(basePx + wPx, pyS);
            }
            ctx.lineTo(basePx, mapY(r, yMaxVal));
            ctx.closePath();
            ctx.fillStyle = 'rgba(15, 157, 104, 0.22)';
            ctx.fill();
            ctx.strokeStyle = 'rgba(15, 157, 104, 0.65)';
            ctx.lineWidth = 1.2;
            ctx.stroke();
          }
        }

        // Start point z marker at t = 0
        var zPy = mapY(r, v.z);
        ctx.beginPath();
        ctx.arc(mapT(0) + 2, zPy, 3.8, 0, Math.PI * 2);
        ctx.fillStyle = '#14181f';
        ctx.fill();

        // Live vertical time-slice line inside panel
        ctx.strokeStyle = '#14181f';
        ctx.lineWidth = 1.3;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(slicePxX, boxTop + 22);
        ctx.lineTo(slicePxX, boxTop + rowH - 2);
        ctx.stroke();
        ctx.setLineDash([]);

        // Live active point at current t
        if (def.kind === 'sde') {
          var sdePy = mapY(r, slice.sdeX);
          ctx.beginPath();
          ctx.arc(slicePxX, sdePy, 5, 0, Math.PI * 2);
          ctx.fillStyle = '#d97706';
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = '#ffffff';
          ctx.stroke();
        } else if (def.kind === 'interp') {
          var intPy = mapY(r, slice.interpX);
          ctx.beginPath();
          ctx.arc(slicePxX, intPy, 5, 0, Math.PI * 2);
          ctx.fillStyle = '#2563eb';
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = '#ffffff';
          ctx.stroke();
        } else {
          // Highlight mean dot on panel 3
          var meanPy = mapY(r, slice.mean);
          ctx.beginPath();
          ctx.arc(slicePxX, meanPy, 4.5, 0, Math.PI * 2);
          ctx.fillStyle = '#0f9d68';
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = '#ffffff';
          ctx.stroke();
        }

        ctx.restore(); // end trajectory clip

        // Panel header strip (cleanly above trajectory band)
        ctx.fillStyle = def.accent;
        ctx.beginPath();
        ctx.arc(trajX0 + 12, boxTop + 12, 3.5, 0, Math.PI * 2);
        ctx.fill();

        ctx.font = '700 11.5px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
        ctx.fillStyle = '#14181f';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(def.title, trajX0 + 20, boxTop + 12);

        ctx.font = '500 10.5px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
        ctx.fillStyle = '#5a6475';
        ctx.textAlign = 'right';
        ctx.fillText(def.sub, trajX0 + trajW - 10, boxTop + 12);

        // RIGHT COLUMN: Identical live Gaussian bell curve p_t(x | z) for all 3 panels!
        ctx.save();
        drawRoundedRect(ctx, densX0 + 1, boxTop + 1, densityColW - 2, rowH - 2, 7);
        ctx.clip();

        var densBaseX = densX0 + 14;
        var densMaxW = densityColW - 26;
        var stdEff = Math.max(slice.std, 0.08);
        var peakVal = 1 / (Math.sqrt(2 * Math.PI) * stdEff);

        // Baseline
        ctx.strokeStyle = '#d8dde6';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(densBaseX, boxTop + 22);
        ctx.lineTo(densBaseX, boxTop + rowH - 8);
        ctx.stroke();

        // Gaussian bell fill
        ctx.beginPath();
        var nPts = 56;
        for (var g = 0; g <= nPts; g++) {
          var gxVal = yMinVal + (g / nPts) * (yMaxVal - yMinVal);
          var gd = Math.exp(-0.5 * Math.pow((gxVal - slice.mean) / stdEff, 2)) / (Math.sqrt(2 * Math.PI) * stdEff);
          var gPx = densBaseX + (gd / peakVal) * densMaxW;
          var gPy = mapY(r, gxVal);
          if (g === 0) ctx.moveTo(densBaseX, gPy);
          ctx.lineTo(gPx, gPy);
        }
        ctx.lineTo(densBaseX, mapY(r, yMaxVal));
        ctx.closePath();
        ctx.fillStyle = def.soft;
        ctx.fill();
        ctx.strokeStyle = def.accent;
        ctx.lineWidth = 1.8;
        ctx.stroke();

        // Mean horizontal tick on density card
        var dMeanY = mapY(r, slice.mean);
        ctx.strokeStyle = 'rgba(20, 24, 31, 0.32)';
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 2]);
        ctx.beginPath();
        ctx.moveTo(densBaseX, dMeanY);
        ctx.lineTo(densBaseX + densMaxW, dMeanY);
        ctx.stroke();
        ctx.setLineDash([]);

        // Project current sample point onto the Gaussian slice!
        if (def.kind === 'sde' || def.kind === 'interp') {
          var sampleVal = def.kind === 'sde' ? slice.sdeX : slice.interpX;
          var sPy = mapY(r, sampleVal);
          var sdVal = Math.exp(-0.5 * Math.pow((sampleVal - slice.mean) / stdEff, 2)) / (Math.sqrt(2 * Math.PI) * stdEff);
          var sDotX = densBaseX + (sdVal / peakVal) * densMaxW;
          ctx.strokeStyle = def.accent;
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(densBaseX, sPy);
          ctx.lineTo(sDotX, sPy);
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(sDotX, sPy, 3.6, 0, Math.PI * 2);
          ctx.fillStyle = def.accent;
          ctx.fill();
        }

        // Small "同分布" tag inside top-right of density box
        ctx.font = '600 10px "SF Mono", Menlo, monospace';
        ctx.fillStyle = def.accent;
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText('𝒩(αₜz, βₜ²)', densX0 + densityColW - 8, boxTop + 12);

        ctx.restore(); // end density clip
        ctx.restore();
      }

      // Highlighted pill for current t on bottom axis
      var pillW = 54;
      var pillH = 16;
      var pillX = clamp(slicePxX - pillW / 2, trajX0, trajX0 + trajW - pillW);
      var pillCenter = pillX + pillW / 2;

      // Bottom shared time axis ticks (skip any static tick overlapped by active pill)
      ctx.save();
      var axisY = H - 12;
      ctx.font = '500 10.5px "SF Mono", Menlo, monospace';
      ctx.fillStyle = '#5a6475';
      ctx.textBaseline = 'middle';
      var tTicks = [
        { t: 0, label: 't=0 (原图 z)', align: 'left', halfW: 48 },
        { t: 0.25, label: '0.25', align: 'center', halfW: 20 },
        { t: 0.5, label: '0.50', align: 'center', halfW: 20 },
        { t: 0.75, label: '0.75', align: 'center', halfW: 20 },
        { t: 1, label: 't=1 (噪声 ε)', align: 'right', halfW: 48 }
      ];
      for (var tt = 0; tt < tTicks.length; tt++) {
        var tickX = mapT(tTicks[tt].t);
        var tickCenter =
          tTicks[tt].align === 'left'
            ? tickX + tTicks[tt].halfW
            : tTicks[tt].align === 'right'
              ? tickX - tTicks[tt].halfW
              : tickX;
        if (Math.abs(tickCenter - pillCenter) < tTicks[tt].halfW + pillW / 2 + 4) {
          continue;
        }
        ctx.textAlign = tTicks[tt].align;
        ctx.fillText(tTicks[tt].label, tickX, axisY);
      }

      drawRoundedRect(ctx, pillX, H - 21, pillW, pillH, 4);
      ctx.fillStyle = '#14181f';
      ctx.fill();
      ctx.font = '700 10px "SF Mono", Menlo, monospace';
      ctx.fillStyle = '#ffffff';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('t=' + state.t.toFixed(2), pillCenter, H - 13);

      // Right column footer note
      ctx.font = '600 10.5px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
      ctx.fillStyle = '#0f9d68';
      ctx.textAlign = 'center';
      ctx.fillText('三者截面完全一致', densX0 + densityColW / 2, axisY);
      ctx.restore();
    }

    function stopPlay() {
      state.playing = false;
      if (state.rafId) {
        cancelAnimationFrame(state.rafId);
        state.rafId = null;
      }
      playBtn.textContent = '▶ 播放';
    }

    stopScreen1PlayHook = stopPlay;

    function tickPlay(ts) {
      if (!state.playing) return;
      if (!state.lastTs) state.lastTs = ts;
      var dtSec = Math.min((ts - state.lastTs) / 1000, 0.08);
      state.lastTs = ts;
      state.t += dtSec * 0.28;
      if (state.t > 1) state.t = 0;
      tSlider.value = state.t.toFixed(2);
      drawForwardViewsCanvas();
      renderFourTargets();
      state.rafId = requestAnimationFrame(tickPlay);
    }

    // Bind events
    schedSeg.addEventListener('click', function (e) {
      var btn = e.target.closest('button[data-sched]');
      if (!btn) return;
      var nextSched = btn.getAttribute('data-sched');
      if (nextSched === state.schedule) return;
      state.schedule = nextSched;
      var btns = schedSeg.querySelectorAll('button[data-sched]');
      for (var i = 0; i < btns.length; i++) {
        btns[i].classList.toggle('is-active', btns[i] === btn);
      }
      rebuildViews();
      drawForwardViewsCanvas();
      renderFourTargets();
    });

    tSlider.addEventListener('input', function () {
      stopPlay();
      state.t = parseFloat(tSlider.value);
      drawForwardViewsCanvas();
      renderFourTargets();
    });

    playBtn.addEventListener('click', function () {
      if (state.playing) {
        stopPlay();
      } else {
        state.playing = true;
        state.lastTs = 0;
        playBtn.textContent = '⏸ 暂停';
        state.rafId = requestAnimationFrame(tickPlay);
      }
    });

    reseedBtn.addEventListener('click', function () {
      state.seed += 17;
      rebuildViews();
      drawForwardViewsCanvas();
      renderFourTargets();
    });

    snrSlider.addEventListener('input', function () {
      state.logSnr = parseFloat(snrSlider.value);
      renderSnrTable();
    });

    snrPresets.addEventListener('click', function (e) {
      var btn = e.target.closest('button[data-logsnr]');
      if (!btn) return;
      state.logSnr = parseFloat(btn.getAttribute('data-logsnr'));
      snrSlider.value = String(state.logSnr);
      renderSnrTable();
    });

    // Initial render
    renderSnrTable();
    renderFourTargets();
    drawForwardViewsCanvas();

    window.addEventListener('resize', function () {
      if (activeScreen === 1) drawForwardViewsCanvas();
    });

    window.addEventListener('dfm:screenchange', function (e) {
      if (e.detail && e.detail.screen === 1) {
        requestAnimationFrame(function () {
          if (activeScreen === 1) drawForwardViewsCanvas();
        });
      }
    });
  }

  /* ========================================================================
     Screen 2: FM vs CFM 为什么等价？条件合速度与拆平方验证
     ======================================================================== */

  function mountScreen2(engine) {
    var root = document.getElementById('screen-2');
    if (!root) return;

    var state = {
      presetId: 'default',
      modes: engine.getModePreset('default'),
      t: 0.48,              // MIT time: t=0 noise -> t=1 data
      probe: { x: 0.05, y: 0.08 },
      // predMode: 'optimal' | 'offset' | 'cat' | 'custom'
      predMode: 'offset',
      predOffset: { x: 1.25, y: 1.05 }, // u_theta - Ybar when in 'offset'/'custom'
      showGrid: true,
      dragMode: null, // null | 'probe' | 'pred'
      arrowScale: 0.25,
      worldBounds: { xMin: -3.2, xMax: 3.2, yMin: -2.4, yMax: 2.4 }
    };

    root.innerHTML =
      '<div class="screen-head">' +
        '<div class="screen-head-main">' +
          '<div class="screen-kicker">第 2 步 · 为什么拿单张图训练，就能学会全局路线？</div>' +
          '<h1 class="screen-title">单图训练（CFM）为什么等价于全局目标（FM）？</h1>' +
          '<p class="screen-subtitle">在模糊点 <span class="math-inline">x</span> 上，可能同时有“猫”和“狗”加噪走过来。拖一拖黑点 <span class="math-inline">x</span> 或紫色预测箭头 <span class="math-inline">u_θ</span>，亲眼看“多出来的底噪”是固定常数，完全不影响模型学出最准的平均方向。</p>' +
        '</div>' +
        '<div class="screen-head-right">' +
          '<div class="segmented" id="s2-preset-seg" role="group" aria-label="目标分布预设">' +
            '<button type="button" class="seg-btn is-active" data-preset="default">猫狗各半</button>' +
            '<button type="button" class="seg-btn" data-preset="asymmetric">猫多狗少 (8:2)</button>' +
            '<button type="button" class="seg-btn" data-preset="three_modes">三种动物</button>' +
          '</div>' +
        '</div>' +
      '</div>' +

      '<div class="grid-12">' +
        /* LEFT HERO CANVAS: 2D Vector Field Stage */
        '<div class="card col-span-7 stack">' +
          '<div class="card-header" style="margin-bottom:0">' +
            '<div>' +
              '<h2 class="card-title">模糊点上的方向拔河：猫 vs 狗 <span class="pill pill-green">绿箭头 = 加权平均后的最佳方向</span></h2>' +
              '<p class="card-subtitle">点画布或拖黑点移动当前噪点 x；拖紫色圆点试试让模型乱猜方向 u_θ，看右边误差怎么变。</p>' +
            '</div>' +
            '<label class="toggle-switch" title="开关背景速度场小箭头">' +
              '<input type="checkbox" id="s2-grid-toggle" checked>' +
              '<span class="toggle-track"></span>' +
              '<span>背景方向网</span>' +
            '</label>' +
          '</div>' +

          '<div class="control-strip">' +
            '<div class="slider-row" style="flex:1; min-width:200px;">' +
              '<label for="s2-t-slider">生成进度 t（0 纯噪点 → 1 清晰图）</label>' +
              '<input type="range" id="s2-t-slider" min="0.10" max="0.90" step="0.02" value="' + state.t.toFixed(2) + '">' +
              '<span class="slider-val" id="s2-t-val">' + state.t.toFixed(2) + '</span>' +
            '</div>' +
            '<span class="pill mono" id="s2-coeff-pill">αₜ=0.48 · βₜ=0.52</span>' +
          '</div>' +

          '<div class="canvas-frame s2-canvas-wrap" id="s2-canvas-wrap">' +
            '<canvas id="s2-field-canvas" aria-label="猫与狗方向拔河 2D 交互画布"></canvas>' +
            '<div class="s2-hint-badge">拖黑点移位置 x · 拖紫点改模型猜测 u_θ</div>' +
          '</div>' +

          '<div class="row-between" style="flex-wrap:wrap; gap:8px;">' +
            '<div class="row-wrap" id="s2-pred-actions">' +
              '<button type="button" class="btn btn-sm" data-action="optimal">✓ 让模型猜到满分（对齐绿箭头）</button>' +
              '<button type="button" class="btn btn-sm btn-active" data-action="offset">↗ 让模型猜偏一点</button>' +
              '<button type="button" class="btn btn-sm" data-action="cat">→ 死盯猫 z₁</button>' +
              '<button type="button" class="btn btn-sm btn-ghost" data-action="reset">↺ 复位</button>' +
            '</div>' +
          '</div>' +

          '<div class="canvas-legend" style="margin-top:0">' +
            '<div class="legend-items">' +
              '<span class="legend-item"><span class="legend-line" style="border-color:var(--accent)"></span>奔向猫的方向</span>' +
              '<span class="legend-item"><span class="legend-line" style="border-color:var(--amber)"></span>奔向狗的方向</span>' +
              '<span class="legend-item"><span class="legend-line" style="border-color:var(--green); border-top-width:3px;"></span>真实最佳合方向 Ȳ</span>' +
              '<span class="legend-item"><span class="legend-line is-dashed" style="border-color:var(--purple); border-top-width:2.5px;"></span>模型当前猜测 u_θ</span>' +
            '</div>' +
          '</div>' +
        '</div>' +

        /* RIGHT INSPECTOR: Posterior + §2.1 Variance Decomposition */
        '<div class="col-span-5 stack">' +
          '<div class="card stack-sm">' +
            '<div class="card-header" style="margin-bottom:2px">' +
              '<div>' +
                '<h2 class="card-title">现在这个噪点，更像猫还是更像狗？</h2>' +
                '<p class="card-subtitle">离谁越近，谁在“最佳合方向”里的话语权（后验概率）就越大。</p>' +
              '</div>' +
              '<span class="badge-info mono" id="s2-probe-badge">x=(0.05, 0.08)</span>' +
            '</div>' +
            '<div class="posterior-list" id="s2-posterior-list"></div>' +
            '<div class="divider" style="margin:6px 0"></div>' +
            '<div class="vector-readout-grid" id="s2-vec-readout"></div>' +
          '</div>' +

          '<div class="card stack-sm">' +
            '<div class="card-header" style="margin-bottom:2px">' +
              '<div>' +
                '<h2 class="card-title">单图训练误差拆解（为什么能学到满分）</h2>' +
                '<p class="card-subtitle mono" style="font-size:11px">单图总误差 = ① 离最佳方向的差距 + ② 相互抵消项(0) + ③ 固有分歧</p>' +
              '</div>' +
              '<span class="badge-pass" id="s2-opt-badge">目标一致</span>' +
            '</div>' +

            '<div class="decomp-equation" id="s2-decomp-eq"></div>' +

            '<div class="stacked-loss-wrap">' +
              '<div class="row-between" style="margin-bottom:5px; font-size:11.5px;">' +
                '<span style="font-weight:650; color:var(--ink)">单图总误差 = 天生消不掉的底噪 + 模型猜偏的误差</span>' +
                '<span class="mono" id="s2-stack-total" style="font-weight:700; color:var(--ink)"></span>' +
              '</div>' +
              '<div class="stacked-bar">' +
                '<div class="stacked-seg-var" id="s2-seg-var"></div>' +
                '<div class="stacked-seg-fm" id="s2-seg-fm"></div>' +
              '</div>' +
              '<div class="stacked-meta" id="s2-stack-note"></div>' +
            '</div>' +

            '<div class="callout callout-info" style="font-size:12px;">' +
              '<strong>大白话类比（看年龄猜身高）：</strong>拿每个人的真实身高当标准（CFM），和拿同龄人的平均身高当标准（FM），训练出来的预测结果完全一样！区别只在多了一块“同龄人本来就高矮不一”的底噪，永远降不到 0。<br><strong>前提：</strong>模型只能看到模糊点 <span class="mono">(x, t)</span>，绝不能偷看原图答案 <span class="mono">z</span>。' +
            '</div>' +
          '</div>' +
        '</div>' +
      '</div>';

    var presetSeg = root.querySelector('#s2-preset-seg');
    var gridToggle = root.querySelector('#s2-grid-toggle');
    var tSlider = root.querySelector('#s2-t-slider');
    var tValEl = root.querySelector('#s2-t-val');
    var coeffPill = root.querySelector('#s2-coeff-pill');
    var canvasWrap = root.querySelector('#s2-canvas-wrap');
    var fieldCanvas = root.querySelector('#s2-field-canvas');
    var predActions = root.querySelector('#s2-pred-actions');

    var probeBadge = root.querySelector('#s2-probe-badge');
    var posteriorList = root.querySelector('#s2-posterior-list');
    var vecReadout = root.querySelector('#s2-vec-readout');
    var decompEq = root.querySelector('#s2-decomp-eq');
    var optBadge = root.querySelector('#s2-opt-badge');
    var stackTotal = root.querySelector('#s2-stack-total');
    var segVar = root.querySelector('#s2-seg-var');
    var segFm = root.querySelector('#s2-seg-fm');
    var stackNote = root.querySelector('#s2-stack-note');

    // Coordinate mapping cache updated on each draw
    var lastGeom = {
      w: 640,
      h: 448,
      scale: 90,
      cx: 320,
      cy: 224,
      predTipPx: { x: 320, y: 224 },
      probePx: { x: 320, y: 224 },
      effArrowScale: 0.22
    };

    function worldToPx(wx, wy) {
      return {
        x: lastGeom.cx + wx * lastGeom.scale,
        y: lastGeom.cy - wy * lastGeom.scale
      };
    }

    function pxToWorld(px, py) {
      return {
        x: (px - lastGeom.cx) / lastGeom.scale,
        y: (lastGeom.cy - py) / lastGeom.scale
      };
    }

    function computeCurrentState() {
      var field = engine.evalMixtureField(state.probe.x, state.probe.y, state.t, state.modes, 'condot', 0);
      var predU;
      if (state.predMode === 'optimal') {
        predU = { x: field.marginalU.x, y: field.marginalU.y };
      } else if (state.predMode === 'cat') {
        var catComp = field.components[0];
        predU = { x: catComp.condU.x, y: catComp.condU.y };
      } else {
        predU = {
          x: field.marginalU.x + state.predOffset.x,
          y: field.marginalU.y + state.predOffset.y
        };
      }
      var decomp = engine.evalVarianceDecomposition(
        state.probe.x,
        state.probe.y,
        state.t,
        predU,
        state.modes,
        'condot'
      );
      return { field: field, predU: predU, decomp: decomp };
    }

    function updateActionButtons() {
      var btns = predActions.querySelectorAll('button[data-action]');
      for (var i = 0; i < btns.length; i++) {
        var act = btns[i].getAttribute('data-action');
        btns[i].classList.toggle('btn-active', act === state.predMode);
      }
    }

    function renderInspector(calc) {
      var f = calc.field;
      var d = calc.decomp;

      tValEl.textContent = state.t.toFixed(2);
      coeffPill.textContent = 'αₜ=' + f.alpha.toFixed(2) + ' · βₜ=' + f.beta.toFixed(2);
      probeBadge.textContent = 'x=(' + fmtSigned(state.probe.x, 2) + ', ' + fmtSigned(state.probe.y, 2) + ')';

      // Posterior bars
      var postHtml = '';
      for (var i = 0; i < f.components.length; i++) {
        var c = f.components[i];
        var pctW = clamp(c.posterior * 100, 0, 100);
        postHtml +=
          '<div class="posterior-row">' +
            '<span class="posterior-name">' +
              '<span class="legend-swatch" style="background:' + c.color + '"></span>' +
              escapeHtml(c.label) +
            '</span>' +
            '<div class="bar-track">' +
              '<div class="bar-fill" style="width:' + pctW.toFixed(1) + '%; background:' + c.color + '"></div>' +
            '</div>' +
            '<span class="posterior-pct">' + fmtPct(c.posterior) + '</span>' +
          '</div>';
      }
      posteriorList.innerHTML = postHtml;

      var diffMag = Math.hypot(calc.predU.x - f.marginalU.x, calc.predU.y - f.marginalU.y);
      vecReadout.innerHTML =
        '<div class="vector-chip">' +
          '<span style="color:var(--green); font-weight:700">最佳合方向 Ȳ</span>' +
          '<span>(' + fmtSigned(f.marginalU.x, 2) + ', ' + fmtSigned(f.marginalU.y, 2) + ')</span>' +
        '</div>' +
        '<div class="vector-chip">' +
          '<span style="color:var(--purple); font-weight:700">模型猜测 u_θ</span>' +
          '<span>(' + fmtSigned(calc.predU.x, 2) + ', ' + fmtSigned(calc.predU.y, 2) + ')</span>' +
        '</div>' +
        '<div class="vector-chip">' +
          '<span style="color:var(--muted)">猜偏了多少</span>' +
          '<span>' + fmtNum(diffMag, 3) + '</span>' +
        '</div>' +
        '<div class="vector-chip">' +
          '<span style="color:var(--muted)">公式校验误差</span>' +
          '<span>' + f.scoreConversionError.toExponential(0) + '</span>' +
        '</div>';

      // 3-term variance decomposition cards
      var isOpt = d.lossFM < 1e-4;
      optBadge.className = isOpt ? 'badge-pass' : 'badge-purple';
      optBadge.textContent = isOpt ? '猜中满分方向！' : '猜偏中 · 可继续优化';

      decompEq.innerHTML =
        '<div class="decomp-term is-cfm">' +
          '<div class="decomp-kicker">单图总误差 CFM</div>' +
          '<div class="decomp-val">' + fmtNum(d.lossCFM, 3) + '</div>' +
          '<div class="decomp-desc">= ① + ② + ③</div>' +
        '</div>' +
        '<div class="decomp-term is-fm">' +
          '<div class="decomp-kicker">① 猜偏误差 FM</div>' +
          '<div class="decomp-val">' + fmtNum(d.lossFM, 3) + '</div>' +
          '<div class="decomp-desc">离绿箭头的差距</div>' +
        '</div>' +
        '<div class="decomp-term is-cross">' +
          '<div class="decomp-kicker">② 相互抵消项</div>' +
          '<div class="decomp-val">' + fmtNum(d.crossTerm, 3) + '</div>' +
          '<div class="decomp-desc">永远是 0！</div>' +
        '</div>' +
        '<div class="decomp-term is-var">' +
          '<div class="decomp-kicker">③ 固有底噪</div>' +
          '<div class="decomp-val">' + fmtNum(d.posteriorVar, 3) + '</div>' +
          '<div class="decomp-desc">猫狗天生不同</div>' +
        '</div>';

      // Stacked bar: scale relative to a smooth max so floor stays vividly visible
      var denom = Math.max(d.lossCFM, d.posteriorVar * 1.15, 1.0);
      var varPct = clamp((d.posteriorVar / denom) * 100, 0, 100);
      var fmPct = clamp((d.lossFM / denom) * 100, 0, 100 - varPct);

      stackTotal.textContent = '总误差 = ' + fmtNum(d.lossCFM, 3);
      segVar.style.width = varPct.toFixed(1) + '%';
      segVar.textContent = varPct >= 18 ? '底噪 ' + fmtNum(d.posteriorVar, 2) : '';
      segFm.style.width = fmPct.toFixed(1) + '%';
      segFm.textContent = fmPct >= 16 ? '猜偏 ' + fmtNum(d.lossFM, 2) : '';

      if (isOpt) {
        stackNote.innerHTML =
          '<span style="color:var(--green); font-weight:650">✓ 模型已猜到满分（猜偏误差 = 0）</span>' +
          '<span>但总误差停在固有底噪 <strong class="mono">' + fmtNum(d.posteriorVar, 3) + '</strong>，这就是为什么训练 loss 永远降不到 0！</span>';
      } else {
        stackNote.innerHTML =
          '<span><strong style="color:var(--amber)">黄色底噪</strong>怎么调模型都不会变</span>' +
          '<span>调模型只消掉 <strong style="color:var(--purple)">紫色猜偏误差 (' + fmtNum(d.lossFM, 3) + ')</strong></span>';
      }
    }

    function drawFieldCanvas(calc) {
      if (activeScreen !== 2) return;
      var setup = setupHiDPICanvas(fieldCanvas);
      if (!setup) return;
      var ctx = setup.ctx;
      var W = setup.w;
      var H = setup.h;
      if (W < 80 || H < 80) return;
      var f = calc.field;

      // Uniform aspect scale so geometry & angles are exact
      var scaleX = (W - 40) / 6.4;
      var scaleY = (H - 40) / 4.8;
      var scale = Math.min(scaleX, scaleY);
      lastGeom.w = W;
      lastGeom.h = H;
      lastGeom.scale = scale;
      lastGeom.cx = W * 0.5;
      lastGeom.cy = H * 0.5;

      // Compute adaptive arrow scale so arrows stay vivid yet inside canvas even at t=0.88
      var maxMag = Math.max(
        Math.hypot(f.marginalU.x, f.marginalU.y),
        Math.hypot(calc.predU.x, calc.predU.y),
        1.5
      );
      for (var mi = 0; mi < f.components.length; mi++) {
        var cm = Math.hypot(f.components[mi].condU.x, f.components[mi].condU.y);
        if (cm > maxMag) maxMag = cm;
      }
      var effArrowScale = Math.min(0.28, 1.85 / maxMag);
      lastGeom.effArrowScale = effArrowScale;

      ctx.clearRect(0, 0, W, H);

      // 1. Subtle editorial grid & axes
      ctx.save();
      ctx.strokeStyle = '#eceae3';
      ctx.lineWidth = 1;
      for (var gx = -3; gx <= 3; gx++) {
        var gpx = worldToPx(gx, 0).x;
        ctx.beginPath();
        ctx.moveTo(gpx, 10);
        ctx.lineTo(gpx, H - 10);
        ctx.stroke();
      }
      for (var gy = -2; gy <= 2; gy++) {
        var gpy = worldToPx(0, gy).y;
        ctx.beginPath();
        ctx.moveTo(10, gpy);
        ctx.lineTo(W - 10, gpy);
        ctx.stroke();
      }

      // Main axes
      var orig = worldToPx(0, 0);
      ctx.strokeStyle = '#d4d8e1';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(12, orig.y);
      ctx.lineTo(W - 12, orig.y);
      ctx.moveTo(orig.x, 12);
      ctx.lineTo(orig.x, H - 12);
      ctx.stroke();
      ctx.restore();

      // 2. Gaussian component 1σ & 2σ soft contour circles centered at αₜ zₖ
      ctx.save();
      for (var ci = 0; ci < f.components.length; ci++) {
        var comp = f.components[ci];
        var meanPx = worldToPx(comp.meanX, comp.meanY);
        var rad1 = f.beta * scale;
        var rad2 = 1.75 * f.beta * scale;

        ctx.beginPath();
        ctx.arc(meanPx.x, meanPx.y, rad2, 0, Math.PI * 2);
        ctx.fillStyle = comp.color + '0a';
        ctx.fill();

        ctx.beginPath();
        ctx.arc(meanPx.x, meanPx.y, rad1, 0, Math.PI * 2);
        ctx.fillStyle = comp.color + '14';
        ctx.fill();
        ctx.strokeStyle = comp.color + '44';
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.restore();

      // 3. Optional background marginal vector field grid
      if (state.showGrid) {
        var gridPts = engine.sampleVectorFieldGrid(state.t, state.modes, 'condot', {
          cols: 11,
          rows: 9,
          xMin: -2.9,
          xMax: 2.9,
          yMin: -2.1,
          yMax: 2.1
        });
        ctx.save();
        for (var gi = 0; gi < gridPts.length; gi++) {
          var gp = gridPts[gi];
          if (gp.mag < 0.05) continue;
          var p0 = worldToPx(gp.x, gp.y);
          var lenPx = Math.min(18, Math.max(6, gp.mag * 4.2));
          var uxN = gp.ux / gp.mag;
          var uyN = gp.uy / gp.mag;
          drawArrow(ctx, p0.x, p0.y, p0.x + uxN * lenPx, p0.y - uyN * lenPx, {
            color: 'rgba(90, 100, 117, 0.28)',
            width: 1.1,
            headLen: 4.5
          });
        }
        ctx.restore();
      }

      // 4. Probe point & dashed rays to modes zₖ
      var probePx = worldToPx(state.probe.x, state.probe.y);
      lastGeom.probePx = probePx;

      for (var ri = 0; ri < f.components.length; ri++) {
        var rc = f.components[ri];
        var modePx = worldToPx(rc.x, rc.y);
        ctx.save();
        ctx.strokeStyle = rc.color;
        ctx.globalAlpha = 0.25 + 0.45 * rc.posterior;
        ctx.lineWidth = 1.4;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(probePx.x, probePx.y);
        ctx.lineTo(modePx.x, modePx.y);
        ctx.stroke();
        ctx.restore();
      }

      // 5. Mode markers (猫 z₁, 狗 z₂, 狐 z₃)
      for (var ki = 0; ki < f.components.length; ki++) {
        var mc = f.components[ki];
        var mp = worldToPx(mc.x, mc.y);

        // Outer halo proportional to posterior weight
        ctx.save();
        ctx.beginPath();
        ctx.arc(mp.x, mp.y, 12 + mc.posterior * 8, 0, Math.PI * 2);
        ctx.fillStyle = mc.color + '1f';
        ctx.fill();

        // Main mode dot
        ctx.beginPath();
        ctx.arc(mp.x, mp.y, 9, 0, Math.PI * 2);
        ctx.fillStyle = mc.color;
        ctx.fill();
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = '#ffffff';
        ctx.stroke();

        // Short char inside dot
        ctx.font = '700 10px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
        ctx.fillStyle = '#ffffff';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(mc.shortLabel, mp.x, mp.y + 0.5);

        // Mode pill label offset cleanly toward outer edge
        var lblText = mc.shortLabel + ' z' + (ki + 1) + ' · ' + Math.round(mc.posterior * 100) + '%';
        ctx.font = '700 11px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
        var tw = ctx.measureText(lblText).width;
        var pillW = tw + 14;
        var pillH = 20;
        var offY = mc.y >= 0 ? -24 : 24;
        var pxLbl = clamp(mp.x - pillW / 2, 8, W - pillW - 8);
        var pyLbl = clamp(mp.y + offY - pillH / 2, 8, H - pillH - 8);

        drawRoundedRect(ctx, pxLbl, pyLbl, pillW, pillH, 6);
        ctx.fillStyle = '#ffffff';
        ctx.fill();
        ctx.strokeStyle = mc.color;
        ctx.lineWidth = 1.2;
        ctx.stroke();

        ctx.fillStyle = '#14181f';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(lblText, pxLbl + pillW / 2, pyLbl + pillH / 2 + 0.5);
        ctx.restore();
      }

      // 6. Conditional velocity arrows uₜ(x | zₖ)
      var labelsToPlace = [];

      for (var vi = 0; vi < f.components.length; vi++) {
        var vc = f.components[vi];
        var tipW = {
          x: state.probe.x + vc.condU.x * effArrowScale,
          y: state.probe.y + vc.condU.y * effArrowScale
        };
        var tipPx = worldToPx(tipW.x, tipW.y);
        drawArrow(ctx, probePx.x, probePx.y, tipPx.x, tipPx.y, {
          color: vc.color,
          width: 2.2,
          headLen: 9
        });
        labelsToPlace.push({
          text: 'u(x|z' + (vi + 1) + ')',
          x: tipPx.x,
          y: tipPx.y,
          dx: tipPx.x - probePx.x,
          dy: tipPx.y - probePx.y,
          color: vc.color,
          bg: '#ffffff'
        });
      }

      // 7. Bold Emerald Marginal Velocity Arrow uₜ(x) = Ȳ
      var margTipW = {
        x: state.probe.x + f.marginalU.x * effArrowScale,
        y: state.probe.y + f.marginalU.y * effArrowScale
      };
      var margTipPx = worldToPx(margTipW.x, margTipW.y);
      drawArrow(ctx, probePx.x, probePx.y, margTipPx.x, margTipPx.y, {
        color: '#0f9d68',
        width: 3.6,
        headLen: 12
      });

      // 8. Interactive Network Prediction Arrow u_θ(x) + Draggable Handle
      var predTipW = {
        x: state.probe.x + calc.predU.x * effArrowScale,
        y: state.probe.y + calc.predU.y * effArrowScale
      };
      var predTipPx = worldToPx(predTipW.x, predTipW.y);
      lastGeom.predTipPx = predTipPx;

      var isNearOpt = Math.hypot(predTipPx.x - margTipPx.x, predTipPx.y - margTipPx.y) < 10;

      // Error residual segment (u_θ - Ȳ) when not at optimum
      if (!isNearOpt) {
        ctx.save();
        ctx.strokeStyle = 'rgba(220, 38, 38, 0.55)';
        ctx.lineWidth = 1.4;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(margTipPx.x, margTipPx.y);
        ctx.lineTo(predTipPx.x, predTipPx.y);
        ctx.stroke();
        ctx.restore();
      }

      drawArrow(ctx, probePx.x, probePx.y, predTipPx.x, predTipPx.y, {
        color: '#7c3aed',
        width: 2.8,
        headLen: 10,
        dash: [6, 4]
      });

      // Draggable handle at u_θ tip
      ctx.save();
      ctx.beginPath();
      ctx.arc(predTipPx.x, predTipPx.y, 7, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff';
      ctx.fill();
      ctx.lineWidth = 2.4;
      ctx.strokeStyle = '#7c3aed';
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(predTipPx.x, predTipPx.y, 2.5, 0, Math.PI * 2);
      ctx.fillStyle = '#7c3aed';
      ctx.fill();
      ctx.restore();

      if (isNearOpt) {
        labelsToPlace.push({
          text: 'u_θ = Ȳ (最优)',
          x: margTipPx.x,
          y: margTipPx.y,
          dx: margTipPx.x - probePx.x,
          dy: margTipPx.y - probePx.y,
          color: '#0f9d68',
          bg: '#ecfdf5'
        });
      } else {
        labelsToPlace.push({
          text: 'Ȳ = uₜ(x)',
          x: margTipPx.x,
          y: margTipPx.y,
          dx: margTipPx.x - probePx.x,
          dy: margTipPx.y - probePx.y,
          color: '#0f9d68',
          bg: '#ecfdf5'
        });
        labelsToPlace.push({
          text: 'u_θ(x)',
          x: predTipPx.x,
          y: predTipPx.y,
          dx: predTipPx.x - probePx.x,
          dy: predTipPx.y - probePx.y,
          color: '#7c3aed',
          bg: '#f5f3ff'
        });
      }

      // 9. Probe point x marker on top
      ctx.save();
      ctx.beginPath();
      ctx.arc(probePx.x, probePx.y, 11, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(20, 24, 31, 0.10)';
      ctx.fill();

      ctx.beginPath();
      ctx.arc(probePx.x, probePx.y, 6.2, 0, Math.PI * 2);
      ctx.fillStyle = '#14181f';
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();

      // Compact "x" tag near probe
      ctx.font = '700 11px "SF Mono", Menlo, monospace';
      ctx.fillStyle = '#14181f';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText('x', probePx.x, probePx.y + 9);
      ctx.restore();

      // 10. Anti-overlap label layout pass for arrow tip pills
      ctx.save();
      ctx.font = '700 10.5px "SF Mono", Menlo, -apple-system, sans-serif';
      var placedBoxes = [];
      for (var li = 0; li < labelsToPlace.length; li++) {
        var lb = labelsToPlace[li];
        var dLen = Math.hypot(lb.dx, lb.dy) || 1;
        var ox = (lb.dx / dLen) * 18;
        var oy = (lb.dy / dLen) * 18;
        var lw = ctx.measureText(lb.text).width + 10;
        var lh = 18;
        var bx = clamp(lb.x + ox - lw / 2, 8, W - lw - 8);
        var by = clamp(lb.y + oy - lh / 2, 34, H - lh - 8);

        // Simple vertical nudge repulsion against previously placed boxes
        for (var tries = 0; tries < 5; tries++) {
          var hit = false;
          for (var pi = 0; pi < placedBoxes.length; pi++) {
            var pb = placedBoxes[pi];
            if (bx < pb.x + pb.w + 3 && bx + lw + 3 > pb.x && by < pb.y + pb.h + 3 && by + lh + 3 > pb.y) {
              by = by + (by >= pb.y ? lh + 4 : -(lh + 4));
              by = clamp(by, 34, H - lh - 8);
              hit = true;
            }
          }
          if (!hit) break;
        }
        placedBoxes.push({ x: bx, y: by, w: lw, h: lh });

        drawRoundedRect(ctx, bx, by, lw, lh, 5);
        ctx.fillStyle = lb.bg;
        ctx.fill();
        ctx.strokeStyle = lb.color;
        ctx.lineWidth = 1.1;
        ctx.stroke();

        ctx.fillStyle = lb.color;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(lb.text, bx + lw / 2, by + lh / 2 + 0.5);
      }
      ctx.restore();
    }

    function renderAll() {
      var calc = computeCurrentState();
      updateActionButtons();
      renderInspector(calc);
      drawFieldCanvas(calc);
    }

    // Pointer drag interaction for probe x and u_theta handle
    function getLocalPos(e) {
      var rect = fieldCanvas.getBoundingClientRect();
      return {
        x: e.clientX - rect.left,
        y: e.clientY - rect.top
      };
    }

    fieldCanvas.addEventListener('pointerdown', function (e) {
      var pos = getLocalPos(e);
      var distPred = Math.hypot(pos.x - lastGeom.predTipPx.x, pos.y - lastGeom.predTipPx.y);
      var distProbe = Math.hypot(pos.x - lastGeom.probePx.x, pos.y - lastGeom.probePx.y);

      if (distPred <= 18 && distPred <= distProbe + 4) {
        state.dragMode = 'pred';
      } else {
        state.dragMode = 'probe';
        var wPos = pxToWorld(pos.x, pos.y);
        state.probe.x = clamp(wPos.x, -2.85, 2.85);
        state.probe.y = clamp(wPos.y, -2.15, 2.15);
        renderAll();
      }
      canvasWrap.classList.add('is-dragging');
      if (fieldCanvas.setPointerCapture) {
        try {
          fieldCanvas.setPointerCapture(e.pointerId);
        } catch (_) {}
      }
    });

    fieldCanvas.addEventListener('pointermove', function (e) {
      var pos = getLocalPos(e);
      if (!state.dragMode) {
        var nearHandle =
          Math.hypot(pos.x - lastGeom.predTipPx.x, pos.y - lastGeom.predTipPx.y) <= 18 ||
          Math.hypot(pos.x - lastGeom.probePx.x, pos.y - lastGeom.probePx.y) <= 16;
        canvasWrap.style.cursor = nearHandle ? 'grab' : 'crosshair';
        return;
      }

      var wPos = pxToWorld(pos.x, pos.y);
      if (state.dragMode === 'probe') {
        state.probe.x = clamp(wPos.x, -2.85, 2.85);
        state.probe.y = clamp(wPos.y, -2.15, 2.15);
      } else if (state.dragMode === 'pred') {
        var fNow = engine.evalMixtureField(state.probe.x, state.probe.y, state.t, state.modes, 'condot', 0);
        var desiredU = {
          x: (wPos.x - state.probe.x) / lastGeom.effArrowScale,
          y: (wPos.y - state.probe.y) / lastGeom.effArrowScale
        };
        state.predMode = 'custom';
        state.predOffset = {
          x: desiredU.x - fNow.marginalU.x,
          y: desiredU.y - fNow.marginalU.y
        };
      }
      renderAll();
    });

    function endDrag(e) {
      if (!state.dragMode) return;
      state.dragMode = null;
      canvasWrap.classList.remove('is-dragging');
      if (fieldCanvas.releasePointerCapture && e && e.pointerId !== undefined) {
        try {
          fieldCanvas.releasePointerCapture(e.pointerId);
        } catch (_) {}
      }
    }

    fieldCanvas.addEventListener('pointerup', endDrag);
    fieldCanvas.addEventListener('pointercancel', endDrag);

    // Controls
    presetSeg.addEventListener('click', function (e) {
      var btn = e.target.closest('button[data-preset]');
      if (!btn) return;
      var pid = btn.getAttribute('data-preset');
      state.presetId = pid;
      state.modes = engine.getModePreset(pid);
      var btns = presetSeg.querySelectorAll('button[data-preset]');
      for (var i = 0; i < btns.length; i++) {
        btns[i].classList.toggle('is-active', btns[i] === btn);
      }
      renderAll();
    });

    gridToggle.addEventListener('change', function () {
      state.showGrid = gridToggle.checked;
      renderAll();
    });

    tSlider.addEventListener('input', function () {
      state.t = parseFloat(tSlider.value);
      renderAll();
    });

    predActions.addEventListener('click', function (e) {
      var btn = e.target.closest('button[data-action]');
      if (!btn) return;
      var act = btn.getAttribute('data-action');
      if (act === 'optimal') {
        state.predMode = 'optimal';
      } else if (act === 'offset') {
        state.predMode = 'offset';
        state.predOffset = { x: 1.25, y: 1.05 };
      } else if (act === 'cat') {
        state.predMode = 'cat';
      } else if (act === 'reset') {
        state.probe = { x: 0.05, y: 0.08 };
        state.t = 0.48;
        tSlider.value = '0.48';
      }
      renderAll();
    });

    // Initial render + resize/screenchange redraw
    renderAll();

    window.addEventListener('resize', function () {
      if (activeScreen === 2) renderAll();
    });

    window.addEventListener('dfm:screenchange', function (e) {
      if (e.detail && e.detail.screen === 2) {
        requestAnimationFrame(function () {
          if (activeScreen === 2) renderAll();
        });
      }
    });
  }

  /* ========================================================================
     Bootstrap
     ======================================================================== */

  function init() {
    bindNavigation();
    var engine = window.DFMEngine;
    if (!engine) {
      return;
    }
    mountScreen1(engine);
    mountScreen2(engine);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
