(function () {
  'use strict';

  /* ========================================================================
     Utilities
     ======================================================================== */

  function escapeHtml(str) {
    return String(str == null ? '' : str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function formatNumber(n) {
    return Number(n).toLocaleString('en-US');
  }

  function formatLatency(ms) {
    if (ms >= 1) return ms.toFixed(3) + ' ms';
    return ms.toFixed(3) + ' ms';
  }

  function injectScopedStyles() {
    if (document.getElementById('xgrammar-s34-styles')) return;
    var style = document.createElement('style');
    style.id = 'xgrammar-s34-styles';
    style.textContent = [
      /* ---------- Screen 3: Funnel & Adaptive Storage ---------- */
      '#screen-3 .s3-funnel-list { display: flex; flex-direction: column; gap: 9px; }',
      '#screen-3 .s3-funnel-stage { display: flex; flex-direction: column; gap: 4px; }',
      '#screen-3 .s3-funnel-meta { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; font-size: 12px; }',
      '#screen-3 .s3-funnel-name { font-weight: 650; color: var(--ink); display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }',
      '#screen-3 .s3-funnel-num { font-family: var(--font-mono); font-variant-numeric: tabular-nums; font-weight: 750; color: var(--ink); white-space: nowrap; }',
      '#screen-3 .s3-bar-track { height: 22px; border-radius: 6px; background: var(--surface-soft); border: 1px solid var(--border); overflow: hidden; display: flex; position: relative; }',
      '#screen-3 .s3-bar-seg { height: 100%; display: flex; align-items: center; padding: 0 8px; font-family: var(--font-mono); font-size: 11px; font-weight: 700; white-space: nowrap; overflow: hidden; transition: width 320ms cubic-bezier(0.2, 0.85, 0.25, 1); }',
      '#screen-3 .s3-bar-full { background: linear-gradient(90deg, #334155, #475569); color: #ffffff; }',
      '#screen-3 .s3-bar-ci { background: linear-gradient(90deg, #10b981, #0f9d68); color: #ffffff; }',
      '#screen-3 .s3-bar-cd { background: linear-gradient(90deg, #f59e0b, #d97706); color: #ffffff; justify-content: center; padding: 0 4px; }',
      '#screen-3 .s3-bar-pruned { background: repeating-linear-gradient(45deg, #e5e7eb, #e5e7eb 5px, #f3f4f6 5px, #f3f4f6 10px); color: var(--muted); }',
      '#screen-3 .s3-bar-final { background: linear-gradient(90deg, #2563eb, #1d4ed8); color: #ffffff; justify-content: center; padding: 0 5px; }',
      '#screen-3 .s3-funnel-caption { font-size: 11.5px; color: var(--muted); line-height: 1.4; }',

      '#screen-3 .s3-storage-box { margin-top: 12px; padding: 11px 12px; border-radius: var(--radius-md); background: var(--surface-subtle); border: 1px solid var(--border); }',
      '#screen-3 .s3-storage-meter { display: flex; align-items: center; gap: 10px; margin: 9px 0 8px; }',
      '#screen-3 .s3-storage-track { flex: 1; height: 16px; border-radius: 5px; background: var(--surface-soft); border: 1px solid var(--border); overflow: hidden; }',
      '#screen-3 .s3-storage-fill { height: 100%; border-radius: 4px; transition: width 340ms cubic-bezier(0.2, 0.85, 0.25, 1), background 220ms ease; }',
      '#screen-3 .s3-storage-fill.is-naive { background: linear-gradient(90deg, #ef4444, #dc2626); }',
      '#screen-3 .s3-storage-fill.is-adaptive { background: linear-gradient(90deg, #10b981, #0f9d68); }',
      '#screen-3 .s3-node-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 7px; margin-top: 8px; }',
      '#screen-3 .s3-node-card { padding: 7px 9px; border-radius: var(--radius-sm); background: var(--surface); border: 1px solid var(--border); font-size: 11.5px; transition: border-color 180ms ease, background 180ms ease; }',
      '#screen-3 .s3-node-card.is-adaptive-hl { border-color: var(--green-border); background: #f8fdfb; }',
      '#screen-3 .s3-node-card.is-naive-hl { border-color: var(--red-border); background: #fffafa; }',
      '#screen-3 .s3-node-head { font-weight: 700; color: var(--ink); margin-bottom: 2px; font-size: 11.5px; }',
      '#screen-3 .s3-node-strat { font-family: var(--font-mono); font-size: 10.5px; font-weight: 700; margin-bottom: 3px; }',
      '#screen-3 .s3-node-desc { color: var(--muted); font-size: 11px; line-height: 1.38; }',

      /* ---------- Screen 3: Ablation Waterfall ---------- */
      '#screen-3 .s3-wf-list { display: flex; flex-direction: column; gap: 6px; }',
      '#screen-3 .s3-wf-row { width: 100%; text-align: left; display: grid; grid-template-columns: 204px minmax(0, 1fr) 78px 60px; gap: 8px; align-items: center; padding: 6px 9px; border-radius: var(--radius-sm); border: 1px solid var(--border); background: var(--surface); cursor: pointer; transition: background 140ms ease, border-color 140ms ease, box-shadow 140ms ease; }',
      '#screen-3 .s3-wf-row:hover { background: var(--surface-subtle); border-color: var(--border-strong); }',
      '#screen-3 .s3-wf-row.is-selected { background: var(--accent-soft); border-color: var(--accent); box-shadow: 0 0 0 1px rgba(37, 99, 235, 0.14); }',
      '#screen-3 .s3-wf-label { font-size: 12px; font-weight: 650; color: var(--ink); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }',
      '#screen-3 .s3-wf-bar-wrap { height: 16px; border-radius: 4px; background: var(--surface-soft); overflow: hidden; position: relative; }',
      '#screen-3 .s3-wf-bar { height: 100%; border-radius: 4px; transition: width 340ms cubic-bezier(0.2, 0.85, 0.25, 1); min-width: 3px; }',
      '#screen-3 .s3-wf-bar.is-base { background: linear-gradient(90deg, #94a3b8, #64748b); }',
      '#screen-3 .s3-wf-bar.is-mid { background: linear-gradient(90deg, #60a5fa, #2563eb); }',
      '#screen-3 .s3-wf-bar.is-star { background: linear-gradient(90deg, #10b981, #0f9d68); }',
      '#screen-3 .s3-wf-val { font-family: var(--font-mono); font-variant-numeric: tabular-nums; font-size: 12px; font-weight: 750; color: var(--ink); text-align: right; white-space: nowrap; }',
      '#screen-3 .s3-wf-spd { font-family: var(--font-mono); font-size: 11px; font-weight: 700; text-align: right; white-space: nowrap; }',
      '#screen-3 .s3-wf-detail { margin-top: 9px; padding: 10px 12px; border-radius: var(--radius-sm); background: var(--surface-subtle); border: 1px solid var(--border); border-left: 3px solid var(--accent); font-size: 12px; line-height: 1.5; color: var(--ink-secondary); }',
      '#screen-3 .s3-scope-note { margin-top: 8px; padding: 7px 10px; border-radius: var(--radius-sm); background: var(--amber-soft); border: 1px solid var(--amber-border); font-size: 11.5px; color: var(--ink-secondary); line-height: 1.45; }',

      /* ---------- Screen 3: Persistent Stack + Trie Pruning ---------- */
      '#screen-3 .s3-ctx-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 9px; }',
      '#screen-3 .s3-ctx-btn { flex: 1 1 155px; padding: 6px 9px; border-radius: var(--radius-sm); border: 1px solid var(--border-strong); background: var(--surface-subtle); font-size: 11.5px; font-weight: 600; color: var(--ink-secondary); cursor: pointer; text-align: left; transition: all 140ms ease; }',
      '#screen-3 .s3-ctx-btn:hover { background: var(--surface); border-color: var(--accent); }',
      '#screen-3 .s3-ctx-btn.is-active { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); box-shadow: 0 0 0 1px rgba(37, 99, 235, 0.14); }',
      '#screen-3 .s3-ctx-prefix { display: block; font-family: var(--font-mono); font-size: 11px; color: var(--muted); margin-top: 2px; font-weight: 500; }',
      '#screen-3 .s3-ctx-btn.is-active .s3-ctx-prefix { color: var(--ink-secondary); }',

      '#screen-3 .s3-trie-toolbar { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; padding: 7px 10px; border-radius: var(--radius-sm); background: var(--surface-soft); border: 1px solid var(--border); margin-bottom: 10px; }',
      '#screen-3 .s3-svg-frame { width: 100%; border-radius: var(--radius-md); background: linear-gradient(180deg, #fcfbf9 0%, #f6f4ef 100%); border: 1px solid var(--border); overflow: hidden; }',
      '#screen-3 .s3-trie-svg { display: block; width: 100%; height: auto; }',
      '#screen-3 .s3-tok-strip { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 6px; margin-top: 10px; }',
      '#screen-3 .s3-tok-pill { padding: 5px 6px; border-radius: var(--radius-sm); border: 1px solid var(--border); background: var(--surface-subtle); text-align: center; transition: all 160ms ease; }',
      '#screen-3 .s3-tok-pill.is-pass { background: var(--green-soft); border-color: var(--green-border); }',
      '#screen-3 .s3-tok-pill.is-fail { background: var(--red-soft); border-color: var(--red-border); }',
      '#screen-3 .s3-tok-pill.is-pruned { background: var(--surface-soft); border-style: dashed; border-color: var(--border-strong); opacity: 0.72; }',
      '#screen-3 .s3-tok-pill.is-current { box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.25); border-color: var(--accent); }',
      '#screen-3 .s3-tok-code { font-family: var(--font-mono); font-size: 12px; font-weight: 750; color: var(--ink); }',
      '#screen-3 .s3-tok-pill.is-pruned .s3-tok-code { text-decoration: line-through; color: var(--muted); }',
      '#screen-3 .s3-tok-state { font-size: 10.5px; font-weight: 650; margin-top: 2px; }',
      '#screen-3 .s3-narration { margin-top: 10px; padding: 9px 11px; border-radius: var(--radius-sm); background: var(--surface-subtle); border: 1px solid var(--border); font-size: 12px; line-height: 1.48; min-height: 58px; }',
      '#screen-3 .s3-narration-title { font-weight: 700; color: var(--ink); margin-bottom: 2px; display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }',

      /* ---------- Screen 4: CPU-GPU Async Overlap ---------- */
      '#screen-4 .s4-controls-grid { display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr) auto auto; gap: 12px; align-items: center; padding: 10px 12px; border-radius: var(--radius-md); background: var(--surface-soft); border: 1px solid var(--border); margin-bottom: 12px; }',
      '#screen-4 .s4-ctrl-group { display: flex; flex-direction: column; gap: 4px; min-width: 0; }',
      '#screen-4 .s4-ctrl-label { font-size: 11px; font-weight: 700; color: var(--muted); display: flex; justify-content: space-between; align-items: center; gap: 6px; }',
      '#screen-4 .s4-timeline-wrap { width: 100%; border-radius: var(--radius-md); background: linear-gradient(180deg, #fcfbf9 0%, #f6f4ef 100%); border: 1px solid var(--border); overflow: hidden; }',
      '#screen-4 .s4-timeline-svg { display: block; width: 100%; height: auto; }',
      '#screen-4 .s4-overlap-readout { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px; margin-top: 9px; padding: 8px 12px; border-radius: var(--radius-sm); background: var(--surface-subtle); border: 1px solid var(--border); font-size: 12px; }',
      '#screen-4 .s4-bench-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-top: 10px; }',
      '#screen-4 .s4-bench-card { padding: 9px 11px; border-radius: var(--radius-sm); background: var(--surface-subtle); border: 1px solid var(--border); }',
      '#screen-4 .s4-bench-k { font-size: 11px; font-weight: 650; color: var(--muted); }',
      '#screen-4 .s4-bench-v { font-family: var(--font-mono); font-size: 14.5px; font-weight: 750; color: var(--ink); margin: 2px 0; }',
      '#screen-4 .s4-bench-sub { font-size: 11px; color: var(--muted); line-height: 1.35; }',

      /* ---------- Screen 4: Coding Agent Sandbox ---------- */
      '#screen-4 .s4-preset-row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 9px; }',
      '#screen-4 .s4-editor { width: 100%; min-height: 116px; resize: vertical; padding: 10px 12px; border-radius: var(--radius-sm); border: 1.5px solid var(--border-strong); background: var(--surface); font-family: var(--font-mono); font-size: 12.5px; line-height: 1.55; color: var(--ink); outline: none; transition: border-color 140ms ease, box-shadow 140ms ease; }',
      '#screen-4 .s4-editor:focus { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.14); }',
      '#screen-4 .s4-json-preview { margin-top: 9px; padding: 9px 11px; border-radius: var(--radius-sm); background: #f5fbf8; border: 1px solid var(--green-border); }',
      '#screen-4 .s4-json-code { margin: 5px 0 0; font-family: var(--font-mono); font-size: 11.5px; line-height: 1.5; color: var(--ink); white-space: pre-wrap; word-break: break-all; max-height: 102px; overflow-y: auto; }',

      '#screen-4 .s4-stream-box { padding: 10px 11px; border-radius: var(--radius-sm); background: var(--surface-subtle); border: 1px solid var(--border); display: flex; flex-wrap: wrap; align-items: center; gap: 4px; font-family: var(--font-mono); font-size: 12px; line-height: 1.5; }',
      '#screen-4 .s4-chip { display: inline-flex; align-items: center; gap: 3px; padding: 2px 6px; border-radius: 5px; border: 1px solid transparent; cursor: pointer; font-family: var(--font-mono); font-size: 11.5px; transition: transform 100ms ease, box-shadow 120ms ease; }',
      '#screen-4 .s4-chip:hover { transform: translateY(-1px); }',
      '#screen-4 .s4-chip.is-selected { box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.35); }',
      '#screen-4 .s4-chip-ascii { background: var(--surface); border-color: var(--border); color: var(--ink-secondary); }',
      '#screen-4 .s4-chip-blocked { background: var(--red-soft); border-color: var(--red-border); color: var(--red); font-weight: 750; }',
      '#screen-4 .s4-chip-utf8 { background: var(--green-soft); border-color: var(--green-border); color: var(--green); font-weight: 700; }',
      '#screen-4 .s4-chip-valid-esc { background: var(--amber-soft); border-color: var(--amber-border); color: var(--amber); font-weight: 700; }',

      '#screen-4 .s4-diag-list { display: flex; flex-direction: column; gap: 6px; margin-top: 9px; max-height: 175px; overflow-y: auto; padding-right: 2px; }',
      '#screen-4 .s4-diag-item { padding: 7px 10px; border-radius: var(--radius-sm); border: 1px solid var(--border); background: var(--surface); font-size: 12px; line-height: 1.45; cursor: pointer; transition: border-color 120ms ease, background 120ms ease; }',
      '#screen-4 .s4-diag-item.is-blocked { border-left: 3px solid var(--red); background: #fffafa; }',
      '#screen-4 .s4-diag-item.is-utf8 { border-left: 3px solid var(--green); background: #f6fdf9; }',
      '#screen-4 .s4-diag-item.is-valid-esc { border-left: 3px solid var(--amber); background: #fffdf5; }',
      '#screen-4 .s4-diag-item.is-selected { border-color: var(--accent); box-shadow: 0 0 0 1px rgba(37, 99, 235, 0.16); }',
      '#screen-4 .s4-diag-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; margin-bottom: 3px; }',
      '#screen-4 .s4-diag-desc { color: var(--muted); font-size: 11.5px; }',

      '#screen-4 .s4-footer-grid { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr); gap: 12px; margin-top: 12px; align-items: start; }',

      /* Responsive tweaks for 1200px and narrow screens */
      '@media (max-width: 1220px) {',
      '  #screen-3 .s3-wf-row { grid-template-columns: 184px minmax(0, 1fr) 72px 54px; gap: 6px; }',
      '  #screen-3 .s3-wf-label { font-size: 11.5px; }',
      '  #screen-4 .s4-controls-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }',
      '  #screen-4 .s4-bench-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }',
      '}',
      '@media (max-width: 980px) {',
      '  #screen-3 .s3-node-grid { grid-template-columns: 1fr; }',
      '  #screen-3 .s3-tok-strip { grid-template-columns: repeat(3, minmax(0, 1fr)); }',
      '  #screen-4 .s4-footer-grid { grid-template-columns: 1fr; }',
      '}'
    ].join('\n');
    document.head.appendChild(style);
  }

  /* ========================================================================
     Screen 3: 128k 词表为何不会卡死：65 ms → 18 μs 加速体系
     ======================================================================== */

  var trieTimer = null;

  function stopTrieAutoPlay() {
    if (trieTimer) {
      clearInterval(trieTimer);
      trieTimer = null;
    }
  }

  function mountScreen3(engine) {
    var root = document.getElementById('screen-3');
    if (!root) return;

    var bench = engine.BENCHMARKS;
    var funnel = bench.vocabFunnel;
    var ablation = bench.ablation;

    var state = {
      storageMode: 'adaptive', // 'naive' | 'adaptive'
      scaleMode: 'log', // 'log' | 'linear'
      selectedStageId: 'adaptive_cache',
      trieContext: 'object_value',
      trieStepIdx: -1, // -1 = initial state, 0..trace.length-1 = step index
      trieSim: engine.simulateTriePruning('object_value')
    };

    root.innerHTML = [
      '<div class="screen-head">',
      '  <div class="screen-head-main">',
      '    <div class="screen-kicker">CHAPTER 03 · ALGORITHM &amp; DATA STRUCTURE</div>',
      '    <h1 class="screen-title">128k 词表为何不会卡死：65 ms → 18 μs 加速体系</h1>',
      '    <p class="screen-subtitle">离线动静分离 + Context Expansion 将运行时需查栈的词表从 128,000 砍至 120 个，再用持久化栈与字典序 Trie 剪枝避免重复校验。</p>',
      '  </div>',
      '  <div class="screen-head-right">',
      '    <span class="pill pill-accent mono">Llama-3.1-8B · JSON CFG</span>',
      '    <span class="pill pill-green mono">3,654× 消融加速</span>',
      '    <span class="pill pill-amber mono">160 MB → 0.46 MB</span>',
      '  </div>',
      '</div>',

      '<div class="grid-12">',
      '  <!-- Left Column: Funnel + Adaptive Storage & Ablation Waterfall -->',
      '  <div class="col-span-6 stack">',

      '    <!-- Card 3.1: 3-Stage Vocab Funnel + Adaptive Storage -->',
      '    <div class="card card-compact">',
      '      <div class="card-header" style="margin-bottom:9px;">',
      '        <div>',
      '          <h2 class="card-title">三阶词表过滤漏斗 &amp; Adaptive 存储压缩</h2>',
      '          <p class="card-subtitle">99%+ 上下文无关词离线抄模板，剩余跨界词靠 Context Expansion“偷瞄门外”再砍 90%</p>',
      '        </div>',
      '        <span class="badge-pass mono">128,000 → 120</span>',
      '      </div>',

      '      <div class="s3-funnel-list">',
      '        <div class="s3-funnel-stage">',
      '          <div class="s3-funnel-meta">',
      '            <span class="s3-funnel-name"><span class="badge-neutral mono">Stage 1</span> 全词表输入（Llama-3.1）</span>',
      '            <span class="s3-funnel-num">128,000 tokens (100%)</span>',
      '          </div>',
      '          <div class="s3-bar-track">',
      '            <div class="s3-bar-seg s3-bar-full" style="width:100%;">128,000 全量候选词</div>',
      '          </div>',
      '        </div>',

      '        <div class="s3-funnel-stage">',
      '          <div class="s3-funnel-meta">',
      '            <span class="s3-funnel-name"><span class="badge-pass mono">Stage 2</span> 动静分离（离线模板直接抄 &gt;99%）</span>',
      '            <span class="s3-funnel-num"><span style="color:var(--green);">126,866</span> 无关 + <span style="color:var(--amber);">1,134</span> 相关 (&lt;1%)</span>',
      '          </div>',
      '          <div class="s3-bar-track" title="126,866 上下文无关 (99.11%) + 1,134 上下文相关 (0.89%)">',
      '            <div class="s3-bar-seg s3-bar-ci" style="width:91%;">126,866 上下文无关（离线直抄 99.1%）</div>',
      '            <div class="s3-bar-seg s3-bar-cd" style="width:9%;">1,134</div>',
      '          </div>',
      '          <div class="s3-funnel-caption">确定合法（如 <span class="code-inline">ce</span>、<span class="code-inline">你好</span>）与确定非法（如裸 <span class="code-inline">\\n</span>）均不依赖外层栈；仅 1,134 个走穿引号的跨界词待定。</div>',
      '        </div>',

      '        <div class="s3-funnel-stage">',
      '          <div class="s3-funnel-meta">',
      '            <span class="s3-funnel-name"><span class="badge-info mono">Stage 3</span> Context Expansion + Rule Inlining + Node Merging</span>',
      '            <span class="s3-funnel-num" style="color:var(--accent);">仅剩 120 tokens (-90%)</span>',
      '          </div>',
      '          <div class="s3-bar-track" title="对 1,134 个跨界 token 静态偷瞄门外，再筛掉 1,014 个出门必死词，仅剩 120 个">',
      '            <div class="s3-bar-seg s3-bar-pruned" style="width:89.4%;">离线“偷瞄门外”再拒掉 1,014 个（如 a"b 出门必死）</div>',
      '            <div class="s3-bar-seg s3-bar-final" style="width:10.6%;">120</div>',
      '          </div>',
      '          <div class="s3-funnel-caption">最终每步运行时仅需结合调用栈现场裁决 <strong>120</strong> 个 token（占总词表 <span class="mono">0.094%</span>）。</div>',
      '        </div>',
      '      </div>',

      '      <!-- Adaptive Storage Comparison -->',
      '      <div class="s3-storage-box">',
      '        <div class="row-between" style="flex-wrap:wrap;gap:8px;">',
      '          <div>',
      '            <strong style="font-size:12.5px;">Adaptive 稀疏缓存对比</strong>',
      '            <span id="s3-storage-badge" class="badge-pass mono" style="margin-left:6px;">0.46 MB（降 99.7%）</span>',
      '          </div>',
      '          <div class="segmented" role="group" aria-label="存储方式对比">',
      '            <button type="button" class="seg-btn" data-storage="naive">原始 Bitset (160 MB)</button>',
      '            <button type="button" class="seg-btn is-active" data-storage="adaptive">Adaptive 稀疏 (0.46 MB)</button>',
      '          </div>',
      '        </div>',
      '        <div class="s3-storage-meter">',
      '          <div class="s3-storage-track"><div id="s3-storage-fill" class="s3-storage-fill is-adaptive" style="width:1.4%;"></div></div>',
      '          <span id="s3-storage-val" class="mono" style="font-size:12px;font-weight:750;min-width:112px;text-align:right;">0.46 / 160 MB</span>',
      '        </div>',
      '        <div id="s3-node-grid" class="s3-node-grid"></div>',
      '      </div>',
      '    </div>',

      '    <!-- Card 3.2: Ablation Speedup Waterfall -->',
      '    <div class="card card-compact">',
      '      <div class="card-header" style="margin-bottom:9px;">',
      '        <div>',
      '          <h2 class="card-title">消融加速瀑布图（点击每一级展开原理解说）</h2>',
      '          <p class="card-subtitle">单通用 JSON CFG 消融实验（§5.4）：65.776 ms → 0.018 ms (18 μs)</p>',
      '        </div>',
      '        <div class="segmented" role="group" aria-label="尺度切换">',
      '          <button type="button" class="seg-btn is-active" data-scale="log">对数尺度</button>',
      '          <button type="button" class="seg-btn" data-scale="linear">线性尺度</button>',
      '        </div>',
      '      </div>',

      '      <div id="s3-wf-list" class="s3-wf-list"></div>',
      '      <div id="s3-wf-detail" class="s3-wf-detail"></div>',
      '      <div class="s3-scope-note">',
      '        <strong>口径说明：</strong>消融实验针对单通用 JSON CFG（最终 <strong>18 μs</strong>）；主实验 Figure 9 在 JSON Schema / CFG JSON 综合基准上的单步 Mask 延迟为 <strong>36 μs</strong>。',
      '      </div>',
      '    </div>',
      '  </div>',

      '  <!-- Right Column: Persistent Execution Stack & Lexicographical Trie Pruning -->',
      '  <div class="col-span-6">',
      '    <div class="card card-compact" style="height:100%;display:flex;flex-direction:column;">',
      '      <div class="card-header" style="margin-bottom:9px;">',
      '        <div>',
      '          <h2 class="card-title">持久化执行栈（Git Commit 树）+ 字典序 Trie 剪枝</h2>',
      '          <p class="card-subtitle">共享公共前缀 Commit，O(1) 回退栈顶指针至 <span class="code-inline">"</span>，撞墙即整枝剪掉无效子树</p>',
      '        </div>',
      '        <span id="s3-step-badge" class="pill pill-accent mono">就绪 · 0 / 6</span>',
      '      </div>',

      '      <div class="s3-ctx-bar" id="s3-ctx-bar" role="group" aria-label="外层上下文切换"></div>',

      '      <div class="s3-trie-toolbar">',
      '        <div class="row" style="flex-wrap:wrap;">',
      '          <button type="button" class="btn btn-sm btn-primary" id="s3-btn-step">单步遍历</button>',
      '          <button type="button" class="btn btn-sm" id="s3-btn-run">全部运行</button>',
      '          <button type="button" class="btn btn-sm" id="s3-btn-reset">重置</button>',
      '        </div>',
      '        <span id="s3-ctx-expect" class="mono" style="font-size:11.5px;color:var(--ink-secondary);font-weight:600;"></span>',
      '      </div>',

      '      <div class="s3-svg-frame">',
      '        <svg id="s3-trie-svg" class="s3-trie-svg" viewBox="0 0 600 325" role="img" aria-label="持久化执行栈与字典序 Trie 前缀剪枝图"></svg>',
      '      </div>',

      '      <div id="s3-narration" class="s3-narration"></div>',

      '      <div id="s3-tok-strip" class="s3-tok-strip"></div>',

      '      <div class="stat-row" style="margin-top:10px;">',
      '        <div class="stat-box">',
      '          <div class="stat-label">朴素逐词检查</div>',
      '          <div class="stat-value" id="s3-stat-naive">15 步</div>',
      '          <div class="stat-note">6 个 token 全长累加</div>',
      '        </div>',
      '        <div class="stat-box">',
      '          <div class="stat-label">当前已检字符步</div>',
      '          <div class="stat-value" id="s3-stat-actual" style="color:var(--accent);">0 步</div>',
      '          <div class="stat-note" id="s3-stat-actual-note">待运行模拟</div>',
      '        </div>',
      '        <div class="stat-box">',
      '          <div class="stat-label">本例字符步占比</div>',
      '          <div class="stat-value" id="s3-stat-ratio" style="color:var(--green);">33.3%</div>',
      '          <div class="stat-note" id="s3-stat-saved">省去 66.7% 校验</div>',
      '        </div>',
      '        <div class="stat-box">',
      '          <div class="stat-label">全词表实测降至</div>',
      '          <div class="stat-value" style="color:var(--green);">~30%</div>',
      '          <div class="stat-note">省去约 70% 字符步</div>',
      '        </div>',
      '      </div>',
      '    </div>',
      '  </div>',
      '</div>'
    ].join('\n');

    /* --- 3.1 Storage toggle rendering --- */
    function renderStorage() {
      var isAdaptive = state.storageMode === 'adaptive';
      var badge = document.getElementById('s3-storage-badge');
      var fill = document.getElementById('s3-storage-fill');
      var val = document.getElementById('s3-storage-val');
      var grid = document.getElementById('s3-node-grid');

      if (isAdaptive) {
        badge.className = 'badge-pass mono';
        badge.textContent = '0.46 MB（压缩 99.7%）';
        fill.className = 's3-storage-fill is-adaptive';
        fill.style.width = '1.8%';
        val.textContent = '0.46 / 160 MB';
      } else {
        badge.className = 'badge-fail mono';
        badge.textContent = '160 MB（每节点全存 128k bit）';
        fill.className = 's3-storage-fill is-naive';
        fill.style.width = '100%';
        val.textContent = '160.0 / 160 MB';
      }

      var btns = root.querySelectorAll('[data-storage]');
      for (var i = 0; i < btns.length; i++) {
        btns[i].classList.toggle('is-active', btns[i].getAttribute('data-storage') === state.storageMode);
      }

      var dists = funnel.cacheMemory.nodeDistributions;
      var html = '';
      for (var d = 0; d < dists.length; d++) {
        var item = dists[d];
        var stratText = isAdaptive ? item.strategyZh : '强制存完整 128k Bitset (16 KB/节点)';
        var stratColor = isAdaptive
          ? (item.id === 'balanced' ? 'var(--accent)' : 'var(--green)')
          : 'var(--red)';
        html += [
          '<div class="s3-node-card ' + (isAdaptive ? 'is-adaptive-hl' : 'is-naive-hl') + '">',
          '  <div class="s3-node-head">' + escapeHtml(item.nameZh.split('（')[0]) + ' <span style="font-weight:500;color:var(--muted);">' + escapeHtml(item.id === 'accept_heavy' ? '几乎全合法' : item.id === 'reject_heavy' ? '几乎全非法' : '分布均衡') + '</span></div>',
          '  <div class="s3-node-strat" style="color:' + stratColor + ';">' + escapeHtml(stratText) + '</div>',
          '  <div class="s3-node-desc">' + escapeHtml(item.exampleZh) + '</div>',
          '</div>'
        ].join('');
      }
      grid.innerHTML = html;
    }

    /* --- 3.2 Ablation waterfall rendering --- */
    function renderWaterfall() {
      var listEl = document.getElementById('s3-wf-list');
      var detailEl = document.getElementById('s3-wf-detail');
      var stages = ablation.stages;
      var maxMs = stages[0].latencyMs; // 65.776
      var minMs = stages[stages.length - 1].latencyMs; // 0.018
      var logMin = Math.log10(minMs * 0.5); // slightly below 0.018 so final bar is clearly visible
      var logMax = Math.log10(maxMs);

      var scaleBtns = root.querySelectorAll('[data-scale]');
      for (var s = 0; s < scaleBtns.length; s++) {
        scaleBtns[s].classList.toggle('is-active', scaleBtns[s].getAttribute('data-scale') === state.scaleMode);
      }

      var rowsHtml = '';
      var selectedStage = stages[0];
      for (var i = 0; i < stages.length; i++) {
        var st = stages[i];
        var isSel = st.id === state.selectedStageId;
        if (isSel) selectedStage = st;

        var pct;
        if (state.scaleMode === 'log') {
          pct = ((Math.log10(st.latencyMs) - logMin) / (logMax - logMin)) * 100;
        } else {
          pct = (st.latencyMs / maxMs) * 100;
        }
        pct = Math.max(pct, state.scaleMode === 'linear' ? 0.6 : 6);
        pct = Math.min(pct, 100);

        var barCls = i === 0 ? 'is-base' : (st.highlight ? 'is-star' : 'is-mid');
        var valStr = st.latencyMs >= 1 ? st.latencyMs.toFixed(3) + ' ms' : st.latencyMs.toFixed(3) + ' ms';
        var spdStr = i === 0
          ? '1.0×'
          : (st.stepSpeedupLabel ? st.stepSpeedupLabel : st.stepSpeedup.toFixed(2) + '×');
        var spdColor = st.id === 'adaptive_cache' ? 'var(--green)' : (i === stages.length - 1 ? 'var(--accent)' : 'var(--muted)');

        rowsHtml += [
          '<button type="button" class="s3-wf-row ' + (isSel ? 'is-selected' : '') + '" data-stage-id="' + escapeHtml(st.id) + '">',
          '  <span class="s3-wf-label" title="' + escapeHtml(st.label) + '">' + escapeHtml(st.label) + '</span>',
          '  <span class="s3-wf-bar-wrap"><span class="s3-wf-bar ' + barCls + '" style="display:block;width:' + pct.toFixed(2) + '%;"></span></span>',
          '  <span class="s3-wf-val">' + escapeHtml(valStr) + '</span>',
          '  <span class="s3-wf-spd" style="color:' + spdColor + ';">' + escapeHtml(spdStr) + '</span>',
          '</button>'
        ].join('');
      }
      listEl.innerHTML = rowsHtml;

      var cumLabel = selectedStage.cumulativeSpeedup >= 100
        ? formatNumber(Math.round(selectedStage.cumulativeSpeedup)) + '×'
        : selectedStage.cumulativeSpeedup.toFixed(2) + '×';
      var usNote = selectedStage.latencyUs < 1000 ? ' (' + selectedStage.latencyUs + ' μs)' : '';

      detailEl.innerHTML = [
        '<div class="row-between" style="margin-bottom:4px;flex-wrap:wrap;">',
        '  <div class="row" style="flex-wrap:wrap;">',
        '    <strong style="color:var(--ink);">' + escapeHtml(selectedStage.label) + '</strong>',
        '    <span class="badge-info">' + escapeHtml(selectedStage.layerZh) + '</span>',
        selectedStage.id === 'adaptive_cache' ? '<span class="badge-pass mono">单级 248.6× 核心突破</span>' : '',
        '  </div>',
        '  <span class="mono" style="font-size:11.5px;color:var(--ink);font-weight:700;">' +
            formatLatency(selectedStage.latencyMs) + usNote + ' · 累计 ' + cumLabel +
          '</span>',
        '</div>',
        '<div>' + escapeHtml(selectedStage.summaryZh) + '</div>'
      ].join('');
    }

    /* --- 3.3 Persistent Execution Stack + Trie Pruning --- */
    var NODE_POS = {
      c_root:       { x: 56,  y: 160, w: 80, h: 38, title: 'string 内部', sub: '历史栈帧' },
      c_quote:      { x: 184, y: 160, w: 76, h: 42, title: '"', sub: '弹栈 Commit' },
      c_comma:      { x: 320, y: 46,  w: 76, h: 38, title: ',', sub: 'Token ",' },
      c_colon:      { x: 320, y: 122, w: 76, h: 38, title: ':', sub: 'Token ":' },
      c_colon_sp:   { x: 440, y: 122, w: 76, h: 38, title: '␣', sub: 'Token ":␣' },
      c_colon_sp_q: { x: 552, y: 122, w: 76, h: 38, title: '"', sub: 'Token ":␣"' },
      c_rbracket:   { x: 320, y: 198, w: 76, h: 38, title: ']', sub: 'Token "]' },
      c_rbrace:     { x: 320, y: 274, w: 76, h: 38, title: '}', sub: 'Token "}' }
    };

    var EDGES = [
      { from: 'c_root',     to: 'c_quote',      label: '"' },
      { from: 'c_quote',    to: 'c_comma',      label: ',' },
      { from: 'c_quote',    to: 'c_colon',      label: ':' },
      { from: 'c_colon',    to: 'c_colon_sp',   label: '␣' },
      { from: 'c_colon_sp', to: 'c_colon_sp_q', label: '"' },
      { from: 'c_quote',    to: 'c_rbracket',   label: ']' },
      { from: 'c_quote',    to: 'c_rbrace',     label: '}' }
    ];

    function renderContextButtons() {
      var bar = document.getElementById('s3-ctx-bar');
      var order = ['object_value', 'array_element', 'object_key'];
      var html = '';
      for (var i = 0; i < order.length; i++) {
        var key = order[i];
        var ctx = engine.TRIE_CONTEXTS[key];
        var active = state.trieContext === key;
        html += [
          '<button type="button" class="s3-ctx-btn ' + (active ? 'is-active' : '') + '" data-trie-ctx="' + key + '">',
          '  <span>' + escapeHtml(ctx.labelZh) + '</span>',
          '  <span class="s3-ctx-prefix">前缀: ' + escapeHtml(ctx.prefixExample) + '</span>',
          '</button>'
        ].join('');
      }
      bar.innerHTML = html;
    }

    function renderTrie() {
      var sim = state.trieSim;
      var trace = sim.trace;
      var idx = state.trieStepIdx;
      var stepBadge = document.getElementById('s3-step-badge');
      var expectEl = document.getElementById('s3-ctx-expect');
      var svgEl = document.getElementById('s3-trie-svg');
      var narEl = document.getElementById('s3-narration');
      var tokStrip = document.getElementById('s3-tok-strip');
      var btnStep = document.getElementById('s3-btn-step');

      var curStep = idx >= 0 && idx < trace.length ? trace[idx] : null;
      var prevStep = idx > 0 && idx - 1 < trace.length ? trace[idx - 1] : null;
      var isDone = idx >= trace.length - 1;

      stepBadge.textContent = idx < 0
        ? '就绪 · 0 / ' + trace.length
        : (isDone ? '完成 · ' + trace.length + ' / ' + trace.length : '第 ' + (idx + 1) + ' / ' + trace.length + ' 步');
      stepBadge.className = isDone ? 'pill pill-green mono' : 'pill pill-accent mono';
      expectEl.textContent = '外层期待: ' + sim.expectedChars.join(' 或 ');
      btnStep.disabled = isDone;

      // Compute revealed node states up to idx
      var nodeStatus = { c_root: 'base' };
      var activeNodeId = 'c_root';
      var prunedGroupVisible = false;
      var rollbackFromId = null;

      for (var t = 0; t <= idx && t < trace.length; t++) {
        var st = trace[t];
        if (st.action === 'prune' && st.prunedCommitIds) {
          for (var p = 0; p < st.prunedCommitIds.length; p++) {
            nodeStatus[st.prunedCommitIds[p]] = 'pruned';
          }
          prunedGroupVisible = true;
        } else {
          nodeStatus[st.commitId] = st.status;
        }
      }

      if (curStep) {
        activeNodeId = curStep.action === 'prune' ? 'c_quote' : curStep.commitId;
        if (curStep.rollbackTo === 'c_quote' && prevStep) {
          rollbackFromId = prevStep.action === 'prune' ? 'c_colon' : prevStep.commitId;
        }
      }

      // Build SVG markup
      var defs = [
        '<defs>',
        '  <marker id="s3-arr-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#9ca3af"/>',
        '  </marker>',
        '  <marker id="s3-arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#0f9d68"/>',
        '  </marker>',
        '  <marker id="s3-arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>',
        '  </marker>',
        '  <marker id="s3-arr-purple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#6d28d9"/>',
        '  </marker>',
        '</defs>'
      ].join('');

      var edgesSvg = '';
      for (var e = 0; e < EDGES.length; e++) {
        var edge = EDGES[e];
        var a = NODE_POS[edge.from];
        var b = NODE_POS[edge.to];
        var x1 = a.x + a.w / 2;
        var y1 = a.y;
        var x2 = b.x - b.w / 2 - 2;
        var y2 = b.y;
        var toStatus = nodeStatus[edge.to];
        var stroke = '#cbd2dc';
        var sw = 1.6;
        var dash = '';
        var marker = 'url(#s3-arr-muted)';

        if (toStatus === 'pass') {
          stroke = '#0f9d68';
          sw = 2.3;
          marker = 'url(#s3-arr-green)';
        } else if (toStatus === 'fail') {
          stroke = '#dc2626';
          sw = 2.3;
          marker = 'url(#s3-arr-red)';
        } else if (toStatus === 'pruned') {
          stroke = '#cbd5e1';
          sw = 1.4;
          dash = '4 4';
        }

        var dPath;
        if (Math.abs(y1 - y2) < 2) {
          dPath = 'M ' + x1 + ' ' + y1 + ' L ' + x2 + ' ' + y2;
        } else {
          var cx1 = x1 + (x2 - x1) * 0.52;
          var cx2 = x1 + (x2 - x1) * 0.48;
          dPath = 'M ' + x1 + ' ' + y1 + ' C ' + cx1 + ' ' + y1 + ', ' + cx2 + ' ' + y2 + ', ' + x2 + ' ' + y2;
        }
        edgesSvg += '<path d="' + dPath + '" fill="none" stroke="' + stroke + '" stroke-width="' + sw + '" ' +
          (dash ? 'stroke-dasharray="' + dash + '"' : '') +
          ' marker-end="' + marker + '"/>';
      }

      // Pruned subtree dashed box when ':' branch is pruned
      var prunedBoxSvg = '';
      if (prunedGroupVisible) {
        prunedBoxSvg = [
          '<g>',
          '  <rect x="394" y="88" width="202" height="68" rx="9" fill="#f1f5f9" fill-opacity="0.72" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="5 4"/>',
          '  <rect x="427" y="74" width="136" height="19" rx="9" fill="#fef2f2" stroke="#fecaca" stroke-width="1"/>',
          '  <text x="495" y="87" text-anchor="middle" font-size="10.5" font-weight="700" fill="#dc2626">✂ 整枝剪枝 · 0 字符开销</text>',
          '</g>'
        ].join('');
      }

      // O(1) rollback arc when rolling back to c_quote (clear of all nodes & edges)
      var rollbackSvg = '';
      if (rollbackFromId && NODE_POS[rollbackFromId] && rollbackFromId !== 'c_quote') {
        var rbPath = '';
        var rbLabelX = 196;
        var rbLabelY = 232;
        if (rollbackFromId === 'c_comma') {
          rbPath = 'M 282 54 Q 204 54 188 112';
          rbLabelX = 192;
          rbLabelY = 66;
        } else if (rollbackFromId === 'c_colon') {
          rbPath = 'M 282 114 Q 238 86 206 112';
          rbLabelX = 228;
          rbLabelY = 86;
        } else if (rollbackFromId === 'c_colon_sp_q') {
          rbPath = 'M 552 141 Q 396 172 225 164';
          rbLabelX = 418;
          rbLabelY = 165;
        } else if (rollbackFromId === 'c_rbracket') {
          rbPath = 'M 282 212 Q 208 242 184 185';
          rbLabelX = 192;
          rbLabelY = 234;
        } else {
          var rf = NODE_POS[rollbackFromId];
          var rq = NODE_POS.c_quote;
          rbPath = 'M ' + (rf.x - rf.w / 2) + ' ' + rf.y + ' Q 246 ' + ((rf.y + rq.y) / 2) + ' ' + (rq.x + rq.w / 2 + 2) + ' ' + rq.y;
          rbLabelX = 246;
          rbLabelY = (rf.y + rq.y) / 2;
        }
        rollbackSvg = [
          '<g>',
          '  <path d="' + rbPath + '" fill="none" stroke="#6d28d9" stroke-width="2.2" stroke-dasharray="4 3" marker-end="url(#s3-arr-purple)"/>',
          '  <rect x="' + (rbLabelX - 33) + '" y="' + (rbLabelY - 9) + '" width="66" height="18" rx="9" fill="#f5f3ff" stroke="#ddd6fe" stroke-width="1"/>',
          '  <text x="' + rbLabelX + '" y="' + (rbLabelY + 3.5) + '" text-anchor="middle" font-size="10" font-weight="700" fill="#6d28d9">O(1) 回退</text>',
          '</g>'
        ].join('');
      }

      // Draw commit nodes
      var nodesSvg = '';
      var ids = ['c_root', 'c_quote', 'c_comma', 'c_colon', 'c_colon_sp', 'c_colon_sp_q', 'c_rbracket', 'c_rbrace'];
      for (var n = 0; n < ids.length; n++) {
        var id = ids[n];
        var pos = NODE_POS[id];
        var stv = nodeStatus[id];
        var isActive = id === activeNodeId;
        var isAnchor = id === 'c_quote';

        var fill = '#ffffff';
        var strokeCol = '#cbd2dc';
        var strokeW = 1.6;
        var textCol = '#14181f';
        var subCol = '#5a6475';
        var opacity = 1;
        var dashAttr = '';
        var statusTag = '';

        if (id === 'c_root') {
          fill = '#f3f1ec';
          strokeCol = '#94a3b8';
        }
        if (stv === 'pass') {
          fill = '#ecfdf5';
          strokeCol = '#0f9d68';
          strokeW = 2;
          statusTag = '✓';
        } else if (stv === 'fail') {
          fill = '#fef2f2';
          strokeCol = '#dc2626';
          strokeW = 2.2;
          statusTag = '✕';
        } else if (stv === 'pruned') {
          fill = '#f1f5f9';
          strokeCol = '#94a3b8';
          strokeW = 1.4;
          dashAttr = 'stroke-dasharray="4 3"';
          textCol = '#94a3b8';
          subCol = '#94a3b8';
          opacity = 0.72;
          statusTag = '✂';
        }
        if (isActive) {
          strokeCol = stv === 'fail' ? '#dc2626' : '#2563eb';
          strokeW = 2.8;
        }

        var rx = pos.x - pos.w / 2;
        var ry = pos.y - pos.h / 2;
        nodesSvg += '<g opacity="' + opacity + '">';
        if (isActive) {
          nodesSvg += '<rect x="' + (rx - 4) + '" y="' + (ry - 4) + '" width="' + (pos.w + 8) + '" height="' + (pos.h + 8) + '" rx="11" fill="none" stroke="' + strokeCol + '" stroke-opacity="0.28" stroke-width="3"/>';
        }
        nodesSvg += '<rect x="' + rx + '" y="' + ry + '" width="' + pos.w + '" height="' + pos.h + '" rx="8" fill="' + fill + '" stroke="' + strokeCol + '" stroke-width="' + strokeW + '" ' + dashAttr + '/>';

        var strikeAttr = stv === 'pruned' ? ' text-decoration="line-through"' : '';
        nodesSvg += '<text x="' + pos.x + '" y="' + (pos.y - 2) + '" text-anchor="middle" font-family="var(--font-mono)" font-size="' + (isAnchor ? '15' : '12.5') + '" font-weight="750" fill="' + textCol + '"' + strikeAttr + '>' + escapeHtml(pos.title) + '</text>';
        nodesSvg += '<text x="' + pos.x + '" y="' + (pos.y + 12) + '" text-anchor="middle" font-size="9.5" font-weight="600" fill="' + subCol + '">' + escapeHtml(pos.sub) + '</text>';

        if (statusTag) {
          var tagBg = stv === 'pass' ? '#0f9d68' : (stv === 'fail' ? '#dc2626' : '#94a3b8');
          nodesSvg += '<circle cx="' + (rx + pos.w - 2) + '" cy="' + (ry + 2) + '" r="8" fill="' + tagBg + '"/>';
          nodesSvg += '<text x="' + (rx + pos.w - 2) + '" y="' + (ry + 5.5) + '" text-anchor="middle" font-size="9.5" font-weight="700" fill="#ffffff">' + statusTag + '</text>';
        }
        nodesSvg += '</g>';
      }

      // Anchor label above c_quote (leaves clean space below c_quote for O(1) rollback arc)
      var anchorLabel = [
        '<g>',
        '  <rect x="138" y="114" width="92" height="19" rx="9" fill="#f5f3ff" stroke="#ddd6fe" stroke-width="1"/>',
        '  <text x="184" y="126.5" text-anchor="middle" font-size="10" font-weight="700" fill="#6d28d9">O(1) 回滚锚点</text>',
        '</g>'
      ].join('');

      // Active HEAD pointer badge
      var hp = NODE_POS[activeNodeId];
      var headY = activeNodeId === 'c_quote' ? 92 : (hp.y - hp.h / 2 - 23);
      if (headY < 4) headY = hp.y + hp.h / 2 + 6;
      var headBadge = [
        '<g>',
        '  <rect x="' + (hp.x - 24) + '" y="' + headY + '" width="48" height="17" rx="5" fill="#14181f"/>',
        '  <text x="' + hp.x + '" y="' + (headY + 11.5) + '" text-anchor="middle" font-family="var(--font-mono)" font-size="9.5" font-weight="700" fill="#ffffff">HEAD</text>',
        '</g>'
      ].join('');

      // Legend at bottom-left of SVG
      var svgLegend = [
        '<g font-size="10" fill="#5a6475">',
        '  <text x="14" y="314">按字典序 DFS 遍历 · 共享父节点指针（零深拷贝）</text>',
        '</g>'
      ].join('');

      svgEl.innerHTML = defs + prunedBoxSvg + edgesSvg + rollbackSvg + nodesSvg + anchorLabel + headBadge + svgLegend;

      // Narration
      if (!curStep) {
        narEl.innerHTML = [
          '<div class="s3-narration-title"><span class="badge-info">初始状态</span> ' + escapeHtml(sim.contextLabelZh) + '</div>',
          '<div style="color:var(--ink-secondary);">' + escapeHtml(sim.expectedZh) + '。点击「单步遍历」或「全部运行」，观察持久化栈如何仅算一次 <span class="code-inline">"</span> 并剪枝无效子树。</div>'
        ].join('');
      } else {
        var bCls = curStep.status === 'pass' ? 'badge-pass' : (curStep.status === 'fail' ? 'badge-fail' : 'badge-warn');
        var bTxt = curStep.status === 'pass' ? '通过' : (curStep.status === 'fail' ? '撞墙' : '剪枝跳过');
        narEl.innerHTML = [
          '<div class="s3-narration-title"><span class="' + bCls + '">' + bTxt + '</span> ' + escapeHtml(curStep.titleZh) + '</div>',
          '<div style="color:var(--ink-secondary);">' + escapeHtml(curStep.detailZh) + '</div>'
        ].join('');
      }

      // Sorted Token verdict strip
      var tokHtml = '';
      for (var k = 0; k < sim.tokens.length; k++) {
        var tk = sim.tokens[k];
        var stt = nodeStatus[tk.commitId];
        var cls = 's3-tok-pill';
        var stLabel = '待检';
        var stCol = 'var(--muted)';
        if (stt === 'pass') {
          cls += ' is-pass';
          stLabel = '✓ 放行';
          stCol = 'var(--green)';
        } else if (stt === 'fail') {
          cls += ' is-fail';
          stLabel = '✕ 拦截';
          stCol = 'var(--red)';
        } else if (stt === 'pruned') {
          cls += ' is-pruned';
          stLabel = '✂ 剪枝';
          stCol = 'var(--muted)';
        }
        if (curStep && curStep.commitId === tk.commitId) {
          cls += ' is-current';
        }
        tokHtml += [
          '<div class="' + cls + '" title="' + escapeHtml(tk.reasonZh) + '">',
          '  <div class="s3-tok-code">' + escapeHtml(tk.display) + '</div>',
          '  <div class="s3-tok-state" style="color:' + stCol + ';">' + stLabel + '</div>',
          '</div>'
        ].join('');
      }
      tokStrip.innerHTML = tokHtml;

      // Stats
      var checkedNow = curStep ? curStep.checkedSoFar : 0;
      document.getElementById('s3-stat-naive').textContent = sim.stats.naiveCharChecks + ' 步';
      document.getElementById('s3-stat-actual').textContent = checkedNow + ' / ' + sim.stats.actualCharChecks + ' 步';
      document.getElementById('s3-stat-actual-note').textContent = isDone
        ? '本轮已完成全部校验'
        : (idx < 0 ? '点击单步或全部运行' : '共需 ' + sim.stats.actualCharChecks + ' 步即可完结');
      document.getElementById('s3-stat-ratio').textContent = sim.stats.checkedRatioPct + '%';
      document.getElementById('s3-stat-saved').textContent = '省去 ' + sim.stats.savedPct + '% 校验';
    }

    function switchTrieContext(ctxKey) {
      stopTrieAutoPlay();
      state.trieContext = ctxKey;
      state.trieSim = engine.simulateTriePruning(ctxKey);
      // Show complete result immediately or reset to initial? Let's show step 0? Better: reset to initial OR run smoothly;
      // actually on initial page load let's pre-run to the final step so the visual tree & pruning are immediately rich and legible at a glance,
      // and when the user clicks Reset / Step / Run All they can step through cleanly!
      state.trieStepIdx = state.trieSim.trace.length - 1;
      renderContextButtons();
      renderTrie();
    }

    // Bind Screen 3 events via delegation
    root.addEventListener('click', function (e) {
      var stBtn = e.target.closest('[data-storage]');
      if (stBtn) {
        state.storageMode = stBtn.getAttribute('data-storage');
        renderStorage();
        return;
      }

      var scBtn = e.target.closest('[data-scale]');
      if (scBtn) {
        state.scaleMode = scBtn.getAttribute('data-scale');
        renderWaterfall();
        return;
      }

      var wfRow = e.target.closest('[data-stage-id]');
      if (wfRow) {
        state.selectedStageId = wfRow.getAttribute('data-stage-id');
        renderWaterfall();
        return;
      }

      var ctxBtn = e.target.closest('[data-trie-ctx]');
      if (ctxBtn) {
        switchTrieContext(ctxBtn.getAttribute('data-trie-ctx'));
        return;
      }

      if (e.target.closest('#s3-btn-step')) {
        stopTrieAutoPlay();
        if (state.trieStepIdx < state.trieSim.trace.length - 1) {
          state.trieStepIdx += 1;
          renderTrie();
        }
        return;
      }

      if (e.target.closest('#s3-btn-reset')) {
        stopTrieAutoPlay();
        state.trieStepIdx = -1;
        renderTrie();
        return;
      }

      if (e.target.closest('#s3-btn-run')) {
        stopTrieAutoPlay();
        if (state.trieStepIdx >= state.trieSim.trace.length - 1) {
          state.trieStepIdx = -1;
          renderTrie();
        }
        trieTimer = setInterval(function () {
          if (state.trieStepIdx < state.trieSim.trace.length - 1) {
            state.trieStepIdx += 1;
            renderTrie();
          } else {
            stopTrieAutoPlay();
          }
        }, 560);
      }
    });

    // Initial render of Screen 3 (pre-populated with complete pruning state for immediate clarity)
    state.trieStepIdx = state.trieSim.trace.length - 1;
    renderStorage();
    renderWaterfall();
    renderContextButtons();
    renderTrie();
  }

  /* ========================================================================
     Screen 4: CPU-GPU 异步重叠 & Coding Agent 落地防爆
     ======================================================================== */

  function mountScreen4(engine) {
    var root = document.getElementById('screen-4');
    if (!root) return;

    var mainBench = engine.BENCHMARKS.mainBench;
    var presets = engine.CODING_AGENT_PRESETS;

    var GRAMMARS = {
      json: { id: 'json', label: 'JSON Schema', us: 36 },
      xml: { id: 'xml', label: 'XML', us: 52 },
      python_dsl: { id: 'python_dsl', label: 'Python DSL', us: 191 }
    };

    var state = {
      gpuMs: 9.0,
      grammarId: 'json',
      batchSize: 16,
      jumpForward: false,
      activePresetId: presets[0].id,
      code: presets[0].code,
      selectedSegIndex: null
    };

    root.innerHTML = [
      '<div class="screen-head">',
      '  <div class="screen-head-main">',
      '    <div class="screen-kicker">CHAPTER 04 · SYSTEM OVERLAP &amp; CODING AGENT</div>',
      '    <h1 class="screen-title">CPU-GPU 异步重叠 &amp; Coding Agent 落地防爆</h1>',
      '    <p class="screen-subtitle">系统层把几十微秒 CPU Mask 彻底藏在 GPU Forward 下方；工程层按 ECMA-404 堵死代码参数里的 JSON 转义炸弹。</p>',
      '  </div>',
      '  <div class="screen-head-right">',
      '    <span class="pill pill-green mono">MLC-LLM 9.0 → 9.1–9.2 ms</span>',
      '    <span class="pill pill-accent mono">SGLang 6.8 → 5.4 ms</span>',
      '    <span class="pill pill-amber mono">Function Calling 100%</span>',
      '  </div>',
      '</div>',

      '<div class="stack-lg">',
      '  <!-- Top Panel: CPU-GPU Async Overlap Pipeline Simulator -->',
      '  <div class="card card-compact">',
      '    <div class="card-header" style="margin-bottom:9px;">',
      '      <div>',
      '        <h2 class="card-title">CPU-GPU 异步重叠流水线模拟器</h2>',
      '        <p class="card-subtitle">GPU 跑 Transformer Forward 时，CPU 多线程并行算 Batch Bitmask 并异步 H2D 拷贝，只在采样前同步一次</p>',
      '      </div>',
      '      <span id="s4-overlap-pill" class="badge-pass mono">✓ 完全隐藏 · 0 ms CPU 阻塞</span>',
      '    </div>',

      '    <div class="s4-controls-grid">',
      '      <div class="s4-ctrl-group">',
      '        <div class="s4-ctrl-label">',
      '          <span>GPU 单步 Forward 耗时</span>',
      '          <span id="s4-gpu-val" class="mono" style="color:var(--ink);">9.0 ms</span>',
      '        </div>',
      '        <input type="range" id="s4-gpu-slider" min="4" max="15" step="0.5" value="9.0" aria-label="GPU单步Forward耗时">',
      '      </div>',

      '      <div class="s4-ctrl-group">',
      '        <div class="s4-ctrl-label">',
      '          <span>并发 Batch Size（CPU 8 线程并行）</span>',
      '          <span id="s4-batch-val" class="mono" style="color:var(--ink);">16 reqs</span>',
      '        </div>',
      '        <input type="range" id="s4-batch-slider" min="1" max="32" step="1" value="16" aria-label="Batch Size">',
      '      </div>',

      '      <div class="s4-ctrl-group">',
      '        <div class="s4-ctrl-label"><span>目标文法（单步 Mask）</span></div>',
      '        <div class="segmented" role="group" aria-label="文法类型切换">',
      '          <button type="button" class="seg-btn is-active" data-grammar="json">JSON 36 μs</button>',
      '          <button type="button" class="seg-btn" data-grammar="xml">XML 52 μs</button>',
      '          <button type="button" class="seg-btn" data-grammar="python_dsl">Python DSL 191 μs</button>',
      '        </div>',
      '      </div>',

      '      <div class="s4-ctrl-group" style="align-items:flex-end;">',
      '        <div class="s4-ctrl-label"><span>确定性片段跳过</span></div>',
      '        <label class="toggle-switch" style="padding:3px 0;">',
      '          <input type="checkbox" id="s4-jf-toggle">',
      '          <span class="toggle-track"></span>',
      '          <span>Jump-forward</span>',
      '        </label>',
      '      </div>',
      '    </div>',

      '    <div class="s4-timeline-wrap">',
      '      <svg id="s4-timeline-svg" class="s4-timeline-svg" viewBox="0 0 920 176" role="img" aria-label="CPU-GPU 异步重叠双泳道时间轴"></svg>',
      '    </div>',

      '    <div id="s4-overlap-readout" class="s4-overlap-readout"></div>',

      '    <div class="s4-bench-grid">',
      '      <div class="s4-bench-card">',
      '        <div class="s4-bench-k">MLC-LLM (H100, Batch=16)</div>',
      '        <div class="s4-bench-v" style="color:var(--accent);">9.0 ms → 9.1–9.2 ms</div>',
      '        <div class="s4-bench-sub">开启/关闭 XGrammar TPOT 几乎持平，端到端近乎零开销</div>',
      '      </div>',
      '      <div class="s4-bench-card">',
      '        <div class="s4-bench-k">SGLang + Jump-forward</div>',
      '        <div class="s4-bench-v" style="color:var(--green);">6.8 ms → 5.4 ms</div>',
      '        <div class="s4-bench-sub">自动跳过语法唯一确定的固定片段，TPOT 反降 20.6%</div>',
      '      </div>',
      '      <div class="s4-bench-card">',
      '        <div class="s4-bench-k">Function Calling 正确率</div>',
      '        <div class="s4-bench-v" style="color:var(--green);">62% → 100%</div>',
      '        <div class="s4-bench-sub">采样前强约束，彻底消除 JSON 解析崩溃与重试浪费</div>',
      '      </div>',
      '      <div class="s4-bench-card">',
      '        <div class="s4-bench-k">XML 正确率 &amp; 复杂 CFG</div>',
      '        <div class="s4-bench-v" style="color:var(--ink);">80% → 100%</div>',
      '        <div class="s4-bench-sub">JSON ~3×、复杂嵌套 CFG 较早期方案超 100× 加速</div>',
      '      </div>',
      '    </div>',
      '  </div>',

      '  <!-- Bottom Panel: Coding Agent JSON Escaping Sandbox -->',
      '  <div class="card card-compact">',
      '    <div class="card-header" style="margin-bottom:9px;">',
      '      <div>',
      '        <h2 class="card-title">Coding Agent JSON 转义防爆沙盒（ECMA-404 字节级拦截）</h2>',
      '        <p class="card-subtitle">编辑左侧 Python <span class="code-inline">edit_file</span> 代码片段，实时观察 XGrammar 在采样前拦截裸换行、未转义引号与非法正则转义</p>',
      '      </div>',
      '      <div class="row" id="s4-sandbox-badges"></div>',
      '    </div>',

      '    <div class="grid-12">',
      '      <div class="col-span-5 stack-sm">',
      '        <div class="s4-preset-row" id="s4-preset-row"></div>',
      '        <textarea id="s4-code-editor" class="s4-editor" spellcheck="false" aria-label="Python 代码片段编辑区"></textarea>',
      '        <div class="s4-json-preview">',
      '          <div class="row-between">',
      '            <span style="font-size:11.5px;font-weight:700;color:var(--green);">✓ 约束后合法 JSON 载荷（JSON.parse 100% 通过）</span>',
      '            <span id="s4-byte-stat" class="mono" style="font-size:11px;color:var(--muted);"></span>',
      '          </div>',
      '          <pre id="s4-json-code" class="s4-json-code"></pre>',
      '        </div>',
      '      </div>',

      '      <div class="col-span-7 stack-sm">',
      '        <div class="row-between" style="flex-wrap:wrap;gap:6px;">',
      '          <span style="font-size:12px;font-weight:700;color:var(--ink);">逐 Token / 片段诊断流（点击高亮芯片查看拦截机制）</span>',
      '          <div class="row" style="font-size:11px;gap:6px;">',
      '            <span class="badge-fail">红：采样前拦截</span>',
      '            <span class="badge-pass">绿：UTF-8 安全放行</span>',
      '            <span class="badge-warn">琥珀：合法转义</span>',
      '          </div>',
      '        </div>',
      '        <div id="s4-stream-box" class="s4-stream-box"></div>',
      '        <div id="s4-diag-list" class="s4-diag-list"></div>',
      '      </div>',
      '    </div>',

      '    <div class="s4-footer-grid">',
      '      <div class="callout callout-warn">',
      '        <strong>边界提醒：XGrammar 只保语法，不保语义。</strong>它能保证输出的 JSON 100% 通过 <span class="code-inline">JSON.parse</span>，但字段名是否与 Prompt 对齐、源码中的 <span class="code-inline">\\n</span> 是否需要再双转义，仍需模型能力与上层校验兜底；长思考场景建议配合 <span class="code-inline">&lt;think&gt;</span> + <strong>Structural Tag</strong>，并在 Schema 中显式写明 <span class="code-inline">required</span> 与 <span class="code-inline">additionalProperties: false</span>。',
      '      </div>',
      '      <details class="details-box">',
      '        <summary>论文 arXiv v1 笔误勘误小贴士（点击展开）</summary>',
      '        <p>' + escapeHtml(mainBench.errataNoteZh) + '</p>',
      '      </details>',
      '    </div>',
      '  </div>',
      '</div>'
    ].join('\n');

    /* --- 4.1 CPU-GPU Timeline Renderer --- */
    function renderTimeline() {
      var g = GRAMMARS[state.grammarId] || GRAMMARS.json;
      var gpuMs = state.gpuMs;
      var batch = state.batchSize;
      var jf = state.jumpForward;

      // Update control labels
      document.getElementById('s4-gpu-val').textContent = gpuMs.toFixed(1) + ' ms';
      document.getElementById('s4-batch-val').textContent = batch + ' reqs';
      var gBtns = root.querySelectorAll('[data-grammar]');
      for (var i = 0; i < gBtns.length; i++) {
        gBtns[i].classList.toggle('is-active', gBtns[i].getAttribute('data-grammar') === state.grammarId);
      }

      // Compute realistic CPU overlap metrics
      // Each request in batch has independent grammar state; 8 CPU worker threads run in parallel
      var cpuWaves = Math.ceil(batch / 8);
      var cpuMaskUs = g.us * cpuWaves;
      var h2dUs = Math.round(24 + batch * 1.5); // async pinned H2D bitmask transfer
      var cpuTotalUs = cpuMaskUs + h2dUs;
      var cpuTotalMs = cpuTotalUs / 1000;
      var applyMaskMs = 0.12; // GPU fused bitmask apply + sample
      var cpuStallMs = Math.max(0, cpuTotalMs - gpuMs);
      var hiddenPct = Math.min(100, (cpuTotalMs / gpuMs) * 100);
      var headroomMs = Math.max(0, gpuMs - cpuTotalMs);
      var rawTpotMs = gpuMs + applyMaskMs + cpuStallMs;
      var effectiveTpotMs = jf ? rawTpotMs * (1 - 0.206) : rawTpotMs;

      var pill = document.getElementById('s4-overlap-pill');
      if (cpuStallMs <= 0) {
        pill.className = 'badge-pass mono';
        pill.textContent = '✓ 完全隐藏 · 仅占 GPU Forward ' + hiddenPct.toFixed(1) + '%（0 ms 阻塞）';
      } else {
        pill.className = 'badge-warn mono';
        pill.textContent = '⚠ CPU 露出 ' + cpuStallMs.toFixed(2) + ' ms';
      }

      // Build dual-lane SVG (viewBox 0 0 920 176)
      var svg = document.getElementById('s4-timeline-svg');
      var plotX = 114;
      var plotW = 786;

      // Layout proportions for Step t and Step t+1 (plus Jump-forward segment if enabled)
      var jfVisualW = jf ? 168 : 0;
      var stepGap = 14;
      var availForTwoSteps = plotW - jfVisualW - stepGap;
      var stepW = availForTwoSteps / 2;
      var sampleW = Math.max(46, Math.min(64, stepW * 0.15));
      var fwdW = stepW - sampleW;

      // CPU Mask visual width (proportional to hiddenPct, clamped so async H2D label never overlaps)
      var cpuMaskVisualW = Math.max(84, Math.min(fwdW - 96, (hiddenPct / 100) * fwdW + 72));

      var s1X = plotX;
      var s1SampleX = s1X + fwdW;
      var jfX = s1SampleX + sampleW + 7;
      var s2X = jf ? (jfX + jfVisualW + 7) : (s1SampleX + sampleW + stepGap);
      var s2SampleX = s2X + fwdW;

      var defs = [
        '<defs>',
        '  <linearGradient id="s4-grad-gpu" x1="0" y1="0" x2="1" y2="0">',
        '    <stop offset="0%" stop-color="#2563eb"/>',
        '    <stop offset="100%" stop-color="#3b82f6"/>',
        '  </linearGradient>',
        '  <linearGradient id="s4-grad-cpu" x1="0" y1="0" x2="1" y2="0">',
        '    <stop offset="0%" stop-color="#d97706"/>',
        '    <stop offset="100%" stop-color="#f59e0b"/>',
        '  </linearGradient>',
        '  <marker id="s4-arr-h2d" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#0f9d68"/>',
        '  </marker>',
        '</defs>'
      ].join('');

      var bgGrid = [
        '<rect x="108" y="24" width="800" height="58" rx="8" fill="#ffffff" stroke="#e3e5ea" stroke-width="1"/>',
        '<rect x="108" y="92" width="800" height="58" rx="8" fill="#ffffff" stroke="#e3e5ea" stroke-width="1"/>',
        '<text x="14" y="49" font-size="12" font-weight="750" fill="#14181f">GPU 泳道</text>',
        '<text x="14" y="65" font-size="10" fill="#5a6475">Forward + 采样</text>',
        '<text x="14" y="117" font-size="12" font-weight="750" fill="#14181f">CPU 泳道</text>',
        '<text x="14" y="133" font-size="10" fill="#5a6475">Mask + H2D 拷贝</text>',
        '<text x="' + plotX + '" y="16" font-family="var(--font-mono)" font-size="10" fill="#5a6475">t = 0.0 ms</text>',
        '<text x="' + (s1SampleX + sampleW) + '" y="16" text-anchor="middle" font-family="var(--font-mono)" font-size="10" fill="#5a6475">t = ' + rawTpotMs.toFixed(1) + ' ms</text>',
        '<text x="' + (s2SampleX + sampleW) + '" y="16" text-anchor="end" font-family="var(--font-mono)" font-size="10" fill="#5a6475">t = ' + (rawTpotMs * 2).toFixed(1) + ' ms' + (jf ? '（含 Jump-forward 跳过）' : '') + '</text>'
      ].join('');

      function drawStepBlocks(startX, stepTag) {
        var smpX = startX + fwdW;
        var cpuEndX = startX + cpuMaskVisualW;
        var syncX = smpX + 6;
        return [
          // GPU Forward
          '<rect x="' + startX + '" y="34" width="' + (fwdW - 2) + '" height="38" rx="6" fill="url(#s4-grad-gpu)"/>',
          '<text x="' + (startX + (fwdW - 2) / 2) + '" y="51" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">' + stepTag + ' · Transformer Forward (' + gpuMs.toFixed(1) + ' ms)</text>',
          '<text x="' + (startX + (fwdW - 2) / 2) + '" y="65" text-anchor="middle" font-size="9.5" fill="#dbeafe">Batch=' + batch + ' 矩阵计算与注意力层</text>',

          // GPU Apply Mask & Sample
          '<rect x="' + smpX + '" y="34" width="' + sampleW + '" height="38" rx="6" fill="#ecfdf5" stroke="#0f9d68" stroke-width="1.6"/>',
          '<text x="' + (smpX + sampleW / 2) + '" y="51" text-anchor="middle" font-size="10.5" font-weight="750" fill="#0f9d68">Mask</text>',
          '<text x="' + (smpX + sampleW / 2) + '" y="64" text-anchor="middle" font-size="9.5" font-weight="600" fill="#0f9d68">采样</text>',

          // CPU Mask bar
          '<rect x="' + startX + '" y="102" width="' + cpuMaskVisualW + '" height="38" rx="6" fill="url(#s4-grad-cpu)"/>',
          '<text x="' + (startX + cpuMaskVisualW / 2) + '" y="119" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" font-weight="750" fill="#ffffff">Mask ' + cpuMaskUs + ' μs</text>',
          '<text x="' + (startX + cpuMaskVisualW / 2) + '" y="132" text-anchor="middle" font-size="9" fill="#fef3c7">' + g.label + '</text>',

          // Async H2D copy arrow up to GPU Sample
          '<path d="M ' + cpuEndX + ' 121 L ' + syncX + ' 121 L ' + syncX + ' 76" fill="none" stroke="#0f9d68" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#s4-arr-h2d)"/>',
          '<text x="' + ((cpuEndX + syncX) / 2) + '" y="114" text-anchor="middle" font-family="var(--font-mono)" font-size="9.5" font-weight="700" fill="#0f9d68">async H2D ' + h2dUs + ' μs</text>',
          '<text x="' + ((cpuEndX + syncX) / 2) + '" y="135" text-anchor="middle" font-size="9.5" fill="#5a6475">余量 ' + headroomMs.toFixed(2) + ' ms</text>'
        ].join('');
      }

      var jfSvg = '';
      if (jf) {
        jfSvg = [
          '<rect x="' + jfX + '" y="34" width="' + jfVisualW + '" height="38" rx="6" fill="#ecfdf5" stroke="#0f9d68" stroke-width="1.6" stroke-dasharray="5 3"/>',
          '<text x="' + (jfX + jfVisualW / 2) + '" y="50" text-anchor="middle" font-size="10.5" font-weight="750" fill="#0f9d68">⚡ Jump-forward 跳过</text>',
          '<text x="' + (jfX + jfVisualW / 2) + '" y="64" text-anchor="middle" font-family="var(--font-mono)" font-size="9.5" fill="#047857">{"tool":"edit_file",…</text>',
          '<rect x="' + jfX + '" y="102" width="' + jfVisualW + '" height="38" rx="6" fill="#f0fdf4" stroke="#a7f3d0" stroke-width="1.2"/>',
          '<text x="' + (jfX + jfVisualW / 2) + '" y="120" text-anchor="middle" font-size="10" font-weight="700" fill="#0f9d68">PDA 唯一确定路径</text>',
          '<text x="' + (jfX + jfVisualW / 2) + '" y="133" text-anchor="middle" font-size="9.5" fill="#5a6475">直接填入，省去 GPU 前向</text>'
        ].join('');
      }

      var bottomAxis = [
        '<text x="114" y="167" font-size="10.5" font-weight="600" fill="#5a6475">',
        '  注：为清晰可读，微秒级 CPU 块做了视觉最小宽度放大；真实时间占比仅 ' + hiddenPct.toFixed(2) + '%（' + cpuTotalUs + ' μs vs ' + (gpuMs * 1000).toFixed(0) + ' μs GPU Forward）。',
        '</text>'
      ].join('');

      svg.innerHTML = defs + bgGrid + drawStepBlocks(s1X, 'Step t') + jfSvg + drawStepBlocks(s2X, 'Step t+1') + bottomAxis;

      // Readout bar
      var readout = document.getElementById('s4-overlap-readout');
      readout.innerHTML = [
        '<div class="row" style="flex-wrap:wrap;gap:12px;">',
        '  <span><strong>CPU 总耗时：</strong><span class="mono" style="color:var(--amber);font-weight:750;">' + cpuMaskUs + ' μs</span> (Mask, ' + cpuWaves + ' 波并行) + <span class="mono" style="color:var(--green);font-weight:750;">' + h2dUs + ' μs</span> (Async H2D) = <strong class="mono">' + cpuTotalUs + ' μs (' + cpuTotalMs.toFixed(3) + ' ms)</strong></span>',
        '</div>',
        '<div class="row" style="flex-wrap:wrap;gap:10px;">',
        '  <span class="pill ' + (jf ? 'pill-green' : 'pill-accent') + ' mono">估算有效 TPOT: ' + effectiveTpotMs.toFixed(2) + ' ms' + (jf ? ' (Jump-forward -20.6%)' : ' (vs 裸 GPU ' + gpuMs.toFixed(1) + ' ms)') + '</span>',
        '</div>'
      ].join('');
    }

    /* --- 4.2 Coding Agent JSON Sandbox Renderer --- */
    function renderPresets() {
      var row = document.getElementById('s4-preset-row');
      var html = '';
      for (var i = 0; i < presets.length; i++) {
        var p = presets[i];
        var isAct = p.id === state.activePresetId;
        html += '<button type="button" class="btn btn-sm ' + (isAct ? 'btn-active' : '') + '" data-agent-preset="' + escapeHtml(p.id) + '">' + escapeHtml(p.labelZh) + '</button>';
      }
      row.innerHTML = html;
    }

    function renderSandbox() {
      var res = engine.analyzeCodingAgentJson(state.code);
      var badgesEl = document.getElementById('s4-sandbox-badges');
      var byteStatEl = document.getElementById('s4-byte-stat');
      var jsonCodeEl = document.getElementById('s4-json-code');
      var streamEl = document.getElementById('s4-stream-box');
      var diagEl = document.getElementById('s4-diag-list');

      badgesEl.innerHTML = [
        '<span class="badge-fail mono">拦截 ' + res.stats.blockedCount + ' 处危险 Token</span>',
        '<span class="badge-pass mono">安全追踪 ' + res.stats.utf8CharCount + ' 个 UTF-8 多字节字符</span>'
      ].join('');

      byteStatEl.textContent = res.stats.totalChars + ' 字符 · ' + res.stats.totalBytes + ' UTF-8 字节';
      jsonCodeEl.textContent = res.jsonWrappedExample;

      // Render interactive inline token stream
      if (res.segments.length === 0) {
        streamEl.innerHTML = '<span style="color:var(--muted);">请在左侧输入或选择 Python 代码片段…</span>';
      } else {
        var chipsHtml = '';
        for (var i = 0; i < res.segments.length; i++) {
          var seg = res.segments[i];
          var isSel = state.selectedSegIndex === seg.index;
          var cls = 's4-chip ';
          var label = '';
          if (seg.severity === 'blocked') {
            cls += 's4-chip-blocked';
            label = '✕ ' + seg.displayRaw + ' → ' + seg.forcedSafeToken;
          } else if (seg.severity === 'utf8_safe') {
            cls += 's4-chip-utf8';
            label = seg.displayRaw;
          } else if (seg.severity === 'valid_escape') {
            cls += 's4-chip-valid-esc';
            label = '⚠ ' + seg.displayRaw;
          } else {
            cls += 's4-chip-ascii';
            label = seg.displayRaw;
          }
          if (isSel) cls += ' is-selected';
          chipsHtml += '<button type="button" class="' + cls + '" data-seg-idx="' + seg.index + '" title="' + escapeHtml(seg.titleZh) + '">' + escapeHtml(label) + '</button>';
        }
        streamEl.innerHTML = chipsHtml;
      }

      // Render diagnostics list (all blocked issues + valid escapes + UTF-8 summary)
      var diagItems = [];
      for (var j = 0; j < res.segments.length; j++) {
        var s = res.segments[j];
        if (s.severity === 'blocked' || s.severity === 'valid_escape') {
          diagItems.push(s);
        }
      }

      var diagHtml = '';
      if (diagItems.length === 0 && res.utf8Chars.length === 0) {
        diagHtml = '<div class="s4-diag-item" style="color:var(--muted);">当前输入均为普通安全 ASCII 字符，经离线 Accept-heavy 模板直接放行。</div>';
      } else {
        for (var d = 0; d < diagItems.length; d++) {
          var item = diagItems[d];
          var isBlock = item.severity === 'blocked';
          var selCls = state.selectedSegIndex === item.index ? ' is-selected' : '';
          diagHtml += [
            '<div class="s4-diag-item ' + (isBlock ? 'is-blocked' : 'is-valid-esc') + selCls + '" data-seg-idx="' + item.index + '">',
            '  <div class="s4-diag-top">',
            '    <div class="row" style="flex-wrap:wrap;gap:6px;">',
            isBlock
              ? '<span class="badge-fail mono">采样前拦截: ' + escapeHtml(item.blockedTokenExample || item.displayRaw) + '</span>' +
                '<span class="mono" style="color:var(--muted);">→</span>' +
                '<span class="badge-pass mono">强制放行: ' + escapeHtml(item.forcedSafeToken) + '</span>'
              : '<span class="badge-warn mono">语法放行: ' + escapeHtml(item.displayRaw) + '</span>' +
                '<span class="badge-neutral">注意业务语义</span>',
            '    </div>',
            '    <span class="mono" style="font-size:10.5px;color:var(--muted);">' + escapeHtml(item.stageZh) + '</span>',
            '  </div>',
            '  <div class="s4-diag-desc">' + escapeHtml(item.detailZh) + '</div>',
            '</div>'
          ].join('');
        }

        if (res.utf8Chars.length > 0) {
          var sampleChars = res.utf8Chars.slice(0, 4);
          var sampleDesc = sampleChars.map(function (u) {
            return '“' + u.raw + '” (' + u.hexChain + ')';
          }).join('、');
          var extra = res.utf8Chars.length > 4 ? ' 等共 ' + res.utf8Chars.length + ' 个汉字/符号' : '';
          var utfSel = false;
          for (var u = 0; u < res.utf8Chars.length; u++) {
            if (res.utf8Chars[u].index === state.selectedSegIndex) utfSel = true;
          }
          diagHtml += [
            '<div class="s4-diag-item is-utf8' + (utfSel ? ' is-selected' : '') + '" data-seg-idx="' + res.utf8Chars[0].index + '">',
            '  <div class="s4-diag-top">',
            '    <div class="row" style="flex-wrap:wrap;gap:6px;">',
            '      <span class="badge-pass">UTF-8 字节链安全放行 × ' + res.utf8Chars.length + '</span>',
            '      <span class="mono" style="font-size:11px;color:var(--green);">[0xE0–0xEF] → [0x80–0xBF] → [0x80–0xBF]</span>',
            '    </div>',
            '    <span class="mono" style="font-size:10.5px;color:var(--muted);">字节级状态机精准追踪</span>',
            '  </div>',
            '  <div class="s4-diag-desc">已追踪 ' + escapeHtml(sampleDesc + extra) + '。即便 BPE 将 3 字节中文拦腰截断，PDA 也停在合法中间字节态，不会误杀。</div>',
            '</div>'
          ].join('');
        }
      }
      diagEl.innerHTML = diagHtml;
    }

    // Bind Screen 4 controls
    var gpuSlider = document.getElementById('s4-gpu-slider');
    var batchSlider = document.getElementById('s4-batch-slider');
    var jfToggle = document.getElementById('s4-jf-toggle');
    var editor = document.getElementById('s4-code-editor');

    editor.value = state.code;

    gpuSlider.addEventListener('input', function () {
      state.gpuMs = parseFloat(this.value);
      renderTimeline();
    });

    batchSlider.addEventListener('input', function () {
      state.batchSize = parseInt(this.value, 10);
      renderTimeline();
    });

    jfToggle.addEventListener('change', function () {
      state.jumpForward = !!this.checked;
      renderTimeline();
    });

    editor.addEventListener('input', function () {
      state.code = this.value;
      state.activePresetId = null;
      state.selectedSegIndex = null;
      renderPresets();
      renderSandbox();
    });

    root.addEventListener('click', function (e) {
      var gBtn = e.target.closest('[data-grammar]');
      if (gBtn) {
        state.grammarId = gBtn.getAttribute('data-grammar');
        renderTimeline();
        return;
      }

      var pBtn = e.target.closest('[data-agent-preset]');
      if (pBtn) {
        var pid = pBtn.getAttribute('data-agent-preset');
        for (var i = 0; i < presets.length; i++) {
          if (presets[i].id === pid) {
            state.activePresetId = pid;
            state.code = presets[i].code;
            state.selectedSegIndex = null;
            editor.value = state.code;
            renderPresets();
            renderSandbox();
            break;
          }
        }
        return;
      }

      var segBtn = e.target.closest('[data-seg-idx]');
      if (segBtn) {
        var sIdx = parseInt(segBtn.getAttribute('data-seg-idx'), 10);
        state.selectedSegIndex = state.selectedSegIndex === sIdx ? null : sIdx;
        renderSandbox();
      }
    });

    renderTimeline();
    renderPresets();
    renderSandbox();
  }

  /* ========================================================================
     Bootstrap on DOMContentLoaded
     ======================================================================== */

  function init() {
    var engine = window.XGrammarEngine;
    if (!engine) return;

    injectScopedStyles();
    mountScreen3(engine);
    mountScreen4(engine);

    window.addEventListener('xgrammar:screenchange', function (e) {
      if (e && e.detail && e.detail.screen !== 3) {
        stopTrieAutoPlay();
      }
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
