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

  function formatPct(p) {
    var val = Number(p);
    if (!isFinite(val) || val <= 0) return '0.0%';
    var pct = val * 100;
    if (pct > 0 && pct < 0.05) return '<0.1%';
    return pct.toFixed(1) + '%';
  }

  function formatLogit(v) {
    if (v === -Infinity || v === '-Infinity' || v === null || v === undefined) {
      return '−∞';
    }
    var n = Number(v);
    if (!isFinite(n)) return '−∞';
    return (n >= 0 ? '+' : '') + n.toFixed(2);
  }

  function formatTokenDisplay(raw) {
    if (raw === '') return '(空串)';
    return String(raw)
      .replace(/\r/g, '\\r')
      .replace(/\n/g, '\\n')
      .replace(/\t/g, '\\t');
  }

  /* ========================================================================
     Presentation Shell & Navigation Controller (window.XGrammarApp)
     ======================================================================== */

  var activeScreen = 1;
  var stopAutoPlayHook = null;

  function goToScreen(n) {
    var target = parseInt(n, 10);
    if (isNaN(target) || target < 1 || target > 4) return activeScreen;
    var prev = activeScreen;
    activeScreen = target;

    if (prev === 2 && target !== 2 && typeof stopAutoPlayHook === 'function') {
      stopAutoPlayHook();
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
      new CustomEvent('xgrammar:screenchange', {
        detail: { screen: target, prev: prev }
      })
    );

    return activeScreen;
  }

  function currentScreen() {
    return activeScreen;
  }

  window.XGrammarApp = {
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

    // Respect initial URL hash if present (#screen-2 or #2)
    var hash = window.location.hash || '';
    var m = hash.match(/^#(?:screen-)?([1-4])$/);
    if (m) {
      goToScreen(parseInt(m[1], 10));
    }
  }

  /* ========================================================================
     Screen 1: Per-token Bitmask Interceptor & BPE Boundary Mismatch
     ======================================================================== */

  function mountScreen1(engine) {
    var root = document.getElementById('screen-1');
    if (!root) return;

    var state = {
      maskEnabled: true,
      temperature: 0.8,
      selectedIdx: 0,
      bpeTab: 'one_to_many'
    };

    root.innerHTML =
      '<div class="screen-head">' +
        '<div class="screen-head-main">' +
          '<div class="screen-kicker">CHAPTER 01 · CONSTRAINED DECODING &amp; BYTE-LEVEL MOTIVATION</div>' +
          '<h1 class="screen-title">采样前 Per-token Bitmask 拦截，以及为什么必须是「字节级 PDA」</h1>' +
          '<p class="screen-subtitle">纯推理阶段生效，不改权重、无需生成失败后重试：卡在 GPU Logits 与 Softmax 之间拉黑非法 token，并以单字节为最小步进单位解决 BPE 边界错位。</p>' +
        '</div>' +
        '<div class="screen-head-right">' +
          '<span class="pill pill-accent">事前拦截 · 一步到位</span>' +
          '<span class="pill">MLSys 2025</span>' +
        '</div>' +
      '</div>' +
      '<div class="grid-2">' +
        // Left Card: Per-token Bitmask
        '<div class="card stack">' +
          '<div class="card-header" style="margin-bottom:0">' +
            '<div>' +
              '<h2 class="card-title">采样前 Per-token Bitmask 拦截器</h2>' +
              '<p class="card-subtitle">非法候选 logit 强制置为 −∞，Softmax 后概率严格归零，合法候选自动重归一化</p>' +
            '</div>' +
            '<span id="s1-mode-badge" class="badge-pass">Bitmask 已开启</span>' +
          '</div>' +

          '<div class="prefix-bar">' +
            '<div>' +
              '<span style="font-size:11.5px;color:var(--muted);margin-right:6px;">已生成前缀</span>' +
              '<span class="prefix-code">{"temp": 72, "unit":<span class="prefix-cursor"></span></span>' +
            '</div>' +
            '<span class="pill pill-accent mono">unit ∈ {"C", "F"}</span>' +
          '</div>' +

          '<div class="s1-controls">' +
            '<label class="toggle-switch">' +
              '<input type="checkbox" id="s1-mask-toggle" checked>' +
              '<span class="toggle-track"></span>' +
              '<span>开启 XGrammar Bitmask</span>' +
            '</label>' +
            '<div class="slider-row" style="flex:1;min-width:190px;max-width:280px;">' +
              '<label for="s1-temp-slider" class="slider-label">Temperature</label>' +
              '<input type="range" id="s1-temp-slider" min="0.2" max="1.5" step="0.1" value="0.8">' +
              '<span id="s1-temp-val" class="slider-val">0.8</span>' +
            '</div>' +
          '</div>' +

          '<div class="pipeline-strip" id="s1-pipeline"></div>' +

          '<div class="logit-table">' +
            '<div class="logit-head">' +
              '<span>候选 Token</span>' +
              '<span>Mask</span>' +
              '<span style="text-align:right">Raw</span>' +
              '<span style="text-align:right">Masked</span>' +
              '<span>Softmax 概率分布</span>' +
              '<span style="text-align:right">概率</span>' +
            '</div>' +
            '<div id="s1-logit-rows" class="stack-sm" style="gap:4px;"></div>' +
          '</div>' +

          '<div id="s1-token-detail" class="token-detail-box"></div>' +

          '<div class="stat-row" id="s1-stats"></div>' +
        '</div>' +

        // Right Card: BPE Mismatch & FSM vs PDA
        '<div class="card stack">' +
          '<div class="card-header" style="margin-bottom:0">' +
            '<div>' +
              '<h2 class="card-title">为什么必须下沉到「字节级」？BPE 边界错位</h2>' +
              '<p class="card-subtitle">BPE 按统计频率切词，token 边界与语法终结符边界天然错位</p>' +
            '</div>' +
            '<div class="segmented" role="tablist" aria-label="BPE 错位类型">' +
              '<button type="button" class="seg-btn is-active" data-bpe="one_to_many">一对多 "F"}</button>' +
              '<button type="button" class="seg-btn" data-bpe="many_to_one">多对一 UTF-8 中</button>' +
            '</div>' +
          '</div>' +

          '<div id="s1-bpe-stage" class="bpe-stage"></div>' +

          '<div class="divider" style="margin:2px 0"></div>' +

          '<div>' +
            '<div class="row-between" style="margin-bottom:4px;">' +
              '<h3 class="card-title" style="font-size:13.5px;">为什么不能只用正则（FSM），而需要 PDA？</h3>' +
              '<span class="pill">嵌套结构表达能力</span>' +
            '</div>' +
            '<div class="fsm-pda-grid">' +
              '<div class="compare-mini is-fsm">' +
                '<h4>FSM 有限状态机 <span class="badge-fail">无深度记忆</span></h4>' +
                '<p>仅靠有限状态无法记录任意层级的括号/结构嵌套深度——对象套数组再套对象时状态爆炸或直接失配。</p>' +
                '<div class="nest-demo">{"a": [{"b": {"c": [1]}}]}<br><span style="color:var(--red)">✕ 无法跟踪任意深度配对</span></div>' +
              '</div>' +
              '<div class="compare-mini is-pda">' +
                '<h4>PDA 下推自动机 <span class="badge-pass">状态机 + 调用栈</span></h4>' +
                '<p>进入子规则时将返回位置压栈，走完子规则弹栈回到上层，完整覆盖上下文无关文法（CFG）。</p>' +
                '<div class="nest-demo">push(root→\'}\') → unit → pop() → \'}\'<br><span style="color:var(--green)">✓ 任意层级精准入栈/弹栈</span></div>' +
              '</div>' +
            '</div>' +
          '</div>' +

          '<div class="callout callout-info">' +
            '<strong>XGrammar 的解法：</strong>离线编译期（Compile once）直接把文法编译为<strong>单字节/字节范围边</strong>的 PDA；校验候选 token 时先解码为原始 UTF-8 字节流再逐字节推进，同时兼容跨界粘连与半截前缀。' +
          '</div>' +
        '</div>' +
      '</div>';

    var maskToggle = document.getElementById('s1-mask-toggle');
    var tempSlider = document.getElementById('s1-temp-slider');
    var tempVal = document.getElementById('s1-temp-val');
    var modeBadge = document.getElementById('s1-mode-badge');
    var pipelineEl = document.getElementById('s1-pipeline');
    var rowsEl = document.getElementById('s1-logit-rows');
    var detailEl = document.getElementById('s1-token-detail');
    var statsEl = document.getElementById('s1-stats');
    var bpeStageEl = document.getElementById('s1-bpe-stage');

    function getNormalizedLogitResults() {
      var rawCandidates = engine.DEFAULT_LOGIT_CANDIDATES || [];
      var computed = engine.computeSoftmaxMask(rawCandidates, {
        maskEnabled: state.maskEnabled,
        temperature: state.temperature
      });

      var list = Array.isArray(computed)
        ? computed
        : (computed && (computed.items || computed.candidates || computed.results)) || [];

      return list.map(function (item, idx) {
        var base = rawCandidates[idx] || {};
        var tokenText = item.token != null ? item.token : (base.token != null ? base.token : '');
        var legal = Boolean(
          item.legal != null ? item.legal : (item.allowed != null ? item.allowed : base.legal)
        );
        var rawLogit = item.rawLogit != null
          ? item.rawLogit
          : (item.logit != null ? item.logit : (base.logit != null ? base.logit : 0));
        var maskedLogit = item.maskedLogit != null
          ? item.maskedLogit
          : (state.maskEnabled && !legal ? -Infinity : rawLogit);
        var prob = item.prob != null
          ? item.prob
          : (item.probability != null ? item.probability : 0);
        var reason = item.reasonZh || item.reason || base.reasonZh || base.reason ||
          (legal ? '符合 unit 规则或合法跨界闭合，放行。' : '破坏当前位置 JSON / unit 语法，采样前拦截。');

        return {
          token: tokenText,
          display: item.display || base.display || formatTokenDisplay(tokenText),
          bytes: item.bytes || base.bytes || (engine.toUtf8Bytes ? engine.toUtf8Bytes(tokenText) : []),
          legal: legal,
          rawLogit: rawLogit,
          maskedLogit: maskedLogit,
          rawProb: item.rawProb != null ? item.rawProb : prob,
          prob: prob,
          tagZh: item.tagZh || base.tagZh || '',
          reasonZh: reason
        };
      });
    }

    function renderLogits() {
      var rows = getNormalizedLogitResults();
      if (state.selectedIdx >= rows.length) state.selectedIdx = 0;

      tempVal.textContent = state.temperature.toFixed(1);
      if (state.maskEnabled) {
        modeBadge.className = 'badge-pass';
        modeBadge.textContent = 'Bitmask 已开启 · 0% 非法';
      } else {
        modeBadge.className = 'badge-fail';
        modeBadge.textContent = 'Bitmask 已关闭 · 裸采样';
      }

      pipelineEl.innerHTML =
        '<span class="pipe-node">GPU Logits</span>' +
        '<span>→</span>' +
        '<span class="pipe-node ' + (state.maskEnabled ? 'is-active' : 'is-bypassed') + '">Bitmask (0 → −∞)</span>' +
        '<span>→</span>' +
        '<span class="pipe-node">Softmax (T=' + state.temperature.toFixed(1) + ')</span>' +
        '<span>→</span>' +
        '<span class="pipe-node">采样 &amp; 推进 PDA</span>';

      var maxProb = 0;
      var legalProbSum = 0;
      var illegalProbSum = 0;
      var blockedCount = 0;
      for (var i = 0; i < rows.length; i++) {
        if (rows[i].prob > maxProb) maxProb = rows[i].prob;
        if (rows[i].legal) {
          legalProbSum += rows[i].prob;
        } else {
          illegalProbSum += rows[i].prob;
          if (state.maskEnabled) blockedCount++;
        }
      }
      var scaleMax = Math.max(maxProb, 0.35);

      var html = '';
      for (var k = 0; k < rows.length; k++) {
        var r = rows[k];
        var isMaskedOut = state.maskEnabled && !r.legal;
        var isSel = k === state.selectedIdx;
        var rowCls = 'logit-row' + (isMaskedOut ? ' is-masked' : '') + (isSel ? ' is-selected' : '');

        var maskCell = state.maskEnabled
          ? '<span class="bit-tag ' + (r.legal ? 'bit-1' : 'bit-0') + '">' + (r.legal ? '1' : '0') + '</span>'
          : '<span class="bit-tag bit-off">—</span>';

        var maskedCell = isMaskedOut
          ? '<span style="text-align:right;display:block;"><span class="neg-inf-pill">−∞</span></span>'
          : '<span class="logit-num">' + formatLogit(r.maskedLogit) + '</span>';

        var barWidth = Math.max(0, Math.min(100, (r.prob / scaleMax) * 100));
        var barCls = r.legal
          ? 'is-legal'
          : (state.maskEnabled ? 'is-illegal-masked' : 'is-illegal-unmasked');

        html +=
          '<div class="' + rowCls + '" data-idx="' + k + '" role="button" tabindex="0">' +
            '<span class="tok-chip" title="' + escapeHtml(r.display) + '">' + escapeHtml(r.display) + '</span>' +
            '<span>' + maskCell + '</span>' +
            '<span class="logit-num">' + formatLogit(r.rawLogit) + '</span>' +
            maskedCell +
            '<div class="prob-bar-wrap">' +
              '<div class="prob-bar-fill ' + barCls + '" style="width:' + barWidth.toFixed(1) + '%"></div>' +
            '</div>' +
            '<span class="prob-pct" style="color:' + (isMaskedOut ? 'var(--red)' : (r.legal ? 'var(--ink)' : 'var(--red)')) + '">' +
              formatPct(r.prob) +
            '</span>' +
          '</div>';
      }
      rowsEl.innerHTML = html;

      var rowEls = rowsEl.querySelectorAll('.logit-row');
      for (var m = 0; m < rowEls.length; m++) {
        rowEls[m].addEventListener('click', function () {
          state.selectedIdx = parseInt(this.getAttribute('data-idx'), 10);
          renderLogits();
        });
        rowEls[m].addEventListener('mouseenter', function () {
          var idx = parseInt(this.getAttribute('data-idx'), 10);
          if (idx !== state.selectedIdx) {
            state.selectedIdx = idx;
            updateSelectedTokenDetail(rows);
            for (var x = 0; x < rowEls.length; x++) {
              rowEls[x].classList.toggle('is-selected', x === state.selectedIdx);
            }
          }
        });
      }

      updateSelectedTokenDetail(rows);

      statsEl.innerHTML =
        '<div class="stat-box">' +
          '<div class="stat-label">合法候选总概率</div>' +
          '<div class="stat-value" style="color:var(--green)">' + formatPct(legalProbSum) + '</div>' +
          '<div class="stat-note">合法分布按原比例重归一化</div>' +
        '</div>' +
        '<div class="stat-box">' +
          '<div class="stat-label">非法语法采样风险</div>' +
          '<div class="stat-value" style="color:' + (illegalProbSum > 0.0001 ? 'var(--red)' : 'var(--green)') + '">' + formatPct(illegalProbSum) + '</div>' +
          '<div class="stat-note">' + (state.maskEnabled ? 'e^(−∞) = 0，彻底清零' : '未掩码，可能直接生成坏 JSON') + '</div>' +
        '</div>' +
        '<div class="stat-box">' +
          '<div class="stat-label">被 −∞ 拦截候选</div>' +
          '<div class="stat-value">' + blockedCount + ' <span style="font-size:12px;color:var(--muted);font-weight:600">/ ' + rows.length + '</span></div>' +
          '<div class="stat-note">采样前 O(1) 位图屏蔽</div>' +
        '</div>';
    }

    function updateSelectedTokenDetail(rows) {
      var r = rows[state.selectedIdx];
      if (!r) return;
      var bytes = r.bytes && r.bytes.length ? r.bytes : (engine.toUtf8Bytes ? engine.toUtf8Bytes(r.token) : []);
      var hexStr = bytes.map(function (b) { return b.hex; }).join(' ');
      var badgeHtml = r.legal
        ? '<span class="badge-pass">' + escapeHtml(r.tagZh || '合法放行') + ' (bit = 1)</span>'
        : (state.maskEnabled
            ? '<span class="badge-fail">' + escapeHtml(r.tagZh || '已置 −∞ 拦截') + ' (bit = 0)</span>'
            : '<span class="badge-warn">' + escapeHtml(r.tagZh || '非法但未拦截') + '</span>');

      detailEl.innerHTML =
        '<div class="row-between" style="margin-bottom:4px;">' +
          '<div class="row">' +
            '<strong>候选解析：</strong>' +
            '<span class="code-inline">' + escapeHtml(r.display) + '</span>' +
            (hexStr ? '<span class="mono" style="font-size:11.5px;color:var(--muted);">[' + escapeHtml(hexStr) + ']</span>' : '') +
          '</div>' +
          badgeHtml +
        '</div>' +
        '<div>' + escapeHtml(r.reasonZh) + ' ' +
          '<span class="mono" style="color:var(--muted);font-size:11.5px;">(Raw ' + formatLogit(r.rawLogit) + ' → Masked ' + formatLogit(r.maskedLogit) + ' → P=' + formatPct(r.prob) + ')</span>' +
        '</div>';
    }

    function renderBpeStage() {
      var examples = engine.BPE_MISMATCH_EXAMPLES || {};
      var isOneToMany = state.bpeTab === 'one_to_many';

      if (isOneToMany) {
        var exA = examples.oneToMany || examples.one_to_many || (Array.isArray(examples) ? examples[0] : null) || {};
        var tokStr = exA.token || '"F"}';
        var bytesA = engine.toUtf8Bytes ? engine.toUtf8Bytes(tokStr) : [
          { hex: '0x22', charHint: '"' },
          { hex: '0x46', charHint: 'F' },
          { hex: '0x22', charHint: '"' },
          { hex: '0x7D', charHint: '}' }
        ];

        var byteBoxesA = bytesA.map(function (b, i) {
          var isRoot = i === bytesA.length - 1;
          return (
            '<div class="byte-box ' + (isRoot ? 'is-rule-root' : 'is-rule-unit') + '">' +
              '<div class="byte-hex">' + escapeHtml(b.hex) + '</div>' +
              '<div class="byte-char">' + escapeHtml(b.charHint || '') + '</div>' +
              '<div class="byte-range" style="color:' + (isRoot ? 'var(--green)' : 'var(--accent)') + '">' +
                (isRoot ? 'root 规则' : 'unit 规则') +
              '</div>' +
            '</div>'
          );
        }).join('');

        bpeStageEl.innerHTML =
          '<div class="row-between">' +
            '<div>' +
              '<strong style="font-size:13px;">情况 A · 一对多（跨语法边界粘连）</strong>' +
              '<div style="font-size:12px;color:var(--muted);">单个 BPE token 同时闭合内层字符串 <span class="code-inline">"F"</span> 与外层对象 <span class="code-inline">}</span></div>' +
            '</div>' +
            '<span class="badge-pass">字节级 PDA 放行</span>' +
          '</div>' +
          '<div class="bpe-visual-row">' +
            '<div class="bpe-lane">' +
              '<div class="bpe-lane-label">BPE Token</div>' +
              '<div class="bpe-blocks">' +
                '<div class="bpe-tok-box">' +
                  '<div class="bpe-tok-main">' + escapeHtml(tokStr) + '</div>' +
                  '<div class="bpe-tok-sub">1 个高频合并 token（共 ' + bytesA.length + ' 字节）</div>' +
                '</div>' +
              '</div>' +
            '</div>' +
            '<div class="bpe-lane">' +
              '<div class="bpe-lane-label">原始字节流</div>' +
              '<div class="bpe-blocks">' + byteBoxesA + '</div>' +
            '</div>' +
            '<div class="bpe-lane">' +
              '<div class="bpe-lane-label">文法边界</div>' +
              '<div class="bpe-blocks">' +
                '<div class="grammar-span" style="flex:3;border-color:var(--accent-border);background:var(--accent-soft);color:var(--accent);">' +
                  '<span>子规则 unit：完成 "F"</span><span class="mono">3 bytes</span>' +
                '</div>' +
                '<div class="grammar-span" style="flex:1.4;border-color:var(--green-border);background:var(--green-soft);color:var(--green);">' +
                  '<span>弹栈回 root：}</span><span class="mono">1 byte</span>' +
                '</div>' +
              '</div>' +
            '</div>' +
          '</div>' +
          '<div style="margin-top:9px;font-size:12px;color:var(--ink-secondary);line-height:1.5;">' +
            '若按完整终结符匹配，类似 <span class="code-inline">": </span>、<span class="code-inline">true,</span>、<span class="code-inline">"F"}</span> 会被误杀；字节级 PDA 逐字节推进并在第 3 字节后弹栈，平滑跨过规则边界。' +
            ' <button type="button" class="btn btn-sm" id="s1-jump-s2" style="margin-left:6px;padding:2px 8px;">去第 02 屏单步试走 →</button>' +
          '</div>';

        var jumpBtn = document.getElementById('s1-jump-s2');
        if (jumpBtn) {
          jumpBtn.addEventListener('click', function () {
            goToScreen(2);
          });
        }
      } else {
        bpeStageEl.innerHTML =
          '<div class="row-between">' +
            '<div>' +
              '<strong style="font-size:13px;">情况 B · 多对一（多字节字符被拦腰截断）</strong>' +
              '<div style="font-size:12px;color:var(--muted);">3 字节 UTF-8 汉字 <span class="code-inline">中</span>（<span class="mono">0xE4 0xB8 0xAD</span>）被 BPE 拆成两半 token</div>' +
            '</div>' +
            '<span class="badge-pass">中间态合法放行</span>' +
          '</div>' +
          '<div class="bpe-visual-row">' +
            '<div class="bpe-lane">' +
              '<div class="bpe-lane-label">BPE 拆分</div>' +
              '<div class="bpe-blocks">' +
                '<div class="bpe-tok-box is-split" style="flex:2;">' +
                  '<div class="bpe-tok-main">Token #1: [0xE4, 0xB8]</div>' +
                  '<div class="bpe-tok-sub">前 2 字节（非完整字符）</div>' +
                '</div>' +
                '<div class="bpe-tok-box is-split" style="flex:1;">' +
                  '<div class="bpe-tok-main">Token #2: [0xAD]</div>' +
                  '<div class="bpe-tok-sub">尾 1 字节补齐「中」</div>' +
                '</div>' +
              '</div>' +
            '</div>' +
            '<div class="bpe-lane">' +
              '<div class="bpe-lane-label">UTF-8 链</div>' +
              '<div class="bpe-blocks">' +
                '<div class="byte-box is-utf8-mid">' +
                  '<div class="byte-hex">0xE4</div>' +
                  '<div class="byte-range">[0xE0–0xEF]</div>' +
                  '<div class="byte-char">首字节 ✓</div>' +
                '</div>' +
                '<div class="byte-box is-utf8-mid">' +
                  '<div class="byte-hex">0xB8</div>' +
                  '<div class="byte-range">[0x80–0xBF]</div>' +
                  '<div class="byte-char">合法中间态 ✓</div>' +
                '</div>' +
                '<div class="byte-box is-rule-root">' +
                  '<div class="byte-hex">0xAD</div>' +
                  '<div class="byte-range">[0x80–0xBF]</div>' +
                  '<div class="byte-char">闭合「中」 ✓</div>' +
                '</div>' +
              '</div>' +
            '</div>' +
            '<div class="bpe-lane">' +
              '<div class="bpe-lane-label">状态推进</div>' +
              '<div class="bpe-blocks">' +
                '<div class="grammar-span" style="flex:2;border-color:var(--amber-border);background:var(--amber-soft);color:var(--amber);">' +
                  '<span>Token #1 停在 utf8_3b_2（放行等续接）</span>' +
                '</div>' +
                '<div class="grammar-span" style="flex:1;border-color:var(--green-border);background:var(--green-soft);color:var(--green);">' +
                  '<span>Token #2 回到 string</span>' +
                '</div>' +
              '</div>' +
            '</div>' +
          '</div>' +
          '<div style="margin-top:9px;font-size:12px;color:var(--ink-secondary);line-height:1.5;">' +
            '同理，关键字 <span class="code-inline">false</span> 被拆为 <span class="code-inline">fal</span> + <span class="code-inline">se</span> 时，前半截虽非完整终结符，但在字节级自动机中仍处于合法中间前缀，绝不误杀。' +
          '</div>';
      }
    }

    maskToggle.addEventListener('change', function () {
      state.maskEnabled = this.checked;
      renderLogits();
    });

    tempSlider.addEventListener('input', function () {
      state.temperature = parseFloat(this.value);
      renderLogits();
    });

    var bpeBtns = root.querySelectorAll('[data-bpe]');
    for (var i = 0; i < bpeBtns.length; i++) {
      bpeBtns[i].addEventListener('click', function () {
        state.bpeTab = this.getAttribute('data-bpe');
        for (var j = 0; j < bpeBtns.length; j++) {
          bpeBtns[j].classList.toggle('is-active', bpeBtns[j] === this);
        }
        renderBpeStage();
      });
    }

    renderLogits();
    renderBpeStage();
  }

  /* ========================================================================
     Screen 2: Hero Interactive Byte-level PDA Stage
     ======================================================================== */

  var NODE_POS = {
    root_start:      { x: 96,  y: 136, labelPos: 'top',    label: 'root_start',      sub: '已消费 {"unit":' },
    root_call_unit:  { x: 276, y: 136, labelPos: 'top',    label: 'root_call_unit',  sub: 'unit 入口' },
    root_after_unit: { x: 496, y: 136, labelPos: 'top',    label: 'root_after_unit', sub: "等待 '}'" },
    root_end:        { x: 668, y: 136, labelPos: 'top',    label: 'root_end',        sub: 'root 终点' },

    unit_start:      { x: 114, y: 342, labelPos: 'bottom', label: 'unit_start',      sub: '等待开引号' },
    unit_val:        { x: 298, y: 342, labelPos: 'bottom', label: 'unit_val',        sub: "等待 'C' | 'F'" },
    unit_close:      { x: 496, y: 342, labelPos: 'bottom', label: 'unit_close',      sub: '等待闭引号' },
    unit_end:        { x: 668, y: 342, labelPos: 'bottom', label: 'unit_end',        sub: 'unit 终点' }
  };

  function buildPdaSvgMarkup() {
    var nodesHtml = Object.keys(NODE_POS).map(function (id) {
      var p = NODE_POS[id];
      var isAccept = id === 'root_end' || id === 'unit_end';
      var labelY = p.labelPos === 'top' ? (p.y - 50) : (p.y + 39);
      var subY = p.labelPos === 'top' ? (p.y - 35) : (p.y + 54);
      return (
        '<g class="pda-node" id="pda-node-' + id + '" data-node="' + id + '">' +
          '<circle class="pda-pulse-ring" id="pda-ring-' + id + '" cx="' + p.x + '" cy="' + p.y + '" r="24" fill="none" stroke="#2563eb" stroke-width="2.5" opacity="0" style="display:none"/>' +
          '<circle cx="' + p.x + '" cy="' + p.y + '" r="22" fill="#ffffff" stroke="#b9c1cf" stroke-width="2"/>' +
          (isAccept
            ? '<circle cx="' + p.x + '" cy="' + p.y + '" r="17" fill="none" stroke="#b9c1cf" stroke-width="1.4"/>'
            : '') +
          '<text x="' + p.x + '" y="' + (p.y + 4) + '" text-anchor="middle" font-family="var(--font-mono)" font-size="11" font-weight="700" fill="#14181f">' +
            (id === 'root_start' ? 'S₀' :
             id === 'root_call_unit' ? 'R₁' :
             id === 'root_after_unit' ? 'R₂' :
             id === 'root_end' ? 'R₃' :
             id === 'unit_start' ? 'U₀' :
             id === 'unit_val' ? 'U₁' :
             id === 'unit_close' ? 'U₂' : 'U₃') +
          '</text>' +
          '<text x="' + p.x + '" y="' + labelY + '" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" font-weight="650" fill="#2c3442">' + p.label + '</text>' +
          '<text x="' + p.x + '" y="' + subY + '" text-anchor="middle" font-family="var(--font-sans)" font-size="10.5" fill="#5a6475">' + p.sub + '</text>' +
        '</g>'
      );
    }).join('');

    return (
      '<svg class="pda-svg" viewBox="0 0 760 456" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="字节级 PDA 双规则状态图">' +
        '<defs>' +
          '<marker id="arr-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">' +
            '<path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#94a3b8"/>' +
          '</marker>' +
          '<marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">' +
            '<path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#0f9d68"/>' +
          '</marker>' +
          '<marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">' +
            '<path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#2563eb"/>' +
          '</marker>' +
          '<marker id="arr-purple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">' +
            '<path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#6d28d9"/>' +
          '</marker>' +
        '</defs>' +

        // Rule container: root (labels sit cleanly above nodes, open runway below for ε arrows)
        '<rect x="20" y="14" width="720" height="178" rx="12" fill="#ffffff" stroke="#e3e5ea" stroke-width="1.2"/>' +
        '<rect x="34" y="24" width="106" height="22" rx="6" fill="#f3f1ec" stroke="#e3e5ea"/>' +
        '<text x="87" y="39" text-anchor="middle" font-family="var(--font-mono)" font-size="11" font-weight="700" fill="#14181f">RULE: root</text>' +
        '<text x="152" y="39" font-family="var(--font-mono)" font-size="11" fill="#5a6475">{"unit": → call(unit) → \'}\' → END</text>' +

        // Rule container: unit (header centered clear of U0/U3 ε anchor runways)
        '<rect x="20" y="256" width="720" height="186" rx="12" fill="#fafcff" stroke="#d9e5fb" stroke-width="1.2"/>' +
        '<rect x="214" y="266" width="104" height="21" rx="6" fill="#eff5ff" stroke="#bfdbfe"/>' +
        '<text x="266" y="280" text-anchor="middle" font-family="var(--font-mono)" font-size="11" font-weight="700" fill="#2563eb">RULE: unit</text>' +
        '<text x="328" y="280" font-family="var(--font-mono)" font-size="11" fill="#5a6475">\'"\' → (\'C\' | \'F\') → \'"\' → END</text>' +

        // Pre-consumed edge root_start -> root_call_unit
        '<line x1="118" y1="136" x2="251" y2="136" stroke="#cbd5e1" stroke-width="2" stroke-dasharray="4 3" marker-end="url(#arr-gray)"/>' +
        '<rect x="148" y="111" width="74" height="19" rx="4" fill="#f3f1ec" stroke="#e3e5ea"/>' +
        '<text x="185" y="124" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" fill="#5a6475">{"unit":</text>' +

        // Subtle call slot bridge in root
        '<line x1="298" y1="136" x2="471" y2="136" stroke="#dce2ec" stroke-width="1.5" stroke-dasharray="3 4" marker-end="url(#arr-gray)"/>' +
        '<text x="386" y="126" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" fill="#7c8799">call unit（返回点）</text>' +

        // Edge: e_root_brace (root_after_unit -> root_end)
        '<path id="pda-edge-e_root_brace" class="pda-edge" d="M 518 136 L 643 136" fill="none" stroke="#94a3b8" stroke-width="2" marker-end="url(#arr-gray)"/>' +
        '<rect x="546" y="110" width="72" height="20" rx="5" fill="#ffffff" stroke="#e3e5ea"/>' +
        '<text x="582" y="124" text-anchor="middle" font-family="var(--font-mono)" font-size="11" font-weight="700" fill="#14181f">0x7D \'}\'</text>' +

        // Edge: e_unit_open (unit_start -> unit_val)
        '<path id="pda-edge-e_unit_open" class="pda-edge" d="M 136 342 L 273 342" fill="none" stroke="#94a3b8" stroke-width="2" marker-end="url(#arr-gray)"/>' +
        '<rect x="170" y="316" width="72" height="20" rx="5" fill="#ffffff" stroke="#e3e5ea"/>' +
        '<text x="206" y="330" text-anchor="middle" font-family="var(--font-mono)" font-size="11" font-weight="700" fill="#14181f">0x22 \'"\'</text>' +

        // Edge: e_unit_C (unit_val -> unit_close upper curve)
        '<path id="pda-edge-e_unit_C" class="pda-edge" d="M 318 331 Q 397 290 476 331" fill="none" stroke="#94a3b8" stroke-width="2" marker-end="url(#arr-gray)"/>' +
        '<rect x="362" y="295" width="70" height="20" rx="5" fill="#ffffff" stroke="#e3e5ea"/>' +
        '<text x="397" y="309" text-anchor="middle" font-family="var(--font-mono)" font-size="11" font-weight="700" fill="#14181f">0x43 \'C\'</text>' +

        // Edge: e_unit_F (unit_val -> unit_close lower curve)
        '<path id="pda-edge-e_unit_F" class="pda-edge" d="M 318 353 Q 397 394 476 353" fill="none" stroke="#94a3b8" stroke-width="2" marker-end="url(#arr-gray)"/>' +
        '<rect x="362" y="369" width="70" height="20" rx="5" fill="#ffffff" stroke="#e3e5ea"/>' +
        '<text x="397" y="383" text-anchor="middle" font-family="var(--font-mono)" font-size="11" font-weight="700" fill="#14181f">0x46 \'F\'</text>' +

        // Edge: e_unit_close (unit_close -> unit_end)
        '<path id="pda-edge-e_unit_close" class="pda-edge" d="M 518 342 L 643 342" fill="none" stroke="#94a3b8" stroke-width="2" marker-end="url(#arr-gray)"/>' +
        '<rect x="546" y="316" width="72" height="20" rx="5" fill="#ffffff" stroke="#e3e5ea"/>' +
        '<text x="582" y="330" text-anchor="middle" font-family="var(--font-mono)" font-size="11" font-weight="700" fill="#14181f">0x22 \'"\'</text>' +

        // Cross-rule ε PUSH edge: bottom of root_call_unit -> top of unit_start (zero label collision)
        '<path id="pda-edge-e_push_unit" class="pda-edge" d="M 270 158 C 244 228, 134 236, 117 316" fill="none" stroke="#8b5cf6" stroke-width="2" stroke-dasharray="6 4" marker-end="url(#arr-purple)"/>' +
        '<rect x="96" y="213" width="188" height="22" rx="11" fill="#f5f3ff" stroke="#ddd6fe"/>' +
        '<text x="190" y="228" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" font-weight="700" fill="#6d28d9">ε push [回 root 等 \'}\']</text>' +

        // Cross-rule ε POP edge: top of unit_end -> bottom of root_after_unit (zero label collision)
        '<path id="pda-edge-e_pop_root" class="pda-edge" d="M 665 320 C 646 238, 526 232, 502 162" fill="none" stroke="#8b5cf6" stroke-width="2" stroke-dasharray="6 4" marker-end="url(#arr-purple)"/>' +
        '<rect x="504" y="213" width="166" height="22" rx="11" fill="#f5f3ff" stroke="#ddd6fe"/>' +
        '<text x="587" y="228" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" font-weight="700" fill="#6d28d9">ε pop → 弹回 root</text>' +

        // Nodes layer
        nodesHtml +

        // Dynamic Red X rejection indicator (positioned clear of labels)
        '<g id="pda-fail-marker" style="display:none">' +
          '<circle id="pda-fail-dot" cx="0" cy="0" r="11" fill="#dc2626" stroke="#ffffff" stroke-width="2"/>' +
          '<text id="pda-fail-x" x="0" y="4" text-anchor="middle" font-family="var(--font-sans)" font-size="12" font-weight="800" fill="#ffffff">✕</text>' +
          '<rect id="pda-fail-bg" x="0" y="0" width="150" height="22" rx="6" fill="#fef2f2" stroke="#fecaca"/>' +
          '<text id="pda-fail-text" x="0" y="0" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" font-weight="700" fill="#dc2626"></text>' +
        '</g>' +
      '</svg>'
    );
  }

  function mountScreen2(engine) {
    var root = document.getElementById('screen-2');
    if (!root) return;

    var defaultPresets = [
      { token: '"F"}', label: '跨规则通过' },
      { token: '"K"}', label: '规则内撞墙' },
      { token: '"F"]', label: '弹栈后撞墙' },
      { token: '"F',   label: '合法半截前缀' },
      { token: '"C"}', label: '正常闭合' }
    ];

    var rawPresets = Array.isArray(engine.PDA_PRESETS) && engine.PDA_PRESETS.length
      ? engine.PDA_PRESETS.map(function (p, i) {
          if (typeof p === 'string') {
            return { token: p, label: (defaultPresets[i] && defaultPresets[i].label) || '预设' };
          }
          return {
            token: p.input != null ? p.input : (p.token != null ? p.token : ''),
            label: p.badgeZh || p.labelZh || p.desc || (defaultPresets[i] && defaultPresets[i].label) || ''
          };
        })
      : defaultPresets;

    var state = {
      inputStr: rawPresets[0].token,
      sim: null,
      cursor: 0, // 0 = initial state before step 1; 1..steps.length = after step N
      timer: null
    };

    var presetButtonsHtml = rawPresets.map(function (p, idx) {
      return (
        '<button type="button" class="preset-btn' + (idx === 0 ? ' is-active' : '') + '" data-preset-idx="' + idx + '">' +
          '<span class="preset-tok">' + escapeHtml(formatTokenDisplay(p.token)) + '</span>' +
          (p.label ? '<span class="preset-tag">' + escapeHtml(p.label) + '</span>' : '') +
        '</button>'
      );
    }).join('');

    root.innerHTML =
      '<div class="screen-head">' +
        '<div class="screen-head-main">' +
          '<div class="screen-kicker">CHAPTER 02 · INTERACTIVE BYTE-LEVEL PDA SIMULATOR</div>' +
          '<h1 class="screen-title">手推一次：字节级 PDA 如何试走跨边界 Token</h1>' +
          '<p class="screen-subtitle">已生成前缀 <span class="code-inline">{"unit":</span>，PDA 停在 <span class="code-inline">root_call_unit</span> 且调用栈为空。在不破坏真实状态的前提下，逐字节试走任意候选 Token。</p>' +
        '</div>' +
        '<div class="screen-head-right">' +
          '<span class="pill">ε 压栈 / 弹栈不消耗字节</span>' +
          '<span class="pill pill-accent">单步可点击跳转</span>' +
        '</div>' +
      '</div>' +

      '<div class="pda-toolbar">' +
        '<div class="pda-presets" id="pda-preset-bar">' + presetButtonsHtml + '</div>' +
        '<form class="pda-custom-form" id="pda-custom-form">' +
          '<input type="text" id="pda-custom-input" class="pda-input" value="' + escapeHtml(state.inputStr) + '" placeholder=\'输入 Token，如 "F"}\' aria-label="自定义候选 Token">' +
          '<button type="submit" class="btn btn-primary btn-sm">试走</button>' +
        '</form>' +
        '<div class="pda-playback">' +
          '<button type="button" class="btn btn-sm" id="pda-btn-prev">← 上一步</button>' +
          '<button type="button" class="btn btn-primary btn-sm" id="pda-btn-next">下一步 →</button>' +
          '<button type="button" class="btn btn-sm" id="pda-btn-play">▶ 自动播放</button>' +
          '<button type="button" class="btn btn-sm" id="pda-btn-reset">重置</button>' +
        '</div>' +
      '</div>' +

      '<div class="grid-12">' +
        // Left Canvas (7 cols)
        '<div class="card pda-canvas-card col-span-7">' +
          '<div class="card-header" style="margin-bottom:10px;">' +
            '<div>' +
              '<h2 class="card-title">PDA 双规则状态图（root &amp; unit）</h2>' +
              '<p class="card-subtitle">实线边消耗 1 个字节；紫色虚线弧为不消耗字节的 ε 压栈/弹栈转移</p>' +
            '</div>' +
            '<span class="pill pill-accent mono" id="pda-step-pill">初始状态 · 0 / 0</span>' +
          '</div>' +
          '<div class="pda-svg-wrap">' + buildPdaSvgMarkup() + '</div>' +
          '<div class="pda-legend">' +
            '<div class="legend-items">' +
              '<span class="legend-dot"><span class="legend-swatch" style="background:var(--accent)"></span>当前所在节点</span>' +
              '<span class="legend-dot"><span class="legend-swatch" style="background:var(--green)"></span>已走通路径</span>' +
              '<span class="legend-dot"><span class="legend-line"></span>ε 压栈 / 弹栈</span>' +
              '<span class="legend-dot"><span class="legend-swatch" style="background:var(--red)"></span>撞墙拦截 (✕)</span>' +
            '</div>' +
            '<span class="mono" style="font-size:11px;">Token: <strong id="pda-legend-tok"></strong></span>' +
          '</div>' +
        '</div>' +

        // Right Inspector (5 cols)
        '<div class="col-span-5 stack">' +
          // 1. Byte Tape
          '<div class="card card-compact">' +
            '<div class="card-header" style="margin-bottom:8px;">' +
              '<h3 class="card-title" style="font-size:13.5px;">字节流磁带 (Byte Tape)</h3>' +
              '<span class="pill mono" id="pda-byte-count">0 bytes</span>' +
            '</div>' +
            '<div class="tape-strip" id="pda-tape-strip"></div>' +
          '</div>' +

          // 2. Call Stack
          '<div class="card card-compact">' +
            '<div class="card-header" style="margin-bottom:8px;">' +
              '<h3 class="card-title" style="font-size:13.5px;">调用栈 (Call Stack)</h3>' +
              '<span class="pill mono" id="pda-stack-depth">深度: 0</span>' +
            '</div>' +
            '<div class="stack-well" id="pda-stack-well"></div>' +
          '</div>' +

          // 3. Step Reasoning & Verdict
          '<div class="card card-compact stack-sm">' +
            '<div class="card-header" style="margin-bottom:0;">' +
              '<h3 class="card-title" style="font-size:13.5px;">单步解说与裁决</h3>' +
              '<span id="pda-verdict-badge" class="badge-info">待开始</span>' +
            '</div>' +
            '<div id="pda-verdict-banner" class="verdict-banner"></div>' +
            '<div class="step-log-list" id="pda-step-log"></div>' +
          '</div>' +
        '</div>' +
      '</div>';

    var presetBar = document.getElementById('pda-preset-bar');
    var customForm = document.getElementById('pda-custom-form');
    var customInput = document.getElementById('pda-custom-input');
    var btnPrev = document.getElementById('pda-btn-prev');
    var btnNext = document.getElementById('pda-btn-next');
    var btnPlay = document.getElementById('pda-btn-play');
    var btnReset = document.getElementById('pda-btn-reset');
    var stepPill = document.getElementById('pda-step-pill');
    var legendTok = document.getElementById('pda-legend-tok');
    var byteCountEl = document.getElementById('pda-byte-count');
    var tapeStrip = document.getElementById('pda-tape-strip');
    var stackDepthEl = document.getElementById('pda-stack-depth');
    var stackWell = document.getElementById('pda-stack-well');
    var verdictBadge = document.getElementById('pda-verdict-badge');
    var verdictBanner = document.getElementById('pda-verdict-banner');
    var stepLogEl = document.getElementById('pda-step-log');

    function stopAutoPlay() {
      if (state.timer) {
        clearInterval(state.timer);
        state.timer = null;
      }
      btnPlay.textContent = '▶ 自动播放';
      btnPlay.classList.remove('btn-active');
    }

    stopAutoPlayHook = stopAutoPlay;

    function startAutoPlay() {
      var steps = (state.sim && state.sim.steps) || [];
      if (!steps.length) return;
      if (state.cursor >= steps.length) {
        state.cursor = 0;
        renderSimulation();
      }
      stopAutoPlay();
      btnPlay.textContent = '⏸ 暂停';
      btnPlay.classList.add('btn-active');
      state.timer = setInterval(function () {
        var total = (state.sim && state.sim.steps ? state.sim.steps.length : 0);
        if (state.cursor < total) {
          state.cursor += 1;
          renderSimulation();
        }
        if (state.cursor >= total) {
          stopAutoPlay();
        }
      }, 950);
    }

    function inferStepEdges(step) {
      var edges = [];
      if (Array.isArray(step.edgesTraversed) && step.edgesTraversed.length) {
        edges = edges.concat(step.edgesTraversed);
      } else {
        if (step.epsilonEdgeId) edges.push(step.epsilonEdgeId);
        if (step.edgeId) edges.push(step.edgeId);
      }
      // Fallback inference if a custom step omitted edgesTraversed
      if (step.nodeBefore === 'root_call_unit' && (step.ruleAfter === 'unit' || (step.nodeAfter && step.nodeAfter.indexOf('unit_') === 0))) {
        if (edges.indexOf('e_push_unit') === -1) edges.push('e_push_unit');
      }
      if ((step.nodeBefore === 'unit_end' || step.ruleBefore === 'unit') && (step.ruleAfter === 'root' || (step.nodeAfter && step.nodeAfter.indexOf('root_') === 0))) {
        if (edges.indexOf('e_pop_root') === -1) edges.push('e_pop_root');
      }
      return edges;
    }

    function getByteIndexForStep(step, stepArrIdx) {
      if (typeof step.byteIndex === 'number') return step.byteIndex;
      // Count non-epsilon steps up to stepArrIdx
      var steps = (state.sim && state.sim.steps) || [];
      var bIdx = -1;
      for (var i = 0; i <= stepArrIdx; i++) {
        var s = steps[i];
        var isEps = s && (s.byteDec === null || s.byteDec === undefined) && !s.byteHex;
        if (!isEps) bIdx++;
      }
      return bIdx >= 0 ? bIdx : stepArrIdx;
    }

    function updateSvgGraph(steps, curStep) {
      var allNodeIds = Object.keys(NODE_POS);
      var passedNodes = { root_start: true };
      var activeNode = 'root_call_unit';
      var failedNode = null;

      var traversedEdges = {};
      var activeEdges = {};

      for (var i = 0; i < state.cursor && i < steps.length; i++) {
        var st = steps[i];
        var isCurrent = i === state.cursor - 1;
        var stEdges = inferStepEdges(st);

        if (st.nodeBefore) passedNodes[st.nodeBefore] = true;

        if (st.status === 'fail') {
          failedNode = st.nodeAfter || st.nodeBefore || activeNode;
          activeNode = failedNode;
          // If failure happened after pop (e.g., "F"] at root_after_unit), keep e_pop_root highlighted
          for (var fe = 0; fe < stEdges.length; fe++) {
            if (stEdges[fe] === 'e_pop_root' || stEdges[fe] === 'e_push_unit') {
              activeEdges[stEdges[fe]] = true;
            }
          }
        } else {
          if (stEdges.indexOf('e_push_unit') !== -1) passedNodes.unit_start = true;
          if (stEdges.indexOf('e_pop_root') !== -1) passedNodes.root_after_unit = true;
          if (st.nodeAfter) {
            passedNodes[st.nodeAfter] = true;
            activeNode = st.nodeAfter;
          }
          for (var e = 0; e < stEdges.length; e++) {
            if (isCurrent) {
              activeEdges[stEdges[e]] = true;
            } else {
              traversedEdges[stEdges[e]] = true;
            }
          }
        }
      }

      // Reset & apply node classes
      for (var n = 0; n < allNodeIds.length; n++) {
        var nid = allNodeIds[n];
        var g = document.getElementById('pda-node-' + nid);
        var ring = document.getElementById('pda-ring-' + nid);
        if (!g) continue;
        g.classList.remove('is-active', 'is-passed', 'is-failed');
        if (ring) ring.style.display = 'none';

        if (failedNode === nid) {
          g.classList.add('is-failed');
          if (ring) {
            ring.setAttribute('stroke', '#dc2626');
            ring.style.display = 'block';
          }
        } else if (activeNode === nid) {
          g.classList.add('is-active');
          if (ring) {
            ring.setAttribute('stroke', '#2563eb');
            ring.style.display = 'block';
          }
        } else if (passedNodes[nid]) {
          g.classList.add('is-passed');
        }
      }

      // Reset & apply edge classes + marker arrowheads
      var edgeIds = ['e_push_unit', 'e_unit_open', 'e_unit_C', 'e_unit_F', 'e_unit_close', 'e_pop_root', 'e_root_brace'];
      for (var k = 0; k < edgeIds.length; k++) {
        var eid = edgeIds[k];
        var pathEl = document.getElementById('pda-edge-' + eid);
        if (!pathEl) continue;
        var isEps = eid === 'e_push_unit' || eid === 'e_pop_root';
        pathEl.classList.remove('is-active', 'is-traversed', 'is-eps-active', 'is-eps-traversed');

        if (activeEdges[eid]) {
          pathEl.classList.add(isEps ? 'is-eps-active' : 'is-active');
          pathEl.setAttribute('marker-end', isEps ? 'url(#arr-purple)' : 'url(#arr-blue)');
        } else if (traversedEdges[eid]) {
          pathEl.classList.add(isEps ? 'is-eps-traversed' : 'is-traversed');
          pathEl.setAttribute('marker-end', isEps ? 'url(#arr-purple)' : 'url(#arr-green)');
        } else {
          pathEl.setAttribute('marker-end', isEps ? 'url(#arr-purple)' : 'url(#arr-gray)');
        }
      }

      // Red X failure marker (positioned away from node labels & ε arrows)
      var failGroup = document.getElementById('pda-fail-marker');
      if (failedNode && NODE_POS[failedNode] && curStep && curStep.status === 'fail') {
        var pos = NODE_POS[failedNode];
        var dotX = pos.x + 21;
        var dotY = pos.y - 21;
        var labelText = '✕ 拒绝 ' + (curStep.charLabel || curStep.byteHex || 'byte');
        var bgW = Math.max(118, labelText.length * 9 + 18);
        var bgX = Math.min(732 - bgW, Math.max(28, pos.x - bgW / 2));
        var bgY = pos.labelPos === 'top' ? 50 : (pos.y + 64);

        document.getElementById('pda-fail-dot').setAttribute('cx', dotX);
        document.getElementById('pda-fail-dot').setAttribute('cy', dotY);
        document.getElementById('pda-fail-x').setAttribute('x', dotX);
        document.getElementById('pda-fail-x').setAttribute('y', dotY + 4);
        document.getElementById('pda-fail-bg').setAttribute('x', bgX);
        document.getElementById('pda-fail-bg').setAttribute('y', bgY);
        document.getElementById('pda-fail-bg').setAttribute('width', bgW);
        document.getElementById('pda-fail-text').setAttribute('x', bgX + bgW / 2);
        document.getElementById('pda-fail-text').setAttribute('y', bgY + 15);
        document.getElementById('pda-fail-text').textContent = labelText;
        failGroup.style.display = 'block';
      } else if (failGroup) {
        failGroup.style.display = 'none';
      }
    }

    function renderSimulation() {
      var sim = state.sim;
      if (!sim) return;

      var steps = sim.steps || [];
      var bytes = sim.bytes || [];
      var totalSteps = steps.length;
      if (state.cursor > totalSteps) state.cursor = totalSteps;
      if (state.cursor < 0) state.cursor = 0;

      var curStep = state.cursor > 0 ? steps[state.cursor - 1] : null;
      var atEnd = state.cursor === totalSteps;

      // Top status pills & button disabled states
      stepPill.textContent = state.cursor === 0
        ? '初始状态 · 0 / ' + totalSteps
        : '第 ' + state.cursor + ' / ' + totalSteps + ' 步';
      legendTok.textContent = formatTokenDisplay(sim.input);
      btnPrev.disabled = state.cursor <= 0;
      btnNext.disabled = state.cursor >= totalSteps;
      btnPlay.disabled = totalSteps === 0;

      // 1. Update SVG Graph
      updateSvgGraph(steps, curStep);

      // 2. Render Byte Tape
      byteCountEl.textContent = bytes.length + ' byte' + (bytes.length === 1 ? '' : 's') + ' · UTF-8';
      if (!bytes.length) {
        tapeStrip.innerHTML = '<div style="font-size:12px;color:var(--muted);padding:8px 0;">空输入（0 字节），停留在初始合法入口。</div>';
      } else {
        // Map each byte index to its status at current cursor
        var byteState = [];
        var byteToStep = [];
        for (var b = 0; b < bytes.length; b++) {
          byteState[b] = 'pending';
          byteToStep[b] = -1;
        }
        for (var s = 0; s < steps.length; s++) {
          var bi = getByteIndexForStep(steps[s], s);
          if (bi >= 0 && bi < bytes.length) {
            byteToStep[bi] = s + 1;
            if (s < state.cursor) {
              if (steps[s].status === 'fail') {
                byteState[bi] = 'fail';
              } else if (s === state.cursor - 1) {
                byteState[bi] = 'current';
              } else {
                byteState[bi] = 'done';
              }
            }
          }
        }

        var tapeHtml = '';
        for (var t = 0; t < bytes.length; t++) {
          var by = bytes[t];
          var stName = byteState[t];
          var cls = 'tape-cell' +
            (stName === 'done' ? ' is-done' : '') +
            (stName === 'current' ? ' is-current' : '') +
            (stName === 'fail' ? ' is-fail' : '');
          var mark = stName === 'done'
            ? '<span class="tape-status-dot" style="color:var(--green)">✓</span>'
            : (stName === 'fail'
                ? '<span class="tape-status-dot" style="color:var(--red)">✕</span>'
                : (stName === 'current' ? '<span class="tape-status-dot" style="color:var(--accent)">●</span>' : ''));
          var targetStep = byteToStep[t] > 0 ? byteToStep[t] : Math.min(totalSteps, t + 1);

          tapeHtml +=
            '<div class="' + cls + '" data-jump-step="' + targetStep + '" title="点击跳到第 ' + targetStep + ' 步">' +
              mark +
              '<div class="tape-idx">#' + (t + 1) + '</div>' +
              '<div class="tape-hex">' + escapeHtml(by.hex || '') + '</div>' +
              '<div class="tape-char">' + escapeHtml(by.charHint || '') + '</div>' +
            '</div>';
        }
        tapeStrip.innerHTML = tapeHtml;

        var cells = tapeStrip.querySelectorAll('.tape-cell[data-jump-step]');
        for (var c = 0; c < cells.length; c++) {
          cells[c].addEventListener('click', function () {
            stopAutoPlay();
            state.cursor = parseInt(this.getAttribute('data-jump-step'), 10);
            renderSimulation();
          });
        }
      }

      // 3. Render Call Stack
      var stackArr = curStep ? (curStep.stackAfter || []) : [];
      stackDepthEl.textContent = stackArr.length ? '深度: ' + stackArr.length : '栈空 (深度 0)';
      if (!stackArr.length) {
        stackWell.innerHTML = '<div class="stack-empty">∅ 调用栈为空（当前位于 root 顶层）</div>';
      } else {
        stackWell.innerHTML = stackArr.map(function (frame, idx) {
          var frameText = typeof frame === 'string'
            ? frame
            : (frame.label || frame.returnTo || JSON.stringify(frame));
          return (
            '<div class="stack-frame">' +
              '<span>' + escapeHtml(frameText) + '</span>' +
              '<span style="font-size:10.5px;opacity:0.78;">frame #' + (idx + 1) + '</span>' +
            '</div>'
          );
        }).join('');
      }

      // 4. Verdict Badge & Reasoning Banner
      var verdict = sim.verdict || 'accept_prefix';
      var isReject = verdict.indexOf('reject') === 0;
      var showFinalVerdict = atEnd || (curStep && curStep.status === 'fail');

      if (!showFinalVerdict) {
        verdictBadge.className = 'badge-info';
        verdictBadge.textContent = state.cursor === 0 ? '准备试走' : '试走通过中';
      } else if (verdict === 'accept_complete') {
        verdictBadge.className = 'badge-pass';
        verdictBadge.textContent = '放行 · 完整闭合';
      } else if (verdict === 'accept_prefix') {
        verdictBadge.className = 'badge-warn';
        verdictBadge.textContent = '放行 · 合法前缀';
      } else if (verdict === 'reject_in_rule') {
        verdictBadge.className = 'badge-fail';
        verdictBadge.textContent = '拦截 · 规则内撞墙';
      } else {
        verdictBadge.className = 'badge-fail';
        verdictBadge.textContent = '拦截 · 弹栈后撞墙';
      }

      if (state.cursor === 0) {
        verdictBanner.className = 'verdict-banner';
        verdictBanner.innerHTML =
          '<div>' +
            '<div class="verdict-title">初始状态：位于 root（unit 入口）</div>' +
            '<div class="verdict-desc">已消费前缀 <span class="code-inline">{"unit":</span>，调用栈为空。点击<strong>「下一步」</strong>或<strong>「自动播放」</strong>，观察候选 token <span class="code-inline">' + escapeHtml(formatTokenDisplay(sim.input)) + '</span> 如何逐字节推进。</div>' +
          '</div>';
      } else if (curStep) {
        var bannerCls = 'verdict-banner ' +
          (curStep.status === 'fail'
            ? 'is-fail'
            : (atEnd && verdict === 'accept_complete'
                ? 'is-pass'
                : (atEnd && verdict === 'accept_prefix' ? 'is-prefix' : 'is-pass')));
        verdictBanner.className = bannerCls;
        var extraFinal = (atEnd && sim.summaryZh)
          ? '<div style="margin-top:5px;padding-top:5px;border-top:1px solid rgba(20,24,31,0.08);font-weight:600;">最终裁决：' + escapeHtml(sim.summaryZh) + '</div>'
          : '';
        verdictBanner.innerHTML =
          '<div>' +
            '<div class="verdict-title">第 ' + state.cursor + ' 步：' + escapeHtml(curStep.titleZh || (curStep.byteHex + ' ' + (curStep.charLabel || ''))) + '</div>' +
            '<div class="verdict-desc">' + escapeHtml(curStep.detailZh || '') + extraFinal + '</div>' +
          '</div>';
      }

      // 5. Step Timeline Log
      var logHtml =
        '<div class="step-log-item' + (state.cursor === 0 ? ' is-active' : '') + '" data-log-step="0">' +
          '<span class="step-log-num">00</span>' +
          '<div><strong>初始</strong> · 停在 <span class="mono">root_call_unit</span>，栈空</div>' +
        '</div>';

      for (var lg = 0; lg < steps.length; lg++) {
        var stItem = steps[lg];
        var stepNum = lg + 1;
        var isCurLog = state.cursor === stepNum;
        var isFuture = stepNum > state.cursor;
        var logCls = 'step-log-item' +
          (isCurLog ? ' is-active' : '') +
          (stItem.status === 'fail' ? ' is-fail' : '') +
          (isFuture ? ' is-future' : '');
        var pillTag = stItem.status === 'fail'
          ? '<span style="color:var(--red);font-weight:700;">拦截</span>'
          : '<span style="color:var(--green);font-weight:700;">通过</span>';

        logHtml +=
          '<div class="' + logCls + '" data-log-step="' + stepNum + '">' +
            '<span class="step-log-num">' + (stepNum < 10 ? '0' + stepNum : stepNum) + '</span>' +
            '<div style="flex:1;min-width:0;">' +
              '<span class="mono" style="font-weight:700;">' + escapeHtml(stItem.byteHex || '') + '</span> ' +
              '<span class="mono" style="color:var(--muted);">(' + escapeHtml(stItem.charLabel || '') + ')</span> · ' +
              escapeHtml(stItem.titleZh || '') + ' ' + pillTag +
            '</div>' +
          '</div>';
      }
      stepLogEl.innerHTML = logHtml;

      var logItems = stepLogEl.querySelectorAll('.step-log-item[data-log-step]');
      for (var li = 0; li < logItems.length; li++) {
        logItems[li].addEventListener('click', function () {
          stopAutoPlay();
          state.cursor = parseInt(this.getAttribute('data-log-step'), 10);
          renderSimulation();
        });
      }
    }

    function runToken(tokenStr, autoAdvanceFirst) {
      stopAutoPlay();
      state.inputStr = tokenStr;
      customInput.value = tokenStr;
      state.sim = engine.simulatePDA(tokenStr);
      state.cursor = autoAdvanceFirst && state.sim.steps && state.sim.steps.length ? 1 : 0;

      // Highlight matching preset button if any
      var pBtns = presetBar.querySelectorAll('.preset-btn');
      for (var i = 0; i < pBtns.length; i++) {
        var idx = parseInt(pBtns[i].getAttribute('data-preset-idx'), 10);
        pBtns[i].classList.toggle('is-active', rawPresets[idx] && rawPresets[idx].token === tokenStr);
      }

      renderSimulation();
    }

    // Event bindings
    var pBtns = presetBar.querySelectorAll('.preset-btn');
    for (var i = 0; i < pBtns.length; i++) {
      pBtns[i].addEventListener('click', function () {
        var idx = parseInt(this.getAttribute('data-preset-idx'), 10);
        if (rawPresets[idx]) {
          runToken(rawPresets[idx].token, false);
        }
      });
    }

    customForm.addEventListener('submit', function (e) {
      e.preventDefault();
      runToken(customInput.value, false);
    });

    btnPrev.addEventListener('click', function () {
      stopAutoPlay();
      if (state.cursor > 0) {
        state.cursor -= 1;
        renderSimulation();
      }
    });

    btnNext.addEventListener('click', function () {
      stopAutoPlay();
      var total = state.sim && state.sim.steps ? state.sim.steps.length : 0;
      if (state.cursor < total) {
        state.cursor += 1;
        renderSimulation();
      }
    });

    btnPlay.addEventListener('click', function () {
      if (state.timer) {
        stopAutoPlay();
      } else {
        startAutoPlay();
      }
    });

    btnReset.addEventListener('click', function () {
      stopAutoPlay();
      state.cursor = 0;
      renderSimulation();
    });

    // Initial load: preset "F"}
    runToken(rawPresets[0].token, false);
  }

  /* ========================================================================
     Bootstrap with Graceful Waiting for window.XGrammarEngine
     ======================================================================== */

  var mounted = false;

  function tryMount() {
    if (mounted) return true;
    var engine = window.XGrammarEngine;
    if (!engine) return false;
    mounted = true;
    mountScreen1(engine);
    mountScreen2(engine);
    return true;
  }

  function init() {
    bindNavigation();
    if (!tryMount()) {
      var attempts = 0;
      var poll = setInterval(function () {
        attempts += 1;
        if (tryMount() || attempts > 40) {
          clearInterval(poll);
        }
      }, 50);
      window.addEventListener('load', tryMount);
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
