/*
 * XGrammar Byte-Level PDA Interactive Engine
 * Zero-dependency plain JS IIFE (compatible with both http:// and file://).
 * Attaches window.XGrammarEngine (and globalThis.XGrammarEngine / module.exports for Node tests).
 */
(function (root) {
  'use strict';

  var textEncoder = typeof TextEncoder !== 'undefined' ? new TextEncoder() : null;

  /**
   * Encode a single JS string into UTF-8 bytes using TextEncoder (with safe fallback).
   * @param {string} str
   * @returns {Uint8Array}
   */
  function encodeUtf8Raw(str) {
    if (textEncoder) {
      return textEncoder.encode(str);
    }
    var out = [];
    for (var i = 0; i < str.length; i++) {
      var code = str.charCodeAt(i);
      if (code >= 0xd800 && code <= 0xdbff && i + 1 < str.length) {
        var next = str.charCodeAt(i + 1);
        if (next >= 0xdc00 && next <= 0xdfff) {
          code = 0x10000 + ((code - 0xd800) << 10) + (next - 0xdc00);
          i++;
        }
      }
      if (code <= 0x7f) {
        out.push(code);
      } else if (code <= 0x7ff) {
        out.push(0xc0 | (code >> 6), 0x80 | (code & 0x3f));
      } else if (code <= 0xffff) {
        out.push(
          0xe0 | (code >> 12),
          0x80 | ((code >> 6) & 0x3f),
          0x80 | (code & 0x3f)
        );
      } else {
        out.push(
          0xf0 | (code >> 18),
          0x80 | ((code >> 12) & 0x3f),
          0x80 | ((code >> 6) & 0x3f),
          0x80 | (code & 0x3f)
        );
      }
    }
    return new Uint8Array(out);
  }

  function formatByteHex(byte) {
    var h = (byte & 0xff).toString(16).toUpperCase();
    return '0x' + (h.length === 1 ? '0' + h : h);
  }

  function formatByteHexRaw(byte) {
    var h = (byte & 0xff).toString(16).toUpperCase();
    return h.length === 1 ? '0' + h : h;
  }

  function asciiCharHint(byte) {
    if (byte === 0x0a) return '\\n';
    if (byte === 0x0d) return '\\r';
    if (byte === 0x09) return '\\t';
    if (byte === 0x00) return '\\0';
    if (byte === 0x08) return '\\b';
    if (byte === 0x0c) return '\\f';
    if (byte === 0x20) return '␣';
    if (byte >= 0x21 && byte <= 0x7e) return String.fromCharCode(byte);
    return 'CTRL(' + formatByteHex(byte) + ')';
  }

  /**
   * 1. Convert any string into UTF-8 byte descriptors using TextEncoder.
   * @param {string} str
   * @returns {Array<{ byte: number, hex: string, hexRaw: string, charHint: string, sourceChar: string, utf8Index: number, utf8Length: number }>}
   */
  function toUtf8Bytes(str) {
    var input = str == null ? '' : String(str);
    var result = [];
    // Iterate by Unicode code point so multi-byte UTF-8 characters get accurate charHint labels.
    var chars = Array.from(input);
    for (var i = 0; i < chars.length; i++) {
      var ch = chars[i];
      var encoded = encodeUtf8Raw(ch);
      for (var j = 0; j < encoded.length; j++) {
        var b = encoded[j];
        var hint =
          encoded.length === 1
            ? asciiCharHint(b)
            : ch + ' (' + (j + 1) + '/' + encoded.length + ')';
        result.push({
          byte: b,
          hex: formatByteHex(b),
          hexRaw: formatByteHexRaw(b),
          charHint: hint,
          sourceChar: ch,
          utf8Index: j,
          utf8Length: encoded.length
        });
      }
    }
    return result;
  }

  /* =========================================================================
   * 2. Per-token Bitmask & Softmax Masking (Screen 1)
   *    Context: {"temp": 72, "unit":
   *    Target schema: unit enum ["C", "F"]
   * ========================================================================= */
  var LOGIT_CONTEXT_PREFIX = '{"temp": 72, "unit":';

  var DEFAULT_LOGIT_CANDIDATES = [
    {
      id: 'tok_space_F',
      token: ' "F"',
      display: '␣"F"',
      logit: 3.3,
      rawLogit: 3.3,
      allowed: true,
      bitmask: 1,
      tagZh: '合法（含前导空白）',
      reasonZh: '前导空格属于 JSON 冒号后的合法空白，紧接合法枚举值 "F"，留待下一步输出 }。'
    },
    {
      id: 'tok_F_brace',
      token: '"F"}',
      display: '"F"}',
      logit: 2.9,
      rawLogit: 2.9,
      allowed: true,
      bitmask: 1,
      tagZh: '合法（跨语法边界）',
      reasonZh: '单 token 跨过两个文法规则：既完成字符串 "F"，又弹栈闭合外层 JSON 对象 }。'
    },
    {
      id: 'tok_K_brace',
      token: '"K"}',
      display: '"K"}',
      logit: 2.6,
      rawLogit: 2.6,
      allowed: false,
      bitmask: 0,
      tagZh: '非法（枚举违规）',
      reasonZh: '第 2 字节 0x4B (K) 不在允许枚举值 ["C", "F"] 中，PDA 在 unit 规则内直接撞墙拦截。'
    },
    {
      id: 'tok_72',
      token: '72',
      display: '72',
      logit: 2.2,
      rawLogit: 2.2,
      allowed: false,
      bitmask: 0,
      tagZh: '非法（类型违规）',
      reasonZh: 'Schema 约束 unit 必须为字符串枚举，数字字面量首字节 0x37 不匹配开引号 "，被拉黑。'
    },
    {
      id: 'tok_C_brace',
      token: '"C"}',
      display: '"C"}',
      logit: 2.0,
      rawLogit: 2.0,
      allowed: true,
      bitmask: 1,
      tagZh: '合法（跨语法边界）',
      reasonZh: '匹配枚举值 "C" 并弹栈闭合外层对象 }，全部 4 字节（22 43 22 7D）走通放行。'
    },
    {
      id: 'tok_F_only',
      token: '"F"',
      display: '"F"',
      logit: 1.7,
      rawLogit: 1.7,
      allowed: true,
      bitmask: 1,
      tagZh: '合法（完整值）',
      reasonZh: '完整匹配 unit 规则 "F"，随后弹回 root 等待下一步采样输出闭合花括号 }。'
    },
    {
      id: 'tok_true',
      token: 'true',
      display: 'true',
      logit: 1.5,
      rawLogit: 1.5,
      allowed: false,
      bitmask: 0,
      tagZh: '非法（布尔类型）',
      reasonZh: '布尔值 true 违反 unit 字符串枚举约束，logit 被强制置为 -∞，采样概率归零。'
    },
    {
      id: 'tok_null',
      token: 'null',
      display: 'null',
      logit: 1.1,
      rawLogit: 1.1,
      allowed: false,
      bitmask: 0,
      tagZh: '非法（禁止 null）',
      reasonZh: 'Schema 未声明 nullable，null 在采样前被 bitmask 置 0 拦截，避免输出非法空值。'
    },
    {
      id: 'tok_newline',
      token: '\n',
      display: '\\n',
      logit: 0.5,
      rawLogit: 0.5,
      allowed: true,
      bitmask: 1,
      tagZh: '合法（结构空白）',
      reasonZh: 'JSON 允许在冒号与值之间插入空白/换行（注意：只有进入字符串内部后才禁止裸 0x0A）。'
    }
  ].map(function (c) {
    c.bytes = toUtf8Bytes(c.token);
    return c;
  });

  /**
   * Compute pre-sampling bitmask + temperature-scaled Softmax probabilities.
   * @param {Array} candidates
   * @param {{ maskEnabled?: boolean, temperature?: number }} [options]
   */
  function computeSoftmaxMask(candidates, options) {
    var list = Array.isArray(candidates) && candidates.length > 0
      ? candidates
      : DEFAULT_LOGIT_CANDIDATES;
    var opts = options || {};
    var maskEnabled = opts.maskEnabled !== undefined ? Boolean(opts.maskEnabled) : true;
    var temperature =
      typeof opts.temperature === 'number' && isFinite(opts.temperature) && opts.temperature > 0
        ? opts.temperature
        : 1.0;

    var rawScaled = [];
    var maskedScaled = [];
    var maxRaw = -Infinity;
    var maxMasked = -Infinity;

    for (var i = 0; i < list.length; i++) {
      var item = list[i];
      var baseLogit =
        typeof item.logit === 'number'
          ? item.logit
          : typeof item.rawLogit === 'number'
            ? item.rawLogit
            : 0;
      var allowed = item.allowed !== undefined ? Boolean(item.allowed) : Boolean(item.bitmask);
      var mLogit = maskEnabled && !allowed ? -Infinity : baseLogit;

      var rs = baseLogit / temperature;
      var ms = mLogit === -Infinity ? -Infinity : mLogit / temperature;

      rawScaled.push(rs);
      maskedScaled.push(ms);
      if (rs > maxRaw) maxRaw = rs;
      if (ms > maxMasked) maxMasked = ms;
    }

    var rawExps = [];
    var maskedExps = [];
    var sumRaw = 0;
    var sumMasked = 0;

    for (var j = 0; j < list.length; j++) {
      var re = isFinite(maxRaw) ? Math.exp(rawScaled[j] - maxRaw) : 0;
      var me = maskedScaled[j] === -Infinity || !isFinite(maxMasked)
        ? 0
        : Math.exp(maskedScaled[j] - maxMasked);
      rawExps.push(re);
      maskedExps.push(me);
      sumRaw += re;
      sumMasked += me;
    }

    var blockedCount = 0;
    var allowedCount = 0;
    var legalProbBeforeMask = 0;
    var legalProbAfterMask = 0;
    var illegalProbBeforeMask = 0;
    var items = [];

    for (var k = 0; k < list.length; k++) {
      var c = list[k];
      var bLogit =
        typeof c.logit === 'number'
          ? c.logit
          : typeof c.rawLogit === 'number'
            ? c.rawLogit
            : 0;
      var isAllowed = c.allowed !== undefined ? Boolean(c.allowed) : Boolean(c.bitmask);
      var isMasked = maskEnabled && !isAllowed;
      var outLogit = isMasked ? -Infinity : bLogit;
      var rawProb = sumRaw > 0 ? rawExps[k] / sumRaw : 0;
      var prob = sumMasked > 0 ? maskedExps[k] / sumMasked : 0;

      if (isAllowed) {
        allowedCount++;
        legalProbBeforeMask += rawProb;
        legalProbAfterMask += prob;
      } else {
        blockedCount++;
        illegalProbBeforeMask += rawProb;
      }

      items.push({
        id: c.id || 'tok_' + k,
        token: c.token,
        display: c.display || c.token,
        bytes: c.bytes || toUtf8Bytes(c.token),
        allowed: isAllowed,
        bitmask: isAllowed ? 1 : 0,
        isMasked: isMasked,
        rawLogit: bLogit,
        maskedLogit: outLogit,
        rawProb: rawProb,
        prob: prob,
        deltaProb: prob - rawProb,
        tagZh: c.tagZh || (isAllowed ? '合法' : '非法'),
        reasonZh: c.reasonZh || ''
      });
    }

    return {
      contextPrefix: LOGIT_CONTEXT_PREFIX,
      maskEnabled: maskEnabled,
      temperature: temperature,
      allowedCount: allowedCount,
      blockedCount: blockedCount,
      legalProbBeforeMask: legalProbBeforeMask,
      illegalProbBeforeMask: illegalProbBeforeMask,
      legalProbAfterMask: legalProbAfterMask,
      items: items
    };
  }

  /* =========================================================================
   * 3. BPE Mismatch Examples & FSM vs PDA Comparison (Screen 1)
   * ========================================================================= */
  var BPE_MISMATCH_EXAMPLES = {
    oneToMany: {
      id: 'one_to_many',
      badgeZh: '一对多 · 跨界粘连',
      titleZh: '单 Token 跨过多个语法边界',
      subtitleZh: 'BPE 按统计频率将语法标点与相邻字符粘连为单个高效率 Token',
      token: '"F"}',
      bytes: toUtf8Bytes('"F"}'),
      hexSequence: '22 46 22 7D',
      otherTokens: ['": "', '",\\n', 'true,', '"F"}'],
      problemZh:
        '如果校验器死板地按完整文法终结符（"、F、"、}）去比对，这种跨界粘连的高频合法 Token 会被误杀。',
      solutionZh:
        'XGrammar 把 Token 解码成 4 个原始字节逐一送入字节级 PDA：前 3 字节走完 unit 规则后自动弹栈，第 4 字节顺手闭合 root 的 }。',
      segments: [
        { byteIndex: 0, hex: '0x22', char: '"', rule: 'unit', actionZh: '压栈进入 unit，开启字符串' },
        { byteIndex: 1, hex: '0x46', char: 'F', rule: 'unit', actionZh: '匹配枚举值 F' },
        { byteIndex: 2, hex: '0x22', char: '"', rule: 'unit', actionZh: '闭合字符串，到达 unit 终点' },
        { byteIndex: 3, hex: '0x7D', char: '}', rule: 'root', actionZh: '弹栈回 root，闭合外层 JSON 对象' }
      ]
    },
    manyToOne: {
      id: 'many_to_one',
      badgeZh: '多对一 · 拦腰截断',
      titleZh: '单个 UTF-8 字符被 BPE 拆成多个 Token',
      subtitleZh: '3 字节 UTF-8 汉字（或关键字 false → fal + se）可能被分词器在半途切开',
      character: '中',
      codePoint: 'U+4E2D',
      bytes: toUtf8Bytes('中'),
      hexSequence: '0xE4 0xB8 0xAD',
      keywordExample: { whole: 'false', parts: ['fal', 'se'] },
      splitTokens: [
        {
          id: 'tok_part_1',
          labelZh: 'Token #1（前半截不完整 UTF-8）',
          bytes: [
            { byte: 0xe4, hex: '0xE4', range: '[0xE0–0xEF]', stateZh: 'UTF-8 首字节（3 字节序列起点）' },
            { byte: 0xb8, hex: '0xB8', range: '[0x80–0xBF]', stateZh: 'UTF-8 续字节 1/2（合法中间态，暂停等待）' }
          ],
          pdaVerdictZh: '放行（合法中间前缀）'
        },
        {
          id: 'tok_part_2',
          labelZh: 'Token #2（补全剩余字节）',
          bytes: [
            { byte: 0xad, hex: '0xAD', range: '[0x80–0xBF]', stateZh: 'UTF-8 续字节 2/2（拼出完整汉字“中”，返回字符串体）' }
          ],
          pdaVerdictZh: '放行（完成字符“中”）'
        }
      ],
      utf8StateChain: [
        { step: 1, range: '[0xE0–0xEF]', actualHex: '0xE4', labelZh: '3 字节引导头' },
        { step: 2, range: '[0x80–0xBF]', actualHex: '0xB8', labelZh: '续字节 1（Token #1 停在此合法态）' },
        { step: 3, range: '[0x80–0xBF]', actualHex: '0xAD', labelZh: '续字节 2（字符完成）' }
      ],
      problemZh:
        'Token #1 解码后不是合法的完整 Unicode 字符；按字符/终结符级匹配会直接将其误判为乱码拦截。',
      solutionZh:
        'XGrammar 在离线编译期把 3 字节 UTF-8 展开为 [0xE0–0xEF] → [0x80–0xBF] → [0x80–0xBF] 字节状态链，Token #1 恰好安全停在中间字节状态。'
    },
    fsmVsPda: {
      fsm: {
        name: '有限状态机 (FSM / 正则)',
        hasStack: false,
        nestingZh: '无深度记忆，无法表达任意层级的递归嵌套（如对象套数组再套对象）',
        example: '{"a": [{"b": [1, 2]}]}',
        verdictZh: '嵌套深度受限，状态数随深度爆炸'
      },
      pda: {
        name: '字节级下推自动机 (Byte-level PDA)',
        hasStack: true,
        nestingZh: '状态机 + 调用栈（Call Stack）：进入子规则压栈、走完弹栈，天然覆盖完整 CFG',
        example: '{"a": [{"b": [1, 2]}]}',
        verdictZh: '支持任意深度递归 JSON / XML / 代码文法'
      }
    }
  };

  /* =========================================================================
   * 4. Byte-level PDA Simulator (Screen 2)
   *    Grammar:
   *      root: {"unit": (consumed) -> call unit -> } -> end
   *      unit: " -> (C | F) -> " -> end
   *
   *    Deterministic Node IDs:
   *      root_start, root_call_unit, root_after_unit, root_end,
   *      unit_start, unit_val, unit_close, unit_end
   *
   *    Deterministic Edge IDs:
   *      e_push_unit, e_unit_open, e_unit_C, e_unit_F,
   *      e_unit_close, e_pop_root, e_root_brace
   * ========================================================================= */
  var PDA_GRAPH = {
    prefixConsumed: '{"unit":',
    initialNode: 'root_call_unit',
    initialRule: 'root',
    nodes: [
      { id: 'root_start', rule: 'root', label: '{"unit":', roleZh: '已生成前缀' },
      { id: 'root_call_unit', rule: 'root', label: 'call unit', roleZh: '当前停驻 · 准备压栈进入 unit' },
      { id: 'root_after_unit', rule: 'root', label: '等 }', roleZh: 'unit 返回点 · 等待闭合 }' },
      { id: 'root_end', rule: 'root', label: 'root 终点', roleZh: 'JSON 对象闭合完成' },
      { id: 'unit_start', rule: 'unit', label: 'unit 入口', roleZh: '等待开引号 "' },
      { id: 'unit_val', rule: 'unit', label: '等 C / F', roleZh: '等待枚举字符 C 或 F' },
      { id: 'unit_close', rule: 'unit', label: '等闭合 "', roleZh: '等待闭合引号 "' },
      { id: 'unit_end', rule: 'unit', label: 'unit 终点', roleZh: '规则完成 · 触发弹栈回 root' }
    ],
    edges: [
      { id: 'e_push_unit', from: 'root_call_unit', to: 'unit_start', type: 'epsilon_push', label: 'ε 压栈' },
      { id: 'e_unit_open', from: 'unit_start', to: 'unit_val', type: 'byte', byte: 0x22, label: '" (0x22)' },
      { id: 'e_unit_C', from: 'unit_val', to: 'unit_close', type: 'byte', byte: 0x43, label: 'C (0x43)' },
      { id: 'e_unit_F', from: 'unit_val', to: 'unit_close', type: 'byte', byte: 0x46, label: 'F (0x46)' },
      { id: 'e_unit_close', from: 'unit_close', to: 'unit_end', type: 'byte', byte: 0x22, label: '" (0x22)' },
      { id: 'e_pop_root', from: 'unit_end', to: 'root_after_unit', type: 'epsilon_pop', label: 'ε 弹栈' },
      { id: 'e_root_brace', from: 'root_after_unit', to: 'root_end', type: 'byte', byte: 0x7d, label: '} (0x7D)' }
    ]
  };

  var PDA_PRESETS = [
    {
      id: 'preset_F_brace',
      input: '"F"}',
      label: '"F"}',
      badgeZh: '跨规则通过',
      expectedVerdict: 'accept_complete',
      descZh: '博客核心例：4 字节横跨 unit 与 root，压栈→匹配→弹栈→闭合一气呵成。'
    },
    {
      id: 'preset_K_brace',
      input: '"K"}',
      label: '"K"}',
      badgeZh: '规则内撞墙',
      expectedVerdict: 'reject_in_rule',
      descZh: '第 2 字节读到 K，unit_val 只有 C / F 两条出边，立即中止判非法。'
    },
    {
      id: 'preset_F_bracket',
      input: '"F"]',
      label: '"F"]',
      badgeZh: '弹栈后撞墙',
      expectedVerdict: 'reject_after_pop',
      descZh: '前 3 字节顺利完成 unit 并弹栈回 root，但第 4 字节读到 ] 而非 }，判非法。'
    },
    {
      id: 'preset_F_prefix',
      input: '"F',
      label: '"F',
      badgeZh: '合法半截前缀',
      expectedVerdict: 'accept_prefix',
      descZh: '手头 2 字节全部走通，虽未闭合仍放行，留给后续 token 接着走。'
    },
    {
      id: 'preset_C_brace',
      input: '"C"}',
      label: '"C"}',
      badgeZh: '正常闭合',
      expectedVerdict: 'accept_complete',
      descZh: '走另一条枚举分支 C（0x43）并弹栈闭合外层对象 }。'
    }
  ];

  var STACK_FRAME_ROOT_AFTER_UNIT = "回 root 等 '}'";

  function cloneStack(stack) {
    return stack.slice();
  }

  /**
   * Simulate the byte-level PDA on any arbitrary candidate string starting after `{"unit":`.
   * @param {string} inputStr
   */
  function simulatePDA(inputStr) {
    var input = inputStr == null ? '' : String(inputStr);
    var bytes = toUtf8Bytes(input);
    var steps = [];

    var curRule = 'root';
    var curNode = 'root_call_unit';
    var stack = [];

    if (bytes.length === 0) {
      return {
        input: input,
        bytes: bytes,
        initialState: {
          rule: 'root',
          node: 'root_call_unit',
          stack: []
        },
        verdict: 'accept_prefix',
        isAllowed: true,
        summaryZh: '空输入（0 字节）：PDA 保持在 root 准备进入 unit 的入口处，尚未消耗字节，视作合法空前缀。',
        steps: []
      };
    }

    var failedVerdict = null;
    var failReasonZh = '';

    for (var i = 0; i < bytes.length; i++) {
      var bInfo = bytes[i];
      var b = bInfo.byte;
      var ruleBefore = curRule;
      var nodeBefore = curNode;
      var stackBefore = cloneStack(stack);

      if (curNode === 'root_call_unit') {
        // Epsilon push into unit_start, then attempt to match '"' (0x22)
        var pushedStack = stackBefore.concat([STACK_FRAME_ROOT_AFTER_UNIT]);
        if (b === 0x22) {
          curRule = 'unit';
          curNode = 'unit_val';
          stack = pushedStack;
          steps.push({
            stepIndex: i,
            byteHex: bInfo.hex,
            byteDec: b,
            charLabel: bInfo.charHint,
            ruleBefore: ruleBefore,
            nodeBefore: nodeBefore,
            ruleAfter: curRule,
            nodeAfter: curNode,
            stackBefore: stackBefore,
            stackAfter: cloneStack(stack),
            transitionType: 'push_and_byte',
            edgeId: 'e_unit_open',
            epsilonEdgeId: 'e_push_unit',
            edgesTraversed: ['e_push_unit', 'e_unit_open'],
            status: 'pass',
            titleZh: '压栈进入 unit 并匹配开引号 "',
            detailZh:
              '执行 ε 压栈（将“回 root 等 \'}\'”压入调用栈）进入 unit_start，随后读入 0x22 (") 沿 e_unit_open 前进至 unit_val。'
          });
        } else {
          curRule = 'unit';
          curNode = 'unit_start';
          stack = pushedStack;
          failedVerdict = 'reject_in_rule';
          failReasonZh =
            '第 ' +
            (i + 1) +
            ' 步在 unit 入口期望开引号 " (0x22)，却读到 ' +
            bInfo.hex +
            ' (' +
            bInfo.charHint +
            ')，规则内撞墙拦截。';
          steps.push({
            stepIndex: i,
            byteHex: bInfo.hex,
            byteDec: b,
            charLabel: bInfo.charHint,
            ruleBefore: ruleBefore,
            nodeBefore: nodeBefore,
            ruleAfter: curRule,
            nodeAfter: curNode,
            stackBefore: stackBefore,
            stackAfter: cloneStack(stack),
            transitionType: 'push_and_reject',
            edgeId: null,
            epsilonEdgeId: 'e_push_unit',
            edgesTraversed: ['e_push_unit'],
            status: 'fail',
            titleZh: '压栈进入 unit 后撞墙：缺少开引号 "',
            detailZh:
              'ε 压栈进入 unit_start 后，当前节点只允许 0x22 (")，实际读入 ' +
              bInfo.hex +
              ' (' +
              bInfo.charHint +
              ')，立即中止并判定非法。'
          });
          break;
        }
      } else if (curNode === 'unit_val') {
        if (b === 0x43 || b === 0x46) {
          var isC = b === 0x43;
          var valEdge = isC ? 'e_unit_C' : 'e_unit_F';
          var valChar = isC ? 'C' : 'F';
          curRule = 'unit';
          curNode = 'unit_close';
          steps.push({
            stepIndex: i,
            byteHex: bInfo.hex,
            byteDec: b,
            charLabel: bInfo.charHint,
            ruleBefore: ruleBefore,
            nodeBefore: nodeBefore,
            ruleAfter: curRule,
            nodeAfter: curNode,
            stackBefore: stackBefore,
            stackAfter: cloneStack(stack),
            transitionType: 'byte',
            edgeId: valEdge,
            epsilonEdgeId: null,
            edgesTraversed: [valEdge],
            status: 'pass',
            titleZh: '匹配枚举值 ' + valChar,
            detailZh:
              '在 unit_val 读入 ' +
              bInfo.hex +
              ' (' +
              valChar +
              ')，命中合法分支 ' +
              valEdge +
              '，前进至 unit_close 等待闭合引号 "。'
          });
        } else {
          failedVerdict = 'reject_in_rule';
          failReasonZh =
            '规则内撞墙：第 ' +
            (i + 1) +
            ' 步在 unit_val 读到 ' +
            bInfo.hex +
            ' (' +
            bInfo.charHint +
            ')，当前节点仅有 C (0x43) 与 F (0x46) 两条出边，立即拦截。';
          steps.push({
            stepIndex: i,
            byteHex: bInfo.hex,
            byteDec: b,
            charLabel: bInfo.charHint,
            ruleBefore: ruleBefore,
            nodeBefore: nodeBefore,
            ruleAfter: curRule,
            nodeAfter: curNode,
            stackBefore: stackBefore,
            stackAfter: cloneStack(stack),
            transitionType: 'reject',
            edgeId: null,
            epsilonEdgeId: null,
            edgesTraversed: [],
            status: 'fail',
            titleZh: '规则内撞墙：非法枚举字节 ' + bInfo.charHint,
            detailZh:
              'unit_val 节点只接受 C (0x43) 或 F (0x46)，读入 ' +
              bInfo.hex +
              ' (' +
              bInfo.charHint +
              ') 无匹配转移边，立即中止试走并判非法。'
          });
          break;
        }
      } else if (curNode === 'unit_close') {
        if (b === 0x22) {
          curRule = 'unit';
          curNode = 'unit_end';
          steps.push({
            stepIndex: i,
            byteHex: bInfo.hex,
            byteDec: b,
            charLabel: bInfo.charHint,
            ruleBefore: ruleBefore,
            nodeBefore: nodeBefore,
            ruleAfter: curRule,
            nodeAfter: curNode,
            stackBefore: stackBefore,
            stackAfter: cloneStack(stack),
            transitionType: 'byte',
            edgeId: 'e_unit_close',
            epsilonEdgeId: null,
            edgesTraversed: ['e_unit_close'],
            status: 'pass',
            titleZh: '匹配闭合引号 "，抵达 unit 终点',
            detailZh:
              '读入 0x22 (") 沿 e_unit_close 抵达 unit_end；子规则已完成，下一步若还有字节将触发 ε 弹栈返回 root。'
          });
        } else {
          failedVerdict = 'reject_in_rule';
          failReasonZh =
            '规则内撞墙：第 ' +
            (i + 1) +
            ' 步期望闭合引号 " (0x22)，实际读入 ' +
            bInfo.hex +
            ' (' +
            bInfo.charHint +
            ')，立即拦截。';
          steps.push({
            stepIndex: i,
            byteHex: bInfo.hex,
            byteDec: b,
            charLabel: bInfo.charHint,
            ruleBefore: ruleBefore,
            nodeBefore: nodeBefore,
            ruleAfter: curRule,
            nodeAfter: curNode,
            stackBefore: stackBefore,
            stackAfter: cloneStack(stack),
            transitionType: 'reject',
            edgeId: null,
            epsilonEdgeId: null,
            edgesTraversed: [],
            status: 'fail',
            titleZh: '规则内撞墙：期望闭合引号 "',
            detailZh:
              'unit_close 仅允许闭合引号 " (0x22)，读入 ' +
              bInfo.hex +
              ' (' +
              bInfo.charHint +
              ') 无法推进，判非法。'
          });
          break;
        }
      } else if (curNode === 'unit_end') {
        // Epsilon pop back to root_after_unit, then match '}' (0x7D)
        var poppedStack = stackBefore.slice(0, -1);
        if (b === 0x7d) {
          curRule = 'root';
          curNode = 'root_end';
          stack = poppedStack;
          steps.push({
            stepIndex: i,
            byteHex: bInfo.hex,
            byteDec: b,
            charLabel: bInfo.charHint,
            ruleBefore: ruleBefore,
            nodeBefore: nodeBefore,
            ruleAfter: curRule,
            nodeAfter: curNode,
            stackBefore: stackBefore,
            stackAfter: cloneStack(stack),
            transitionType: 'pop_and_byte',
            edgeId: 'e_root_brace',
            epsilonEdgeId: 'e_pop_root',
            edgesTraversed: ['e_pop_root', 'e_root_brace'],
            status: 'pass',
            titleZh: '弹栈回 root 并闭合外层 }',
            detailZh:
              'unit 到达终点触发 ε 弹栈（弹出返回地址，栈归空）回到 root_after_unit，随即读入 0x7D (}) 沿 e_root_brace 抵达 root_end！'
          });
        } else {
          curRule = 'root';
          curNode = 'root_after_unit';
          stack = poppedStack;
          failedVerdict = 'reject_after_pop';
          failReasonZh =
            '弹栈后撞墙：前 3 步顺利走完 unit 并弹栈回到 root，但第 ' +
            (i + 1) +
            ' 步读到 ' +
            bInfo.hex +
            ' (' +
            bInfo.charHint +
            ')，而 root 正在等待闭合 } (0x7D)，判非法。';
          steps.push({
            stepIndex: i,
            byteHex: bInfo.hex,
            byteDec: b,
            charLabel: bInfo.charHint,
            ruleBefore: ruleBefore,
            nodeBefore: nodeBefore,
            ruleAfter: curRule,
            nodeAfter: curNode,
            stackBefore: stackBefore,
            stackAfter: cloneStack(stack),
            transitionType: 'pop_and_reject',
            edgeId: null,
            epsilonEdgeId: 'e_pop_root',
            edgesTraversed: ['e_pop_root'],
            status: 'fail',
            titleZh: '弹栈后撞墙：root 期待 } 却读到 ' + bInfo.charHint,
            detailZh:
              'unit 结束并成功 ε 弹栈回到 root_after_unit（栈归空），但外层对象只接受 0x7D (})，读入 ' +
              bInfo.hex +
              ' (' +
              bInfo.charHint +
              ') 撞墙拦截！'
          });
          break;
        }
      } else if (curNode === 'root_end') {
        failedVerdict = 'reject_after_pop';
        failReasonZh =
          '多余尾随字节：第 ' +
          i +
          ' 步已完成整个 root 规则闭合 }，第 ' +
          (i + 1) +
          ' 步多出非法尾随字节 ' +
          bInfo.hex +
          ' (' +
          bInfo.charHint +
          ')，判非法。';
        steps.push({
          stepIndex: i,
          byteHex: bInfo.hex,
          byteDec: b,
          charLabel: bInfo.charHint,
          ruleBefore: ruleBefore,
          nodeBefore: nodeBefore,
          ruleAfter: curRule,
          nodeAfter: curNode,
          stackBefore: stackBefore,
          stackAfter: cloneStack(stack),
          transitionType: 'reject_trailing',
          edgeId: null,
          epsilonEdgeId: null,
          edgesTraversed: [],
          status: 'fail',
          titleZh: '闭合后多余字节：' + bInfo.charHint,
          detailZh:
            'PDA 已到达 root_end 终点且调用栈为空，不再接受任何后续字节；读入 ' +
            bInfo.hex +
            ' (' +
            bInfo.charHint +
            ') 撞墙拦截。'
        });
        break;
      }
    }

    var verdict;
    var summaryZh;
    var isAllowed;

    if (failedVerdict) {
      verdict = failedVerdict;
      isAllowed = false;
      summaryZh = failReasonZh;
    } else if (curNode === 'root_end' && stack.length === 0) {
      verdict = 'accept_complete';
      isAllowed = true;
      summaryZh =
        '完整通过并闭合：全部 ' +
        bytes.length +
        ' 个字节依次走通，完成 unit 子规则并弹栈闭合外层 root 对象 }，Token 合法放行！';
    } else {
      verdict = 'accept_prefix';
      isAllowed = true;
      var waitingHint =
        curNode === 'unit_val'
          ? '等待枚举字符 C 或 F'
          : curNode === 'unit_close'
            ? '等待闭合引号 "'
            : curNode === 'unit_end'
              ? '已完成 unit，等待下一步弹栈后输出 }'
              : '等待后续合法字节';
      summaryZh =
        '合法半截前缀：手头 ' +
        bytes.length +
        ' 个字节全部走通、未撞墙（当前停在 ' +
        curNode +
        '，' +
        waitingHint +
        '），放行并留给后续 token 接着走。';
    }

    return {
      input: input,
      bytes: bytes,
      initialState: {
        rule: 'root',
        node: 'root_call_unit',
        stack: []
      },
      verdict: verdict,
      isAllowed: isAllowed,
      summaryZh: summaryZh,
      steps: steps
    };
  }

  /* =========================================================================
   * 5. Exact Paper Benchmarks (Screens 3 & 4)
   *    100% aligned with MLSys 2025 paper & blog post numbers
   * ========================================================================= */
  var BENCHMARKS = {
    vocabFunnel: {
      model: 'Llama-3.1-8B',
      grammar: '通用 JSON CFG',
      totalVocab: 128000,
      contextIndependent: 126866,
      contextIndependentPct: 99.11,
      contextIndependentLabel: '>99%',
      contextDependentInitial: 1134,
      contextDependentInitialPct: 0.89,
      contextDependentInitialLabel: '<1%',
      contextDependentAfterExpansion: 120,
      contextDependentAfterExpansionPct: 0.094,
      contextExpansionReductionPct: 89.4,
      contextExpansionReductionLabel: '-90%',
      cacheMemory: {
        naiveBitsetMB: 160,
        adaptiveCacheMB: 0.46,
        reductionPct: 99.7,
        reductionLabel: '-99.7%',
        nodeDistributions: [
          {
            id: 'accept_heavy',
            nameZh: 'Accept-heavy（几乎全合法）',
            exampleZh: '例如 JSON 字符串内部节点',
            strategyZh: '仅存极短黑名单（拒绝列表）',
            detailZh: '绝大多数字符/汉字都合法，只需记录裸换行等极少数黑名单 token。'
          },
          {
            id: 'reject_heavy',
            nameZh: 'Reject-heavy（几乎全非法）',
            exampleZh: '例如刚写完对象 Key 只能接 :',
            strategyZh: '仅存极短白名单（允许列表）',
            detailZh: '绝大部分词表都会撞墙，只需存少数允许的标点/空白白名单。'
          },
          {
            id: 'balanced',
            nameZh: 'Balanced（分布均衡）',
            exampleZh: '极少数高分支节点',
            strategyZh: '保留完整 128k 位图（Bitset）',
            detailZh: '此类节点占比极低，整体总缓存仍稳定在 0.46 MB。'
          }
        ]
      }
    },
    ablation: {
      model: 'Llama-3.1-8B',
      dataset: '单通用 JSON CFG（论文 §5.4 消融口径）',
      totalSpeedupLabel: '3,654×',
      scopeNoteZh:
        '注：消融表为单通用 JSON CFG 口径（最终 18 μs）；主实验 Figure 9 在 JSON Schema / CFG JSON 综合基准上的单步延迟为 36 μs。',
      stages: [
        {
          id: 'baseline',
          label: 'PDA Baseline',
          shortLabel: 'Baseline',
          latencyMs: 65.776,
          latencyUs: 65776,
          stepSpeedup: 1.0,
          cumulativeSpeedup: 1.0,
          highlight: false,
          summaryZh: '每步对 128k 全词表暴力试走 PDA，耗时比 GPU 算一步前向还慢。',
          layerZh: '无优化基线'
        },
        {
          id: 'node_merging',
          label: '+ Node Merging',
          shortLabel: '+Node Merging',
          latencyMs: 38.28,
          latencyUs: 38280,
          stepSpeedup: 1.72,
          cumulativeSpeedup: 1.72,
          highlight: false,
          summaryZh: '合并同一节点下匹配相同字节的重复出边，并消去冗余 ε 空跳转。',
          layerZh: '图结构瘦身'
        },
        {
          id: 'adaptive_cache',
          label: '+ Adaptive Token Mask Cache',
          shortLabel: '+Mask Cache',
          latencyMs: 0.154,
          latencyUs: 154,
          stepSpeedup: 248.6,
          stepSpeedupLabel: '248.6×',
          cumulativeSpeedup: 427.1,
          highlight: true,
          summaryZh:
            '最核心的一刀（单级 248.6× 加速）：动静分离，离线预计算 >99% 上下文无关 token（126,866 个），推理时直接抄模板，仅对 1,134 个跨界 token 现场查栈；自适应稀疏存储将缓存从 160 MB 压至 0.46 MB（-99.7%）。',
          layerZh: '动静分离（核心）'
        },
        {
          id: 'rule_inlining',
          label: '+ Rule Inlining',
          shortLabel: '+Rule Inlining',
          latencyMs: 0.035,
          latencyUs: 35,
          stepSpeedup: 4.4,
          cumulativeSpeedup: 1879.3,
          highlight: false,
          summaryZh: '把不再引用子规则的小规则直接内联展平进父规则，减少栈跳转，同时放大上下文静态视野。',
          layerZh: '图结构瘦身'
        },
        {
          id: 'context_expansion',
          label: '+ Context Expansion',
          shortLabel: '+Context Exp.',
          latencyMs: 0.018,
          latencyUs: 18,
          stepSpeedup: 1.94,
          cumulativeSpeedup: 3654.2,
          highlight: true,
          summaryZh:
            '编译期沿父规则向外“偷瞄一步”汇总门外合法后缀，提前筛掉 a"b 这类“出门必死”的跨界 token，运行时待查词表再砍 90%（1,134 → 120）。',
          layerZh: '静态门外过滤'
        }
      ]
    },
    mainBench: {
      maskLatencyUs: [
        {
          id: 'json',
          label: 'JSON Schema / CFG JSON',
          latencyUs: 36,
          latencyMs: 0.036,
          comparisonZh: '较 Outlines / llama.cpp-Grammar 最高 ~3× 加速'
        },
        {
          id: 'xml',
          label: 'XML',
          latencyUs: 52,
          latencyMs: 0.052,
          comparisonZh: '复杂嵌套 CFG 较早期方案超过 100× 加速'
        },
        {
          id: 'python_dsl',
          label: 'Python DSL',
          latencyUs: 191,
          latencyMs: 0.191,
          comparisonZh: '复杂编程语言文法较早期方案超过 100× 加速'
        }
      ],
      serving: {
        mlcLlm: {
          engine: 'MLC-LLM',
          hardware: 'H100',
          batchSize: 16,
          baselineTpotMs: 9.0,
          xgrammarTpotMinMs: 9.1,
          xgrammarTpotMaxMs: 9.2,
          displayRange: '9.1–9.2 ms',
          summaryZh: 'MLC-LLM (H100, Batch=16)：开启 XGrammar TPOT 为 9.1–9.2 ms vs 关闭 9.0 ms，几乎零额外开销。'
        },
        sglang: {
          engine: 'SGLang',
          hardware: 'H100',
          baselineTpotMs: 6.8,
          jumpForwardTpotMs: 5.4,
          reductionMs: 1.4,
          speedupPct: 20.6,
          summaryZh: 'SGLang + Jump-forward decoding：自动跳过语法唯一确定的固定片段，TPOT 从 6.8 ms 降至 5.4 ms。'
        }
      },
      accuracy: [
        {
          id: 'function_calling',
          taskZh: 'Function Calling 语法正确率',
          beforePct: 62,
          afterPct: 100
        },
        {
          id: 'xml_gen',
          taskZh: 'XML 生成语法正确率',
          beforePct: 80,
          afterPct: 100
        }
      ],
      errataNoteZh:
        '论文阅读勘误备忘：原论文 arXiv v1 版本的 Abstract 中的 "reduce the number of context-independent tokens" 和 Conclusion 中的 "prechecks the context-dependent tokens" 属于作者笔误；结合正文 §3.1 与 §3.2 的推导和实验，准确含义应为：预计算 context-independent tokens，并通过上下文扩展减少 context-dependent tokens。'
    }
  };

  /* =========================================================================
   * 6. Persistent Execution Stack & Lexicographical Trie Pruning (Screen 3)
   *    Tokens (sorted lexicographically):
   *      ",   ":   ":    ": "   "]   "}
   *    Context modes:
   *      'object_value' | 'array_element' | 'object_key'
   * ========================================================================= */
  var TRIE_CONTEXTS = {
    object_value: {
      mode: 'object_value',
      labelZh: '对象值结束（期待 , 或 }）',
      prefixExample: '{"name": "Ali',
      expectedChars: [',', '}'],
      expectedZh: '闭合 " 弹栈回 JSON 对象后，外层只允许接 ,（下个字段）或 }（闭合对象）'
    },
    array_element: {
      mode: 'array_element',
      labelZh: '数组元素结束（期待 , 或 ]）',
      prefixExample: '["Ali',
      expectedChars: [',', ']'],
      expectedZh: '闭合 " 弹栈回 JSON 数组后，外层只允许接 ,（下个元素）或 ]（闭合数组）'
    },
    object_key: {
      mode: 'object_key',
      labelZh: '对象 Key 结束（期待 :）',
      prefixExample: '{"name',
      expectedChars: [':'],
      expectedZh: '闭合 " 弹栈回对象 Key 位置后，必须接 :（其后可接空格与字符串开引号 "）'
    }
  };

  /**
   * Simulate persistent stack commit tree & lexicographical Trie pruning.
   * @param {'object_value'|'array_element'|'object_key'} [contextMode='object_value']
   */
  function simulateTriePruning(contextMode) {
    var mode = TRIE_CONTEXTS[contextMode] ? contextMode : 'object_value';
    var ctx = TRIE_CONTEXTS[mode];

    var commaPass = mode === 'object_value' || mode === 'array_element';
    var colonPass = mode === 'object_key';
    var rbracketPass = mode === 'array_element';
    var rbracePass = mode === 'object_value';

    var commits = [
      {
        id: 'c_root',
        parentId: null,
        depth: 0,
        char: 'string',
        display: 'string 内部',
        prefix: '',
        token: null,
        isRollbackAnchor: false,
        status: 'pass',
        checked: false,
        noteZh: '公共历史栈帧：位于 string 规则内部，所有候选 token 共享此父指针（零深拷贝）。'
      },
      {
        id: 'c_quote',
        parentId: 'c_root',
        depth: 1,
        char: '"',
        display: '"',
        prefix: '"',
        token: null,
        isRollbackAnchor: true,
        status: 'pass',
        checked: true,
        noteZh: '闭合引号与弹栈只执行 1 次；后续分支只需 O(1) 将栈顶指针退回此 Commit。'
      },
      {
        id: 'c_comma',
        parentId: 'c_quote',
        depth: 2,
        char: ',',
        display: ',',
        prefix: '",',
        token: '",',
        isRollbackAnchor: false,
        status: commaPass ? 'pass' : 'fail',
        checked: true,
        noteZh: commaPass
          ? '外层允许逗号 , 分隔下一项，Token ", 合法放行。'
          : '对象 Key 后面必须接 :，不允许直接跟逗号 ,，撞墙拦截。'
      },
      {
        id: 'c_colon',
        parentId: 'c_quote',
        depth: 2,
        char: ':',
        display: ':',
        prefix: '":',
        token: '":',
        isRollbackAnchor: false,
        status: colonPass ? 'pass' : 'fail',
        checked: true,
        noteZh: colonPass
          ? 'Key 后合法接冒号 :，Token ": 放行，并继续沿此 Commit 深入检查子分支。'
          : '当前并非 Key 位置，不允许接 ":"，立刻撞墙并剪掉整棵 ":" 子树！'
      },
      {
        id: 'c_colon_sp',
        parentId: 'c_colon',
        depth: 3,
        char: ' ',
        display: '␣',
        prefix: '": ',
        token: '": ',
        isRollbackAnchor: false,
        status: colonPass ? 'pass' : 'pruned',
        checked: colonPass,
        noteZh: colonPass
          ? '复用 ": 栈帧，仅多检查 1 个空格字符即判定 ": ␣ 合法。'
          : '父分支 ":" 已撞墙，整条子树直接剪枝跳过（0 字符检查）。'
      },
      {
        id: 'c_colon_sp_q',
        parentId: 'c_colon_sp',
        depth: 4,
        char: '"',
        display: '"',
        prefix: '": "',
        token: '": "',
        isRollbackAnchor: false,
        status: colonPass ? 'pass' : 'pruned',
        checked: colonPass,
        noteZh: colonPass
          ? '复用 ": ␣ 栈帧，检查字符串值开引号 "，判定 ": " 合法。'
          : '父分支 ":" 已撞墙，整条子树直接剪枝跳过（0 字符检查）。'
      },
      {
        id: 'c_rbracket',
        parentId: 'c_quote',
        depth: 2,
        char: ']',
        display: ']',
        prefix: '"]',
        token: '"]',
        isRollbackAnchor: false,
        status: rbracketPass ? 'pass' : 'fail',
        checked: true,
        noteZh: rbracketPass
          ? '外层是数组，闭合 ] 合法放行。'
          : '外层并非数组，不允许闭合 ]，撞墙拦截。'
      },
      {
        id: 'c_rbrace',
        parentId: 'c_quote',
        depth: 2,
        char: '}',
        display: '}',
        prefix: '"}',
        token: '"}',
        isRollbackAnchor: false,
        status: rbracePass ? 'pass' : 'fail',
        checked: true,
        noteZh: rbracePass
          ? '外层是 JSON 对象值，闭合 } 合法放行。'
          : mode === 'array_element'
            ? '外层是数组而非对象，不允许闭合 }，撞墙拦截。'
            : '刚写完 Key 尚未给出 Value，不能直接用 } 闭合对象，撞墙拦截。'
      }
    ];

    var tokens = [
      {
        index: 0,
        token: '",',
        display: '",',
        commitId: 'c_comma',
        status: commaPass ? 'pass' : 'fail',
        naiveChars: 2,
        actualChars: 1, // shared '"' counted once at root commit
        prunedBy: null,
        reasonZh: commaPass ? '闭合字符串后接逗号合法' : 'Key 后不可直接接逗号'
      },
      {
        index: 1,
        token: '":',
        display: '":',
        commitId: 'c_colon',
        status: colonPass ? 'pass' : 'fail',
        naiveChars: 2,
        actualChars: 1,
        prunedBy: null,
        reasonZh: colonPass ? 'Key 后接冒号合法' : '非 Key 位置禁止接冒号，触发子树剪枝'
      },
      {
        index: 2,
        token: '": ',
        display: '":␣',
        commitId: 'c_colon_sp',
        status: colonPass ? 'pass' : 'pruned',
        naiveChars: 3,
        actualChars: colonPass ? 1 : 0,
        prunedBy: colonPass ? null : 'c_colon',
        reasonZh: colonPass ? '复用 ": 栈帧，冒号后空格合法' : '被 ":" 分支剪枝跳过（免检）'
      },
      {
        index: 3,
        token: '": "',
        display: '":␣"',
        commitId: 'c_colon_sp_q',
        status: colonPass ? 'pass' : 'pruned',
        naiveChars: 4,
        actualChars: colonPass ? 1 : 0,
        prunedBy: colonPass ? null : 'c_colon',
        reasonZh: colonPass ? '复用 ":␣ 栈帧，开启字符串值合法' : '被 ":" 分支剪枝跳过（免检）'
      },
      {
        index: 4,
        token: '"]',
        display: '"]',
        commitId: 'c_rbracket',
        status: rbracketPass ? 'pass' : 'fail',
        naiveChars: 2,
        actualChars: 1,
        prunedBy: null,
        reasonZh: rbracketPass ? '闭合数组合法' : '外层非数组，禁止 ]'
      },
      {
        index: 5,
        token: '"}',
        display: '"}',
        commitId: 'c_rbrace',
        status: rbracePass ? 'pass' : 'fail',
        naiveChars: 2,
        actualChars: 1,
        prunedBy: null,
        reasonZh: rbracePass ? '闭合 JSON 对象合法' : '当前位置禁止 }'
      }
    ];

    // Build step-by-step DFS trace for interactive animation
    var trace = [];
    var checkedSoFar = 0;

    function pushStep(step) {
      step.stepIndex = trace.length;
      step.checkedSoFar = checkedSoFar;
      trace.push(step);
    }

    // Step 0: shared '"' commit
    checkedSoFar += 1;
    pushStep({
      action: 'advance',
      commitId: 'c_quote',
      rollbackTo: null,
      activePath: ['c_root', 'c_quote'],
      token: null,
      status: 'pass',
      charChecked: '"',
      titleZh: '共享公共前缀 "（闭合引号并弹栈）',
      detailZh: '在持久化栈中新建 Commit "，所有 6 个以 " 开头的候选 token 共享这一步结果，永不重算。'
    });

    // Step 1: ",
    checkedSoFar += 1;
    pushStep({
      action: 'advance',
      commitId: 'c_comma',
      rollbackTo: null,
      activePath: ['c_root', 'c_quote', 'c_comma'],
      token: '",',
      status: commaPass ? 'pass' : 'fail',
      charChecked: ',',
      titleZh: '检查 ", → ' + (commaPass ? '通过' : '撞墙'),
      detailZh: commaPass
        ? '从 Commit " 分叉检查 ,，外层允许逗号分隔，判定 ", 合法。'
        : '从 Commit " 分叉检查 ,，对象 Key 后不可接逗号，判定 ", 非法。'
    });

    // Step 2: rollback to " and check ":
    checkedSoFar += 1;
    pushStep({
      action: 'rollback_and_advance',
      commitId: 'c_colon',
      rollbackTo: 'c_quote',
      activePath: ['c_root', 'c_quote', 'c_colon'],
      token: '":',
      status: colonPass ? 'pass' : 'fail',
      charChecked: ':',
      titleZh: 'O(1) 回退至 "，检查 ": → ' + (colonPass ? '通过' : '撞墙并剪枝'),
      detailZh: colonPass
        ? '栈顶指针 O(1) 退回 Commit "，检查 : 通过！保留该节点继续深度优先检查子节点。'
        : '栈顶指针 O(1) 退回 Commit "，检查 : 撞墙！标记整棵 ":" 子树失效。'
    });

    // Step 3 & 4: ": " and ": \""
    if (colonPass) {
      checkedSoFar += 1;
      pushStep({
        action: 'advance',
        commitId: 'c_colon_sp',
        rollbackTo: null,
        activePath: ['c_root', 'c_quote', 'c_colon', 'c_colon_sp'],
        token: '": ',
        status: 'pass',
        charChecked: ' ',
        titleZh: '复用 ": 栈帧，检查 ":␣ → 通过',
        detailZh: '无需重走 " 与 :，直接在 Commit : 后追加检查空格 ␣，合法放行。'
      });

      checkedSoFar += 1;
      pushStep({
        action: 'advance',
        commitId: 'c_colon_sp_q',
        rollbackTo: null,
        activePath: ['c_root', 'c_quote', 'c_colon', 'c_colon_sp', 'c_colon_sp_q'],
        token: '": "',
        status: 'pass',
        charChecked: '"',
        titleZh: '复用 ":␣ 栈帧，检查 ":␣" → 通过',
        detailZh: '继续向下检查值开引号 "，合法放行。'
      });
    } else {
      pushStep({
        action: 'prune',
        commitId: 'c_colon_sp',
        prunedCommitIds: ['c_colon_sp', 'c_colon_sp_q'],
        rollbackTo: 'c_quote',
        activePath: ['c_root', 'c_quote'],
        token: '":  / ": "',
        status: 'pruned',
        charChecked: null,
        titleZh: '整枝剪枝：直接跳过 ":␣ 与 ":␣"（省去 7 次朴素检查）',
        detailZh: '因为父节点 ":" 已判定非法，字典序紧随其后的 ":␣" 与 ":␣\"" 全部跳过，0 字符开销！'
      });
    }

    // Step: rollback to " and check "]
    checkedSoFar += 1;
    pushStep({
      action: 'rollback_and_advance',
      commitId: 'c_rbracket',
      rollbackTo: 'c_quote',
      activePath: ['c_root', 'c_quote', 'c_rbracket'],
      token: '"]',
      status: rbracketPass ? 'pass' : 'fail',
      charChecked: ']',
      titleZh: 'O(1) 回退至 "，检查 "] → ' + (rbracketPass ? '通过' : '撞墙'),
      detailZh: rbracketPass
        ? '栈顶指针 O(1) 退回 Commit "，检查 ] 命中数组闭合规则，放行！'
        : '栈顶指针 O(1) 退回 Commit "，检查 ] 与当前外层结构不匹配，拦截。'
    });

    // Step: rollback to " and check "}
    checkedSoFar += 1;
    pushStep({
      action: 'rollback_and_advance',
      commitId: 'c_rbrace',
      rollbackTo: 'c_quote',
      activePath: ['c_root', 'c_quote', 'c_rbrace'],
      token: '"}',
      status: rbracePass ? 'pass' : 'fail',
      charChecked: '}',
      titleZh: 'O(1) 回退至 "，检查 "} → ' + (rbracePass ? '通过' : '撞墙'),
      detailZh: rbracePass
        ? '栈顶指针 O(1) 退回 Commit "，检查 } 命中对象闭合规则，放行！'
        : '栈顶指针 O(1) 退回 Commit "，检查 } 与当前外层结构不匹配，拦截。'
    });

    var naiveCharChecks = 15; // 2 + 2 + 3 + 4 + 2 + 2
    var actualCharChecks = checkedSoFar; // 5 for object_value/array_element (33.3%), 7 for object_key (46.7%)
    var savedCharChecks = naiveCharChecks - actualCharChecks;
    var checkedRatioPct = Math.round((actualCharChecks / naiveCharChecks) * 1000) / 10;
    var savedPct = Math.round((savedCharChecks / naiveCharChecks) * 1000) / 10;

    return {
      contextMode: mode,
      contextLabelZh: ctx.labelZh,
      prefixExample: ctx.prefixExample,
      expectedChars: ctx.expectedChars.slice(),
      expectedZh: ctx.expectedZh,
      rollbackTarget: {
        commitId: 'c_quote',
        char: '"',
        labelZh: 'O(1) 回滚锚点：Commit "'
      },
      commits: commits,
      tokens: tokens,
      trace: trace,
      stats: {
        naiveCharChecks: naiveCharChecks,
        actualCharChecks: actualCharChecks,
        savedCharChecks: savedCharChecks,
        checkedRatioPct: checkedRatioPct,
        savedPct: savedPct,
        paperVocabCheckedPct: 30,
        summaryZh:
          '本例仅需检查 ' +
          actualCharChecks +
          ' / ' +
          naiveCharChecks +
          ' 字符步（降至 ' +
          checkedRatioPct +
          '%，省去 ' +
          savedPct +
          '%）；全词表预处理实测检查字符数降至 ~30%。'
      }
    };
  }

  /* =========================================================================
   * 7. Coding Agent ECMA-404 JSON String Analyzer (Screen 4)
   * ========================================================================= */
  var CODING_AGENT_PRESETS = [
    {
      id: 'preset_py_all',
      labelZh: '综合坑点（引号 + 换行 + 正则 + 中文）',
      toolName: 'edit_file',
      code:
        '# 校验用户编号（中文 UTF-8 注释）\n' +
        'def parse_uid(text):\n' +
        '    m = re.search(r"\\d+", text)\n' +
        '    print("hello", m.group(0) if m else "none")'
    },
    {
      id: 'preset_py_regex',
      labelZh: '正则反斜杠陷阱（\\d / \\w / \\s）',
      toolName: 'edit_file',
      code: 'pattern = re.compile(r"^\\d{4}-\\w+\\s+\\p{L}$")'
    },
    {
      id: 'preset_py_quotes',
      labelZh: '未转义引号复合 Token',
      toolName: 'edit_file',
      code: 'def greet(name):\n    print("hello " + name)\n    return "完成"'
    },
    {
      id: 'preset_py_utf8',
      labelZh: '多字节 UTF-8 中文日志',
      toolName: 'edit_file',
      code: 'log_msg = "状态正常：字节级PDA无惧BPE截断"'
    }
  ];

  var VALID_JSON_ESCAPES = {
    '"': true,
    '\\': true,
    '/': true,
    b: true,
    f: true,
    n: true,
    r: true,
    t: true,
    u: true
  };

  function isHexDigit(ch) {
    return /^[0-9a-fA-F]$/.test(ch);
  }

  function escapeControlForJson(codePoint) {
    if (codePoint === 0x0a) return '\\n';
    if (codePoint === 0x0d) return '\\r';
    if (codePoint === 0x09) return '\\t';
    if (codePoint === 0x08) return '\\b';
    if (codePoint === 0x0c) return '\\f';
    var hex = codePoint.toString(16).toUpperCase();
    while (hex.length < 4) hex = '0' + hex;
    return '\\u' + hex;
  }

  /**
   * Analyze a raw code snippet that a Coding Agent wants to emit inside a JSON string value.
   * Demonstrates how XGrammar enforces ECMA-404 byte-level constraints before sampling.
   * @param {string} codeStr
   */
  function analyzeCodingAgentJson(codeStr) {
    var input = codeStr == null ? '' : String(codeStr);
    var chars = Array.from(input);
    var segments = [];
    var issues = [];
    var utf8Chars = [];

    var rawNewlineCount = 0;
    var rawControlCount = 0;
    var unescapedQuoteCount = 0;
    var invalidEscapeCount = 0;
    var validEscapeCount = 0;
    var utf8CharCount = 0;

    var asciiBuffer = '';

    function flushAscii() {
      if (!asciiBuffer) return;
      segments.push({
        index: segments.length,
        raw: asciiBuffer,
        displayRaw: asciiBuffer,
        kind: 'safe_ascii',
        severity: 'allowed',
        blockedTokenExample: null,
        forcedSafeToken: asciiBuffer,
        bytes: toUtf8Bytes(asciiBuffer),
        stageZh: '上下文无关放行（Accept-heavy 字符串体）',
        titleZh: '安全 ASCII 片段',
        detailZh: '合法 JSON 字符串字符，走离线缓存模板直接放行。'
      });
      asciiBuffer = '';
    }

    for (var i = 0; i < chars.length; i++) {
      var ch = chars[i];
      var cp = ch.codePointAt(0);

      // 1. Raw control characters (0x00 - 0x1F), notably raw newline 0x0A
      if (cp < 0x20) {
        flushAscii();
        var forced = escapeControlForJson(cp);
        var bList = toUtf8Bytes(ch);
        rawControlCount++;
        if (cp === 0x0a) rawNewlineCount++;

        var ctrlSeg = {
          index: segments.length,
          raw: ch,
          displayRaw: cp === 0x0a ? '↵ (0x0A)' : bList[0].charHint + ' (' + bList[0].hex + ')',
          kind: 'raw_control',
          severity: 'blocked',
          blockedTokenExample: cp === 0x0a ? '裸换行 0x0A' : '裸控制符 ' + bList[0].hex,
          forcedSafeToken: forced,
          bytes: bList,
          stageZh: '预处理直接拒绝（Context-Independent Reject）',
          titleZh: cp === 0x0a ? '拦截裸换行符 0x0A → 强制 ' + forced : '拦截裸控制字符 ' + bList[0].hex + ' → 强制 ' + forced,
          detailZh:
            'ECMA-404 严禁 JSON 字符串内出现未转义控制字符（0x00–0x1F）。XGrammar 离线掩码直接将 ' +
            bList[0].hex +
            ' 拉黑，迫使模型输出转义序列 ' +
            forced +
            '。'
        };
        segments.push(ctrlSeg);
        issues.push(ctrlSeg);
        continue;
      }

      // 2. Unescaped double quote '"' (0x22)
      if (ch === '"') {
        flushAscii();
        unescapedQuoteCount++;
        // Show realistic BPE compound token context around the quote
        var prevSnippet = chars.slice(Math.max(0, i - 5), i).join('').replace(/\n/g, '');
        var nextSnippet = chars.slice(i + 1, Math.min(chars.length, i + 6)).join('').replace(/\n/g, '');
        var compoundExample = (prevSnippet.slice(-4) || '') + '"' + (nextSnippet.slice(0, 5) || '');

        var quoteSeg = {
          index: segments.length,
          raw: '"',
          displayRaw: '"',
          kind: 'unescaped_quote',
          severity: 'blocked',
          blockedTokenExample: compoundExample,
          forcedSafeToken: '\\"',
          bytes: toUtf8Bytes('"'),
          stageZh: 'Context Expansion 拦截未转义 " 复合 Token',
          titleZh: '拦截未转义双引号 " → 强制 \\"',
          detailZh:
            '若模型尝试吐出未转义的 "' +
            (nextSnippet ? '（如复合 token ' + compoundExample + '）' : '') +
            '，PDA 会把 " 当成 JSON 字符串闭合，Context Expansion 发现门外紧跟非法字符直接拦截，迫使改输出 \\"。'
        };
        segments.push(quoteSeg);
        issues.push(quoteSeg);
        continue;
      }

      // 3. Backslash escape sequences (\d, \w, etc. vs valid ECMA-404 escapes)
      if (ch === '\\') {
        flushAscii();
        var nextCh = i + 1 < chars.length ? chars[i + 1] : null;
        if (nextCh === null) {
          invalidEscapeCount++;
          var trailSeg = {
            index: segments.length,
            raw: '\\',
            displayRaw: '\\ (末尾悬空)',
            kind: 'invalid_escape',
            severity: 'blocked',
            blockedTokenExample: '\\',
            forcedSafeToken: '\\\\',
            bytes: toUtf8Bytes('\\'),
            stageZh: '字节级 PDA 转义态拦截',
            titleZh: '拦截孤立反斜杠 \\ → 强制 \\\\',
            detailZh: '末尾孤立反斜杠会将闭合引号误转义，必须双转义为 \\\\。'
          };
          segments.push(trailSeg);
          issues.push(trailSeg);
          continue;
        }

        var isValidEsc = false;
        var escRaw = '\\' + nextCh;
        var advanceBy = 1;

        if (nextCh === 'u') {
          var hexPart = chars.slice(i + 2, i + 6).join('');
          if (hexPart.length === 4 && /^[0-9a-fA-F]{4}$/.test(hexPart)) {
            isValidEsc = true;
            escRaw = '\\u' + hexPart;
            advanceBy = 5;
          }
        } else if (VALID_JSON_ESCAPES[nextCh]) {
          isValidEsc = true;
        }

        if (!isValidEsc) {
          invalidEscapeCount++;
          var forcedEsc = '\\\\' + nextCh;
          var invSeg = {
            index: segments.length,
            raw: escRaw,
            displayRaw: escRaw,
            kind: 'invalid_escape',
            severity: 'blocked',
            blockedTokenExample: escRaw,
            forcedSafeToken: forcedEsc,
            bytes: toUtf8Bytes(escRaw),
            stageZh: 'PDA 转义状态直接拦截非法转义',
            titleZh: '拦截非法 JSON 转义 ' + escRaw + ' → 强制 ' + forcedEsc,
            detailZh:
              'ECMA-404 只允许 \\" \\\\ \\/ \\b \\f \\n \\r \\t \\uXXXX；正则/路径里的 ' +
              escRaw +
              ' 在采样前直接被拦截，迫使模型双转义为 ' +
              forcedEsc +
              '。'
          };
          segments.push(invSeg);
          issues.push(invSeg);
          i += advanceBy;
          continue;
        } else {
          validEscapeCount++;
          var valSeg = {
            index: segments.length,
            raw: escRaw,
            displayRaw: escRaw,
            kind: 'valid_escape',
            severity: 'valid_escape',
            blockedTokenExample: null,
            forcedSafeToken: '\\\\' + escRaw.slice(1),
            bytes: toUtf8Bytes(escRaw),
            stageZh: 'JSON 语法合法转义（但注意业务语义）',
            titleZh: '合法 JSON 转义序列 ' + escRaw,
            detailZh:
              escRaw +
              ' 本身符合 ECMA-404 语法会被放行；若代码字面需要保留反斜杠（如 Python 源码里要写 \\n），需靠模型/Prompt 决定是否双转义（只保语法，不保语义）。'
          };
          segments.push(valSeg);
          i += advanceBy;
          continue;
        }
      }

      // 4. Multi-byte UTF-8 characters (e.g. Chinese comments)
      if (cp > 0x7f) {
        flushAscii();
        var utfBytes = toUtf8Bytes(ch);
        utf8CharCount++;
        var hexChain = utfBytes.map(function (x) { return x.hex; }).join(' → ');
        var rangeChain =
          utfBytes.length === 2
            ? '[0xC2–0xDF] → [0x80–0xBF]'
            : utfBytes.length === 3
              ? '[0xE0–0xEF] → [0x80–0xBF] → [0x80–0xBF]'
              : '[0xF0–0xF4] → [0x80–0xBF] × 3';
        var utfSeg = {
          index: segments.length,
          raw: ch,
          displayRaw: ch,
          kind: 'utf8_multibyte',
          severity: 'utf8_safe',
          blockedTokenExample: null,
          forcedSafeToken: ch,
          bytes: utfBytes,
          hexChain: hexChain,
          rangeChain: rangeChain,
          stageZh: '字节级 PDA 按 UTF-8 状态链安全放行',
          titleZh: 'UTF-8 多字节字符“' + ch + '”安全放行',
          detailZh:
            '字节序列 ' +
            hexChain +
            ' 匹配字节状态链 ' +
            rangeChain +
            '；即便被 BPE 拦腰截断也不会误杀。'
        };
        segments.push(utfSeg);
        utf8Chars.push(utfSeg);
        continue;
      }

      asciiBuffer += ch;
    }

    flushAscii();

    var safeJsonLiteral = JSON.stringify(input);
    var jsonWrappedExample = JSON.stringify(
      {
        tool: 'edit_file',
        new_code: input
      },
      null,
      2
    );

    return {
      input: input,
      safeJsonLiteral: safeJsonLiteral,
      jsonWrappedExample: jsonWrappedExample,
      segments: segments,
      issues: issues,
      utf8Chars: utf8Chars,
      stats: {
        totalChars: chars.length,
        totalBytes: toUtf8Bytes(input).length,
        blockedCount: issues.length,
        rawNewlineCount: rawNewlineCount,
        rawControlCount: rawControlCount,
        unescapedQuoteCount: unescapedQuoteCount,
        invalidEscapeCount: invalidEscapeCount,
        validEscapeCount: validEscapeCount,
        utf8CharCount: utf8CharCount,
        jsonValidAfterXGrammar: true
      },
      boundaryNoteZh:
        '边界提示：XGrammar 只保语法，不保语义。它能确保输出 100% 通过 JSON.parse，但字段名是否对齐 Prompt、代码逻辑转义是否符合预期，仍需模型能力与上层校验兜底。'
    };
  }

  /* =========================================================================
   * Export API on window.XGrammarEngine (and globalThis / CommonJS for tests)
   * ========================================================================= */
  var XGrammarEngine = {
    version: '1.0.0',
    toUtf8Bytes: toUtf8Bytes,
    LOGIT_CONTEXT_PREFIX: LOGIT_CONTEXT_PREFIX,
    DEFAULT_LOGIT_CANDIDATES: DEFAULT_LOGIT_CANDIDATES,
    computeSoftmaxMask: computeSoftmaxMask,
    BPE_MISMATCH_EXAMPLES: BPE_MISMATCH_EXAMPLES,
    PDA_GRAPH: PDA_GRAPH,
    PDA_PRESETS: PDA_PRESETS,
    simulatePDA: simulatePDA,
    BENCHMARKS: BENCHMARKS,
    TRIE_CONTEXTS: TRIE_CONTEXTS,
    simulateTriePruning: simulateTriePruning,
    CODING_AGENT_PRESETS: CODING_AGENT_PRESETS,
    analyzeCodingAgentJson: analyzeCodingAgentJson
  };

  if (typeof window !== 'undefined') {
    window.XGrammarEngine = XGrammarEngine;
  }
  if (root && typeof root === 'object') {
    root.XGrammarEngine = XGrammarEngine;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = XGrammarEngine;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof window !== 'undefined' ? window : this);
