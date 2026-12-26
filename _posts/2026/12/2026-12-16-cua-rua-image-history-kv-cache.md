---
layout: article
title: CUA 与 RUA 多轮任务的历史图像管理：从 OpenAI Codex 源码看 KV Cache 保活范式
tags: LLM Agent AIInfra
---

做 CUA（Computer-Use Agent）或具身 RUA（Robot-Use Agent）长程任务时，一个看似天经地义的直觉优化往往会把账单和延迟直接打爆：“旧截图太占上下文，每轮只留最近 2–3 张图，更早的删掉不就行了？”

在现代推理引擎与商业 API 普遍依赖 **Prefix Caching（前缀缓存）** 的今天，这种“朴素滑动窗口”几乎是最昂贵的反模式——Browser-Use 1.0.3 曾因此把 200 步基准打出了 **197/199 次 Cache Miss**，14 个任务 87 美元账单里有 **47 美元**纯粹烧在逐轮删图导致的缓存击穿上。

<!--more-->

这篇笔记拆解 OpenAI Codex（`codex-rs`）如何死保前缀稳定与它的真实踩坑史，再横向对比 Anthropic、Browser-Use、Lento 1.0 与 SGLang PORTAL 等前沿方案，给出可直接落地的选型清单。

> 关联阅读：[Agent 工具调用三层架构：模型私有协议、推理引擎 Parser 与框架执行]({% post_url 2026/12/2026-12-13-agent-tool-calling-three-layers %})

## 1. 核心矛盾：为什么朴素滑动窗口会击穿 Cache

当前主流商业 API（OpenAI / Anthropic / Gemini / DeepSeek）与开源推理引擎（vLLM Automatic Prefix Caching、SGLang RadixAttention）的 KV Cache 复用，底层都受制于同一条硬约束——**严格前缀精确匹配（Exact Prefix Match）**。因果自注意力里，第 $i$ 个 token 的 Key/Value 依赖前序 $[0, i-1]$ 全部 token 及位置编码（RoPE）；**只要靠前的位置增删或改写了哪怕 1 个 token，其后的整段 KV Cache 全部失效，触发全量 Re-prefill。**

在多轮视觉 Agent 任务中，这个代价被两件事放大到了极致：
- **极高的输入输出比**：每步高清截图或多视角相机帧动辄消耗 `1,000–12,000` input tokens，单步输出动作往往只有几十到百余 tokens，Prefill : Decode 比例常达 **50:1 到 100:1**。
- **悬殊的缓存读写价差**：商业 API 的缓存命中读价通常只有未命中输入价的 **10%–20%**（例如 Anthropic 缓存读为原价 0.1×、写 1.25×；OpenAI GPT-5.6+ 30m 缓存写 1.25×、12h 写 2.5×，命中读显著折价）。

对比三种典型策略在前缀上的行为，差距一眼可见：

```text
[1. 朴素滑窗 keep=3：每步改头部 -> 命中率 ≈ 0%]
T4: [Sys][I1][I2][I3]                  <-- Write
T5: [Sys][DEL][I2][I3][I4]             <-- I1 改动! I2..I4 重算 (MISS)
T6: [Sys][DEL][DEL][I3][I4][I5]        <-- I2 改动! I3..I5 重算 (MISS)

[2. 滞回分批清图 min=3, interval=20：窗 [3,22] 严格追加 -> 命中率 ~95%]
T4:     [Sys][I1][I2][I3]              <-- Write
T5..23: [Sys][I1]...[I22]              <-- 前缀一字不改 (HIT × 19)
T24:    [Sys][I1..20:OMIT][I21..I23]   <-- 一次批量清空 20 张 (MISS × 1)

[3. RUA Live-Tail 解耦 (Lento 1.0)：图像永不进缓存前缀]
Tt: [Sys | (a1,r1) | ... | (a_{t-1},r_{t-1})] || [s_t | o_t^img]
    |<------ Append-Only Cached KV --------->|   |<-- 每轮覆盖 -->|
```

**三个真实的逐轮删图反例**：
- **`browser-use` 1.0.3** [1]：每步剪掉超窗的第 3 张旧图，200 步基准 **199 次请求出现 197 次 Miss**；一条 705 步 trace 读入 `27.8M` input tokens，仅 `1.6M` 命中缓存；14 个重图任务总账单 87 美元中有 **47 美元**浪费在缓存击穿上。
- **`google-gemini/computer-use-preview`** [2]：每轮把超过 3 轮的旧 `part.function_response.parts` 置 `None`，属典型缓存不友好写法。
- **`trycua/cua`** [3]：每轮剔除超窗的旧 `computer_call_output` 及配对 `computer_call` 与前置 `reasoning`，逐轮打穿前缀。

2026 年调研 19 个主流 Agent Harness 的系统论文 *Residency Is Not Enough* [4] 证实：**没有任何主流生产级 Agent Harness 默认每轮改写旧 tool output**（5 个默认分批改写，16 个依赖阈值触发的全量 Compaction）。

## 2. 源码拆解：OpenAI Codex (`codex-rs`) 的死保前缀路线

核查 `openai/codex` 主分支 Rust 源码 [5] 与 Responses API 文档 [6]，Codex 选择的是一条非常坚决的路线：**常规轮次严格 Append-Only + 服务端图像压缩协同 + 阈值触发 Compaction 边界一次清仓。**

### 2.1 常规轮次：零滑动窗口，死保 Byte-Identical Prefix

- **不删旧图（`context_manager/history.rs`）**：常规多轮交互中**完全不做滑动窗口**。无论是用户输入的 `ContentItem::InputImage`，还是 `view_image` / MCP 工具返回的 `FunctionCallOutputContentItem::InputImage`，全部 append-only 留在历史中。
- **仅在不可用时投影替换**：`ContextManager::for_prompt_annotated` 只在两种情况下替换媒体：一是目标模型不支持视觉（`normalize.rs::strip_unsupported_media`），二是附件存储中文件确认失效（`media_availability.rs::replace_unresolvable_media_files` 替换为 `[image unavailable]`）。
- **重放字节确定性（`image_preparation.rs` & `normalize.rs`）**：
  - `ImageReplaySource` 记录首次缩放编码后的图片表示，后续重放原样复用，避免跨轮重新编码导致前缀 hash 漂移；
  - `normalize.rs` 为缺失工具输出生成合成 `ResponseItemId` 时写死了固定 UUIDv5 命名空间 `SYNTHETIC_OUTPUT_ID_NAMESPACE`（源码注释明确警告：*Changing this value would change model-visible IDs and invalidate prompt caches*），并对工具定义排序以锁定前缀字节序。
- **真实图像 Token 估算（`history.rs`）**：避免按 base64 长度严重高估上下文而过早触发压缩——非原图采用字节常量 `RESIZED_IMAGE_BYTES_ESTIMATE = 7373`（按约 4 bytes/token 折合约 `1,844` tokens），`detail: "original"` 按 32px patch 网格计算 `ceil(width / 32) * ceil(height / 32)` patches（约 1 patch ≈ 1 token，上限 `10,000` patches）。

### 2.2 Responses API 服务端协同与缓存陷阱

- 官方推荐通过 `previous_response_id` 或 WebSocket 续接上下文，避免客户端反复改写前缀 [6]；GPT-5.6+ 支持 `prompt_cache_options`（`ttl`: `"30m"` / `"12h"`）与块级 `prompt_cache_breakpoint`（单次最多写 4 个断点，匹配时最多向前回溯 80 个历史断点）。
- **容易踩坑的 `image.context_compression`**：Responses API 提供 `"auto" | "enabled" | "disabled"` 控制服务端是否压缩旧工具图像。在默认 `"auto"` 下，WebSocket 与 HTTP 请求对同一批旧图可能选中不同压缩表示，切通道或调独立 `/responses/compact` 时会直接缓存失配。官方规范要求：**读取上一轮响应实际生效的 `image.context_compression` 值并在后续所有请求中显式透传，且客户端历史中保留原图不自行删除。**

### 2.3 清图的唯一边界：阈值触发的 Compaction

当 `session/turn.rs` 检测到累计 token 跨过自动压缩阈值时触发 Compaction。**关键优势在于：压缩请求本身复用当前未改动的热前缀缓存（读前缀极便宜），压缩完再开启全新的干净前缀 Epoch。** Codex 内部包含三条路径：

1. **本地 Compaction（`compact.rs`）**：`build_compacted_history_with_limit` 丢弃全部旧 assistant、tool call 与 tool output（含所有工具截图）并替换为文本摘要，仅保留最近 `20,000` token 的用户消息纯文本部分（剥离附带媒体）；只有压缩请求本身触发 `ContextWindowExceeded` 时，才调用 `history.remove_first_item()` 队头兜底裁剪。
2. **远端 Compaction V2（`compact_remote_v2.rs` + `compact_remote_v2_media.rs`）**：调用 `/responses/compact` 得到加密摘要块 `ResponseItem::Compaction`，客户端默认丢弃所有旧工具截图，只保留总预算 `64,000` token 内的用户消息、部分 `AgentMessage` 与 pinned 项。
3. **Token-Budget 重置（`compact_token_budget.rs`）**：跳过摘要，直接开启新上下文窗口。

### 2.4 真实踩坑史：历史图像引发“224 次无限自动压缩死循环”

2026 年 5–9 月，Codex Desktop / Computer Use 重图会话曾暴露出一个极具警示意义的线上 Bug [7]：
- **根因**：`compact_remote_v2` 虽清掉了 tool 截图，但对保留的用户消息里的 `InputImage`，预算函数 `message_text_token_count` 将图片 token 算作 **`0`**，截断函数无条件放行。
- **后果**：一个真实会话的 compacted checkpoint 里残留了 **92 张历史原图（约 2,647 万 base64 字符）**，每次压缩完水位仍卡在 `236k / 244.8k`（auto-compaction 压缩阈值的 97%），用户随便问一句就立刻再触发 auto-compact，连续压缩 **224 次**把 rollout JSONL 写爆到 **4.16 GB**。
- **修复**：引入门控特性 `Feature::CompactionImageBudget` 与 `compact_remote_v2_media.rs`，为 `InputImage` 按真实 token 计费，并按 **newest-first** 策略在 Compaction 边界连同 harness 标签硬截断超预算旧图。

## 3. 主流 Agent 处理旧图像的五大范式

把 2026 年主流工业实践和前沿系统论文放在同一张表里，行业清晰收敛到了五种范式：

| 范式 | 核心机制 | Cache 命中率 | 代表方案 | 适用场景与取舍 |
| :--- | :--- | :--- | :--- | :--- |
| **1. Append-Only + 阈值 Compaction** | 平时不删图，满水位一次压成摘要/加密块 | 间隔内 **~100%** | OpenAI Codex、Manus | 最保长推理链；两次压缩间单步负载爬升 |
| **2. 滞回分批清图** | 锯齿增长，攒满一批一次换占位符 | 理论 $(B-1)/B$（**95%+**） | Anthropic CUA、Claude Code、Browser-Use 1.0.4、OpenHands | **商业 API CUA 性价比最高的通用解** |
| **3. Append-Only 文本 + Live Tail** | 前半段只追加文本状态；实时图永挂队尾覆盖 | 最高 **~70%** | Lento 1.0、Unified-RUA | **实时闭环 RUA 极佳解**；旧像素靠工具召回 |
| **4. 外部层次记忆 + 队尾检索** | 旧帧落库，需要时检索并**追加到队尾** | 主循环前缀稳定 | DrillMem、ReflexMem、Robo-Harness K1 | 擅长超长程强记忆任务；编排复杂度较高 |
| **5. 引擎层掩码 / RoPE 重旋** | 不改文本，引擎内做 token mask 或 KV drop+重旋 | 物理 **95%–98%** | PORTAL、AKV、Kamera | 彻底解耦上下文与缓存，仅限**自托管 VLM** |

### 3.1 Anthropic Claude CUA & Claude Code：三层缓存感知架构

在 2026 版 `computer-use-best-practices` [8][9] 中，Anthropic 将缓存保护拆成三层：
1. **4 断点阶梯（Cache Breakpoint Ladder）**：1 个 `ephemeral` 断点钉死 system prompt，其余 3 个滚动打在最近 3 个 `tool_result` / `compaction` 上。
2. **锯齿分批删图 `StripImagesAtIntervals`**（默认 `min_images = 3, interval = 40`，官方文档推荐 `keep_n = 3, interval = 25`，并配 `max_message_mb` 载荷熔断）：

   ```python
   # formatters.py: self._offset 初始为 0（仅在触发 max_message_mb 强剪熔断时重置为 min_images）
   keep = ((total - self._offset) % self.interval) + self.min_images
   if total > keep:
       for container, i in slots[: total - keep]:
           container[i] = {"type": "text", "text": "[Image Omitted]"}
   ```

   注意一个容易踩坑的细节：`loop.py` 是**原地修改** `messages` 的，下一轮 `total` 只统计仍存活的图。因此默认 `_offset = 0` 时，实际锯齿区间是 `[min_images, interval - 1]`、真实清图周期为 `interval - min_images`（默认 3→39、每 **37 轮**一次清 37 张，切忌误设 `interval <= min_images`）；若希望周期恒为 `interval`、窗口落在 `[min_images, min_images + interval - 1]`，需将 `_offset` 初始化为 `min_images`（或在非原地副本上按累计图数计算）。
3. **服务端 Context Editing & Auto-Compaction**：`clear_tool_uses_20250919` 的防击穿核心是 **`clear_at_least`**（可释放 token 低于下限则直接跳过清理保缓存）；Claude Code 的 Microcompact 同样硬编码 `clearAtLeastTokens = 20_000`、目标释放 `75_000`。

### 3.2 Browser-Use 1.0.4：逐轮删图改分批清图，账单立降 52%

PR `#6394` [1] 将逐轮删图改为 `PRUNE_IMAGES_AT = 20, KEEP_IMAGE_RESULTS = 2`（**超过 20 张、第 21 张到达时一次丢 19 张、留最近 2 张**，每 19 轮触发一次 Miss），在评测分持平（`76.0 → 76.1`）的前提下收益立竿见影：

| 指标（PR `#6394` & `1.0.4` Release 实测） | 1.0.3（逐轮删图，留 2 张） | 1.0.4（超 20 张一次丢 19 张） |
| :--- | ---: | ---: |
| 200 步（每步截屏）Cache Miss | 197 / 199 | **10 / 199** |
| 200 步（每 3 步截屏）Cache Miss | 65 / 199 | **3 / 199** |
| BU Bench v2.1（200 tasks）单任务平均成本 | 0.434 美元 | **0.208 美元（降 52%）** |

### 3.3 Manus、OpenHands 与 OpenGCUA

- **Manus** [10]：把 KV-Cache 命中率奉为生产 Agent 第一指标，坚持前缀零动态时间戳、严格 Append-Only、确定性 JSON 序列化，甚至**用解码期 Logit Masking 替代动态增删工具列表**。
- **OpenHands** [11]：`AmortizedForgettingCondenser` 采用**半窗均摊遗忘**（超 `max_size = 100` 时一次缩至 `50`），替代早期每轮原地改写旧观测的 `BrowserOutputCondenser`。
- **OpenGCUA** [12]：让模型自主决定何时截图减少废帧，同时在 Harness 对截图与文本输出做分批滚动缓冲。

## 4. 具身 RUA 领域的特色解法

相比桌面 CUA，机器人具身任务（RUA）有两重更苛刻的约束：**① 物理闭环操控对单步 TTFT 延迟极度敏感；② 多视角相机帧（头视 + 左/右腕）每轮增量极大，大部分中间帧像素转瞬过时，但长程记忆任务又依赖早期关键事实。**

### 4.1 分批占位 + Codex 同款 Compaction
*Democratizing Robot-Use Agents* [13] 直接在开源 RUA Harness 中采用“双保险”：常规轮次用分批占位符替换旧帧保住前缀缓存，累计超预算时借同一 Policy 模型配 Codex compaction prompt 做整段历史压缩。

### 4.2 Append-Only 文本前缀 + 可覆盖实时视觉尾段（Lento 1.0）
*Lento 1.0 / RUAInfer* [14] 将 Policy 上下文严格拆成只追加的缓存前缀与每轮覆盖的实时尾段：

$$
h_t = \Big[\underbrace{\ell \mid (a_1, r_1) \mid \cdots \mid (a_{t-1}, r_{t-1})}_{\text{Append-Only 缓存前缀}} \;\Big\|\; \underbrace{s_t \mid o_t^{\mathrm{img}}}_{\text{每轮覆盖的实时尾段}}\Big]
$$

**核心巧妙在于旧图像从未进入前缀内部**：每步结束后只有紧凑文本动作、执行回执与轻量语义图晋升进前半段；实时多视角相机帧 $$o_t^{\mathrm{img}}$$ 永远挂在序列末尾、下轮直接原地覆盖。既锁死每步仅 1 组图的恒定视觉开销，又维持**最高约 70% KV Cache 命中率**；同时将异常检测 Observer 解耦为无历史两帧对比，不污染 Policy 缓存。

### 4.3 显式可写状态表与外部层次记忆
- **Unified-RUA** [15]：用 append-only 的 `todo_write` / `todo_patch` 将子目标状态 $$\mathcal{M}_t$$ 追加进共享前缀，巡航帧直接复用前缀做零思考快速动作解码。
- **DrillMem [16] / ReflexMem [17] / Robo-Harness K1 [18]**：主决策只看最近 $K=1$ 帧实时图 + Working Memory，完整历史落外部层次记忆库（摘要 / 关键帧 / 视频）；需要回看遮挡或早期事实时，由检索工具把关键帧**追加到队尾**，同样零缓存击穿。

## 5. 自托管开源 VLM 的引擎层根本解

以上方案本质都是在“迎合 Exact Prefix Match”。如果你自托管开源 VLM（SGLang / vLLM），2026 年的系统研究已开始从 Serving 层直接解绑上下文管理与前缀缓存：

- **PORTAL（基于 SGLang）** [19]：Harness 发送**未修改的完整历史 + Token 级二值可见性掩码**；引擎用双色 RadixTree 照常命中前缀，但在 FlashAttention-3 分页索引表（`view_req_to_token`）中直接跳过不可见 token，并可稀疏逐出全不可见的旧图 page。逻辑上随意逐轮删图，物理上仍维持 **~98% Cache 命中率**，端到端加速 **1.60×–2.45×**，TPOT 开销 `<0.6%`。
- **AKV** [20]：把 `drop`（移出旧观测 KV）与 `repos`（重排保留 Key 位置编码）原语直接暴露给 Agent，对比阈值摘要平均提分 +1.7、成本降 27.7%。
- **Kamera [21] & Models Take Notes [22]**：证明滑动窗口淘汰最旧图像块时，留存图像块在 GQA / MLA 上**只需精确重旋 RoPE $R(\delta)$ 即可近无损前移（zero re-encode）**（带深层视觉重注入的 deepstack 架构需配合低秩 `rank-m` patch 修正）；召回旧图时亦可毫秒级恢复。*Models Take Notes* 在 Qwen2.5-VL / Qwen3-VL 上仅重旋 M-RoPE 时间轴即实现 **2.4×–8.4×** TTFT 加速。
- **History Stabilizer** [4]：在代理层无痛拦截客户端的逐轮删图请求，自动攒批统一下推，无需改业务代码即可把朴素滑窗的缓存命中率拉回高位。

## 6. 工程落地选型与避坑清单

### 6.1 按场景快速选型

- **调商业 API（OpenAI / Claude / DeepSeek）跑 CUA，或需短期多帧对比的 RUA**：
  - 首选 **滞回分批清图（`StripImagesAtIntervals` / `clear_at_least`）+ 阈值 Compaction**。参数起点：保留最近 $N = 3$–$5$ 轮图、批次间隔 $B = 12$–$25$ 轮（或单批至少释放 `20k–40k` image tokens），并设 MB 级载荷硬上限熔断。
  - 强 Memory 任务可把初始参考帧 / 关键示范帧 **Pin 在前缀最头部永不清理**，只分批清理中间过程帧——头部不动既 100% 契合 Prefix Cache，又保住长程记忆。
  - 走 OpenAI Responses API 时按 Codex 路线：Append-Only + 显式透传 `image.context_compression` + 阈值 `/responses/compact`。
- **高轮数（30–100+ 轮）、低 TTFT 敏感的闭环 RUA**：
  - 首选 **Lento 1.0 式「Append-Only 文本/结构化感知前缀 + 可覆盖 Live Visual Tail」**，配一个 `inspect_history_frame(step_id)` 工具按需把历史关键帧追加到队尾。
- **自托管开源 VLM（SGLang / vLLM）**：
  - 短期：Harness 分批清图 / Live-Tail 解耦 + **Session 粘性路由（Sticky Routing）**防多节点缓存漂移；
  - 中长期：跟进引擎层 **PORTAL**（可见性掩码）或 **Kamera**（RoPE 重旋滑窗）。

### 6.2 高频踩坑 Checklist

1. **占位符必须定长且静态**：删掉的旧图原地换为固定字符串（如 `[Image Omitted]`），绝不能拼入时间戳或动态计数。
2. **重放图像字节流必须稳定**：不要每轮重新压缩 JPEG/PNG 或变更缩放参数（参考 Codex `ImageReplaySource`）。
3. **工具列表与 JSON 键序保持稳定**：中途增删工具或字典乱序会从前缀最头部直接打穿整条对话缓存。
4. **Compaction 必须计入保留媒体的真实 Token**：严防类似 Codex `#33493` 的“图片算 0 token → 压完仍超阈值 → 无限循环 auto-compact”。
5. **跨路由/跨通道显式对齐缓存参数**：经 OpenRouter / Bedrock 调 Claude 需显式传 `cache_control` / `cachePoint`；OpenAI Responses API 跨 WebSocket / HTTP 重放含图历史需透传一致的 `image.context_compression`。

## 参考

1. Browser-Use 1.0.4 Batch Screenshot Pruning: [PR #6394 (`480d0bd`)](https://github.com/browser-use/browser-use/commit/480d0bd508ce10dcf27a4716f2f87355a08e8372).
2. Google Gemini Computer Use Reference: [`google-gemini/computer-use-preview/agent.py`](https://github.com/google-gemini/computer-use-preview/blob/main/agent.py).
3. Cua (`trycua/cua`): [`image_retention.py`](https://github.com/trycua/cua/blob/main/libs/python/agent/cua_agent/callbacks/image_retention.py).
4. *Residency Is Not Enough: Where Agent Prompts Lose the Prefix Cache, and What the Serving Layer Can Recover*. 2026, [arXiv:2612.11419](https://arxiv.org/html/2612.11419v1).
5. OpenAI Codex (`codex-rs`): `context_manager/history.rs`, `normalize.rs`, `media_availability.rs`, `image_preparation.rs`, `compact.rs`, `compact_remote_v2.rs`, `compact_remote_v2_media.rs`. [github.com/openai/codex](https://github.com/openai/codex).
6. OpenAI API Docs: [Prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching) / [Keep the prefix unchanged](https://developers.openai.com/api/docs/guides/keep-prefix-unchanged) / [Compaction](https://developers.openai.com/api/docs/guides/compaction).
7. OpenAI Codex Issues (Compaction 图像死循环): [#23257](https://github.com/openai/codex/issues/23257), [#28150](https://github.com/openai/codex/issues/28150), [#33493](https://github.com/openai/codex/issues/33493), [#38835](https://github.com/openai/codex/issues/38835).
8. Anthropic Claude Quickstarts: [`computer-use-best-practices/computer_use/formatters.py`](https://github.com/anthropics/claude-quickstarts/blob/main/computer-use-best-practices/computer_use/formatters.py), [`loop.py`](https://github.com/anthropics/claude-quickstarts/blob/main/computer-use-best-practices/computer_use/loop.py).
9. Anthropic Docs: [Best practices for computer and browser use with Claude](https://claude.com/resources/articles/best-practices-for-computer-and-browser-use-with-claude) / [Context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing).
10. Manus (Yichao 'Peak' Ji): [Context Engineering for AI Agents](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus).
11. OpenHands Condenser Architecture: [software-agent-sdk condenser README](https://raw.githubusercontent.com/OpenHands/software-agent-sdk/main/openhands-sdk/openhands/sdk/context/condenser/README.md).
12. *OpenGCUA: Toward a Fully Open Stack for Generalist Computer Use*. 2026, [arXiv:2610.22200](https://arxiv.org/html/2610.22200v1).
13. *Democratizing Robot-Use Agents: A Unified Harness with Open Models*. 2026, [arXiv:2611.01560](https://arxiv.org/html/2611.01560v2).
14. *Lento 1.0: Unlocking Real-time Generalist Robot-Use Agents via Minimal-Complete Interfaces*. 2026, [arXiv:2612.18627](https://arxiv.org/html/2612.18627).
15. *Unified-RUA: Unifying Multimodal Reasoning and Continuous Trajectory Generation in a Robot-Use Agent*. 2026, [arXiv:2612.16356](https://arxiv.org/html/2612.16356).
16. *DrillMem: Progressive Retrieval over Hierarchical Memory for Long-Horizon Robotic Manipulation*. 2026, [arXiv:2612.06747](https://arxiv.org/pdf/2612.06747v1).
17. *ReflexMem: Fast, Verified Memory for Agentic Vision-Language-Action Policies*. 2026, [arXiv:2611.38435](https://arxiv.org/abs/2611.38435).
18. *Robo-Harness K1: Harnessing Robot-Use Agents via Perception Augmentation*. 2026, [arXiv:2609.29389](https://arxiv.org/pdf/2609.29389v1).
19. *Just Redefine the Portal: Freeing Agent Context Management from Prefix-Cache Awareness (PORTAL)*. 2026, [arXiv:2612.19499](https://arxiv.org/html/2612.19499).
20. *Cache Engineering for Agents (AKV)*. 2026, [arXiv:2610.28577](https://arxiv.org/html/2610.28577).
21. *Kamera: Unified Position-Invariant Multimodal KV Cache for Training-Free Reuse*. 2026, [arXiv:2606.23581](https://arxiv.org/html/2606.23581).
22. *Models Take Notes at Prefill: KV Cache Can Be Editable and Composable*. 2026, [arXiv:2606.17107](https://arxiv.org/pdf/2606.17107).
