---
layout: article
title: Agent 工具调用三层架构：模型私有协议、推理引擎 Parser 与框架执行
tags: LLM Agent AIInfra
---

做 Agent 开发或自部署开源大模型时，经常会看到几个概念混在一块讨论：模型吐出来的 `<tool_call>` 或 DSML 标签、OpenAI API 返回的 `tool_calls` JSON、Agent 框架里的工具执行器，以及现在到处都在提的 MCP。

如果把它们混为一谈，排查线上问题时会非常痛苦——比如模型明明生成了工具调用文本，客户端收到的 `tool_calls` 却是空的；或者切了一个模型后端，多轮对话突然报 `tool_call_id` 非法。

其实从大模型输出一串 token，到你的本地函数真正跑起来，中间严格跨越了**三个职责完全不同的层级**。这篇笔记顺着一次工具调用的完整链路，把三层边界拆清楚，再横向对比 2026 年主流开源模型的私有协议演进，最后落回自部署与 Agent 工程里的几个真实避坑点。

<!--more-->

## 1. 三层分工全景：从一维 Token 流到真实函数执行

把一条工具调用请求从底层拉到应用层，三层分工非常清晰：

```text
[层 3：Agent 框架]  进程内调度（注册 / 校验 / 执行 / 回传）
   │  ▲
   │  │  ▼ 下行：下发统一 tools schema
   ▼  │  ▲ 上行：收标准 tool_calls（OpenAI / Anthropic API）
[层 2：推理引擎层]  双向翻译（Chat Template 进 / Tool Parser 出）
   │  ▲
   │  │  ▼ 下行：按权重模板渲染模型输入
   ▼  │  ▲ 上行：吐私有文本流（DSML / XTML / <arg_key>）
[层 1：模型协议层]  固化在权重里的一维文本方言
```

### 层 1：模型私有序列化协议（Model-specific Serialization）

这是模型厂商在预训练、SFT 和 RL 阶段固化进权重里的“文本方言”。大模型本质上只能自回归地吐出一维文本 token 流，这一层只解决一件事：**如何在这条一维文本流里，可靠、免转义、不和正文撞车地表达结构化调用**。

### 层 2：推理引擎适配层与统一 API 协议（Translation & Unified API）

推理引擎（vLLM、SGLang 等）或 API 网关夹在模型和上层应用之间，干的是“翻译”的活，而且**进出两端的归属完全不同**：

- **输入渲染（Chat Template / Tokenizer Renderer）跟着权重走**：通常由权重目录里的 `tokenizer_config.json` 或 `chat_template.jinja` 定义，推理引擎自动加载，把统一 `tools` JSON 打包成模型私有格式。少数模型（如 Mistral、DeepSeek V4.1）单靠 Jinja 不够，还需配合专用 `--tokenizer-mode` 或 `mistral_common` 渲染器。
- **输出解析（Tool / Reasoning Parser）跟着引擎走**：是 vLLM / SGLang 里的 Python 解析代码，部署时需显式开启（`--enable-auto-tool-choice` 搭配 `--tool-call-parser` 与 `--reasoning-parser`）。运行时它同时扛三件事：**流式缓冲**（状态机暂存前缀、拼出增量 JSON delta，防半截标签泄露给客户端）、**思考区隔离**（拆出 `<think>`），以及按需开启 `validate_tool_names`（vLLM 默认关闭）拦截幻觉工具名。

经过这一层翻译后，对外协议基本收敛为两套事实标准：**OpenAI 兼容协议**（`message.tool_calls`，绝对主流）和 **Anthropic Messages 协议**（`content: [{type: "tool_use", ...}]`），只在少量扩展字段（如思考字段叫 `reasoning_content`、`reasoning` 还是 `thinking`）和历史消息校验细节上有差异。

### 层 3：Agent 框架内部调度架构（Agent Harness Dispatch）

拿到统一 API 返回的 `{name, args}` 之后，**模型和推理引擎的工作就已经结束了**。函数并不是模型执行的，而是由 Agent 运行框架在本地进程内执行。它不是通信协议，而是一套标准软件流水线——以 OpenHands 为例，典型流程分两个阶段：

1. **初始化注册**：加载 `Tool spec` → 经 `resolve_tool` 解析 → 写入 `tools_map[name]`，为每个工具绑定三元组：发给模型的 `schema`、强类型参数校验类 `Action`、真正干活的 `executor`。
2. **运行时分发**：`Parse`（提取调用）→ `Lookup`（查 `tools_map`，防模型编造不存在的工具）→ `Validate`（强类型校验参数，出错直接拦截并把报错返给模型重试）→ `Execute`（执行）→ `Return`（封装带 `call_id` 的 `ObservationEvent` 回填对话历史）。

> **那 MCP（Model Context Protocol）处于什么位置？**
> 层 3 解决的是进程内调度；当 Agent 需要跨进程、跨服务连接外部数据源和工具时，才由 **MCP** 标准化工具发现（`tools/list`）、Schema 描述和远程调用（`tools/call`）。接入后的 MCP 工具仍会注册进框架的 `tools_map` 统一调度——**MCP 既不替代底层私有协议，也不替代推理引擎的 Tool Parser。**

---

## 2. 2026 主流开源模型私有协议横向对比

统一用一次最简单的调用 `get_weather(city="Pittsburgh")` 来看看 6 家主流开源模型怎么写底层协议。扫读时只需盯住三个分歧点：**参不参 JSON 转义、怎么防正文撞车、参数类型靠标签显式标还是靠 Schema 猜**。

### 2.1 六大代表流派

#### 1. GLM-5.3 Flash（智谱）—— 极简键值标签派

```text
<tool_call>get_weather
<arg_key>city</arg_key>
<arg_value>Pittsburgh</arg_value>
</tool_call>
```

- **设计亮点**：免 JSON 转义、极其紧凑省 token；不带显式类型标注，靠工具 Schema 推断参数类型。
- **演进与部署**：从 GLM-4.7 到 GLM-5.3 保持向后兼容，vLLM 直接复用 `--tool-call-parser glm47`。

#### 2. Qwen 3.8（阿里）—— 简写类 XML 派

```text
<tool_call>
<function=get_weather>
<parameter=city>
Pittsburgh
</parameter>
</function>
</tool_call>
```

- **设计亮点**：非严格 XML 的简写风格，同样免转义、省 token，写长代码参数顺手；无显式类型标注，标签较常规。
- **部署**：对应 vLLM 的 `qwen3_coder` / `qwen3_xml` parser。

#### 3. DeepSeek V3.2 → V4.1 —— 重装防撞车 DSML 派

```text
<｜DSML｜ calls>
<｜DSML｜ invoke name="get_weather">
<｜DSML｜ parameter name="city" string="true">Pittsburgh</｜DSML｜ parameter>
</｜DSML｜ invoke>
</｜DSML｜ calls>
```

- **设计亮点**：用罕见的全角竖线前缀 `｜DSML｜` 彻底隔绝正文/代码/HTML 撞车；用二元属性 `string="true/false"` 兼顾纯文本免转义与非字符串 JSON 类型还原。
- **演进与部署**：从 V3.2 升到 V4.1，外层标签从 `function_calls` 精简为 `calls`，并在关键字前加显式空格（Spaced DSML）贴合 BPE 分词边界——属破坏性变更，必须切换 `--tool-call-parser deepseek_v41`。

#### 4. HY4（腾讯混元 4）—— 命名空间后缀 + 原子 Token 键值派

```text
<tool_calls:opensource>
<tool_call:opensource>get_weather
<arg_key:opensource>city</arg_key:opensource>
<arg_value:opensource>Pittsburgh</arg_value:opensource>
</tool_call:opensource>
</tool_calls:opensource>
```

- **设计亮点**：逐参数 `<arg_key>` / `<arg_value>` 免整包 JSON 转义，参数类型由解析器对照工具 Schema 自动转换（`bool`/`int`/`number`/`json.loads`/`string`）。
- **流式与部署**：整段标签均为词表**原子控制 token** 并带 checkpoint 后缀（开源版 `:opensource`，`hy_v4` 自动从词表探测）。普通流式模式下直接按 **Token ID 级别**识别结构标记，正文出现 `<` 不会触发缓冲卡顿（仅受限解码可能切碎特殊 token 时才回退字符串匹配）。

#### 5. Kimi K2/K2.5 → K3.1 Pro（月之暗面）—— XTML 统一多通道派

```text
<|open|>think<|sep|>思考过程...<|close|>think<|sep|>
<|open|>response<|sep|>我来查天气。<|close|>response<|sep|>
<|open|>tools<|sep|>
<|open|>call tool="get_weather" index="1"<|sep|>
<|open|>argument key="city" type="string"<|sep|>Pittsburgh<|close|>argument<|sep|>
<|close|>call<|sep|>
<|close|>tools<|sep|>
```

- **设计亮点**：仅靠 `<|open|>` / `<|sep|>` / `<|close|>` 统一思考、回复与工具三通道；抛弃外层整包 JSON，改为逐参数节点（`type="string"` 走裸文本免转义，`object`/`array` 才在节点内走 JSON），并提供最细粒度的 `type` 与并发序号 `index`。
- **演进与部署**：代际变化最彻底——旧代 K2/K2.5 仍用 5 个专用控制 token + `functions.get_weather:0` 复合 ID 包裹 JSON 参数（`kimi_k2`），K3/K3.1 Pro 全面切换至 `kimi_k3`。

#### 6. Mistral Small 4 —— 控制符 + 内层 JSON 派

```text
[TOOL_CALLS]get_weather[ARGS]{"city": "Pittsburgh"}</s>
```

- **设计亮点与短板**：从 tokenizer v11+ 到 **Mistral Small 4**（依赖 `mistral_common >= 1.11.0`），相比旧代 v3/v7 的纯 JSON 数组 `[TOOL_CALLS] [{"name": ..., "id": ...}]` 去掉了外层数组壳和原生 `id`；但 `[ARGS]` 后面的参数体仍是整包 JSON，Coding Agent 写大段带引号/反斜杠的代码时依然容易触发转义故障。
- **部署**：对应 vLLM 的 `mistral` parser（需匹配 `mistral_common` 渲染器）。

### 2.2 横向速查与三大演进趋势

| 模型 | 协议流派 | 免 JSON 转义 | 防撞车隔离 | 显式类型 | vLLM Parser |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GLM-5.3 Flash** | 极简键值 XML | 是 | 一般 | 无（靠 Schema） | `glm47` |
| **Qwen 3.8** | 简写类 XML | 是 | 一般 | 无（靠 Schema） | `qwen3_coder` / `qwen3_xml` |
| **DeepSeek V4.1** | Spaced DSML | 是 | 极强（DSML 前缀） | 二元（`string`） | `deepseek_v41` |
| **HY4（混元 4）** | 原子 Token 键值 | 是 | 强（原子 Token） | 无（靠 Schema） | `hy_v4` |
| **Kimi K3.1 Pro** | XTML 多通道 | 是 | 极强（控制符通道） | 最细（`type`） | `kimi_k3` |
| **Mistral Small 4** | 控制符 + JSON | 否（内层 JSON） | 中（控制符） | JSON 原生 | `mistral` |

横向摆在一起，三条行业演进主线非常明显：

1. **全面“去 JSON 化”**：Coding Agent 场景下，让自回归模型手写带多层转义的 JSON 字符串故障率太高，连上一代坚持 JSON 参数的 Kimi（K2 → K3.1）都全面转向了逐参数免转义标签。
2. **从普通 XML 升级为防伪命名空间 / 原子控制 Token**：正文代码或 HTML 里到处都是 `<...>`，普通 XML 标签既容易撞车，又会让流式解析器一见到 `<` 就被迫挂起缓冲。`｜DSML｜`、`<|open|>`、`:opensource` 原子 token 都是为了彻底隔离正文与控制面。
3. **“思考 + 回复 + 工具”走向协议层融合**：从早期的外挂 `<think>` 演进成统一多通道协议，部署时普遍需要 `--tool-call-parser` 与 `--reasoning-parser` 成对配置。

---

## 3. 为什么模型私有协议这么“啰嗦”，API 协议却这么简洁？

第一次看 DSML 或 XTML，很容易觉得过度设计：明明 API 里一个干净的 `{"name": "get_weather", "arguments": {"city": "Pittsburgh"}}` 就够了，底层为什么要搞这么多奇怪的竖线、开闭标签和 `string="true"`？

本质源于两个底层差异：**一维文本流 vs 树状结构化容器**，以及 **概率自回归生成 vs 确定性程序序列化**。

- **容器形态不同（一维流 vs 树状容器）**：HTTP + JSON 的 API 天生分格子（`reasoning_content`、`content`、`tool_calls` 各自独立）；模型只能吐出一条一维 token 流，必须塞进 `｜DSML｜`、`:opensource`、`index="1"` 这类围栏与路标——既防正文撞车，也充当模型注意力的“格式拐杖”和流式解析器的状态切换信号。
- **生成机制不同（概率采样 vs 确定性序列化）**：服务端调 `json.dumps()` 永远不会写错转义符，概率模型手写 JSON 却很容易崩。为了免转义才把参数拆成裸文本节点，可一拆成裸文本就丢了类型（分不清 `"123"` 和 `123`），于是又不得不打补丁加上 `string="true"` 或 `type="string"`。

| 底层私有协议里的“啰嗦元素” | 底层作用 | 收敛到 API 协议后的去向 |
| :--- | :--- | :--- |
| <code>&lt;&#124;open&#124;&gt;think</code> / `<think>` | 隔离思考与回复 | 归入 `reasoning_content` 字段（标签丢弃） |
| `<｜DSML｜ calls>` / `[TOOL_CALLS]` | 标记调用区起止 | 变成 `tool_calls: [...]` 数组（标签丢弃） |
| `｜DSML｜` / `:opensource` | 防止与代码/HTML 撞车 | 纯解析边界（拆包即弃） |
| `string="true"` / `type="object"` | 弥补免转义后的类型丢失 | 还原为 JSON 原生 `"123"` vs `123`（属性丢弃） |
| `index="1"` / `functions.xxx:0` | 对齐多工具并发序号 | 映射为 `tool_calls[i].id` |

打个比方：**模型私有协议是快递箱里的泡沫、胶带、易碎贴纸和隔板**，用来护着“结构化调用”穿过概率自回归生成这条颠簸链路时不碎、不串味；**OpenAI / Anthropic API 协议则是拆掉包装盒后摆上桌的干货**。

---

## 4. 自部署与 Agent 工程里的 4 个真实避坑点

把这三层边界理顺之后，线上最常见的几类工具调用故障也就一眼能定位到根因：

1. **【层 1 × 层 2】应用层坚持走标准 `tools` API，别在 Prompt 里自创标签**
   新一代开源模型都经过高强度的原生协议 RL 训练，直接走标准 `tools` 接口最稳。不要再沿用早期 [ReAct]({% post_url 2026/11/2026-11-23-react-agent-evolution %}) 的做法，在 System Prompt 里手教一套 `<my_tool>` 去覆盖原生协议——那样既破坏训练分布，又吃不到推理引擎的 Parser 和特定模式（`tool_choice="required"`、指定工具或 Structural Tag 引导）下的受限解码红利。推理侧如何用字节级 PDA 在采样前兜底结构化输出，见同日笔记 [XGrammar：从一个跨语法边界的 Token 讲透字节级 PDA]({% post_url 2026/12/2026-12-13-xgrammar-byte-level-pda %})。
2. **【层 2】自部署 / 中转网关严防“三件套”失配**
   部署新模型或升级大版本（如 DeepSeek V3.2 升 V4.1、Kimi K2 升 K3.1）时，务必确认 **Chat Template（含必要的 `--tokenizer-mode`）+ Tool Parser + Reasoning Parser** 与权重版本精确对齐。Agent 侧建议加一条简单但极有效的告警规则：**一旦 `tool_calls` 为空、而 `content` 里残留了 `<tool_call>` / `DSML` / `<|open|>` 等未解析标签就立刻报警**——十有八九是网关或推理引擎配错了 Parser。
3. **【层 2 × 层 3】分清 Interleaved Thinking 下 `reasoning_content` 的留与删**
   **同一用户轮次内**连续多步调工具时，思考模型依赖上一步的 `reasoning_content` 维持连贯性——按规范将其透传回历史上下文，一防模型“失忆重想”，二让输入前缀与上一步 decode 流保持一致以命中 Prefix Cache。**新一轮用户输入**到来时则相反：不少模型的 Chat Template 会主动剥离历史思考块，用一次前缀重算换取上下文窗口。
4. **【层 3】跨模型动态切换时，在适配层清洗 Message 与 `tool_call_id`**
   很多 Agent 系统支持会话中途切模型，但各家对历史 `tool_call_id` 有隐性校验（如 Mistral 严格校验长度与字符集，Kimi K2 有特定命名约定）。切模型时需在适配层统一重映射 `tool_call_id`，并归一化不同后端的思考字段（`reasoning_content` / `reasoning` / `thinking`）。

---

## 参考

- CMU AI Agents 2026, Lecture 2: *Tool Use for Language Model Agents*（*Mechanics of tool calling* & *Dispatch and execution*）.
- vLLM 官方文档：[Tool Calling](https://docs.vllm.ai/en/latest/features/tool_calling/)（`--enable-auto-tool-choice` / `--tool-call-parser` / `--reasoning-parser`）.
- Model Context Protocol (MCP) Specification：[modelcontextprotocol.io](https://modelcontextprotocol.io/).
