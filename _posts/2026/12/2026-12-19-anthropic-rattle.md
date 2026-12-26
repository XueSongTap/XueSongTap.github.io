---
layout: article
title: 拆解 Anthropic Rattle：一门面向 AI 的形式化验证语言与它的真实边界
tags: LLM Agent Rust Compiler
---

2026 年 12 月 17 日，Anthropic 用一次单独的 `Initial release` 提交，在 GitHub 上以 Apache 2.0 协议放出了 [anthropics/rattle](https://github.com/anthropics/rattle)，两天内冲到了近 1.1 万 Star。[1] 讨论区很快分化成两个极端：一边把这当成“3 个人靠 Claude 造出干翻 Rust、Lean 和 libdeflate 的语言”，另一边则把它归类为“不承诺维护的 AI 生成大玩具”。

打开仓库目录树，最先撞上的是一个很反常的体积比例。整个仓库共 59,151 个文件、约 685 MB（不含 Git 历史），其中语言和编译器所在的 `rattle/` 目录下，`.rt` 源码只有 42.6 MB，配套的 `.antt` 文件（包含语言形式化语义、规约与证明）却高达 **156.5 MB**——形式化资产体量接近 `.rt` 源码的 3.7 倍。而且这三位作者（Sujay Jayakar、Rohan Yadav，以及斯坦福博士生 Benjamin Driscoll）没有止步于造一门语言，他们顺手把配套的证明助手 **AnTT**（作者在脚注里注明就读作 “ant”，和 Anthropic 的简称刚好对上）以及一套可执行的 x86-64/Linux 形式化模型全重写了一遍。

顺着这个反常往下翻，本文基于仓库的目录结构、示例源码与一手文档，集中回答三个问题：既然现成工具链里已有 `rustc`、LLVM、Verus、CompCert 和 Lean，为什么还要把整条栈从头重造一遍？Rattle 和 AnTT 到底为“AI 写代码”做了哪些设计，几个高调 Demo 的真实成色如何？扒开它自己写的近 400 行威胁模型和 591 条漏洞记录，这套系统眼下真正的软肋在哪里？

> *注：官方自举流程在 x86-64 Linux 上需跑 4–6 小时，本地未完整复现，下文性能数字均引自仓库文档并保留原始口径。*

<!--more-->

## 1. 不止是一门语言：为什么把整条栈从头重写了一遍

先看仓库的顶层结构（通过 GitHub API 递归统计各目录 blob 数与体积）：

| 目录 | 定位 | 文件数 / 体积 | 关键说明 |
| :--- | :--- | :---: | :--- |
| `rattle/` | 类 Rust 依赖类型语言、自举编译器、程序逻辑、标准库与示例 | 33,727 / 210.4 MB | `compiler/` 占 144.6 MB；`.antt` 156.5 MB、`.rt` 42.6 MB |
| `antt/` | 用 Rust 编写的新证明助手 AnTT | 24,030 / 463.3 MB | `mathlib/` 占 380.3 MB；Rust 源码约 50.2 万行（不含注释与测试） |
| `x86-model/` | x86-64 处理器与 Linux 用户态进程形式化模型 | 1,384 / 11.1 MB | `.antt` 6.5 MB、`.lean` 4.1 MB；Lean 版可直接执行二进制 |
| `skills/` | 写给 AI Agent 的技能说明（配合 `AGENTS.md`） | 5 / 0.06 MB | 涵盖 `rattle` 与 `antt` 两份 `SKILL.md` |

很多人第一眼会把 Rattle 归类为 Verus 或 Creusot 的同类——在 Rust 上套一层形式化验证。但从整条编译与证明链路来看，它试图解决的是形式化验证领域长期存在的断层问题：

```text
Rattle 源码 (.rt)
   │  未验证前端（信任）
   ▼
MIR（完整形式化语义） ◀── AnTT + 并发分离逻辑（Iris / RustBelt / Nola）
   │  三套已验证后端（baseline / quick / O3），共享 ABI 与 IsCompiledFrom
   ▼
静态 x86-64 Linux ELF ──▶ x86-model（x86-TSO + Linux UserMachine）
```

拿现有生态对照，就能明白它为什么要从头造轮子。Verus 和 Kani 对 Rust 开发者最友好，但底层依赖 Z3（SMT 求解器）以及庞大的 `rustc`/LLVM，可信计算基（TCB，即无法靠证明兜底、只能无条件相信它没错的底层代码）很难收小，也难以把证明一路穿透到内联汇编和最终机器码；CompCert 是已验证编译器的标杆，但没有现代 Rust 的所有权体系，优化水平也离 LLVM O3 有距离；Iris、RustBelt、RefinedRust 理论足够强，却停留在抽象语义层；Lean、Agda、Rocq 擅长写数学证明，但不适合写无 GC、贴着寄存器榨性能的系统软件。

Rattle 的做法很干脆：把过去三十年编程语言与形式化验证界的成果——Rust 语法与 MIR、下一代借用检查 Polonius、验证多线程内存安全的并发分离逻辑、立方体类型论、并发 CompCert 级验证 O3 编译、x86-TSO 内存模型——垂直拧成一根管子。它的 [`RELATED_WORK.md`](https://github.com/anthropics/rattle/blob/main/rattle/RELATED_WORK.md) 几乎就是一份三百多行的经典 PL 与系统论文致谢清单，甚至连标准库里的组件都不含糊：内存分配器仿照 Mimalloc，并发队列锁参考 Hemlock，哈希表吸收了 SwissTable 和 Folly F14 的思路。

为了避免引入“已编译好的不可信二进制”，整套编译器（用 Rattle 自己编写）设计了 6 阶段自举（Stage 0–5）：先用 Cargo 编译出 Rust 写的 AnTT；Stage 1 让 AnTT 解释执行一个用 AnTT 写的迷你参考前端和简单已验证后端，产出第一个很慢、不含证明器的 Rattle 编译器；Stage 2–3 逐步编出完整版和 dev 版；Stage 4–5 连续编出两份 O3 产物，**要求最后两份逐字节完全一致**。这套自举在 12 核 / 32 GiB 内存的 x86-64 Linux 机器上需要跑 4 到 6 小时，期间可能安静无输出长达一小时。[2]

## 2. 长得像 Rust，但底层假设完全变了

如果你只想把一段普通 Rust 放进来跑，Rattle 提供了一个 `#![dialect(Rust)]` 方言开关。仓库里的银行转账示例 `rattle/tests/first_programs/bank/src/main.rt` 写得和常规 Rust 几乎没有区别。

一旦切回 Rattle 原生模式，它的脾气就和 Rust 完全不同了。官方 README 给了 `Vec::at` 的实现，里面直接用了裸指针加法，没有任何运行时边界检查：[1]

```rust
#[total]
pub fn at(&self, index: usize) -> &T
    requires { index < length self.now }
    ensures { specs.IsAt self.now index result.now }
{
    unsafe { &*self.buffer.as_ptr().add(index) }
}
```

数据类型也可以直接挂不变量。下面这个偶数类型来自 `rattle/docs/GUIDE.md`：[3]

```rust
#[derive(Drop)]
pub struct Even {
    n: u8,
    ghost even: { n % 2 ≡ 0 },
}

impl Model for Even {
    ghost Value = { ℕ };
    ghost Even = { λ n. n };
}
```

这里的 `ghost` 字段只存在于证明期，不会落进运行时内存布局；`Model` 则告诉契约系统，在逻辑世界里把 `Even` 当成一个自然数看待。

除了把 `requires` / `ensures` 塞进函数签名，Rattle 在语言层面做了好几处比 Rust 更激进的改动，基本都指向“消除运行时开销”和“降低验证耦合”：

首先是**把运行时检查全部转成编译期证明义务**。在 Rattle 里，`a + b` 不检查溢出，`a[i]` 不检查越界，`a / b` 不检查除零，连 `f32` 和 `f64` 的基础运算都不允许悄悄产生 NaN（需要回绕或 NaN 得显式用 `wrapping_add` 或 `MaybeNan`）。写出来，就得证明它不会越雷池一步。

其次是**默认线性类型（Linear by default）**。Rust 的类型默认是仿射的（affine），最多消费一次，不用可以静默 drop；Rattle 默认要求值**必须精确消费一次**，想让它离开作用域自动销毁，得像上面 `Even` 那样显式 `#[derive(Drop)]` 或实现 `Drop`。泛型参数同样默认线性，想在泛型函数里丢弃 `T` 必须加 `T: Drop` 约束。

第三是**Swift 式可选单态化**。为了避开 Rust 编译慢的痛点（Rattle 的目标是 debug 构建比 Rust 快 10 倍、增量编辑到二进制小于 100 ms），编译器可以把泛型函数只编译一份，运行时通过 witness table 传入类型尺寸和方法；单态化退化为一种可选优化。这个取舍对形式化验证尤其顺手：**不管后续特化出多少份，泛型函数只需要验证一次**。

第四是**把 `unsafe` 和内联汇编纳入同一套逻辑**。`unsafe` 不再意味着“程序员打包票”，而是“Polonius 借用检查器搞不定，改由程序逻辑证明”。它还提供了 `asm fn`——直接写一段 x86 机器码和一份等价 Rattle 函数体，附上契约，由 AnTT 证明机器码满足契约，并并入最终可执行文件的端到端定理。除此之外，语言还加入了原生 `&pin mut`、必须自证数学公理的 `PartialEq`/`Ord`、命名 `impl`（如 `impl Ord for Point as ByX`），以及用锁层级 `Mutex<T, Leveled>` 在编译期排除死锁。

代价同样直观：可读性门槛很高。契约里用 `≡` 表示相等，`×` 表示“且”，`⊎` 表示“或”，`x.now` 表示不可变引用指向的值，`x.old` / `x.new` 分别表示 `&mut` 借用开始前和结束时的值。而且契约目前**不能直接调用 Rattle 函数**，写复杂规约时必须先在 `specs/` 里用 AnTT 写一份数学上的“孪生体（twin）”，再证明参考实现和孪生体等价。

## 3. 为什么说它是写给 AI 用的：AnTT 与几个高调 Demo

### 3.1 AnTT：为 Agent 裁剪的证明助手

回到开头那个数字：156.5 MB 形式化逻辑与证明配 42.6 MB 代码。放在十年前，这种开销足以判任何通用系统语言死刑——人类程序员根本写不动。

Anthropic 的赌注很清楚：当大模型接管绝大多数代码编写后，**生成代码变得极便宜，确认代码没错成为真正的瓶颈**。与其靠人眼去 review 上万行 AI 吐出来的实现，不如让 AI 去扛下 3.7 倍体量的证明苦力活，人类把精力收束到审计几百行高层规约（spec）和一个足够小的可信计算基上。

这种“Agent 优先”的取舍在 AnTT 的设计里体现得很直接。[4] 它底层采用直谓笛卡尔立方体类型论（一类把等价关系直接内建进类型系统的现代证明理论，受 Cubical Agda 和 cooltt 启发），但在工程接口上刻意砍掉了许多“讨好人类、却行为飘忽”的语法糖：
- **少猜测、多显式**：隐式参数推导只采用规则固定、结果唯一的 Miller pattern，不做模糊的启发式猜测，宁可让调用方多写标注。
- **无状态、易局部验证**：证明脚本（tactic）遵循双向类型检查规则，不像 Lean 那样维护步步改写的全局待证目标（goal）状态，Agent 更容易局部生成与排错。
- **默认封闭、便于并行缓存**：所有定义默认不透明（opaque），必须显式 `unfolding` 才展开，防止一处改动引发雪崩式重算，从而撑起声明级并行检查与早停（early cutoff）缓存。

在内核结构上，AnTT 也没有把所有逻辑塞进一个大检查器，而是把 **41 万行负责补全推导细节、但无需信任的前端推导器（elaborator）** 与两个小内核彻底拆开：主内核 `judge`（17,238 行 Rust，带字节码虚拟机加速长计算）负责日常 `antt check`；慢速内核 `proved`（16,574 行）供 `antt-core` 对最终产物复核。仓库根目录甚至专门给 Agent 配了 `skills/rattle/SKILL.md`，里面明确写了一句防作弊条款：永远不要通过弱化契约、加强 `requires`，或者加 `proved = False`、`unproved`、`axioms` 来混过检查。

### 3.2 三个高调 Demo 的真实成色

把这套体系落到实际工作负载上，仓库里最值得看的不是 `Hello World`，而是几个直奔性能极限的 Demo。它们也顺便回答了另一个老问题：**形式化验证会不会把性能拖垮？**

#### Demo 1：已验证的 `zlib`（`rattle/examples/zlib`）[1]
- **核心技巧**：先写约 500 行普通 Rattle 作为 RFC 1950/1951 参考解码器，再让三套实现去满足同一份顶层契约（`lean-zip` 移植版、高速算法版、以及**手写 6 个 AVX-512 内联汇编 kernel 的版本**）。压缩器里一个很漂亮的设计是把“搜索好方案”和“保证正确”彻底拆开：做动态规划选匹配的 `plan` 函数**一条 `ensures` 都没写**，因为最终输出必须经过带契约的 `Blocks`（如 `Blocks::repeat` / `Blocks::literal`）校验——启发式写得再差，最多压出来体积大一点，绝不可能生成错流。
- **基准成绩**：整文件解压速度约为未验证的 `libdeflate` 的 **1.5 倍**，且连 6 个 AVX-512 汇编 kernel 都通过了证明。
- **前提与边界**：测的是 raw deflate，专门在 AMD Zen 5 单一处理器上调优过，且目前不支持流式处理和预设字典。

#### Demo 2：已验证的光线追踪器（`rattle/examples/ray_tracer`）
- **核心做法与保证**：证明分三层推进——实数上的 Kajiya 渲染方程 → 约 170 行 AnTT 写的非确定性路径追踪规约（允许 ε 几何误差） → 多线程 + 8-wide BVH + AVX2/AVX-512 内联汇编实现。不仅证明了无数据竞争和无死锁，还把 IEEE-754 浮点累积误差锁死在 `3/100_000` 以内。
- **基准成绩**：在 520 万到 1,140 万几何体的大场景上，端到端渲染耗时（含 BVH 构建）达到 Intel Embree 4.4 对比基线的 **0.9×–1.0×**。
- **前提与边界**：对比基线是团队自写的向量化 C++ 移植版（调用 Embree 做 BVH 构建与遍历），测于较早版编译器且该基准未随仓库公开；小场景下仍慢 **1.2×–1.6×**，单独看 BVH 构建慢 **4×–5×**。

> *同目录下的 `rounding` 示例也值得一笔：它在类型检查期直接跑 2–3 分钟的数学搜索（沿用 Lefèvre–Muller 弦带与欧几里得算法思路，专门穷举排查浮点最易舍入翻车的边界输入），证明了 17 个 `f32` 初等函数全输入精确舍入，外加 `sin`/`cos`/`tan` 在 `|x| ≤ 6.5` 内精确舍入，连硬例表都不依赖外部信任。*

#### Demo 3：`x86-model` 与 Mathlib / GRH 压测 [5][6]
- **x86-64 / Linux 可执行模型**：ISA 覆盖到 AVX10.2、APX、AMX、Intel VMX / AMD SVM（含嵌套页表）、x2APIC 和 x86-TSO。在 Lean 可执行语义上，5 分钟可以把 4 核 Linux 启动到 shell，15 分钟能在 KVM 中嵌套启动第二个 Linux，还能跑通 Nginx、OpenJDK（含 JIT）、GCC、Doom、CPython+NumPy，甚至在模型上运行 Lean 反过来检验一条关于模型本身的证明（50 分钟）。
- **AnTT 吞吐压测（Mathlib 与 GRH）**：翻译校验了 Lean Mathlib 230,940 条定理中的绝大多数（仅缺 88 条；16 核 / 32 线程冷启动校验 `library` 目标约 6 分钟，完整 `mathlib` 约 12 分钟），并跑通了一个 1.4 GB 证明项的广义黎曼猜想（GRH）Lean 证明。
- **需要澄清的边界**：`antt/mathlib/README.md` 明确说明这**不是新数学成果**，也不是 Rattle 证明了 GRH——只是把外部仓库中 Levent Alpöge 借助 Claude 写的 Lean 证明翻译过来做吞吐压测；原证明**尚未经过同行评审**，且 AnTT 并未证明排中律和选择公理与自身规则相容。[6]

把 `zlib` 和 `ray_tracer` 放在一起看，我觉得这是整个仓库最有启发性的信号：在传统软件工程里，因为怕出内存和并发事故，大家对 AI 写 `unsafe`、SIMD 和手写汇编充满戒心；但在有顶层契约锁死的系统里，**形式化验证反而成了激进优化的安全网**——只要过得了证明器，AI 可以放手把性能卷到 `libdeflate` 和 Embree 的区间，人类不需要看懂那段 AVX-512 汇编是怎么写的。

## 4. 翻开威胁模型：那些被官方自己摊开的硬伤

相比不少只把漂亮 benchmark 放首页的 AI 项目，Rattle 最难得的地方在于它的坦诚。仓库里的 `THREAT_MODEL_DETAILS.md`（392 行）[7] 和 `antt/docs/soundness-record.md` [8] 几乎把所有未解决的洞逐条摊在了阳光下。认真读完这两份文档，也就不会被各种“颠覆”标题带偏。

### 4.1 AnTT 内核与缓存的成熟度

先把 AnTT 和几个主流证明系统并排看一下（数据直接取自 `antt/docs/overview.md` 在 2026 年 12 月整理的对比表，原文也提醒这并非排位）：[4]

| 系统 | 始于 | 内核 / 总代码量（行） | 独立复核现状 |
| :--- | :---: | :--- | :--- |
| AnTT | 2026 | 17,238 / 501,743 | 由慢速内核复核（Lean 一致性证明未公开） |
| Lean | 2013 | 5,850（含运行时 20,000）/ 219,000 | 25 个外部检查器，14 个通过 Mathlib，2 个带证明 |
| Agda | 1999 | 无独立内核（类型检查器 52,925）/ 104,000 | 暂无在用外部检查器 |
| Verus | 2021 | 无独立内核（115,471，另依赖 Z3 与 rustc） | 未见独立复核器 |

AnTT 最大的现实问题不是“有没有独立内核”，而是**太新、且缺少外部审查**。整个 AnTT 只有三个月历史，主内核 `judge`、慢速内核 `proved` 以及 41 万行 elaborator 的核心部分在发布前**只重写了几天**；`rw`、`simp`、`omega`、`grind` 等核心 tactic 甚至是 **12 月 15 日（发布前两天）** 刚换上的。文档直接写明：“**没有任何一个人逐行读过内核代码**”，而且编写和红队攻击都来自同一个模型家族。至于 `proved` 内核通过 Aeneas（Rust 到 Lean 的转译工具）生成的一致性证明（即证明内核本身不会放行假命题），以及相关补丁、旧内核和参考检查器，**都没有随仓库开源**（原文直白地写着“*so you have our word for it*”），且该证明不覆盖任何公理。[4]

漏洞记录同样直接。自 2026 年 8 月 31 日起，Anthropic 用 AI Agent 持续对 AnTT 做红队攻击，主干一共记录了至少 **591 起** *wrong yes*（不该通过的通过了，或含义被曲解）。其中 **31 起允许证明假命题**：**缓存层占了 21 起**（官方直言这是整个系统最薄弱的环节），elaborator 占 5 起，主内核 `judge` 占 4 起，旧内核占 1 起。具体到主内核 `judge` 那 4 起，均可推导出逻辑矛盾（`⊥`）——2 起来自核心代码逻辑，2 起是 32 位计数器溢出（需几十 GiB 内存触发）；其中 2 个曾在主干潜伏超 3 天，累计约 80 小时自动攻击都没撞出来，好在发布前已全部修复。不过截至发布，全部 31 起里仍有 **8 起处于未修复状态**，集中在缓存、深层路径/符号链接，以及自定义公理的隐式推导受库加载顺序影响。[4][8]

### 4.2 未验证前端与验证“逃生舱”

往上看一层，**Rattle 的前端是未验证的“法外之地”**。2026 年 12 月，AI Agent 通读审计了几乎整个 `rattle/` 目录（不含 AnTT 和 x86 模型）：在无 FFI 的已验证后端里找到了 **0 个相对 MIR 的假判决、0 个误编译**；但在前端直接翻出了**约 40 个 bug**，FFI 支持约 10 个。[7] 因为证明验证的是 MIR 而不是源码，前端一旦悄悄选错方法或推导错类型，后端就会“一本正经地证明另一个程序是对的”。文档里列了不少颇为微妙的例子，比如 `use std::clone::Clone as Debug` 会直接跑 `Debug` 宏、某些 `derive` 下 `(&s).clone()` 会克隆 `s` 而非引用、`repr(transparent)` 跨强转函数指针传参不对。

此外，还有三个非常实际的形式化验证“逃生舱”值得留意：

- **栈溢出（及 OOM）被定理放行**：负责保证“机器码行为不超出 MIR 语义”的后端精化定理 `IsCompiledFrom`，允许程序在任意函数调用处因栈溢出或 OOM 直接中止。一旦中止，程序根本没有正常返回，逻辑上就会被判定自动满足任意 `ensures` 契约（即“空洞满足”）。文档自己调侃，一个只生成“一运行就栈溢出”二进制的编译器，同样满足这个证明。
- **容易写错却无警告的契约**：在契约的模式匹配里写 `Some LIMIT`，不会拿它和常量 `LIMIT` 比较，而是绑定一个新变量，匹配**任何** `Some`，且没有任何警告。
- **`--unproved` 模式连安全代码都可能搞坏内存**：Rattle 允许关掉证明快速迭代，但此时 `requires` 不会被检查。由于 `Vec::at` 压根没有运行时边界检查，哪怕普通安全代码或 `.rs` 文件也会直接越界。[7]

### 4.3 运行边界与工程门槛

最后是运行边界与工程门槛，主要卡在三层：

- **编译器自身不在端到端证明内**：最终跑起来的 `rattle` 可执行文件静态链接了 Rust 写的 AnTT（引入约 140 条 FFI 公理）和 musl，且自举流程跳过了证明检查；真要核验，需用独立 AnTT 复核后端证明。
- **硬件与系统层靠测试和假设兜底**：x86 和 Linux 模型与真实硬件的对齐靠 fuzzing 和红队测试而非证明，且实际测的是 Lean 版、与 AnTT 版等价靠假设；同样不防 CPU/内核 bug、`/proc/self/mem`、调试器以及时间/侧信道攻击。
- **工程落地门槛高**：目前仅支持 x86-64 Linux（验证产物为直接系统调用的静态 ELF），强依赖 Bazel、没有包管理器，全套测试需约 2 小时以上与 100 GB 磁盘，加上首页挂着的“**不维护、不接受外部贡献**”，它眼下显然只是一个用于验证想法的实验品。

## 5. 小结

把工程成熟度和研究信号分开看，对 Rattle 的评价其实不难把握。作为一门工具，它离替代 Rust、Lean 或任何生产编译器都还很远——前端几十个已知 bug、内核刚重写几天且无人逐行审读、关键一致性证明未公开、缓存和公理仍有未闭环的洞，官方文档自己也反复提醒不要用于生产或校验不可信代码。

但把它当成“AI 糊出来的 700 MB 垃圾”显然同样失实。三位作者在几个月内借助 Claude，把一门现代系统语言、三套经审计零误编译的验证后端、一个能吞下 23 万条 Mathlib 定理的立方体类型论证明助手，以及一套能启动 Linux 和嵌套 KVM 的 x86 模型完整串了起来，还顺手在 `zlib` 和 `ray_tracer` 上跑出了接近甚至超过手调 C/C++ 库的速度。更重要的是，它给出了一种在 AI 圈相当少见的审计姿态：不是把问题藏起来，而是用 Agent 持续攻击自己，把 591 条 *wrong yes*、40 个前端 bug 和所有假设边界写进主文档公开对照。

我更倾向于把 Rattle 看作一份提前落地的工程路线图。即便这个具体仓库明天就彻底停更，它已经证明了一件事的方向可行性：当代码生成越来越廉价，软件工程未必只能靠堆更多单测和更累的 Code Review 去兜底，形式化验证的成本曲线正在被 AI 重新拉平。当然，它也顺手把最后一个、也最难的堡垒留给了人类——哪怕有一天“证明实现符合规约”真的接近零成本，**怎么把脑子里模糊的业务意图，准确无误地写成那几百行没有歧义、且人类自己也能读懂的规约**，依然没有答案。

## 参考

[1] anthropics/rattle，`README.md`，GitHub。<https://github.com/anthropics/rattle>

[2] anthropics/rattle，`rattle/README.md` 与 `rattle/bootstrap/README.md`，GitHub。<https://github.com/anthropics/rattle/blob/main/rattle/README.md>

[3] anthropics/rattle，`rattle/docs/GUIDE.md`，GitHub。<https://github.com/anthropics/rattle/blob/main/rattle/docs/GUIDE.md>

[4] anthropics/rattle，`antt/README.md` 与 `antt/docs/overview.md`，GitHub。<https://github.com/anthropics/rattle/blob/main/antt/docs/overview.md>

[5] anthropics/rattle，`x86-model/README.md` 与 `x86-model/x86/docs/COVERAGE.md`，GitHub。<https://github.com/anthropics/rattle/tree/main/x86-model>

[6] anthropics/rattle，`antt/mathlib/README.md`，GitHub。<https://github.com/anthropics/rattle/blob/main/antt/mathlib/README.md>

[7] anthropics/rattle，`rattle/docs/THREAT_MODEL.md` 与 `rattle/docs/THREAT_MODEL_DETAILS.md`，GitHub。<https://github.com/anthropics/rattle/blob/main/rattle/docs/THREAT_MODEL_DETAILS.md>

[8] anthropics/rattle，`antt/docs/soundness-record.md`，GitHub。<https://github.com/anthropics/rattle/blob/main/antt/docs/soundness-record.md>
