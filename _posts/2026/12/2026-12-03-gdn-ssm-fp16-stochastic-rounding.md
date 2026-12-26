---
layout: article
title: 混合架构的循环状态精度：GDN 遗忘门、Nemotron 3 随机舍入与 SSM FP32 源码拆解
tags: LLM AIInfra Precision
---

在讨论混合架构（Hybrid Linear-Attention / SSM + Transformer）的推理低精度优化时，圈内流传着一句信息量很大的工程总结：

> “GDN 那个遗忘门天生抗纯 FP16 掉精度；老黄在 Nemotron 3 里面给 SSM FP16 用的方法是随机舍入；一般用上 SSM 的，都是精度 FP32（SSM + Conv 这里）。”

一句话点中了**带循环状态（Recurrent State）大模型在低精度推理中最棘手的三个问题**。这篇笔记结合论文推导、标量数值仿真与 `Megatron-LM`（`core v0.16`）源码，把这三层判断逐一拆透、核实对错与边界。

<!--more-->

## 1. 先给结论：三句话分别对了多少

先把整篇文章的定性判断摊在前面（具体实验数字与推导见下文各节）：

1. **“一般用上 SSM 的，SSM + Conv 通常留 FP32”——工程常态大体成立，但必须区分「算子内部累加」与「参数/缓存存储」**：核心核函数内部的状态更新与 log-decay 几乎全用 FP32；但翻开源码会发现，`conv1d` 权重与部分推理缓存常跟随模型 dtype，并非所有张量都锁死 FP32。
2. **“Nemotron 3 用随机舍入（SR）救 FP16 SSM 缓存”——完全属实且有论文数据支撑**：NVIDIA 在 Nemotron 3 Super 中发现，FP16 普通最近舍入（RTN）写回会导致思维链明显膨胀，改用 FP16 + 5 轮 Philox（轻量伪随机数生成器）随机舍入后，推理长度与精度双双追平 FP32 缓存。
3. **“GDN 遗忘门天生抗纯 FP16 掉精度”——直觉有数学根源，但表述偏绝对（已有实测反例）**：GDN 的 Delta Rule 残差自校正与门控非线性压缩确实让它比纯 Mamba 更抗上游量化噪声，FP16 尾数也比 BF16 细 8 倍；但在**与当前 key 正交的方向**上它退化为纯标量遗忘，长记忆 head 照样会被 FP16 RTN“冻死”，已在 Qwen3.5 上出现实测长度膨胀反例。

## 2. 背景速览：Mamba-2 与 GDN 的状态递推长什么样

现代长上下文混合模型（如 Qwen3-Next / Qwen3.5、NVIDIA Nemotron 3、Kimi Linear、Falcon-H1）通常用 **线性注意力 / 状态空间模型（SSM）层** 替换大部分 Softmax Attention（常见配比 `SSM/线性层 : Full Attention = 3:1`），仅保留少量 Full Attention 兜底。

这类层的共同特征是：**没有随序列长度线性增长的 KV Cache，而是把全部历史信息压缩进一个固定大小的循环状态矩阵 $$S_t$$**，每步 decode 原地更新写回；输入前端通常再配一个短因果深度卷积（`ShortConv / conv1d`，kernel size 一般为 $k=4$）捕获局部上下文。

### 2.1 Mamba-2（典型 SSM，Nemotron 3 采用）

Mamba-2 [1] 每个 head 的状态递推为：

$$
S_{t,h} = a_{t,h} S_{t-1,h} + \Delta_{t,h} x_{t,h} B_{t,g(h)}^\top
$$

其中标量遗忘门由对数参数 $$A_{\log}$$ 和输入依赖步长 $$\Delta_t$$ 决定（$$\text{dt\_logit}_{t,h}$$ 为步长分支的线性投影输出，区别于 Mamba-2 的输出门控分支 $z$）：

$$
a_{t,h} = \exp\big(-\Delta_{t,h} \exp(A_{\log,h})\big) \in (0, 1), \qquad \Delta_{t,h} = \mathrm{softplus}(\text{dt\_logit}_{t,h} + b_{\Delta,h})
$$

关键特征：**写入项与旧状态 $$S_{t-1,h}$$ 无关**——本质是一个纯粹的“旧记忆按标量衰减 + 新内容直接叠加”的线性系统。

### 2.2 GDN（Gated DeltaNet，Qwen3-Next / Qwen3.5 采用）

**GDN（Gated Delta Networks）** [2] 在 Mamba-2 的标量遗忘门 $$\alpha_t$$ 之外引入了 **Delta Rule（增量误差更新）**。记遗忘后的状态为 $$X_t = \alpha_t S_{t-1}$$，GDN 先拿旧记忆去“回忆”当前 key $$k_t$$ 对应的 value（即 $$X_t k_t$$），再把预测残差 $$v_t - X_t k_t$$ 按写入步长 $$\beta_t \in (0, 1)$$ 写回：

$$
S_t = X_t + \beta_t (v_t - X_t k_t) k_t^\top = S_{t-1} \underbrace{\alpha_t \left(I - \beta_t k_t k_t^\top\right)}_{M_t} + \beta_t v_t k_t^\top
$$

其中：
- $$k_t$$ 通常做 L2 归一化（$$\lVert k_t \rVert_2 = 1$$）；
- $$\alpha_t = \exp(g_t) \in (0, 1)$$ 是全局遗忘门，$$g_t = -\exp(A_{\log})\,\mathrm{softplus}(\text{alpha\_logit}_t + b_\Delta)$$；
- $$\beta_t = \sigma(\text{beta\_logit}_t) \in (0, 1)$$ 是写入强度 / 擦除步长；
- $$(I - \beta_t k_t k_t^\top)$$ 是广义 Householder 变换 / 擦除算子（当 $$\beta_t = 1$$ 时退化为正交投影），用于**沿 $$k_t$$ 方向定点擦除旧关联**。

## 3. 为什么说“GDN 天生抗纯 FP16”？合理之处与硬边界

### 3.1 误差传播对比：Mamba-2 靠被动衰减，GDN 自带定向纠偏

固定单层每步的输入、key 与门控，设状态误差为 $$E_t = \widehat{S}_t - S_t$$，第 $t$ 步舍入新引入的局部误差为 $$\eta_t$$：

- **Mamba-2 的误差递推**：

  $$
  E_t = a_t E_{t-1} + \eta_t
  $$

  历史误差在所有方向上**只靠标量 $$a_t$$ 被动衰减**。如果某个长记忆 head 的 $$a_t \approx 0.9999$$，历史误差几乎消不掉，会长期残留累积。

- **GDN 的误差递推**：

  $$
  E_t = E_{t-1} M_t + \eta_t, \qquad M_t = \alpha_t (I - \beta_t k_t k_t^\top)
  $$

  把旧误差 $$E_{t-1}$$ 沿单位向量 $$k_t$$ 做正交分解，会分裂出两条截然不同的演化轨道：
  1. **平行于 $$k_t$$ 的分量**：乘以特征值 $$\alpha_t(1 - \beta_t)$$。这就是**残差自校正（self-correcting）效应**——如果旧状态沿 $$k_t$$ 方向因为舍入偏大了，回忆出的预测值 $$\alpha_t \widehat{S}_{t-1} k_t$$ 也会偏大，残差 $$v_t - \alpha_t \widehat{S}_{t-1} k_t$$ 会相应减小（引入负向误差修正 $$-\alpha_t E_{t-1} k_t$$），把多余误差扣回来。
  2. **正交于 $$k_t$$ 的分量**：乘以特征值 $$\alpha_t$$，与 Mamba-2 的纯标量衰减**完全一致**。

### 3.2 支持“GDN 抗低精度”的三条真实依据

1. **上游 W4A4 GEMM 量化下的定向擦除与误差有界**（*Why Gated DeltaNet Survives 4-Bit Quantization* [3]，注意该研究针对的是**上游线性层权重/激活 NVFP4 W4A4 量化**，而非将循环状态本身压到 4-bit）：当 $$0 \le \beta_t \lVert k_t \rVert^2 \le 2$$ 时，转移矩阵谱范数 $$\lVert M_t \rVert_2 = \alpha_t < 1$$，误差不会指数爆炸；活跃 key 方向的持续覆写会让注入的误差脉冲在**几百步内被迅速遗忘**（远快于 $$\alpha_t$$ 的名义半衰期），使 32K 上下文内的量化噪声被钉在平坦上限内。
2. **门控非线性压缩（Gate Dampening）** [3]：遗忘门和写门经过 `softplus → exp` 与 `sigmoid` 映射后，饱和区会大幅吸收上游线性投影误差——文献测得约 **11% 的 GEMM 量化误差**经过门控参数化后，在最终门控输出上仅剩约 **2%**。
3. **FP16 有效尾数比 BF16 细 8 倍**：很多工程体感来自 FP16 与 BF16 的横向对比。含隐含位的有效尾数位宽分别为 **FP32 = 24 bit、FP16 = 11 bit、BF16 = 8 bit**；在 $[0.5, 1)$ 区间，最近偶数舍入（RTN）吞掉微小变化的半间距（half-ULP）分别是：
   - FP32：$$2^{-25} \approx 2.98 \times 10^{-8}$$
   - FP16：$$2^{-12} \approx 2.44 \times 10^{-4}$$
   - BF16：$$2^{-9} \approx 1.95 \times 10^{-3}$$

### 3.3 数值仿真：为什么“抗纯 FP16”并不绝对

低精度循环状态真正的杀手是 **RTN（最近舍入）引发的衰减停滞（Stagnation / Freezing）**：只要单步净衰减 $$\lvert \Delta s \rvert = (1 - a)\lvert s \rvert$$ 小于当前区间的 **half-ULP**，即便递推本身用高精度算，**写回 16-bit 缓存的瞬间也会被四舍五入回原值**，旧记忆彻底“冻死”。

下面做一组纯标量仿真（从 $$s_0 = 1$$ 出发，每步用 FP64 精确计算衰减，仅写回时做一次 RTN；GDN 行取无写入项 $$v=0$$）：

| 场景与步数 | 精确值 | FP16 RTN | BF16 RTN | FP32 RTN | 现象 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| $a = 0.999$，1,000 步 | 0.367695 | 0.377441 | 1.000000 | 0.367695 | BF16 冻在 1.0；FP16 基本跟住 |
| $a = 0.9997$，10,000 步 | 0.049765 | 0.813477 | 1.000000 | 0.049765 | **FP16 降到 `0.8134765625` 后卡死** |
| $a = 0.9999$，10,000 步 | 0.367861 | 1.000000 | 1.000000 | 0.367861 | 长记忆 head 下 **FP16 与 BF16 全冻死** |
| GDN 沿 $$k_t$$（$$\alpha=0.9999, \beta=0.25$$，8 步） | 0.100033 | 0.100037 | 0.099609 | 0.100033 | Delta Rule 将有效系数压至 0.7499，正常衰减 |

一张表就把边界划清了：
- **沿当前 $$k_t$$ 方向**：Delta Rule 让单步步幅远超 half-ULP，FP16 几乎无损；
- **在 $$k_t$$ 的正交子空间**：没有 Delta 擦除，长记忆 head（$$\alpha_t \to 0.9999$$）下 **纯 FP16 照样冻死**；
- **动态范围硬伤**：FP16 最大有限值仅 `65,504`、最小正次正规数约 `5.96e-8`，如果连 `A_log.exp()` 等门控计算也落在纯 FP16 里，$$\exp(12)$$ 直接 `Inf` 溢出，$$\exp(-20)$$ 直接下溢成 `0`。

### 3.4 论文实测反例（Qwen3.5 GDN 混合架构）

2026 年底三篇针对 Qwen3.5 **状态缓存本身量化**的论文给出了直接反例：

- **纯 FP16 状态缓存膨胀**（*Low-Bit GDN Recurrent-State Quantization*, `arXiv:2610.39931`, Table 6 [4]）：在 **Qwen3.5-4B** 上保持 BF16 权重与 FP32 内部更新，**仅把 GDN 持久状态从 FP32 改为纯 FP16 RTN**，7 项推理任务的平均输出长度就从 **24.94k 涨到 28.72k**。
- **BF16 状态缓存复读灾难**（*Lost in Rounding*, `arXiv:2611.12127`, Table 1 [5]）：在 **Qwen3.5-9B** 上改为 BF16 RTN 后，590 道竞赛数学题触及 32K 上限的样本从 **118 翻倍至 223**，总体正确率从 **85.6% 暴跌至 70.8%**；放宽至 128K 后，未完成样本中 **85% 陷入精确复读死循环**。换用**随机舍入**写回 BF16 后，正确率立刻恢复到 **85.6%–87.6%**——直接证明元凶是 RTN 的系统性舍入偏置，而非 16-bit 分辨率本身。
- **4-bit 状态缓存下更敏感**（*Joint KV-Cache and Recurrent-State Quantization*, `arXiv:2611.38968` [6]）：与 [3] 只量化上游 W4A4 GEMM 不同，当**把循环状态缓存本身压到 4-bit** 时，GDN（Qwen3.5）的对数困惑度（NLL）损失约 1 nat（等价于 PPL 放大约 2.7 倍），反而比 Mamba-2（Falcon-H1）更敏感，需要引入**量化误差反馈（Error Feedback，跨步补偿量化残差 $$S_t - Q(S_t)$$）** 才能兜底。

## 4. Nemotron 3 怎么用“随机舍入”救 FP16 SSM 缓存

### 4.1 痛点：FP16 RTN 让长推理输出暴涨 +36.95%

NVIDIA 的 **Nemotron 3 Super** [7] 与 **Nemotron 3 Ultra** [8] 采用 MoE + Mamba-2 + Attention 混合架构并支持 1M 上下文。为了在高并发长推理下把 SSM State Cache 显存和 HBM 带宽压力砍半，团队希望将状态缓存从 FP32 降到 FP16。

但在 **Nemotron 3 Super 技术报告 §4.3（Table 9）** 中，直接用 **FP16 RTN** 写回会产生严重的**相干舍入偏置（Coherent Rounding Bias）**——每步截断误差朝同一方向累积，导致思维链明显膨胀：

| Nemotron 3 Super（BF16 权重/激活）SSM 缓存配置 | LiveCodeBench 平均输出长度 | 相对 FP32 变化 |
| :--- | ---: | ---: |
| FP32 状态缓存（基线） | 21,769 tokens | — |
| **FP16 + 普通最近舍入（RTN）** | **29,812 tokens** | **+36.95%（严重膨胀）** |
| **FP16 + 随机舍入（SR，5 轮 Philox）** | **21,392 tokens** | **持平基线** |

> *注：Nemotron 3 训练端也在 NVFP4 梯度上使用了随机舍入防止小梯度消失；这里讨论的是推理端 Mamba SSM State Cache 的 FP16 随机舍入写回。*

### 4.2 原理：把致命的“系统性漂移”换成“零均值微噪声”

设 FP32 递推算出的新状态为 $y$，夹住它的两个相邻 FP16 网格点满足 $$l < u$$ 且 $$l \le y \le u$$：
- **RTN**：只要单步变化量小于 half-ULP（无论是向上微增 $$y < (l+u)/2$$ 还是向下微减 $$y > (l+u)/2$$），就会连续数千步永远被舍回原网格点；
- **SR（Stochastic Rounding）**：以概率 $$p = \frac{y - l}{u - l}$$ 向上舍入到 $u$，以概率 $$1 - p$$ 向下舍入到 $l$：

$$
Q_{\mathrm{SR}}(y) = \begin{cases}
u, & \text{with probability } \frac{y - l}{u - l} \\[4pt]
l, & \text{with probability } \frac{u - y}{u - l}
\end{cases}
$$

其条件期望**严格无偏**：

$$
\mathbb{E}\big[Q_{\mathrm{SR}}(y) \mid y\big] = u \cdot \frac{y-l}{u-l} + l \cdot \frac{u-y}{u-l} = y
$$

这样一来，持续数千步的微小衰减或更新不再被吞成零，而是以正确的期望速率演进——**把致命的“方向性漂移”转化成了“零均值的微小随机噪声”**，而零均值噪声又恰好能被 SSM 的衰减门随时间自然抹平。

### 4.3 硬件指令与主流推理引擎配置

NVIDIA 选择 **FP16 + SR** 而非 INT8/FP8 块量化，核心原因有两点：一是无需额外存储与加载 Block Scale 因子，访存开销极低；二是 **Blackwell 架构**（PTX 8.7+ / `sm_100`）提供了原生随机舍入指令 `cvt.rs.satfinite.f16x2.f32`，配合轻量级 **5 轮 Philox PRNG** 在 kernel 写回状态时顺手完成，几乎零额外延迟。

主流推理引擎已经将该能力做成标准开关：

```bash
# vLLM 部署 Nemotron 3 等 Mamba 混合模型启用 FP16 SSM 缓存 + 随机舍入
vllm serve <model-path> \
    --mamba-ssm-cache-dtype float16 \
    --enable-mamba-cache-stochastic-rounding \
    --mamba-cache-philox-rounds 5
```

- **vLLM**：`--enable-mamba-cache-stochastic-rounding` 配合 `--mamba-ssm-cache-dtype float16` 与 Philox 轮数控制；
- **TensorRT-LLM**：提供对应的 `mamba_ssm_stochastic_rounding` 与 Philox 轮数选项；
- **SGLang**：通过 `--mamba-ssm-dtype` 将 SSM 状态精度与卷积状态/权重精度解耦。

## 5. “SSM + Conv 通常跑 FP32”——对照 `Megatron-LM` 源码做精细区分

工程上常把“SSM 和 Conv 留 FP32”笼统地说成一句话，但翻开 `Megatron-LM`（`core v0.16`）[9] 与上游 CUDA/Triton kernel 源码，必须拆成**「参数存储」「算子内部累加」「推理状态缓存」**三个维度才准确：

1. **Mamba-2 训练与参数（`megatron/core/ssm/mamba_mixer.py`）**：`conv1d` 权重与 `dt_bias` 按 `config.params_dtype` 创建，`A_log` 初始化为 FP32；前向对 `A_log.float()` 求指数并传 `dt_bias.float()` 给 fused scan。但注意 [Float16Module]({% post_url 2025/11/2025-11-29-float16module %}) 会对整个模块执行 `.half()` / `.bfloat16()`，并非所有参数都永驻 FP32。
2. **Mamba-2 推理缓存与内核（`mamba_mixer.py` / `dynamic_context.py`）**：静态推理中 `conv_state` 跟随 `conv1d.weight.dtype`，`ssm_state` 跟随 `in_proj.weight.dtype`；动态推理两者均跟随 `params_dtype`。上游 Triton `selective_state_update` 与 `causal-conv1d` 均采用 **FP32 内部累加、按缓存/输入 dtype 写回**。
3. **Gated DeltaNet 隐蔽溢出坑（`megatron/core/ssm/gated_delta_net.py:365`）**：`conv1d`、`A_log`、`dt_bias` 同样按 `params_dtype` 创建，其门控计算写着：

   ```python
   # In fp32
   g = -self.A_log.exp() * F.softplus(alpha.float() + self.dt_bias)
   ```

   尽管注释写着 `# In fp32`，`self.A_log.exp()` 会**先按 `A_log` 原 dtype 求指数**再与右侧 FP32 张量做类型提升——若在纯 FP16 下运行仍存在先溢出的隐患。确定性 chunk 路径则把 `Q/K/V/beta/g` 升 FP32 计算块间状态，最后将输出 `core_attn_out` 转回原 dtype。

综合源码来看，为什么生产部署仍习惯把 `ssm_state` 和 `conv1d` 当成高精度保护区？
- **SSM 状态递推（`ssm_state` + `A_log` + `dt_bias`）**：涉及数万步指数连乘和精细读写，算子内核（FLA 即 flash-linear-attention / `selective_state_update` / cuDNN GDN）内部的累加器与 log-decay 几乎无一例外锁死 FP32；推理引擎在未开 SR 时也普遍默认 `float32` 兜底。
- **短卷积（`conv1d`）**：参数量极小（仅 $$\text{conv\_dim} \times k$$，$k=4$，覆盖 Mamba-2 的 `x/B/C` 或 GDN 的 `q/k/v` 通道），占显存与算力微乎其微，却紧贴门控前端。算子内部做 FP32 累加，激进量化配方（W4A4 / FP8）通常会直接跳过 `conv1d` 以零成本换稳定性。

## 6. 工程落地选型速查清单

面对 Mamba-2 / GDN 混合架构的低精度部署，可以直接按下面四条决策：

| 场景与目标 | 推荐配置 | 避坑重点 |
| :--- | :--- | :--- |
| **追求绝对零精度损失（显存充裕）** | 算子内部累加 + 门控 `exp` + 持久状态缓存均留 **FP32** | 核查框架是否像 `gated_delta_net.py:365` 那样漏掉了 `A_log.float()` |
| **高并发长上下文，需将状态缓存砍半** | **FP32 递推更新 + FP16 随机舍入（5 轮 Philox SR）写回** | 优先选带原生 SR 指令的 Blackwell；**切忌裸用 FP16 RTN**（易触发长思考膨胀） |
| **BF16 权重/激活下的状态缓存** | **严禁直接 BF16 RTN**；必须留 FP32 或改用 FP16/BF16 + SR | BF16 有效尾数仅 8 bit，RTN 极易触发长记忆停滞与精确复读死循环 |
| **4-bit 权重/激活（W4A4）或状态极端压缩** | 上游线性层可上 W4A4，但 `conv1d` 与门控留高位宽；4-bit 状态缓存须引入 Error Feedback | 区分“W4A4 GEMM 量化”与“4-bit 状态缓存量化”，GDN 对后者反而更敏感 |

## 参考

1. Tri Dao, Albert Gu. *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality* (Mamba-2). ICML 2024, [arXiv:2405.21060](https://arxiv.org/abs/2405.21060).
2. Songlin Yang, Jan Kautz, Ali Hatamizadeh. *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR 2025, [arXiv:2412.06464](https://arxiv.org/abs/2412.06464).
3. Sergii Kozyrev, Davyd Maiboroda. *Why Gated DeltaNet Survives 4-Bit Quantization: NVFP4 W4A4 for the Recurrent Half of a Hybrid 27B LLM*. Sep 2026, [arXiv:2609.04098](https://arxiv.org/abs/2609.04098).
4. Qinghang Huang, Xuchu Huang, Xunzhao Yin. *Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows*. Oct 2026 (Table 6), [arXiv:2610.39931](https://arxiv.org/abs/2610.39931).
5. Yuchuan Weng, Xin Chen, Chi Liu. *Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer*. Nov 2026, [arXiv:2611.12127](https://arxiv.org/abs/2611.12127).
6. Minseok Shin. *Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs*. Nov 2026, [arXiv:2611.38968](https://arxiv.org/abs/2611.38968).
7. NVIDIA. *Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning*. 2026 (§4.3 & Table 9), [arXiv:2604.12374](https://arxiv.org/abs/2604.12374).
8. NVIDIA. *Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning*. 2026, [arXiv:2606.15007](https://arxiv.org/abs/2606.15007).
9. NVIDIA Megatron-LM (`core v0.16`): `megatron/core/ssm/mamba_mixer.py` 与 `megatron/core/ssm/gated_delta_net.py` ([NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)).
