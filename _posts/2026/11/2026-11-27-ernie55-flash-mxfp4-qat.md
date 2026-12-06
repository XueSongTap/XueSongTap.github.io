---
layout: article
title: ERNIE-5.5-Flash-Preview 的量化方案：FP4 是怎么混进去的，又是怎么做到的
tags: LLM quantization AIInfra
---

2026 年 11 月 24 日，百度在 Hugging Face 上发布了 ERNIE-5.5-Flash-Preview。[1] 它是 ERNIE-5.5-Flash-Base 之后第一个经过后训练的 checkpoint：280B 总参数、每个 token 激活 14B 的 MoE，上下文 1M。和 Base 相比，它最显眼的变化是默认权重从 268.6 GiB 降到了 154.5 GiB——因为一部分权重变成了 FP4。

模型卡里关于精度只有一行：「Blockwise FP8；routed experts in MXFP4 (W4A8, quantization-aware trained)；FP8 KV cache；FP4 DSA indexer」。这篇围绕两个问题把这一行拆开：

1. **怎么混**：FP4 用在了哪些张量上，其余部分是什么精度，为什么这样切分。
2. **怎么做到**：从 FP8 的 Base 到 FP4 的 Preview，中间的训练是怎么做的，为什么不需要校准。

文中的张量 dtype 和形状来自仓库里的 `config.json` 和 safetensors 文件头，不需要下载权重。

<!--more-->

## 1. 先看结论

- **混合方式**：全模型是 blockwise FP8，只有 MoE 的路由专家换成 MXFP4。`config.json` 的 `quantization_config` 与 Base 相同，只多了一个键 `"expert_dtype": "mxfp4"`（Base 和 Preview-FP8 的配置里都没有这个键）。路由专家占约 96.6% 的参数，所以只动这一块，体积就几乎减半。
- **实现方式**：不是把 Base 的 FP8 权重离线转成 FP4（PTQ），而是在后训练阶段做 W4A8 量化感知训练（QAT）。训练前向里的伪量化与推理使用相同的分组粒度、scale 和舍入规则，因此导出后直接部署，不需要额外校准。

同一份后训练结果导出了三个仓库：

| 仓库 | 精度 | 体积 |
|---|---|---|
| ERNIE-5.5-Flash-Preview（默认） | FP8 + MXFP4 路由专家 | 154.5 GiB |
| ERNIE-5.5-Flash-Preview-FP8 | 全 blockwise FP8 | 281.1 GiB |
| ERNIE-5.5-Flash-Preview-BF16 | 全 BF16，用于微调 | 558.4 GiB |
| （参考）ERNIE-5.5-Flash-Base | blockwise FP8 | 268.6 GiB |

模型卡的建议是：有 FP4 kernel 的硬件用默认仓库，没有的用 FP8 或 BF16，微调从 BF16 开始。

## 2. 怎么混：FP4 落在哪里

### 2.1 路由专家：唯一的 FP4 权重

模型共 43 层。第 0 层是 dense FFN（`first_k_dense_replace: 1`），第 1–42 层是 MoE：每层 512 个路由专家、1 个共享专家，每个 token 选 10 个路由专家。专家本身很窄，`moe_intermediate_size` 和 `moe_latent_size` 都是 2048——token 先经 `fc1_latent_proj` 从 4096 维投到 2048 维的潜空间，再送进专家。

被压到 MXFP4 的就是这些张量：

```text
model.layers.{1..42}.block_sparse_moe.experts.{0..511}.{w1,w2,w3}
```

它们的参数量：

$$
42 \times 512 \times 3 \times 2048 \times 2048 \approx 270.6\text{B},\qquad 270.6 / 280 \approx 96.6\%.
$$

在 safetensors 里，每个专家矩阵存成两个张量：

| 张量 | dtype | 形状 | 含义 |
|---|---|---|---|
| `weight` | I8 | [2048, 1024] | 每字节打包两个 4-bit FP4（E2M1），逻辑形状 [2048, 2048] |
| `weight_scale_inv` | F8_E8M0 | [2048, 64] | 每 32 个权重共享 1 个 2 的幂 scale |

这正是 OCP MX 规范里的 MXFP4：[2] 32 个元素一组，组内共享一个 E8M0（只有指数、没有尾数）的 scale。对比一下其余层的 FP8：E4M3 的值配 128×128 一块的 scale（存为 F32），分组大得多。FP4 只有 16 个可表示值，必须用更细的分组把动态范围局部化，否则一组里的大值会把小值全部舍成 0。

用这个格式可以算出默认仓库的体积。路由专家每个参数占 $0.5 + 1/32 \approx 0.531$ 字节：

$$
270.6\text{B} \times 0.531\ \text{B} \approx 143.7\ \text{GB} \approx 133.9\ \text{GiB}.
$$

这只是主干。checkpoint 里还有一个 `model.mtp` 模块（DSpark 投机解码的 draft head），带 3 个同样结构的 MoE block，约 20B 参数，其中 19.33B 是路由专家，也存成 MXFP4。把账算全：

| 部分 | 体积 |
|---|---|
| 主干 42 层路由专家（含 scale） | 133.875 GiB |
| `model.mtp` 的 3 个 MoE block 路由专家 | 9.5625 GiB |
| 其余所有张量（FP8 / BF16 / FP32）及 scale | 11.053 GiB |
| 合计 | 154.490 GiB |

和仓库索引里的 `total_size`（165,882,599,176 字节）逐字节对得上。这也解释了另一个数字：模型卡说 280B，但 BF16 仓库 558.4 GiB 折算约 300B 参数。两者差的约 20B 就是 `model.mtp`。算上它，整个 checkpoint 里路由专家占 $(270.6+19.3)/299.6 \approx 96.8\%$，比例基本不变。

### 2.2 DSA indexer：运行时的 FP4

另一处 FP4 不在权重里，而在推理时的缓存和打分上。

`compress_ratios` 里有 6 个位置是 `-2`，对应第 7、14、21、28、35、42 层。这 6 层是带动态稀疏注意力（DSA）的 MLA 层，其余层用 128 倍压缩的 HCA。每个 DSA 层有一个轻量 indexer，给历史 token 打分，选出 Top-2048（`index_topk: 2048`）参与注意力。

indexer 的 KV 在推理时以 MXFP4 存储，vLLM 的启动参数里能直接看到：

```bash
--attention-config '{"indexer_kv_dtype":"mxfp4"}'
```

注意 indexer 自己的投影权重 `indexer.wq_b` 仍以 FP8 存储，FP4 指的是推理时 indexer 的 KV 和打分。indexer 只负责「挑哪些 token」，不直接参与注意力输出，对精度不敏感，适合用 FP4。模型卡还提到两个配套优化：按 query 只算一部分 indexer head（head routing），以及用阈值提前剔除低分候选（精确过滤，不改变 TopK 结果）。在 1M 上下文下，这两项让 indexer 这一步提速 40%（模型卡没有给端到端数字）。

### 2.3 其余部分：FP8 和 BF16

| 模块 | 精度 | 说明 |
|---|---|---|
| 路由专家 `experts.*.w1/w2/w3`（主干和 MTP） | MXFP4（E8M0 scale），运行为 W4A8 | ~96.6% 参数 |
| DSA indexer 的 KV / 打分 | MXFP4 | 运行时 |
| 共享专家 `shared_experts.*` | Blockwise FP8（E4M3，128×128 一块，scale 存为 F32） | 每个 token 必经 |
| 潜空间投影 `fc1/fc2_latent_proj` | Blockwise FP8 | 4096 ↔ 2048 |
| 第 0 层 dense FFN、各层注意力线性层 | Blockwise FP8 | 含 q/kv/o 投影和 indexer 的 `wq_b` |
| 主干 KV cache | FP8 | |
| DSpark 的 `feature_projection` | Blockwise FP8 | |
| Embedding、LM head、router、norm、HCA 压缩器线性层、DSpark 其余投影 | BF16 | 参数少或对数值敏感 |
| hyper-connection 系数、router bias（`e_score_correction_bias`）、HCA 压缩器的 `ape` | FP32 | 极小，保证数值稳定 |

### 2.4 为什么这样切

切分的依据是两个维度：**参数占比**和**每个 token 是否必经**。

- 路由专家参数多、每个 token 只用 10/512。单个专家的量化误差只影响路由到它的那部分 token，而它占了几乎全部体积，压它收益最大、风险最分散。
- 共享专家、潜空间投影、注意力、第 0 层 FFN 每个 token 都要经过，误差会累积到所有输出上，留在 FP8。
- embedding、LM head、router、norm 直接决定输入表示、输出分布和路由选择，对数值最敏感，留在 BF16 甚至 FP32。

这些高精度部分加起来只占主干约 3.4% 的参数，保留它们几乎不占空间。

## 3. 怎么做到：后训练里的 W4A8 QAT

### 3.1 官方说了什么

模型卡对训练只给了几句话：

- W4A8 QAT 是在**后训练**阶段加入的。在此之前的 mid-training 负责能力过渡，并把上下文从 128K 扩到 1M。
- 训练里的伪量化和推理**使用相同的粒度、scale 和舍入规则**，因此训练和推理数值一致，不存在两者不匹配带来的精度差。
- 训练吞吐基本不受影响；导出的权重直接按 W4A8 部署，不需要额外转换或校准。

也就是说，路由专家不是「训完再压」，而是在后训练里一直「按 FP4 的样子」参与前向。

### 3.2 按标准 QAT 的做法理解

模型卡没有给出更多细节，下面按标准 QAT 的做法补上理解，不是官方描述：

1. **主权重保持高精度。** 优化器状态和主权重留在高精度（通常是 FP32），否则一次很小的更新 $\Delta w$ 会直接被 4-bit 的量化步长吞掉。
2. **前向「戴着 FP4 眼镜」算 loss。** 路由专家的前向先把主权重按 MXFP4 规则量化再反量化（32 个一组、E8M0 scale、同样的舍入），激活用 FP8，即 W4A8；其余线性层走 FP8。量化误差因此直接进入 loss，其他层看到的特征也带着 MXFP4 噪声，会一起学会补偿。
3. **反向用直通估计（STE）。** 量化函数几乎处处导数为 0，STE 把它当成恒等映射，梯度原样回到高精度主权重。小更新在主权重里不断累积，跨过量化格点的中点后，前向的 FP4 值才跳到相邻的格点。
4. **训练会自己压离群值。** 32 个权重共享一个 scale，组里一旦有个很大的值，scale 被它撑大，其余权重就会被舍入到 0，loss 随之变差。梯度会推着权重分布变平，变成对 MXFP4 更友好的形状。
5. **从同一份主权重导出三个版本。** 训练结束后，按 MXFP4+FP8、FP8、BF16 分别导出。MXFP4 版本与训练前向完全一致，所以不用再校准。

### 3.3 为什么不用 PTQ

如果直接拿 Base 的 FP8 权重离线转 FP4，每组 32 个权重只能落在 16 个格点上，再加上离群值把 scale 撑大，误差会集中出现在那些训练时从未见过这种噪声的层上，通常需要校准数据来补救，效果也受校准集影响。QAT 让模型在后训练期间一直面对真实的 FP4 误差，误差被吸收进了权重本身；又因为训练和推理用的是同一套量化规则，部署时不需要任何额外步骤。

### 3.4 和 Base 的全程 FP8 预训练对比

两者都是「高精度主权重 + 低精度前向」，但目的不同：

| | Base：全程 FP8 预训练 | Preview：后训练 W4A8 QAT |
|---|---|---|
| 主要目的 | 降低预训练算力成本 | 降低推理显存和 decode 带宽 |
| 前向 | 真 FP8 GEMM，直接用 Tensor Core 加速 | 路由专家做 MXFP4 伪量化，重点是与推理数值一致 |
| 反向 | dgrad / wgrad 也走 FP8 | 不用 FP4（4-bit 梯度容易发散），保持 FP8/BF16 |
| 覆盖范围 | 全模型 | 只有路由专家 |

预训练用成熟的全程 FP8 把训练速度和能力上限吃满；后训练再用少得多的算力，把占 96.6% 参数的路由专家对齐到 MXFP4。

## 4. 换来了什么

- **显存几乎减半。** 从 FP8 的 281.1 GiB 降到 154.5 GiB，比 BF16 少约 72%。官方部署示例的并行度是 4（SGLang `--tp 4 --attn-dp-size 4`，vLLM `--data-parallel-size 4`），省下的显存留给长上下文的 KV cache。
- **缓解 MoE decode 的带宽瓶颈。** decode 主要受 HBM 带宽限制，路由专家的读取量减半，再加上 W4A8 kernel 和 DSpark 投机解码，生成速度明显提升。
- **长上下文检索更便宜。** FP4 indexer 加上 head routing 和阈值预过滤，1M 上下文下 indexer 这一步提速 40%。

## 参考

[1] baidu/ERNIE-5.5-Flash-Preview, Hugging Face, 2026-11-24. <https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview>

[2] OCP Microscaling Formats (MX) Specification v1.0. <https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf>
