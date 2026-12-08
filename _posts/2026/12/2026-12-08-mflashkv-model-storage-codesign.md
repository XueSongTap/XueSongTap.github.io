---
layout: article
title: MFlashKV 拆解：模型结构前置选块与 GPU 直连 NVMe 的软硬协同
tags: LLM AIInfra Storage
---

最近看了一遍 MiniMax 开源的 [MFlashKV](https://github.com/MiniMax-AI/MFlashKV) 仓库以及随库附带的论文（`docs/MFlashKV-MiniMax.pdf`）。第一眼很容易把它当成一个“比较常见的 KV Cache SSD Offload + Prefetch Overlap 优化”，但细读代码和论文之后会发现，它走得比常规推理侧 offload 激进得多。

先区分一个边界：**GitHub 仓库开源的是底层的 GPU / NPU 裸 NVMe I/O 数据面和 Linux 内核 target 驱动**；而完整的端到端系统（落地在 3T 参数级别的 **MiniMax-M4** 上）则是**两条腿并行**的软硬协同：

1. **模型结构侧**：不再把模型当黑盒去“猜”下一层要读什么，而是直接改了计算图并在 Mid-Training 阶段续训，让选块器提前 2 层合法地给出最终真值，顺便卡进 MoE 的通信空隙；
2. **存储 I/O 侧**：绕过文件系统、Linux Block 层、`io_uring`、SPDK、cuFile（GDS）与标准 NVMe-oF，让 GPU Warp / Ascend AIV 核自己当 NVMe 驱动，通过链式单边 RDMA 直接敲远端 SSD 的 BAR0 Doorbell，做到数据面双端 0-CPU 介入。

这篇笔记重点把这两条线，尤其是**模型结构怎么做到无损 Prefetch、以及 Indexer 前置后怎么训练不掉点**，结合配图彻底拆清楚。

<!--more-->

## 1. 为什么常规 SSD Offload 跑不满：两条腿缺一不可

在多轮 Agent（例如 DeepSWE 这类长程编码任务）场景下，即使模型用了块级稀疏注意力（Block Sparse Attention），每一步实际参与计算的 KV 只是全量历史的一小部分，但因为不同层、不同轮次命中的历史块会动态漂移，**完整的 KV 历史依然必须全部保留**。论文测算，一个双节点服务单元跑 1,700–4,000 个并发会话时，留存的 KV 状态可达 9.4–21.9 TB，远远超过单机 4 TB Host DRAM 的容量上限，且 DRAM 单位容量成本约是 NVMe SSD 的 22 倍。

把冷 KV 放到跨节点池化的 NVMe SSD 上，天然面临两堵墙：

| 瓶颈维度 | 常规黑盒 SSD Offload（如 Janus）的做法 | MFlashKV 的软硬协同破局 |
| :--- | :--- | :--- |
| **选块时机** | 把模型当黑盒，用上一层状态“预测”Top-$k$ 预取，到当前层仍要重算精确 Indexer + 同步补读漏块 | **改模型结构**：Layer $\ell$ 的 Indexer 直接吃 Layer $\ell-2$ 的 Pre-MoE 残差，提前算出的就是最终消费块，零重算、零补读 |
| **索引与读放大** | 1M 上下文下 Indexer 耗时占比高达 56%–63%；单 token 256 B 读 4 KiB 页浪费 93.8% 带宽 | **4× Softmax Pool + FP4** 将索引压至 1/14.2 常驻 HBM；**16 tokens × 256 B = 4 KiB** 精确页对齐 |
| **跨节点 I/O 路径** | 计算端 CPU 调度 + 存储端 CPU 代理读盘再转发 RDMA，尾延迟与 CPU 开销大 | **裸数据面**：GPU / NPU 单边链式 RDMA 直写远端 NVMe SQ 并敲 BAR0 门铃，双端 0-CPU |

两条腿缺一不可：如果只有极致 SSD I/O、不改模型，预测补读还是会把 GPU 卡在关键路径上；如果只改模型、还走传统 CPU 代理 + 文件系统，跨节点小块随机读的尾延迟依然塞不进单层计算窗口里。

---

## 2. 模型结构侧：相比传统 MoE，它怎么做到真正的 Prefetch？

### 2.1 传统稀疏注意力 + MoE 的数据依赖死锁

在常规的 Sparse Attention + MoE 架构里，第 $\ell$ 层的执行是严格串行锁死的：

```text
Layer ℓ-1 (Attn + MoE) 算完 ──▶ 拿到输入 x_ℓ ──▶ 用 x_ℓ 跑 Indexer (Top-k) ──▶ 去 SSD 读缺失 KV ──▶ 算 Layer ℓ Attention
```

不改模型、想提前预取，只能像 **Janus** 那样拿前面层的 hidden state 去**盲猜** Layer $\ell$ 要用的块。但模型权重原本是按 $x_\ell$ 训出来的，提前算出来的 Top-$k$ 和真实 Top-$k$ 会有明显偏移——论文在未适配的 MiniMax-M4 上实测，拿 $\ell-1$ 或 $\ell-2$ 的状态去选块，中位数漏选率高达 **12.4%–18.0%**，最差层高达 **47%–54%**。

于是到了 Layer $\ell$，系统必须做两件卡死关键路径的事：
1. **Pass 2 重算精确 Indexer**：哪怕 Pass 1 全部猜中，Attention 依然要等第二次索引算完；
2. **Fix-up 同步补读**：把猜漏的块从远端 SSD 同步拉回来，GPU 只能干等最慢的那次跨节点读盘。

实测下来，Janus 在 Decode 阶段有 **20%–23%** 的时间都在干等 KV 读盘，而且大约 70% 的预测读流量与并行模型算子争抢内存/PCIe 带宽，反过来拖慢了 Attention（1.5×）和 MoE（1.3×）本身。

### 2.2 关键一刀：把 Indexer 焊到 Layer $\ell-2$ 的 Pre-MoE 残差

MFlashKV 的核心改动非常直接——**把 Layer $\ell$ 拆成主干线（Main Branch）和选块线（Index Branch）**：

* **主干线不变**：Layer $\ell$ 自己的主干 Attention（$Q, K, V$ 投影与注意力计算）依然正常吃 Layer $\ell$ 的输入 $x_\ell$；
* **选块线前移 2 层**：把 Layer $\ell$ 的 Indexer 输入，直接接到 **Layer $\ell-2$ 做完 Attention、还没进 MoE 之前的残差（$x_{\ell-2}^{\text{pre}}$）** 上。

历史 token 写入索引库时，用的同样是各自在 Layer $\ell-2$ 时的 $x_{\ell-2}^{\text{pre}}$ 投影出的 index key，从而保证提前 2 层的 Query 和历史 Index Key 始终处于同一个语义空间。

![MFlashKV 1.5 层重叠流水线与 Janus 对比](/img/2026/12/08/mflashkv-pipeline-compare.png)

为什么偏偏选在 **$\ell-2$ 的 Pre-MoE（`2-M`）** 这个切入点？这正是它和 **MoE 架构**配合最巧妙的地方：

1. **窗口 1（前 0.5 层，$\ell-2$ 的 MoE 阶段）用来藏“选块耗时”**：大规模 MoE 在专家并行（EP）下有很重的 **All-to-All 通信**，期间 GPU 的计算单元（SM）其实在等网络。MFlashKV 在 side stream 上并行跑 Layer $\ell$ 的 Indexer 与 Cache Planner，**正好白嫖 MoE 通信空隙把最终要读的 Top-$k$ 块算出来**；
2. **窗口 2（后 1.0 层，整个 $\ell-1$ 层）用来藏“SSD 读盘耗时”**：$\ell-2$ 的 MoE 刚一结束，Layer $\ell$ 的精确缺失块列表已经 100% 确定。GPU 花 ~16 µs 提交完异步读命令就撒手不管，接下来整整一个 **Layer $\ell-1$（Attn + MoE）** 的计算时间，全用来等远端 SSD 把数据搬回 HBM；
3. **到了 Layer $\ell$**：数据已经躺在 HBM 里，**没有二次索引，没有补读**，直接开算 Attention。

（注：Layer 0 和 Layer 1 没有前两层可借，保持本地选块且 KV 常驻 HBM；Layer 2–5 借的是 MiniMax-M4 前四层 Dense 层的残差，没有 EP All-to-All 空隙，但在正常 batch size 下读盘延迟依然可以被藏住。）

### 2.3 让 1.5 层窗口真正“装得下”的三个配套设计

光有 1.5 层窗口还不够，如果选块太慢、或者一次缺失要读太多零碎小块，照样会溢出窗口。MFlashKV 在模型与缓存层补齐了三块拼图：

1. **4× Softmax Pool + FP4 压缩索引（让选块塞进 MoE 窗口）**：1M 上下文下，未压缩的 Indexer 扫描本身就会吃掉 56%–63% 的单层耗时。直接做 4× AvgPool 会稀释高分 key 导致检索崩掉，MFlashKV 改用每层一个可学习探针向量 $\hat{q}_\ell$ 做 **4-token 窗口内 Softmax 加权池化（Softmax Pool）**，再存成 FP4（含 scale 共 72 B/pooled key，折合 18 B/token/layer）。每 16-token block 的索引从 **4,096 B 压到 288 B（14.2× 压缩）**，全量索引得以常驻 HBM，扫描量直接砍掉 3/4。
2. **KV 表示与 4 KiB SSD 页 1:1 严格对齐（消灭读放大）**：Main Branch 采用共享 KV 的 MQA 结构，128 个 Q head 共享 1 个 256 维 FP8 向量（前 64 维做 RoPE 作为 K 的一部分，后 192 维不旋转直接复用为 V）。一个 16-token block 正好是 `16 × 256 B = 4,096 B`，实现 **1 个缺失块 = 恰好 1 次 4 KiB SSD 读 = 1 个 HBM 槽位**。
3. **单卡全局共享 Exact-LRU 池 + Prefill 预热（压低单层最坏缺失量）**：不同层、不同请求的热点极不均匀，按层静态切分 HBM（per-layer LRU）在 8K quota 下会有 85% 的 trace 溢出。MFlashKV 改为单卡跨层、跨请求共享一个 Exact-LRU 池，并由 Prefill 阶段直接推送最后 512 个新 token 选出的块做预热（单请求约 512 MiB GPU-to-GPU RDMA，首步命中率拉到 84%），把最忙层的读量再压低 30%，最终 Decode 阶段的 read stall 降到 **0.2%–1.7%**。

---

## 3. Indexer 前置后，训练怎么做到不崩、不掉点？

看到“把 Indexer 往前挪 2 层”，最自然的担心就是：**跨层连线会不会搞乱反向传播？是不是得从头训一遍？是在预训练还是后训练改的？**

### 3.1 不续训直接切确实会掉点

论文表 4 给出了未适配 checkpoint 上的 training-free 实测：
* 直接切到 `2-M Lookahead`：PPL 和 SWE-bench 几乎不变，但精准检索任务（RULER-32K Multi-Key）从 **81.8% 掉到 70.2%**；
* 再叠加 `4× Softmax Pool`：RULER-32K MK 进一步掉到 **32.8%**。

所以必须通过续训让 Index Branch 适应新的输入分布与压缩表征。

### 3.2 训练机制：梯度完全隔离 + Window KL 蒸馏

![Indexer 前置的梯度隔离与 Mid-Training 两阶段切换](/img/2026/12/08/mflashkv-training-adaptation.png)

论文 §5.5 用了三个非常干净的机制保证训练稳定性：

1. **反向梯度完全隔离（Stop-Gradient）**：
   * 从 Layer $\ell-2$ 拉过来的残差 $x_{\ell-2}^{\text{pre}}$ 在进入 RMSNorm 之前直接做 `sg(·)`（detach）；
   * 同时，Index Branch 的 loss **也不回传梯度给 Layer $\ell$ 共享的 RMSNorm 权重**。
   * 也就是说：**跨 2 层的连线只在前向借特征，反向完全截断**。所有更新封闭在 Index Branch 这一小支内部，完全不扰动主干网络（Main Branch）的梯度流。
2. **Training-Only Window KL 蒸馏**：
   * Top-$k$ 选块本身不可微，Index Branch 是靠独立的 KL 散度 loss 来学的：把 detached 的 Layer $\ell$ 主干 Attention 概率分布按每 4 个 token 求和作为 Teacher，监督压缩后的 Index Branch（Student）输出分布。
   * **因果性防泄漏**：在当前 query 所在的 local block 内，4-token 池化可能聚合到未来位置的 key，因此训练时直接把 **local block 从 Teacher 和 Student 的 KL 目标中排除**。
3. **探针向量均值初始化**：开启 4× Softmax Pool 时，先把可学习探针 $\hat{q}_\ell$ 离线初始化为校准集上 index query 的均值，避免冷启动时池化权重坍塌。

### 3.3 改动时机：Mid-Training（预训练中后期），而非后训练（SFT）

需要特别区分的是：**这套结构改动不是在后训练（SFT/RL）阶段做的，而是在预训练中后期（Mid-Training / Continued Pre-training）完成的，在 SFT 之前。**

* **两阶段无缝切换**：在长上下文预训练中后期，**不重置 optimizer 状态、不重置学习率调度**，先切 `2-Layer Lookahead`，稳住后再切 `4× Softmax Pool`。
* **极低抖动与恢复预算**：切完 Lookahead 时，同 batch 的 LM loss 仅差 **0.002**，global gradient norm 只在 Index Branch 刚适配时出现短暂尖峰便回落；开启 4× Softmax Pool 后，RULER-256K/512K 与 LongBio-512K 在续训约 **420B tokens** 后完全恢复并略超切换前。
* **后训练效果无损**：在完全相同的 SFT 配方下对比无前置的 Baseline：
  * **AIME**：87.39% → **88.52%**
  * **MMMU-Pro**：73.86% → **73.37%**
  * **DeepSWE**（长程多轮 Agent，P50/P95 上下文 294K/440K）：40.22% → **43.48%**（+3.26 pt）

之所以不在 SFT 才改，是因为 SFT 的 token 量级太小，撑不起 4× Softmax Pool 在 256K–512K 检索上的完整恢复；而如果在从头预训练一个新模型，也可以直接把这套结构写进初始架构里。

---

## 4. 存储侧：绕过整个 Linux / SPDK / GDS 栈的裸 NVMe I/O

把模型侧的选块窗口打开后，仓库里开源的核心代码解决的是第二件事：**如何让 GPU / NPU 以极低延迟、零 CPU 代理的方式，直接并发读取跨节点 SSD 池里的 4 KiB 裸块？**

![MFlashKV GPU/NPU 单边 RDMA 直连远端 NVMe 裸数据面](/img/2026/12/08/mflashkv-gpu-nvme-datapath.png)

### 4.1 架构拆解：让加速器核自己当 NVMe 驱动

仓库里没有任何文件系统、`io_uring`、SPDK、cuFile 或 NVMe-oF 协议代码，整条数据面被削到了物理极限：

1. **存储端内核模块（`target/mflashkv_target.c`）**：
   * 先把目标 SSD 从 Linux 原生 `nvme` 驱动解绑，由 `mflashkv_target.ko` 独占接管 PCIe 控制器，初始化 Admin Queue 并创建 NVMe I/O 队列对（SQ / CQ）以及按队列深度分配的 4 KiB Staging Slots（默认在主机 DRAM，也支持 `hbm=1` 通过 CUDA DMA-BUF 放在存储侧 GPU HBM）。
   * 通过 RDMA（Verbs 或 URMA）将 **5 块内存区域**暴露给计算节点：`NVMe SQ`、`NVMe CQ`、`4 KiB Staging Slots`、`SQ-Tail Doorbell（4 B BAR0 MMIO）`、`CQ-Head Doorbell（4 B BAR0 MMIO）`。其中两个门铃寄存器通过 `dma_map_resource` 映射，允许远端网卡经 **PCIe P2P 直接敲 SSD 的硬件寄存器**。
   * 稳态 I/O 期间，**存储端 CPU 零参与**。
2. **计算端加速器内核（`src/cuda/` & `src/ascend/`）**：
   * **CUDA 后端（Hopper SM90+）**：一个 GPU Warp 通过 **DOCA GPUNetIO + mlx5**，直接拼装原生 64 字节 NVMe 读写命令，发一条**链式单边 RDMA（Chained One-Sided RDMA）**：
     > `① RDMA Write (写 SQEs)` → `② 8B RDMA Read (保序 readback)` → `③ Fenced 4B RDMA Write (直敲 NVMe BAR0 SQ-Tail Doorbell)`
     
     整波请求只敲一次门铃；论文消融显示，这种链式提交把单次 submission 耗时从 55.26 µs 压到 **16.22 µs**（3.4× 加速）。
   * **Ascend 后端（Ascend 950 AIV）**：AIV 核直接写 **UDMA WQE** 访问本机 CPU URMA 导出的同一套 5 区域。
3. **两阶段 Split 接口与 CUDA Graph 兼容**：
   * 仓库暴露了 `submit_batches` 和 `finish_batches` 两个独立阶段。`submit` 发出第一波命令后立刻返回，**不在 GPU 上常驻轮询核占用 SM**（把算力完整留给 Layer $\ell-1$，单步省下 2.7%–4.4% 时间），临近 Layer $\ell$ 再调 `finish` 校验 CQ、通过 GPUDirect RDMA 拉回 4 KiB 页并更新 CQ-Head Doorbell。
   * 请求列表和数量直接从设备内存读取，**不打断 CUDA Graph 复用**，也不需要每层把 miss list 拷回 Host CPU。

### 4.2 硬件与 NVMe 的绑定边界在哪里？

从源码审计来看，它对硬件的绑定可以分成两层看——**协议层通用，生态与白名单层强绑定**：

* **协议层是标准 NVMe**：代码里没有针对特定 SSD 型号写私有 opcode 或固件分支，走的是标准 NVMe 命令（64B SQE / 16B CQE、标准 Doorbell Stride、写路径置 FUA），并且通过 `target/nvme_qos.h` 支持标准的 NVMe WRR（加权轮询）队列优先级仲裁（读写队列分级）；唯一的通用兼容性处理是跳过 command ID `0xffff`。
* **代码与部署层有明确的硬约束**：
  * **NVMe 厂商白名单**：`target/mflashkv_target.c` 第 238 行硬编码只放行 3 家 PCI Vendor ID：`0x1e3b`、`0x144d`（Samsung）、`0x19e5`（Huawei），并强制校验 BDF 与 Identify Controller Serial；
  * **PCIe P2P 能力**：Verbs 路径必须支持 **RNIC → NVMe BAR0 MMIO 的 PCIe P2P**；开启 `hbm=1` 还要求 SSD/NIC ↔ GPU PCIe P2P 与 DMA-BUF（无 DRAM fallback）；
  * **加速器与网卡生态**：CUDA 端强绑定 **SM90+（Hopper+）+ mlx5 网卡 + DOCA 3.4 GPUNetIO + GPUDirect RDMA**；Ascend 端强绑定 **Ascend 950 AIV + UDMA + URMA/UBCORE + CANN 9.2 + HCCP**；
  * **整盘独占与页约束**：要求 Host `PAGE_SIZE == 4096`、`CAP.MPSMIN == 0`、固定 NSID 1（512–4096 B LBA 且无 metadata/PI），且因为解绑原生驱动直接裸写 LBA，SSD 必须整盘专用。

---

## 5. 实测数据与小结

在论文的 4 节点 32 块 NVMe SSD 集群（回放 DeepSWE 多轮 Agent 真实轨迹，平均输入 114.4K tokens）实测中：

* **裸 I/O 性能**：8 块本地 SSD 做 4 KiB 随机读，GPU 直发达到 **28.2 MIOPS**；作为对比，传统 `fio` 吃掉 27.8–42.4 核 CPU 也只在 **20.6 MIOPS** 饱和。
* **端到端服务吞吐**：
  * 在并发未超 HBM 容量（768 sessions）时，MFlashKV 达到 All-HBM 吞吐的 **99.3%**（38.5K vs 38.8K tok/s）；
  * 并发继续拉高到超出 HBM 与 Host DRAM（1,152–1,920 sessions）后，All-HBM 崩溃（大量重算），DRAM 方案被容量锁死在 42.9K tok/s，而 MFlashKV 在 25 ms median TPOT 下扩展到 **53.8K tok/s**；
  * 对比同样跑在 SSD 上的黑盒预测方案 Janus，MFlashKV **输出吞吐高 1.5–1.8×，中位 TPOT 降 48%–52%**，Decode 读盘等待占比从 ~20%–23% 压到了 **0.2%–1.7%**。

回过头看，MFlashKV 之所以能把 SSD 用出接近 HBM 的速度，本质上不是把“传统 prefetch”调得更细，而是**用 Mid-Training 阶段的模型架构改造把“预测-补读”彻底抹掉，再用 GPU/NPU 直连 NVMe Doorbell 的裸数据面把跨节点小块读的软件开销彻底归零**。它对纯推理团队的复用门槛很高（需要能改模型并续训 + 严苛的 PCIe P2P/RDMA 硬件条件），但对于同时掌握大模型训练与底层集群基建的团队，这基本指明了下一代 PB 级长程 Agent KV 存储的工程上限。

---

**参考资料**
1. [MiniMax-AI/MFlashKV GitHub Repository](https://github.com/MiniMax-AI/MFlashKV)
2. Weiqi Xu, Weiwei Chen, Xunhao Lai, et al., *MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving* (`docs/MFlashKV-MiniMax.pdf`).
