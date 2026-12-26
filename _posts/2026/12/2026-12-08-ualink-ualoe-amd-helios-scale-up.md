---
layout: article
title: UALink 演进与 Scale-Up 卡间互联全景：为何开放阵营转向 UALoE 与 AMD Helios
tags: AIInfra GPU NVLink
---

在大模型训练与 MoE 推理进入机架级超节点时代后，真正拉开集群 MFU（模型算力利用率）差距的已经不只是单卡算力，而是 **Scale-Up（纵向扩展）卡间互联**——如何把几十到上千颗芯片紧耦合为“一颗逻辑上的超级大芯片”，撑住高频、小包、低延迟的张量并行（TP）与专家并行（EP All-to-All）通信。

NVIDIA 凭借封闭的 NVLink + NVSwitch 构筑了极厚壁垒，非 NVIDIA 阵营则联手推出了开放标准 **UALink**。但走到 2026 年底，产业链却发生了一次极具现实意义的转向：**原生专用 UALink 交换芯片推进受阻，以 AMD 和 Broadcom 为首的核心阵营迅速收敛到了 UALoE（UALink over Ethernet）——保留 UALink 的内存语义（魂），直接跑在商用以太网交换机上（壳）。**

<!--more-->

这篇笔记系统梳理 UALink 从 1.0 到 2.0 再到 UALoE 的演进、开放生态落地真正的五道深水区、AMD Helios 72 卡超节点架构，以及 2026 年全球主流厂商的 Scale-Up 路线全景。

> 前置阅读：[NVL72 架构解析：72 GPU 全互连拓扑]({% post_url 2026/05/2026-05-04-nvl72-node %}) · [从 DeepSeek 昇腾线上数据看超节点取舍：950DT UBL128、8 卡机与 NVL72]({% post_url 2026/12/2026-12-02-deepseek-ascend950-supernode-vs-nvl72 %})

## 1. UALink 的定位与演进：1.0 → 2.0 → UALoE

### 1.1 背景与 UALink 1.0 核心骨架（2025 年 4 月）

AI 集群网络分为两层：**Scale-Out（横向扩展）** 跨机柜连接成千上万台服务器（走 InfiniBand 或 RoCEv2 / Ultra Ethernet）；**Scale-Up（纵向扩展）** 则在单机或机柜级超节点内紧耦合几十到上千颗加速器，直接服务于 TP 与 MoE EP。

由于 PCIe 带宽与拓扑规模受限、传统以太网协议栈偏重，而 NVIDIA 的 NVLink + NVSwitch 属于封闭垂直生态，UALink 联盟聚集了 AMD、Intel、Google、Microsoft、Meta、AWS、Apple、Alibaba、Cisco、HPE 等 115+ 家厂商，试图打造“开放版 NVLink”。2025 年 4 月发布的 **UALink 1.0** 确立了三根支柱：

- **原生内存语义**：技术底座脱胎于 AMD Infinity Fabric，支持加速器直接对远端显存发起 **Load / Store / Atomic** 操作，绕过沉重网络协议栈，追求硬件链路/单跳百纳秒级延迟。
- **双轨物理层复用**：主推的 **UALink 200G 1.0** 对齐 IEEE 802.3dj 的 **200G/lane SerDes**（串行解串器，向下兼容 100G/lane IEEE 802.3ck），直接复用以太网铜缆、信号重定时器（Retimer）与光模块供应链压低总拥有成本（TCO）；此外另设基于 PCIe 6.x/7.0 Flit Mode 物理层的 **128G/lane** 独立分支。
- **千卡级 Pod 域**：采用 10-bit 路由 ID，单个 UALink Switch 域最高支持 **1,024 颗加速器**。

### 1.2 UALink 2.0 规范套件（2026 年 4 月）补齐商用拼图

时隔一年，UALink 联盟一口气发布四份协同规范，让标准从“能连通”走向“可多租户运维”：

| 规范文档 | 核心变化与解决的痛点 |
| :--- | :--- |
| **UALink Common Spec 2.0** | 引入**在网计算（In-Network Compute）**让交换机直接参与 AllReduce 规约（对标 NVIDIA SHARP 硬件在网归约）；增加 Pod / Virtual Pod 级独立加密密钥与机密计算隔离，满足公有云多租户需求。 |
| **UALink 200G DL/PL Spec 2.0** | 将数据链路层/物理层与上层协议**彻底解耦**，未来演进至 400G/lane 时无需重写上层协议栈。 |
| **UALink Chiplet Spec 1.0** | 标准化 UALink 在芯粒（Chiplet）SoC 内的 Die-to-Die 集成、流控与管理（兼容 UCIe 封装生态）。 |
| **UALink Manageability Spec 1.0** | 补齐集中管理平面，原生支持 **gNMI、YANG、SAI、Redfish** 等数据中心主流遥测、配置与带外管理协议，打破开放超节点运维黑盒。 |

### 1.3 2025–2026 关键转折：原生专用交换机受阻，UALoE / ESUN 胜出

规范虽然完备，但 2025–2026 年产业链给出了更现实的路线分化：
- **原生 UALink Switch 推进缓慢**：交换机霸主 Broadcom 力推基于以太网改造的 **SUE（Scale-Up Ethernet）** 及 OCP **ESUN（Ethernet for Scale-Up Networking）**；**2026 年 12 月初，Marvell 也在财报会上正式叫停原生专用 UALink Switch 研发**，直言 *"Ethernet always wins"*，团队回归以太网交换机（Teralynx 102.4T 等）与 UALoE/ESUN。
- **UALoE 折中方案胜出**：以 AMD + Broadcom + 云大厂为核心迅速向 **UALoE（UALink over Ethernet）** 收敛，实现“一套商用以太网底座同时承载 Scale-Up 与 Scale-Out”：

```text
层级        NVLink 5/6        原生 UALink        UALoE / OCP ESUN
─────────  ────────────────  ─────────────────  ────────────────────
上层语义    私有内存语义       UALink 内存语义     UALink 内存语义（魂）
传输/流控   私有低延迟协议     UALink DL（轻量化） 轻量以太网 + CBFC/LLR
交换芯片    NVSwitch（封闭）   专用 UALink Switch  商用 Tomahawk 等（壳）
物理层      私有铜/光背板      200G 802.3dj PHY   标准以太网铜/光生态
```

## 2. 为什么 UALink 落地这么难？协议之外的五道深水区

NVLink 协议本身并不神秘，NVIDIA 真正的壁垒是**从 Die、SerDes、NVSwitch、盲插铜缆背板、液冷机柜到 CUDA/NCCL 的垂直整合**。开放多厂商拼装把落地难度放大了整整一个量级：

1. **200G/lane 跨厂互操作（Interop）与信号完整性工程**：200G PAM4（四电平脉冲幅度调制）在高密度铜背板中插损和串扰极大，对 SI/PI（信号/电源完整性）极为苛刻。NVIDIA 可以端到端魔改自家 SerDes、低延迟前向纠错（FEC）与 5,000 余根铜缆组成的无源背板；UALink 却必须保证 A 厂卡 + B 厂 Retimer/线缆 + C 厂交换机混插也能低延迟跑满 200G，跨厂联调周期极长。
2. **专用 Switch 芯片的“鸡生蛋”死锁**：流片一颗高基数（100+ 端口 200G）且带在网计算的专用 UALink Switch 动辄数亿美元。Broadcom 不领头、Marvell 退出后，交换机厂怕下游量不够；芯片与云厂商没见到成熟廉价的交换机，也不敢把主力芯片全押原生 UALink。
3. **对 AI 芯片内部的强侵入性改造**：内存语义总线不是外挂网卡，需要深度改造片内地址翻译单元（MMU）、片上网络（NoC）与原子操作引擎，并吃掉大量 Die 边缘海岸线（Beachfront）和功耗。已有成熟私有互联的云大厂（Google ICI、AWS NeuronLink）重构动力天然不足。
4. **超大故障域的 RAS（可靠性、可用性与可维护性）噩梦**：几十上百张卡共享内存语义，一条链路闪断或一次静默数据错误（SDC）就能拖垮整场训练。封闭全栈能直接定位到单根线缆，多厂商拼装则极易陷入跨厂扯皮。
5. **软件栈碎片化——缺少统一的“开源版 NCCL”**：UALink 只管硬件协议，不管集合通信软件。NVIDIA 的 NCCL 与每代 GPU、NVSwitch、SHARP、CUDA Graph 深度咬合；开放阵营则分散在 AMD RCCL、Intel oneCCL 与各云厂自研库中，硬件带宽吃不满，实际 MFU 仍难抗衡 NVLink。

## 3. 重点拆解：AMD 的卡间互联演进与 Helios 72 卡超节点

作为 UALink 联盟的发起方与主席单位，AMD 在商业落地上经历了清晰的三阶段演进：

1. **单机 8 卡时代（MI300X / MI325X / MI355X）**：机内采用自研 **Infinity Fabric（xGMI）** 8 卡全互联 Mesh，免外部交换机，但 Scale-Up 域锁死在单机 8 卡，无力正面抗衡 72 卡机架超节点。
2. **原生 UALink 构想期（2024–2025）**：贡献 Infinity Fabric 核心思路推动 UALink 1.0，原计划用“MI400 系列 + 原生专用 UALink Switch”打造机架超节点，但遭遇专用交换机供应链滞后。
3. **2026 主力机架方案：Helios 超节点 + UALoE**：正式转型为开放机架级超节点供应商，推出 72 卡液冷旗舰 **Helios**，联手 **Broadcom 与 HPE/Juniper**，直接用 **HPE Juniper 交换托盘 + Broadcom Tomahawk 6**（102.4T / 200G SerDes）以太网交换芯片承载 UALoE，彻底绕开专用交换机短板。

### AMD Helios 超节点核心规格（2026）

| 模块 | 规格与核心组件 | 关键细节 |
| :--- | :--- | :--- |
| **AI 加速器** | **72 颗 Instinct MI450X / MI455X**（CDNA 5，HBM4） | **MI455X**：单卡 **432 GB HBM4**、带宽最高 **23.3 TB/s**（早期预览口径 19.6 TB/s），整柜 **31.1 TB HBM4**、OCP MXFP4 ~2.9 / MXFP8 ~1.4 ExaFLOPS；**MI450X**：单卡 **288 GB HBM4**（整柜 20.7 TB）；另有面向 HPC 的原生 FP64 型号 **MI430X**。 |
| **Host CPU** | 第 6 代 **EPYC “Venice”**（Zen 6，TSMC 2nm） | 提供高核心数与高 I/O 吞吐支撑。 |
| **Scale-Up（机柜内 72 卡）** | **UALoE（兼容 OCP ESUN）** | 基于 HPE Juniper 交换托盘 + **Broadcom Tomahawk 6**；单卡 Scale-Up 3.6 TB/s，整柜聚合带宽 **260 TB/s**。 |
| **Scale-Out（跨机柜）** | **Ultra Ethernet（UEC）** | 搭配 AMD 自研 **Pensando Vulcano 800G AI NIC**（整柜 Scale-Out ~43.2 TB/s）与标准以太网交换机。 |

把系统账拉到同一条起跑线上对比会非常直观：**Helios 72 卡整柜 260 TB/s 的 Scale-Up 聚合带宽（单卡 3.6 TB/s）与 NVIDIA 下一代 Vera Rubin NVL72 完全对齐**（较上一代 Blackwell GB200 NVL72 的 130 TB/s 翻倍），且 MI455X 整柜 31.1 TB 的 HBM4 容量在超大 MoE 推理上颇具吸引力。这套打法胜在“快、省、机房全以太网化易于运维”，代价则是通用以太网交换机承载 UALoE 在绝对延迟下限、硬件在网计算成熟度以及 **RCCL vs NCCL** 软件调优上仍处于追赶期。

## 4. 全球主流厂商 Scale-Up 互联方案全景（2026）

| 厂商 | 核心方案 | 拓扑与关键规格 | 开放性与 2026 现状 |
| :--- | :--- | :--- | :--- |
| **NVIDIA** | NVLink 5/6 + NVSwitch | 私有内存语义 + 铜/光背板 + SHARP；NVLink 5 单卡 1.8 TB/s（整柜 130 TB/s），NVLink 6 翻倍至 **3.6 TB/s**（Vera Rubin NVL72 整柜 **260 TB/s**） | **封闭**（含有限授权 NVLink Fusion）；带宽、延迟与 NCCL 生态稳居行业天花板，代价是高溢价与强锁定 |
| **AMD** | UALoE（Helios 72 卡）+ xGMI | 机柜内 UALoE（对齐 OCP ESUN）+ Tomahawk 6（**260 TB/s**）；跨机柜 UEC + Pensando Vulcano 800G NIC | **开放标准**；开放阵营领头羊，借商用以太网快速落地 72 卡超节点，RCCL 仍在追赶 NCCL |
| **Broadcom** | SUE / OCP ESUN + Tomahawk | 轻量以太网 + 链路重传/信用流控；**Tomahawk Ultra**（51.2T 极低时延）与 **Tomahawk 6**（102.4T / 200G SerDes）双线覆盖 | **OCP 开放 + 商用芯片**；最大幕后赢家，成功将开放 Scale-Up 拉回以太网交换机主场 |
| **Google** | ICI（Inter-Chip Interconnect）+ OCS | 芯片直连 **3D Torus** + 光路交换机（OCS）动态重构拓扑，绕过电交换机（TPU v7 Ironwood 单芯 1.2 TB/s，最高 9,216 芯 Pod） | **内部私有**；功耗与超大规模扩展标杆，仅限 GCP TPU 内部使用 |
| **AWS** | NeuronLink | Trainium2（NeuronLink-v3，**1.28 TB/s**/卡，64 卡域）→ Trainium3（NeuronLink-v4 + NeuronSwitch-v1，**2.56 TB/s**/卡，最高 144 卡） | **内部私有**；与 EC2 及 Neuron SDK 深度绑定、性价比高，限于 AWS 自家生态 |
| **Intel** | 片上以太网（Gaudi）+ PCIe/CXL | Gaudi 系列靠片上集成以太网口（如 Gaudi 3 的 24×200GbE RoCEv2）直连，后续逐步靠拢开放 Scale-Up 与 CXL 内存池化 | **开放标准**；历史上超节点规模偏小，在 Scale-Up 赛道处于补课追赶阶段 |
| **Huawei（华为）** | 灵衢 UB（UnifiedBus）/ HCCS | HCCS 覆盖早期单机互联；**灵衢 UB** 支撑昇腾 950DT UBL128 与 Atlas 950 跨柜全光超节点 | **自主全栈**（国内开放生态）；国内超节点绝对主力，“以互联补单卡算力”的典型代表 |

上游连接与交换芯片配套厂的分化同样极具风向标意义：**Marvell** 已于 2026 年 12 月正式退出原生 UALink Switch 研发、全面倒向以太网交换与光互联；而 **Astera Labs** 则在稳固 Taurus（面向 Ethernet/UALink/ESUN 的 Retimer 与有源铜缆）和 Aries（PCIe/CXL）之外，凭借 **Scorpio** Smart Fabric Switch 成为少数仍在推进原生 UALink 交换芯片的独立玩家。

## 5. 小结：两大阵营定型与下一个物理层拐点

走到 2026 年底，AI Scale-Up 互联已经清晰定型为两大派系：
- **垂直封闭极致派**：NVIDIA NVLink、Google ICI、华为灵衢 UB——全栈软硬协同，压榨极致延迟与训练 MFU；
- **开放以太网融合派**：以 **AMD Helios（UALoE）+ Broadcom（ESUN/Tomahawk）+ 云大厂** 为核心，通过“内存语义跑在以太网上”打通供应链，成为抗衡 NVLink 最现实的最大公约数。

再往下一代看，随着单卡互联带宽突破 3.6 TB/s、超节点继续向百卡与千卡扩张，无源铜缆已逼近物理传输距离极限——**200G/224G PAM4 有源铜缆（AEC）与共封装光学（CPO）** 将成为下一轮 Scale-Up 交换机和机柜背板的必争之地。

## 参考

1. UALink Consortium. *UALink 200G 1.0 & 2.0 Specification Suite (Common Spec 2.0, 200G DL/PL 2.0, Chiplet 1.0, Manageability 1.0)*. [ualinkconsortium.org/specifications](https://ualinkconsortium.org/specifications/).
2. Open Compute Project (OCP) & Ultra Ethernet Consortium (UEC). *ESUN (Ethernet for Scale-Up Networking)* & *UEC Specification*. [opencompute.org](https://www.opencompute.org/) / [ultraethernet.org](https://ultraethernet.org/).
3. AMD. *Instinct MI450X / MI455X & Helios Rack-Scale AI Architecture*. [amd.com/en/products/accelerators/instinct](https://www.amd.com/en/products/accelerators/instinct.html).
4. Broadcom. *Scale-Up Ethernet (SUE), Tomahawk Ultra & Tomahawk 6 Switch Series*. [broadcom.com/products/ethernet-connectivity/switching](https://www.broadcom.com/products/ethernet-connectivity/switching).
