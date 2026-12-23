---
layout: article
title: DeepSeek 3FS (vnext) 精读：从训练文件系统到 100 PiB 推理 KV Cache 底座
tags: LLM AIInfra Storage
---

2026 年 12 月 18 日，DeepSeek 将开源分布式文件系统 [deepseek-ai/3FS](https://github.com/deepseek-ai/3FS) 的默认分支切换到 `vnext`，并首次放出 15 页完整系统报告（`docs/3fs_paper.pdf`）。

通读论文和 `vnext` 源码后，最震撼的信号是一次彻底的**负载重心翻转**：在 DeepSeek 生产集群里，300 节点专属推理 KV Cache 集群的日均读带宽已达 **6.3 TiB/s**（峰值 **10.8 TiB/s**），是 240 节点训练集群（`0.96 TiB/s`）的 **6.56 倍**（单节点归一化 **5.25 倍**）。这直接倒逼 3FS 长出了一套绕过 POSIX 与元数据层的专用 Chunk-API 客户端、Best-Effort 混合纠删码（EC）与概率懒恢复机制。

<!--more-->

> 关联阅读：[MFlashKV 拆解：模型结构前置选块与 GPU 直连 NVMe 的软硬协同]({% post_url 2026/12/2026-12-08-mflashkv-model-storage-codesign %}) · [DualPath：用双路径 KV-Cache 加载打破 Agentic 推理的存储瓶颈]({% post_url 2026/03/2026-03-22-dualpath-kv-cache-inference %}) · [DeepSeek V4.1：拆分 Transformer，压缩 KV Cache]({% post_url 2026/10/2026-10-22-deepseek-v41-ced-kv-cache %})

这篇笔记结合论文原文、`vnext` 客户端源码与独立定量验算，拆解 3FS 的演进脉络、三大架构闭环、生产集群定量反演（重点回答“3FS SSD 到底扛了多少 KV Cache 命中率”），以及五个最值得推敲的底层设计问题。

## 1. 演进脉络：从训练文件系统到「POSIX + KV Cache」双模底座

3FS（Fire-Flyer File System）的演进清晰经历了三个阶段：

| 阶段 | 时间节点 | 核心定位与架构形态 |
| :--- | :--- | :--- |
| **1. 起源期** | 早期 Fire-Flyer 集群 | 面向 AI 训练与数据处理的分布式文件系统（Dataloader、高频大体积 Checkpoint）；纯 SSD、纯多副本 CRAQ（链式复制分摊读，写沿链串行、所有副本并发读）、全 POSIX 语义。 |
| **2. 初代开源** | 2025-02-28（`main`） | 在文件系统外壳下开始兼顾推理 KV Cache：引入绕过 FUSE 数据面的 **USRBIO 共享内存批量随机读**，但 KV Cache 仍按常规文件存放，容错仍为多副本。 |
| **3. `vnext` 破壳** | 2026-12-18（默认切换 `vnext` + 15 页报告） | 推理 KV Cache 成为第一大带宽/容量户，倒逼新增**专用 Chunk-API 客户端（绕过 FUSE/文件/FDB）+ 块级 Best-Effort 混合 EC + KV Cache 概率懒恢复**；同时向冷数据方向长出 **~500 PiB HDD 集群支线**。 |

放在业界坐标系里看，3FS `vnext` 踩中了一个很独特的位置：

- **最接近的通用存储底座**：WEKA（WEKAFS + AMG）、VAST Data 和开源 Intel DAOS——底层高速 NVMe+RDMA 对象/块引擎 + 上层 POSIX 兼容，性能敏感负载可绕过 POSIX 直调原生 API。
- **与 MFlashKV 的正交路线**：同为 PB 级 NVMe SSD KV Cache 卸载，[MFlashKV]({% post_url 2026/12/2026-12-08-mflashkv-model-storage-codesign %}) 走的是“改模型 2 层前瞻选块 + GPU 裸 RDMA 直敲 NVMe 门铃”的极限低延迟软硬协同；3FS `vnext` 则走“模型无关 + 100 PiB 级 EC 共享池 + 批处理吞吐优先”的通用分布式存储底座。
- **与推理内存池化互补**：Mooncake、LMCache、SGLang HiCache 聚焦推理集群内的 HBM/DRAM 分层调度（微秒级低延迟，但受限于内存成本与扩缩容波动）；3FS 充当的是超大容量、算存分离的远端 SSD 池。

## 2. 三大架构闭环与工程取舍

3FS 明确锚定**高带宽（顺序 + 随机）、强一致性、异构客户端兼容（x86/ARM + 多内核版本）**三大目标，同时坦诚声明**两大非目标**：**不追求极致单次 I/O 延迟**（刻意用 Batching 以延迟换带宽），**不追求通用小文件元数据吞吐**。围绕这组边界，3FS 搭出了三套干净的闭环。

![3FS 整体架构：客户端控制/数据解耦、无状态元数据与 BIBD 数据面（论文 Fig. 1）](/img/2026/12/21/3fs-overview.png)

如上图所示，3FS 在客户端入口处就画出了第一道分界线：兼容类操作走左侧 `FUSE-Based POSIX API`，高吞吐随机 I/O 走右侧 `Data-Decoupled API`（USRBIO），在 `3FS Userspace Client` 汇合后经由 RDMA 兵分两路——左侧 `Metadata Path` 对接无状态元数据服务与 FoundationDB，右侧 `Data Path` 则依靠客户端本地缓存的 BIBD 静态 `Chain Table` 直接寻址各 Chunk Server，按链式复制（CRAQ）或纠删码（EC）落盘。下面按图中的三个核心模块依次拆解。

### 2.1 客户端侧：Data-Decoupled FUSE + USRBIO + 专用 Chunk-API

标准 FUSE 跨内核兼容性好，但并发封顶（峰值 ~400K IOPS，4 KiB 读仅 ~1.5–1.6 GB/s）且存在多道拷贝；改内核客户端（Lustre）或加内核模块（ZUFS）又背上沉重跨内核运维债。3FS 的解法是**控制面与数据面解耦**：

- **通用 POSIX 路径（Data-Decoupled FUSE + USRBIO）**：保留零改动 FUSE 走控制面；性能敏感随机 I/O 走用户态共享内存直连本地 FUSE daemon——`Iov` 共享数据缓冲直接注册为 RDMA MR 实现网卡到应用零拷贝，`Ior`（类 `io_uring` 的 SQ/CQ 环）把发往同一 Chunk Server 的多笔 I/O 聚合成单次 RDMA RPC。在单张 200G 客户端网卡上，512 KiB 读与 2 MiB 读写均可打满 **~23 GiB/s**，512 KiB 默认块写入约 **18 GiB/s**（明显领先 POSIX AIO 的 ~11 GiB/s）。
- **免心跳崩溃回收**：进程首次建 `Iov`/`Ior` 时打开虚拟目录 `<mountpoint>/3fs-virt/iovs` 作为进程级租约；进程崩溃时 Linux 内核自动关闭所有 FD 并向 daemon 发 `FUSE_RELEASEDIR`，配合在途 I/O 引用计数安全回收共享内存与 RDMA MR，零额外心跳组件。
- **`vnext` 专用 KVCache Chunk-API**：彻底摘掉 FUSE、POSIX 文件抽象与 FoundationDB，详见第 4 节拆解。

![单客户端在不同线程数、批大小（BS）与 I/O 尺寸下的中位延迟与吞吐对比（论文 Fig. 2）](/img/2026/12/21/3fs-single-client-io.png)

从论文对生产集群持续一天的单客户端监控（Fig. 2）可以非常直观地看出 USRBIO“攒批换带宽”的收益曲线：

- **低并发延迟基线（左、中两列，`BS=1`）**：4 KiB 随机读中位延迟约 **350 μs**，2 MiB 读约 **1 ms**；写延迟略高（1.2–2.9 ms）是因为写路径必须完成跨机副本同步或 EC 编码。在 512 KiB / 2 MiB 写场景下，USRBIO 省掉 FUSE 内核拷贝与上下文切换后，已把 2 MiB 写延迟从 ~2.7–2.9 ms 压到 **~1.7–2.0 ms**。
- **高并发吞吐打满（右列，`8 threads, BS=32`）**：一旦把在途批大小拉到 `BS=32`，512 KiB 读与 2 MiB 读写均能把单张 200G 客户端网卡打满至 **~23 GiB/s**；而在最核心的 **512 KiB 默认块写** 场景，USRBIO 跑到约 **18 GiB/s**，显著拉开 POSIX AIO（~11 GiB/s）与 POSIX Sync（~2.5 GiB/s）的差距。

### 2.2 元数据侧：无状态元数据服务 + FoundationDB SSI 三板斧

无状态元数据服务（`meta_main`）依托 FoundationDB 的 **SSI（可串行化快照隔离，并发修改同一键易触发写冲突回滚）** 事务做强一致持久化（在 240 节点训练集群中，3 台独立控制面物理机共驻元数据服务、FDB 与主备 Cluster Manager）。为了不让 FDB 成为瓶颈，3FS 用三招把元数据移出数据热路径：

1. **只读 `open` 无状态化**：放弃“文件被并发 `unlink` 后已打开只读 FD 仍可读”的严格 POSIX 语义，`O_RDONLY` 降级为纯只读 FDB 事务（`close` 为 no-op），吞吐冲到 **970K ops/s**（对比创建 `69K files/s`、删除 `46.5K files/s`）。
2. **写路径属性 5 秒批量上报 + 按需精确重建**：客户端本地维护最大偏移与 `mtime`，每 5 秒合并上报；需要精确长度（`fsync`/`close`）且存在活跃写入者时，按 `chain ID + inode ID` 并发查各 Chunk Server 尾块汇总。
3. **Rendezvous Hashing 分区序列化**：同一 inode 更新路由至唯一元数据实例在内存合并串行化，避免 FDB SSI 写冲突；文件创建时把 `chain ranges + shuffle seed` 固化进 inode，后续读写全程零元数据交互。

### 2.3 数据面、流控与容错

**单机数据面与网络流控**：

- **不对称单边 RDMA**：读路径由服务端 Direct I/O 读 SSD 后主动 **RDMA WRITE** 回写客户端缓冲（写完立刻释放服务端缓冲，不惧客户端崩溃）；写路径由服务端主动 **RDMA READ** 拉数后落盘返回 ACK（因预分配 slab 避免文件系统元数据变更，配合企业级 SSD 掉电保护 PLP 与多副本 CRAQ，可省去显式 `fdatasync`）。
- **零数据缓存 + Direct I/O Slab**：每盘独立 XFS，数据文件走 Direct I/O 绕过 OS Page Cache 且关闭服务端数据缓存，把内存全留给 RocksDB 索引与位图；通过预分配定长 slab 大文件 + CoW 覆盖写（Append 旁路 CoW）减少磁盘碎片。
- **读路径 32 槽位 Grant 流控**：应对千台级 RoCE Fat-Tree + ECMP 下多台存储机同时回包灌爆单张客户端网卡的 **Incast 拥塞**，Chunk Server 发 RDMA WRITE 前须向客户端申请接收槽位（上限 32），合并后的批量 RPC 仅占 1 槽位。

**分布式容错、EC 与双轨恢复**：

- **简化单-Pending 无 WAL CRAQ**：所有副本并发可读（Read-Any）；Head 串行化保证每块最多 1 个 pending 版本，依靠定长预分配 slab + CoW 封顶瞬态副本，省掉数据面独立 WAL 双写与预留空间，从而支撑 **>95% 高盘水位**；读撞上 pending 时让客户端短暂重试。
- **BIBD 静态链表**：将节点-链映射构造成均衡不完全区组设计——例如 `(7, 3, 1)-BIBD`（7 节点、3 副本链、任意两节点同链恰好 1 次）——同时保证常态均衡与单节点故障后流量精确均摊至全部存活节点，避免固定条带宽度下的全组合 O(n^k) 链表膨胀（并可按故障域分组控制总链数）。
- **块级 Best-Effort 混合 EC**：满块静默一段时间（如 30 min）后异步转 EC，热块/未满块留副本态；读路径查副本链轻量状态后，向 EC 链并行发 **k+1 路对冲读**（k 为数据分片数）取最快 k 份削平尾延迟；局部覆盖写先退回副本态避免跨节点分布式事务，整块写（如 KV Cache）则直接编码落 EC 链。
- **双轨故障恢复**：常规文件采用统一故障检测与恢复路径（25 TiB 坏盘换新后 ~108 分钟恢复完且生产无明显抖动）；KV Cache 则**砍掉服务端主动修复，改为客户端降级读概率懒恢复**——既避免修复写放大拖垮在线推理，又自动只修热前缀、冷前缀直接等 LRU 淘汰。

![生产环境 25 TiB 坏盘换新恢复期间，同步盘与正常盘的带宽与 I/O 延迟对比（论文 Fig. 4）](/img/2026/12/21/3fs-recovery-ssd.png)

上图记录了一次真实的生产坏盘恢复过程（25 TiB 副本数据换新盘，`14:40` 至 `16:30` 历时约 108 分钟）：恢复期间新盘（`Syncing SSD`）一边承接 **~2.5 GiB/s** 的前台流量，一边以 **~4 GiB/s** 持续拉取同步数据，总盘带宽抬升至 **~6.5 GiB/s**，本地盘 I/O 延迟随之从 **~2 ms 升至 ~4 ms**。在常规集群里，文件条带被 BIBD 打散到大量复制链上，单个客户端只分摊极小比例请求，因此前台几乎无感；但换到 >95% 满盘水位、单请求要拼几十上百块的 **100 PiB KV Cache 集群**，全盘主动重构带来的额外写放大与盘延迟翻倍极易击穿推理 Read P99——这正是 3FS 为 KV Cache 单独切出「概率懒恢复」轨道的直接工程动因。

### 2.4 工程边界与适用前提

3FS 的极致吞吐是拿明确的功能与延迟取舍换来的，部署前必须认清三类边界：

- **延迟与网络**：以延迟换带宽（不适合亚百微秒点查）；32 槽位 Grant 强绑定 Batched I/O，对逐个发包的 Pipeline I/O 极不友好；强依赖 RDMA 与 `io_uring`（容器需放行 seccomp）。
- **POSIX 与元数据**：非完整严格 POSIX，且创建/删除受单全局 FDB 上限约束（海量小样本须打包如 FFRecord）；元数据按目录子树分片仍属 future work。
- **介质与写模式**：强 **WORM（一次写入多次读取）** 偏置（EC 局部覆写需退回副本态）；确定性 `shuffle seed` 依赖全集群锁死 `HF3FS_SHUFFLE_METHOD`（规避不同 GCC 版本 `std::shuffle` 差异）；盘水位 >95% 且无服务端数据缓存，强依赖 SSD 并发与 `fallocate` 打洞 GC 稳定性。

## 3. 生产集群定量反演与 SSD Cache 命中率拆解

以下数据严格区分论文原文披露的数字、PDF 内嵌矢量曲线提取值，以及按 IEC（`PiB/TiB/GiB`）与 SI（`PB/TB/GB`）严格区分的独立验算结果。

### 3.1 `~1 EiB` 生产集群的多实例版图

DeepSeek 全司 3FS 逻辑总存量约 **1 EiB（1,024 PiB）**，按业务域物理隔离为多套实例，跑在千台级 RoCE Fat-Tree + ECMP 网络上（表中 `V4 / V4F / V4P / V4.1F` 为论文对线上不同规格模型的代号）：

| 生产实例 | 节点与冗余 | 逻辑容量 | 实测带宽 / 运维指标 |
| :--- | :--- | :--- | :--- |
| **训练 / 后训练 / 评测 SSD** | **240 存储节点** + 3 控制面机；2 副本 CRAQ | **~64 PiB** | 读均 `0.96` / 峰 `4.67 TiB/s`；写均 `0.25` / 峰 `3.23 TiB/s`（每 20 min ~3 TiB/s×6s Checkpoint 脉冲） |
| **推理专属 KV Cache SSD** | **300 存储节点**（同构）；V4 `10+2 EC`（440/630 KiB + SWA 滑动窗口块 5.64/8.59 MiB）、V4.1F `4+2 EC`（112 KiB）；概率懒恢复 | **~100 PiB** | 读均 **6.3** / 峰 **10.8 TiB/s**；写均 **530** / 峰 **858 GiB/s**；整请求读 P50 **14.7 ms**（P99 `105.5 ms`） |
| **最大语料与备份 HDD** | 3 副本 + `8+3 EC`；10 MiB 块 | **~500 PiB** | ~5 盘/周故障（~260 盘/年） |
| **其余独立实例** | 其他 HDD 集群、旧集群、搜索索引等 | **~360 PiB** | 全司逻辑 1 EiB 对应物理裸容约 **1.4–1.8 EiB** |

把 240 节点训练集群与 300 节点推理 KV Cache 集群的 24 小时实测曲线并排看，就能直观感受到这次**“从脉冲写到潮汐读”的负载重心翻转**：

![240 节点训练/后训练/评测 SSD 集群一天聚合读写带宽（论文 Fig. 3）](/img/2026/12/21/3fs-cluster-bandwidth-training.png)

在 240 节点训练集群（Fig. 3）中，读带宽全天围绕 `0.96 TiB/s` 高频锯齿波动（峰值 `4.67 TiB/s`）；写带宽平时几乎贴着底线（日均仅 `0.25 TiB/s`），但每隔 **20 分钟** 就会像心电图一样准时打出一根 **~3 TiB/s、持续约 6 秒** 的尖峰脉冲——这是典型的周期性 Checkpoint 落盘特征，核心考验的是存储集群吸收瞬间写突发的能力。

切到 300 节点推理专属 KV Cache 集群（Fig. 7），流量形态则彻底反转：

![300 节点推理 KV Cache 集群一天聚合读写带宽与整请求延迟（论文 Fig. 7）](/img/2026/12/21/3fs-kvcache-bandwidth-latency.png)

这里不再是间歇脉冲，而是**全天候高水位奔涌的巨量读潮汐**：即便在凌晨 `06:00–08:00` 的日内低谷，聚合读带宽依然稳在 **~2.5 TiB/s** 以上；白天随业务请求一路攀升，在午间和 `16:00–18:00` 晚高峰冲上 **`10.8 TiB/s`**（日均 `6.3 TiB/s`），而写带宽全天平贴在底部（日均 `530 GiB/s`、峰值 `858 GiB/s`），形成约 **12:1** 的极度读重格局。更值得关注的是下半张整请求延迟曲线：即便在 `10+ TiB/s` 洪峰期间，拉取单条 LLM 请求全部所需 KV Cache 的中位延迟（Read P50）仍死死压在 **`14.7 ms`** 左右（Write P50 仅数毫秒），Read P99 也平稳收敛在 **`105.5 ms`** 附近，没有出现排队雪崩。

**单台 SSD 存储节点的硬件甜点与独立定量反演**：

- **零 PCIe Switch 全直连配比**：240 与 300 节点两套 SSD 集群硬件完全同构——单路 `96C EPYC 9A85`（SP5 标配 `128` 条 PCIe 5.0 通道）+ `20× 30.72TB Gen5×4 SSD`（80 lanes）+ `2× 400G CX-7`（32 lanes）= **`112 / 128` lanes 全直连 CPU**，彻底省掉 Switch 成本与跨 NUMA 跳数；内存插满 12 通道 `12× 96GB DDR5-6400`（1-DPC 每通道单条满频，总计 `1,152 GiB`），每块 30.72 TB 盘分得 **`57.6 GiB` 宿主机 DRAM 预算**（占盘二进制容量 **0.20%**，充分容纳 RocksDB 索引与位图）。
- **240 节点训练集群**：`4,800` 盘裸容 `130.97 PiB`（2 副本上限 `65.48 PiB` → FS/RocksDB 元数据开销仅 **~2.3%**）；聚合网卡线速 `192 Tbps`（`21.83 TiB/s`）。
- **300 节点推理集群**：`6,000` 盘裸容 `163.71 PiB`——**2 副本上限仅 ~80 PiB，根本装不下 ~100 PiB，证明 EC 是数学刚需**；聚合线速 `240 Tbps`（**`27.28 TiB/s`**），峰值读 `10.8 TiB/s` 叠加写与 EC `k+1` 对冲读放大后占线速 **40%–50%**；日均逻辑写 `530 GiB/s ≈ 43.67 PiB/day`（纯逻辑 0.27 DWPD，DWPD 即日均全盘写入次数），计入 `10+2` 到 `4+2` EC 冗余写放大后主机侧约 **`0.32–0.40 DWPD`**，仍稳居企业级 SSD 1-DWPD 5 年质保安全区。
- **500 PiB HDD 集群**：对应裸容 `764–944 PiB`（约 3.6 万–5.9 万块 18–24TB HDD），配合年故障 ~260 盘反推年故障率 `0.44%–0.73%`，完全自洽。

### 3.2 核心专题：3FS SSD 到底占了整体 KV Cache 命中率多少？

回答这个问题前，先划清两条原文事实边界：

1. **原文只披露了端到端整体命中率与 3FS TTL 下界，未拆解 HBM / DRAM / SSD 分层占比**：从论文 Fig. 8 生产集群一周命中率曲线提取，周均值 `V4F (chat)` **95.59%**、`V4F (API)` **94.90%**、`V4P` **97.64%**；3FS 实测 LRU TTL 下界 `V4F (API)` 周均 **3.14 天**、`Chat` 周均 **8.52–8.65 天**，已达 P999 复用间隔的 **3.7×–5.4×**，几乎彻底消除了容量未命中。
2. **关于 `>12 h` 的常见误解**：论文提及的 `>12 h` 并非前置 DRAM 池的 TTL，而是 Chatbot 块的 P99 复用间隔（V4P Chat P99 = `12.77 h`，V4F Chat P99 = `22.42 h`）。DeepSeek 是拿专属 3FS SSD **替代** Mooncake 式巨型分布式 DRAM 池，而非在 3FS 前再叠几十 PiB 内存池。

![生产推理集群一周 KV Cache 命中率与实测 LRU TTL 下界（论文 Fig. 8）](/img/2026/12/21/3fs-kvcache-hitrate-ttl.png)

从这一周连续监控（Fig. 8）里能直接读出两个关键信号：

- **命中率的“日夜双周期”**：`V4P` 全周稳居 `96.3%–98.5%`（周均 `97.64%`）；`V4F (chat)` 与 `V4F (API)` 每天都在清晨出现同步回落（低谷约 `92%–94%`），午后至晚间回到 `95.5%–97%`。这并非缓存容量不足导致的淘汰，而是清晨新对话占比升高带来的固有冷启动（compulsory miss）——恰好与 Fig. 7 中清晨读写比从 `~12.7×` 收缩至 `~10.3×` 严密咬合。
- **不受扩缩容扰动的超长 TTL 下界**：下半张图统计的是全集群“块最后一次被访问到被 LRU 淘汰”的最小间隔。由于 KV Cache 独立驻留在算存分离的 3FS 池中，夜间推理算力节点缩容或转训练并不会冲掉任何历史缓存——`V4F (API)` 全周稳在 **`65–90 小时`（2.7–3.7 天，周均 3.14 天）**，`V4F / V4P (chat)` 稳在 **`180–240 小时`（7.7–10 天，周均 8.5+ 天）**，彻底消除了容量淘汰引发的命中率断崖。

把问题拆成「**现网运行态流量归属**」与「**反事实边际增益**」两个口径，结论立刻清晰：

| 分析口径 | 回答的问题 | 3FS 绝对命中贡献 | 占总命中比例 |
| :--- | :--- | :---: | :---: |
| **口径 A：现网运行态流量归属** | 实际生产中，全部命中的 KV Cache 有多少**直接从 3FS SSD 读出**？ | **~60%–92%**（中枢 **75%–90%**） | **~65%–95%+**（中枢 **80%–94%**） |
| **口径 B：反事实增益（对标 1–2 PiB DRAM 池）** | 若先建 `1–2 PiB` 全局 DRAM 池（有效 TTL ~0.5–1.5 h），3FS 额外多贡献多少？ | Chat：`+2.8`–`+9.0 pp`<br>API：`+0.4`–`+1.2 pp` | Chat：~2.9%–9.4%<br>API：~0.4%–1.3% |
| **口径 B（极端对照：对标 15–25 PiB DRAM 池）** | 即使砸下天价 `15–25 PiB` 全局 DRAM 池（有效 TTL ~12–16 h），3FS 仍多贡献多少？ | Chat：`+0.7`–`+1.5 pp`<br>API：`~+0.1 pp` | Chat：~0.7%–1.6% |

**核心量化依据拆解**：

- **口径 A 的三组互证**：① **Token 守恒**——3FS 单日读 `531.56 PiB`，按 V4F/V4P 主力块密度（`3.3–5.6 KiB/tok`，[V4.1F]({% post_url 2026/10/2026-10-22-deepseek-v41-ced-kv-cache %}) 更紧凑）折算约 `105T–176T tok/d`，直接对应全司 `>100T tok/d` 总规模；② **日周期共振**——剔除论文 Fig. 7 中 `08:00` 单分钟下探毛刺后，整小时读写比由下午/晚间 `12.32×–13.12×` 回落至清晨 `10.09×–10.61×`（收缩 ~1.23×，精准闭合 Fig. 8 清晨 Miss 扩大 `1.25×–1.4×`）；③ **延迟吻合**——P99 读 `105.5 ms` 严密匹配客户端单张 200G NIC 全量拉取 P99 请求体积（`1.59–2.39 GiB`）的传输耗时（`69–104 ms`）。
- **口径 B 的算力与成本杠杆**：在高命中区残余 Miss 基数极小，对标 `1–2 PiB` DRAM 池时，3FS 仍能将 Prefill Miss 算力削减 **2.2×–3.0×（-54% 到 -67%）**（Chat）与 **1.1×–1.5×**（API，上界含 V4P 高命中模型口径）；若按“Cache 命中读取成本约合重算 Prefill 的 2%”折算，可节省用户成本 **39%–58%**（Chat）与 **6%–21%**（API）。即便对标 `15–25 PiB` 巨型 DRAM 池，Chat 仍可削减残留 Miss 算力 **1.28×–1.43×（-22% 到 -30%）**。

一句话打通双口径：靠 DRAM 覆盖 Chatbot 12 小时到数天的长尾需要几十 PiB 天价内存；一旦用 300 台 Gen5 SSD + EC 低成本建起 `~100 PiB` 3FS 池，其 `27.28 TiB/s` 线速与 `14.7 ms` 中位延迟**足以直接扛下全网 ~80%–94% 的主力命中读取（口径 A）**，顺带把最贵的最后 **`+1`–`+9 pp` 边际长尾（口径 B）** 一网打尽。

## 4. 深入底层：五个绕不开的架构设计问题

### 4.1 为什么 POSIX 对 KV Cache 太重？Chunk-API 到底摘掉了什么？

POSIX 是 Unix/Linux 的“目录树 + 文件”标准接口，训练与数仓工具（PyTorch DataLoader、DuckDB）零改造开箱即用；但对几百万个 `112–440 KiB`、随时读写淘汰的 KV 块来说，维护目录树、FUSE 切换、FD、文件长度与 FoundationDB 事务就像“买瓶矿泉水要办房产过户”。

`vnext` 的专用 KVCache Chunk-API（`src/client/kvcache/lib`，编出 `libhf3fs_kvcache.so` 嵌在推理引擎里）直接**把 3FS 上层的「文件系统外壳（FUSE + Meta + FoundationDB）」整层摘掉，直插底层高速块引擎**：

```text
【普通训练/数仓路径（POSIX / USRBIO）】
  PyTorch / DuckDB ──► FUSE / USRBIO ──► Meta + FoundationDB
                              │ (拿块位置后直连数据面)
                              ▼
  ══════════════════════════════════════════════════════════
  [ 3FS 底层高速块引擎（两种路径共享）]
    客户端路由/EC ──► 批量 RDMA RPC ──► storage_main (RocksDB+XFS)
                  ──► 多节点 Gen5 SSD 池（如 300 节点 / 6,000 盘）
  ══════════════════════════════════════════════════════════
                              ▲
                              │ BatchGet / BatchPut / Check (128b hash)
                              │ ★ 彻底跳过 FUSE、文件抽象、Meta、FDB ★
【专用 KVCache Chunk-API（SDK 嵌在推理引擎内）】
  DeepSeek 推理引擎（每 128 tokens 算一个 prefix hash）
```

### 4.2 推理侧真正的瓶颈：正面是读，隐形杀手是“写干扰读”

正面卡脖子的是**读**（12:1 读重占 92.4% 流量且同步卡着 TTFT）：细粒度高并发 IOPS、多对一 RDMA WRITE 灌向客户端单张 200G 网卡引发 **Incast 拥塞**、单请求拼几十上百块产生的**木桶尾延迟**。背后的隐形杀手则是**写干扰读**——百万级块增删若走 POSIX 会打爆 FDB，且 **>95% 满盘水位**下随机小写或坏盘大流量重构极易触发 SSD 内部 GC 抖动，反手打崩读 P99。

3FS 对此配了四层联动控制：**攒批合并**（同目标节点多块合 1 次 RDMA RPC）→ **发牌限流**（32 槽位 Grant 防 Incast）→ **多发削尾**（EC 读发 `k+1` 路取最快 `k` 份）→ **后台控写**（绕过 FDB + 概率懒恢复 + 6,000 盘均摊仅 `0.32–0.40 DWPD`）。

### 4.3 推理集群如何共享？需要粘性路由吗？

完全**算存分离 + 跨机打散 + 全共享读**。每个 KV 块按 `10+2`（跨 12 台）或 `4+2`（跨 6 台）EC 跨机打散，同一 RoCE Fat-Tree 机房网络域内的任何一台推理机都能跨机拉回任意历史对话的完整 KV Cache——**不需要粘性路由，也不受夜间推理节点缩容/转训练影响**。单一 300 节点专属实例统一服务全部在线模型（V4F / V4P / V4.1F 的 API 与 Chatbot），但与训练集群和 HDD 语料集群物理隔离。

### 4.4 没有中心目录，怎么知道某个 KV 块存没存？（对照源码）

靠本地哈希确定性路由直问对应副本链的 **`MetaChunk`**（索引与 Bloom Filter 常驻存储节点内存，Bloom Filter 拦截绝大部分 Miss、几乎零磁盘 I/O 秒回 `kChunkNotFound`）。SDK 提供两种模式：

- **先批量探测 `table->check(keys)`（`KvCacheCheck.cc` Check Fast-Path）**：只批量查极小的 `MetaChunk` 不传正文，微秒到毫秒级拿回存在性位图，帮推理调度器快速算出**最长连续命中前缀**（KV Cache 必须前缀连续），再分配显存拉取命中段、安排尾部 Prefill。
- **直接批量读 `table->read(reqs)`（`KvCacheRead.cc`）**：副本态可开投机读 1 次 RTT 连 Meta 带正文读回；主力 EC 态下先极速查 `MetaChunk`，确认存在后立刻发 `k+1` 路对冲读拉正文。`check()` 与 `read()` 还会顺手刷新访问时间戳，直接驱动后端 LRU 热度更新。

### 4.5 为什么本地索引选 RocksDB？

因为 RocksDB 精准命中了 3FS 五大刚需，同时靠 **KV 分离** 彻底避开了 LSM-Tree 的大 Value 写放大死穴：

1. **有序前缀扫描（哈希表做不到）**：查精确 `file size` 扫 `chain ID + inode ID` 尾块、故障同步按 `chain ID` 扫全链 diff、用 `2B type` 前缀隔离普通块/KV 块/位图，全都强依赖有序范围扫描；
2. **充当 CoW 原子提交点**：正文先 Direct I/O 落盘，再用 RocksDB `WriteBatch` 原子提交索引与位图，顺手省掉数据面独立 WAL；
3. **扛得住亿级无序哈希键高频增删**：`128-bit prefix hash` 完全随机，B+Tree 会严重随机页分裂，LSM-Tree 转为内存写 + 顺序写 SST 天然契合 NVMe；
4. **KV 分离 + 索引全常驻内存**：大块正文走 XFS 大文件，RocksDB 只存几十字节元数据；每盘配足 `57.6 GiB` 宿主机 DRAM 预算，索引和 Bloom Filter 几乎 100% 常驻内存，绝大部分 Cache Miss 零磁盘 I/O 秒回；
5. **成熟嵌入式 C++ 库零 IPC**：和元数据层选用 FoundationDB 一样，坚持把精力花在 AI 负载真正卡脖子的地方。

## 参考

1. DeepSeek-AI. *Deployed System: 3FS: A High-Bandwidth Distributed File System for AI Infrastructure*. 2026-12-18 (`vnext` branch, `docs/3fs_paper.pdf`). [github.com/deepseek-ai/3FS](https://github.com/deepseek-ai/3FS/blob/vnext/docs/3fs_paper.pdf).
2. DeepSeek-AI. *3FS (`vnext` branch)* 源码与 KVCache 客户端（`src/client/kvcache/`：`KvCacheChainMapping.h`、`KvCacheCheck.cc`、`KvCacheRead.cc`）. [github.com/deepseek-ai/3FS/tree/vnext](https://github.com/deepseek-ai/3FS/tree/vnext).
