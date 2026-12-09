---
title: From GPU Architecture to Kernel Design
pubDate: 2026-12-09
tags: [gpu, dsl, flashattention]
draft: false
---

## GPU Architecture

### The CUDA Programming Model

Kernel 是在 GPU（device）上并行运行的函数。CPU（host）提交启动请求（kernel launch）时指定块数和每块的线程数。

* 一次启动的所有线程块组成一个 grid。线程块也叫 CTA（Cooperative Thread Array）。
* CUDA 的 SIMT（Single Instruction, Multiple Threads）模型让线程运行同一个 kernel。各线程可以用自己的逻辑索引决定读写哪些数据<sup class="citation"><a href="#ref-3" aria-label="参考文献 3">[3]</a></sup>。

以矩阵乘（GEMM）$C=AB$ 为例，一个 CTA 用 $16\times16$ 个线程计算 $C$ 的一个 $16\times16$ tile（小块）。每个线程累加一个输出元素。

* `blockIdx.y` 和 `blockIdx.x` 选出输出 tile 的行和列。`threadIdx.y` 和 `threadIdx.x` 选出 tile 内的位置。
* 例如 `blockIdx.x=2`、`threadIdx.x=3` 对应 $C$ 的列下标 $16\times2+3=35$（从 0 开始）。

GPU 把一个 CTA 整体派到一个 SM。SM 里有 warp 调度器、做普通算术的执行单元和做矩阵乘的 Tensor Core。

* 例子里的 256 个线程分成 8 个 warp，每个 warp 有 32 个线程。
* 寄存器和共享内存够用时，一个 SM 可以同时容纳多个 CTA。程序不能假定哪个 CTA 先跑<sup class="citation"><a href="#ref-3" aria-label="参考文献 3">[3]</a></sup>。
* 线程是逻辑执行单位，同一个硬件执行单元可以先后处理不同线程。
* 调度器选一个就绪 warp 发射指令，由它的活跃 lane 用各自的数据执行。一个 warp 等数据时，调度器可以发射另一个就绪 warp 的指令。

一个 CTA 沿 $A$ 和 $B$ 共有的 $K$ 维逐块取数，每轮取 16 项。

* 每个线程从 $A$ 和 $B$ 的输入 tile 各搬一个元素，写进这个 CTA 在 SM 上的共享内存（shared memory）。各线程在块内屏障（如 `__syncthreads()`）等数据写完再开始乘加。
* $A$ 的同一段行数据可以和 $B$ 的不同列相乘，供多个线程复用。每个线程把自己负责的输出元素的部分和留在寄存器里。
* 覆盖共享缓冲前还要同步一次，等本轮的读操作结束<sup class="citation"><a href="#ref-3" aria-label="参考文献 3">[3]</a></sup>。

全局内存（global memory）是 CUDA 的一个地址空间。这里讨论的训练 GPU 用片外高带宽内存（HBM）存放设备数据。

每个 SM 有自己的 L1，各 SM 共用 L2，两级缓存都由硬件管理。全局内存读取命中缓存时，可以省掉一次 HBM 访问<sup class="citation"><a href="#ref-3" aria-label="参考文献 3">[3]</a></sup>。

![CUDA 的 grid、CTA 和 warp 如何映射到 SM，以及寄存器、共享内存、缓存和 HBM 的位置](../../shared/gpu-architecture-and-kernel-design/cta-to-sm.svg)

这个例子里每个线程都搬数据、做乘加。同一个 CTA 也可以让不同 warp 分别负责搬运和计算，称为按 warp 分工（warp specialization）。

Bauer、Cook 和 Khailany 在 2011 年的 CudaDMA 论文里用 Fermi 架构的 Tesla C2050 实测过这种分工。一组 warp 在 DRAM 和共享内存之间搬数据，另一组从共享缓冲区取数计算<sup class="citation"><a href="#ref-4" aria-label="参考文献 4">[4]</a></sup>。

### Ampere and Asynchronous Copy

在 Volta V100 上，线程通常先把矩阵乘的输入从全局内存读到寄存器，再写进共享内存。2020 年发布的 Ampere A100 把每 SM 每周期的稠密 FP16 矩阵乘峰值提高到 V100 的两倍，两者都按 FP32 累加计算<sup class="citation"><a href="#ref-5" aria-label="参考文献 5">[5]</a></sup>。

A100 用 `cp.async` 把下一块输入直接异步搬到共享内存，省下中转用的通用寄存器<sup class="citation"><a href="#ref-5" aria-label="参考文献 5">[5]</a></sup>。双缓冲在共享内存里给输入留两块位置，让拷贝和计算同时进行。

* 各线程计算自己负责的片段地址，再用 `cp.async` 把下一块输入搬到空闲缓冲区。
* 搬运期间，计算线程从当前缓冲区把操作数读进寄存器，再交给 Tensor Core。等下一块的数据到齐、当前块也用完，再交换两块缓冲区的用途<sup class="citation"><a href="#ref-3" aria-label="参考文献 3">[3]</a></sup><sup class="citation"><a href="#ref-5" aria-label="参考文献 5">[5]</a></sup>。

假设搬一块用 3 微秒，算一块用 2 微秒，串行处理每块要 5 微秒。

* 如果 2 微秒的计算全叠进搬运，双缓冲在稳态每 3 微秒就完成一块。首块搬运和末块计算的时间仍要计入总耗时。
* 每多预取一块，就要多占一块共享内存。同一个 SM 能驻留的 CTA 可能因此变少<sup class="citation"><a href="#ref-3" aria-label="参考文献 3">[3]</a></sup>。

A100 还支持 BF16 和 TF32 输入，其中 BF16 的峰值吞吐与 FP16 相同<sup class="citation"><a href="#ref-5" aria-label="参考文献 5">[5]</a></sup>。

### TMA and WGMMA on Hopper

用稠密 BF16 输入、FP32 累加时，H100 每 SM 每周期的矩阵乘峰值是 A100 的两倍。这里比较的是一个 SM 内所有 Tensor Core 的合计吞吐<sup class="citation"><a href="#ref-6" aria-label="参考文献 6">[6]</a></sup>。

Ampere 已能异步拷贝，发起时还得各线程分头算地址、提交各自的片段。Hopper H100 上，一个线程就可以用 Tensor Memory Accelerator（TMA）提交整块拷贝<sup class="citation"><a href="#ref-6" aria-label="参考文献 6">[6]</a></sup>。

CUTLASS 的 Hopper GEMM 用一组 warp 搬下一块输入，另一组 warp 算当前块。两组在交接共享缓冲区时同步<sup class="citation"><a href="#ref-3" aria-label="参考文献 3">[3]</a></sup><sup class="citation"><a href="#ref-6" aria-label="参考文献 6">[6]</a></sup><sup class="citation"><a href="#ref-7" aria-label="参考文献 7">[7]</a></sup>。

* TMA 按张量描述符里的起始地址、形状和步幅，把指定坐标的 tile 搬进共享内存。生产者 warp 中的一个线程发起拷贝，TMA 写完后通过屏障通知消费者。
* 消费者由四个 warp 组成一个 warpgroup，共同发起异步矩阵乘 WGMMA。累加值分散在这四个 warp 的线程寄存器里。
* 发出 WGMMA 后，消费者可以先做其他工作。等矩阵乘用完当前输入，再通过屏障把缓冲区还给生产者。

只有一两轮的 GEMM 留给搬运和计算重叠的时间很少，初始化和收尾可能抵消流水线的收益<sup class="citation"><a href="#ref-3" aria-label="参考文献 3">[3]</a></sup>。

![H100 的四个 warp 共同发起 WGMMA，从共享内存读取 A 和 B，累加值分布在各线程的寄存器中](../../shared/gpu-architecture-and-kernel-design/hopper-wgmma.svg)

> NVIDIA 在 2022 年公布了面向数据中心的 Hopper H100，以及面向游戏与创作的 Ada Lovelace GeForce RTX 4090。2023 年推出的 L4 也采用 Ada Lovelace，面向数据中心推理<sup class="citation"><a href="#ref-8" aria-label="参考文献 8">[8]</a></sup>。
>
> * H100 和 RTX 4090 的 Tensor Core 都支持 FP8。RTX 4090 原生支持 E4M3 和 E5M2 输入，可用 FP16 或 FP32 累加<sup class="citation"><a href="#ref-6" aria-label="参考文献 6">[6]</a></sup><sup class="citation"><a href="#ref-9" aria-label="参考文献 9">[9]</a></sup>。
> * CUTLASS 的 Ada FP8 GEMM 在 `sm_89` 上用 warp 级 `mma.sync`<sup class="citation"><a href="#ref-10" aria-label="参考文献 10">[10]</a></sup><sup class="citation"><a href="#ref-11" aria-label="参考文献 11">[11]</a></sup>。FA3 的 H100 kernel 依赖 TMA 和 `sm_90a` 的 `wgmma.mma_async`，移植到 RTX 4090 要换成 Ada 支持的搬运和矩阵乘指令，并调整同步。
> * RTX 4090 也可以直接用已有的 Ada 实现，比如支持 FP16 和 BF16 的 FA2<sup class="citation"><a href="#ref-10" aria-label="参考文献 10">[10]</a></sup><sup class="citation"><a href="#ref-12" aria-label="参考文献 12">[12]</a></sup>。
> * FP8 操作数只占 BF16 一半的字节。输入仍是 BF16 时，端到端计时要计入量化开销<sup class="citation"><a href="#ref-11" aria-label="参考文献 11">[11]</a></sup><sup class="citation"><a href="#ref-12" aria-label="参考文献 12">[12]</a></sup>。

### Blackwell and Tensor Memory

2024 年发布的 Blackwell B200 用 Tensor Core 算完同一块数据比 H100 更快，留给同一个 SM 搬输入和算指数的时间更短<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup><sup class="citation"><a href="#ref-13" aria-label="参考文献 13">[13]</a></sup>。

* 按每 SM 每周期的峰值计，稠密 BF16 矩阵乘从 4,096 FLOP 升到 8,192 FLOP<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup>。
* 共享内存的读带宽仍是 128 字节，硬件 FP32 指数吞吐仍是 16 次。在 B200 上排 attention 流水线，Tensor Core 更容易在做完一块后等下一块输入，或等 softmax 交回权重。

B200 的 `tcgen05.mma` 可以由一个线程发起。累加值从 Hopper 的寄存器移到了专用的片上 Tensor Memory（TMEM）<sup class="citation"><a href="#ref-14" aria-label="参考文献 14">[14]</a></sup>。

* 在 TMEM 里可以同时留住多块矩阵乘的结果，把寄存器留给别的中间值。
* 做 attention 时，softmax 线程仍要把分数读进寄存器。算出的权重可以写回 TMEM，供下一次矩阵乘读取<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup><sup class="citation"><a href="#ref-14" aria-label="参考文献 14">[14]</a></sup>。

![B200 的单 CTA 矩阵乘由一个线程发起，结果累加在 TMEM，需要逐元素处理时再由各 warp 读入寄存器](../../shared/gpu-architecture-and-kernel-design/blackwell-tmem-mma.svg)

两个 CTA 也可以在同一线程块簇（cluster）里合做一次矩阵乘。图中 $A$ 和输出沿 $M$ 维分行，两个 CTA 各算一半输出行<sup class="citation"><a href="#ref-14" aria-label="参考文献 14">[14]</a></sup>。

* 每个 CTA 只把一半 $B$ 列搬进自己的共享内存，硬件用完整的 $B$ 计算两份输出。这样能省去一份重复的 $B$ 读取，FA4 的反向实现就用它减轻共享内存读带宽的压力<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup><sup class="citation"><a href="#ref-14" aria-label="参考文献 14">[14]</a></sup>。
* 采用这种排法时，两个 CTA 要配对推进。输出维度太窄也容易填不满联合 tile<sup class="citation"><a href="#ref-14" aria-label="参考文献 14">[14]</a></sup>。

![两个 CTA 各暂存半数 B 列，硬件使用完整 B，每个 CTA 在本地 TMEM 保留半数输出行的全部列](../../shared/gpu-architecture-and-kernel-design/blackwell-2cta.svg)

NVFP4 用更少字节表示权重，在支持的 Tensor Core 路径上也提高了矩阵乘的峰值吞吐。选这条路径时，要把每块缩放因子的存储、格式转换的时间和量化误差一起算进去<sup class="citation"><a href="#ref-15" aria-label="参考文献 15">[15]</a></sup>。

### Compute and Data Movement on Rubin

按单颗 GPU 的峰值规格，Rubin 的稠密 NVFP4 矩阵乘吞吐增幅高于 HBM 带宽，稠密 BF16 的增幅则更小<sup class="citation"><a href="#ref-16" aria-label="参考文献 16">[16]</a></sup>。

<div class="table-scroll" role="region" aria-label="Compute and Data Movement on Rubin" tabindex="0">

| 指标 | HGX B200 单颗 B200 | Vera Rubin NVL72 单颗 Rubin | Rubin / B200 |
| --- | ---: | ---: | ---: |
| 稠密 NVFP4 Tensor Core 吞吐（PFLOP/s） | 9 | 35 | 3.9× |
| 稠密 BF16 Tensor Core 吞吐（PFLOP/s） | 2.25 | 4 | 1.8× |
| HBM 峰值带宽（TB/s） | 7.7（HBM3e） | 19.2（HBM4） | 2.5× |

</div>

* 预训练的线性层可以把一批 token 排成一个大 GEMM，多行输入复用同一块权重。这时权重读取摊到每行的开销小，矩阵乘更容易吃到峰值算力的提升<sup class="citation"><a href="#ref-52" aria-label="参考文献 52">[52]</a></sup>。
* 小批量 decode 读同一块权重，可能只用它算几行输出。权重复用少时，Tensor Core 更容易等 HBM 送数据<sup class="citation"><a href="#ref-17" aria-label="参考文献 17">[17]</a></sup>。
* 用 GRPO 做后训练时，同一个作业会交替生成候选答案、更新模型。两段的 batch 大小可以不同，搬来一块权重能用来算多少行也会随之变动<sup class="citation"><a href="#ref-52" aria-label="参考文献 52">[52]</a></sup>。

![Rubin GPU 内两个计算裸片通过 NV-HBI 相连，各自接入 HBM4，封装经 NVLink 6 连接其他 GPU。](../../shared/gpu-architecture-and-kernel-design/rubin-architecture.svg)

NVIDIA 的 Rubin 架构介绍举了发起工具调用、读回结果再继续推理的例子。上下文越长，用全量 attention 每生成一个 token 就要读越多 KV cache<sup class="citation"><a href="#ref-17" aria-label="参考文献 17">[17]</a></sup>。

* Vera Rubin NVL72 每颗 GPU 有 288 GB HBM4。放完权重后剩多少空间，会限制 KV cache 能放多长的上下文，或同时服务多少请求<sup class="citation"><a href="#ref-16" aria-label="参考文献 16">[16]</a></sup><sup class="citation"><a href="#ref-17" aria-label="参考文献 17">[17]</a></sup>。
* 模型、精度和上下文长度相同，每步要处理的 KV 数据量就相同。实际从 HBM 读多少取决于缓存命中，读了多久还要看 kernel 能用上多少带宽。

张量并行按列切分小批量投影层的权重时，每张卡只算一小段输出列，仍要沿整个 $K$ 维累加。CUTLASS 支持 FP8 搭配 FP4 或 FP6 的分块缩放矩阵乘，每条 MMA 覆盖的 $K$ 从 Blackwell 的 32 增到 Rubin 的 64<sup class="citation"><a href="#ref-17" aria-label="参考文献 17">[17]</a></sup>。

* 取两代都支持的输出 tile，沿 $K$ 累加 256 项，矩阵乘指令就从 8 条减到 4 条。
* 软件循环要跑几轮，还要看输入缓冲怎么分块。实际耗时也取决于输入读了多少次，以及多少搬运时间能叠到计算里<sup class="citation"><a href="#ref-17" aria-label="参考文献 17">[17]</a></sup>。

B200 上的 FA4 用浮点乘加（FMA）分担一部分 FP32 指数运算。Rubin 的硬件 FP32 指数吞吐按每 SM 每周期计算，是 B200 的 2 倍<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup><sup class="citation"><a href="#ref-17" aria-label="参考文献 17">[17]</a></sup>。

* 移植时先保留 FP32 指数和原先的逐行归约，试着少分一些指数给 FMA，或全走硬件指数。固定 tile 和输入，测完整前向的耗时和寄存器用量。
* FA4 的 BF16 路径用 BF16 做矩阵乘，分数在 softmax 中仍用 FP32 求指数。Rubin 的 FP16 和 BF16 指数吞吐各为 B200 同精度的 4 倍，另试低精度时要用 FP32 结果核对输出误差<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup><sup class="citation"><a href="#ref-17" aria-label="参考文献 17">[17]</a></sup>。

小批量 MoE 把专家分到多张卡，路由结果决定各卡收到哪些 token。GPU 可以经 NVLink 直接把 token 的激活写到专家所在的卡<sup class="citation"><a href="#ref-17" aria-label="参考文献 17">[17]</a></sup>。

* Rubin 的 counted writes 让接收方用计数追踪一组写入何时完成，减少等数据时的同步开销<sup class="citation"><a href="#ref-17" aria-label="参考文献 17">[17]</a></sup>。
* 本卡做 grouped GEMM 时，用 TMA 把专家权重搬进共享内存。TMA 指令可以覆写指针或步幅，布局相同的专家只需换起始地址就能共用一份描述符<sup class="citation"><a href="#ref-17" aria-label="参考文献 17">[17]</a></sup>。

CUTLASS 的双 GEMM 示例用 TMA 逐块读前一个 kernel 的输出。两个 kernel 允许重叠执行时，后一个在所需的那块数据到齐后就可以开始计算<sup class="citation"><a href="#ref-18" aria-label="参考文献 18">[18]</a></sup>。

### Insight

<div class="table-scroll" role="region" aria-label="Insight" tabindex="0">

| 工作 | 方向 | 方法 | 启示 |
| --- | --- | --- | --- |
| Quartet II（ICML 2026）<sup class="citation"><a href="#ref-53" aria-label="参考文献 53">[53]</a></sup> | B200 上 NVFP4 训练的线性层反向再量化 | 第一遍旋转张量，写出 FP4 值和临时块尺度，同时归约全张量的绝对最大值。第二遍用归约结果校正块尺度。 | 只有块尺度的最终编码需要等全局归约。FP4 值先写出，第二遍就能省去整张量的重读和旋转。 |
| DeepSeek DeepGEMM Mega MoE<sup class="citation"><a href="#ref-54" aria-label="参考文献 54">[54]</a></sup> | Blackwell SM100 上的专家并行推理 | 把 token 分发、两次专家矩阵乘和结果合并放进同一个 kernel。本波数据到齐就开算，同时接收下一波 token、回传前面已算完的结果。 | 一波专家越多，需要等齐的 token 就越多。实现按每个专家预计收到的 token 数估算矩阵块数，选预计能铺满 SM 的最小分组。 |
| FlashInfer PrimTS<sup class="citation"><a href="#ref-55" aria-label="参考文献 55">[55]</a></sup> | Rubin VR200 上的稠密 attention 前向 | 在 SM107 的 FP8 V 路径上，用 FP32 缩放分数并减去行最大值，再用 `ex2.f16x2` 成对求指数。指数值转成 FP32 累加行和，同时打包为 E4M3 供 $PV$ 矩阵乘。 | 按下一步的用途选精度。求指数可以用 FP16，决定归一化分母的行和仍用 FP32 累加。 |

</div>

## Kernel Programming Models

用 CUDA C++ 写 kernel 时，通常要用线程索引算出每个线程的读写位置。换一种 tile 形状或搬运指令，这些索引也可能跟着改。

GPU 领域专用语言（DSL）可以直接描述整块数据的运算，还能把内存位置和线程分工交给编译器推导，或留给作者指定。

### From DSL Source to a Running Kernel

GPU 执行为目标架构生成的设备代码。各套 DSL 有各自的编译流程，下面以 Triton 3.9 的 NVIDIA 后端为例<sup class="citation"><a href="#ref-23" aria-label="参考文献 23">[23]</a></sup>。

* 作者在源码中写出块张量的读写和运算。前端结合参数类型和编译期常量，把源码转成中间表示（Intermediate Representation，IR）。
* 最初的 Triton IR（TTIR）保留块张量运算。编译器把它转成带布局的 TritonGPU IR，有了布局就能确定元素如何分到各线程。
* NVIDIA 后端结合目标 GPU 生成 PTX 虚拟指令，再调用 `ptxas` 汇编成含设备机器码的 cubin。
* 调用时，JIT 按参数和编译配置查找特化版本，缓存未命中才编译。运行时把实际参数（如设备指针）、grid 和每块线程配置随启动请求提交到 CUDA stream。

### Programs and Block Tensors in Triton

经典 Triton（`triton.language`）用 program 表示 kernel 的执行实例。作者通过 program ID 选出当前实例要处理的数据，再对整个块张量写加载、计算和写回。

同一个 tile 在两条操作里可以用不同的布局。编译器负责把元素分到各线程，选择访存方式，并生成所需的线程间交换<sup class="citation"><a href="#ref-22" aria-label="参考文献 22">[22]</a></sup>。

* NVIDIA 上的常规单 CTA 配置中，一个 program 由一个 CTA 执行。关闭自动 warp 分工时，每块用 `num_warps` × 32 个线程，默认 4 个 warp，也就是 128 个线程。
* 在支持的路径上，`tl.range(..., warp_specialize=True)` 可以让编译器给同一个 CTA 加 warp。运行时按编译后的 warp 总数设置每块的线程数<sup class="citation"><a href="#ref-22" aria-label="参考文献 22">[22]</a></sup>。
* 作者也可以列出候选配置，让 autotuner 试跑并选择。支持线程块簇的目标还能用多个 CTA 执行一个 program<sup class="citation"><a href="#ref-22" aria-label="参考文献 22">[22]</a></sup>。

### Tile Dataflow in TileLang

TileLang 在源码里显式声明缓冲区，再用块操作描述数据怎么从一个缓冲区流到另一个<sup class="citation"><a href="#ref-24" aria-label="参考文献 24">[24]</a></sup><sup class="citation"><a href="#ref-25" aria-label="参考文献 25">[25]</a></sup>。

* 共享内存缓冲区由整个 CTA 访问，片段缓冲区（fragment）则把一个 tile 的元素分到各线程的寄存器。`T.copy` 指明源和目标，比如把全局内存的一块数据搬到共享内存。
* `T.Kernel(threads=…)` 的 `threads` 设 CTA 的线程数，位置参数给出 grid，普通 CUDA 路径默认每块 128 个线程。自动按 warp 分工时，编译器可以再加负责搬运的 warp<sup class="citation"><a href="#ref-24" aria-label="参考文献 24">[24]</a></sup>。
* `T.Parallel` 写出逻辑迭代范围，编译器结合操作与缓冲区的约束，推断迭代及元素怎样分到线程。作者可以用 `T.annotate_layout` 或 `loop_layout` 给缓冲区或并行循环指定布局<sup class="citation"><a href="#ref-25" aria-label="参考文献 25">[25]</a></sup>。

用 `T.Pipelined` 标记流水循环后，编译器根据缓冲区的读写依赖安排操作重叠，再插入所需的同步<sup class="citation"><a href="#ref-25" aria-label="参考文献 25">[25]</a></sup>。

### Layouts and Atoms in CuTe DSL

Python CuTe DSL 沿用了 NVIDIA CUTLASS 中 C++ CuTe 的布局模型<sup class="citation"><a href="#ref-26" aria-label="参考文献 26">[26]</a></sup>。

* 数据布局把元素坐标映射为存储偏移。线程–值布局（thread-value layout）用线程编号和线程内的值槽位找到 tile 中的元素，两种布局组合起来就能算出该线程访问的地址<sup class="citation"><a href="#ref-27" aria-label="参考文献 27">[27]</a></sup><sup class="citation"><a href="#ref-28" aria-label="参考文献 28">[28]</a></sup>。
* Copy atom 和 MMA atom 分别封装基本的搬运和矩阵乘累加操作，也带上硬件要求的线程与元素布局。作者可以选定 atom，再用布局把它铺到更大的 tile 上，也可以复用库里铺好的组件<sup class="citation"><a href="#ref-27" aria-label="参考文献 27">[27]</a></sup>。

库按布局把 tile 切给各参与线程，编译器据此计算偏移并生成指令<sup class="citation"><a href="#ref-27" aria-label="参考文献 27">[27]</a></sup>。

![Ampere FP64 MMA 的 8×8 累加器布局，一个 warp 的 32 个线程各持有两个值](../../shared/gpu-architecture-and-kernel-design/dsl-programming-models.svg)

按（行，列）读图，T0 的 V0、V1 对应 $(0,0)$、$(0,1)$，右边两格 $(0,2)$、$(0,3)$ 是 T1 的 V0、V1。图取自 Cris Cecka 的 *CuTe Layout Representation and Algebra*，图 6（CC BY 4.0）<sup class="citation"><a href="#ref-28" aria-label="参考文献 28">[28]</a></sup>。

图里是这条指令用到的一个 warp。启动时，作者用 `grid` 和 `block` 指定规模，`block` 要把所用组件需要的线程和额外安排的搬运等协作线程都算进去<sup class="citation"><a href="#ref-26" aria-label="参考文献 26">[26]</a></sup><sup class="citation"><a href="#ref-27" aria-label="参考文献 27">[27]</a></sup>。

### Comparing the Programming Models

一个 128 元素的 tile 可以交给一个 128 线程的 CTA。要知道是否每线程各拿一个元素，还要看这份数据的线程布局。

<div class="table-scroll" role="region" aria-label="Comparing the Programming Models" tabindex="0">

| DSL | 作者写的抽象 | 一个 CTA 有多少线程 | 每个线程处理哪些元素 | 编译器或库接手 |
| --- | --- | --- | --- | --- |
| 经典 Triton | program 内的块张量运算 | `num_warps` × 32（常规单 CTA 默认 128），自动分工可加 warp | 编译器为块张量选布局 | 生成访存、计算和线程交换 |
| TileLang | 缓冲区之间的 tile 数据流 | 作者设定，普通 CUDA 路径默认 128，自动分工可加搬运 warp | 编译器推断，可标注布局 | 生成块拷贝和计算，按依赖安排流水 |
| CuTe DSL | 布局、copy atom 和 MMA atom | 作者设定 `block`，含所有协作线程 | 由 atom 和作者选用的布局给出 | 库按线程切片，编译器生成地址计算和指令 |

</div>

### Insight

<div class="table-scroll" role="region" aria-label="Insight" tabindex="0">

| 工作 | 方向 | 方法 | 启示 |
| --- | --- | --- | --- |
| Triton Gluon<sup class="citation"><a href="#ref-34" aria-label="参考文献 34">[34]</a></sup> | 显式控制线程布局 | 转换布局时可用 `assert_trivial=True`，让编译器检查转换是否至多需要线程内的寄存器重排。 | 两份布局的 tile 形状一样，也可能要在线程间搬数据。原本只想重排线程手里的值时，可以让编译直接检查这个假设。 |
| NVIDIA cuTile<sup class="citation"><a href="#ref-35" aria-label="参考文献 35">[35]</a></sup><sup class="citation"><a href="#ref-36" aria-label="参考文献 36">[36]</a></sup> | 让一份 tile 源码适配多代 GPU | 编译器通过 CUDA Tile IR 生成设备代码。`ByTarget` 可为不同架构指定编译提示，例如每个线程块簇含多少 CTA。 | 簇大小可以随架构调整，tile 的读写和索引仍用同一份源码。未单独调过的架构可以沿用默认值。 |

</div>

## FlashAttention

### FlashAttention-1 and HBM Traffic

在 Ampere A100 上跑长序列时，FA1 论文用分步实现作对照。这个实现把完整的分数矩阵和概率矩阵依次写回 HBM，耗时主要受这些读写限制<sup class="citation"><a href="#ref-37" aria-label="参考文献 37">[37]</a></sup>。

序列长度为 8192 时，一个 head 就有约 6700 万个分数。按每个分数 2 字节算，光写一遍就是 128 MiB，softmax 还得把分数读回来，再写出概率<sup class="citation"><a href="#ref-37" aria-label="参考文献 37">[37]</a></sup>。

FA1 的 CUDA 代码从面向短序列的 Apex FMHA 改起，沿用在一个 kernel 里做两次矩阵乘和 softmax 的做法。

前向只在片上生成一块分数 $S$ 和局部权重，用完就丢。反向需要哪块，就从 Q 和 K 重算分数，用前向留下的统计量恢复权重<sup class="citation"><a href="#ref-37" aria-label="参考文献 37">[37]</a></sup>。

![FA1 固定一块片上的 K/V，遍历各 Q 块并从 HBM 读写归一化输出 O 和逐行统计量。分数和局部权重用完即丢。](../../shared/gpu-architecture-and-kernel-design/flashattention-1.svg)

按 FA1 论文 §3.1 的 Algorithm 1，先留住一块 $K_j,V_j$，扫完所有 $Q_i$ 才换下一块。图中第 4 步从 HBM 重读 $Q_0$ 和第 1 步留下的状态，更新后再写回 $O_0,m_0,\ell_0$<sup class="citation"><a href="#ref-37" aria-label="参考文献 37">[37]</a></sup>。

Milakov 和 Gimelshein 在 2018 年的在线 softmax 算法里，用两个量保存每行的归一化状态<sup class="citation"><a href="#ref-38" aria-label="参考文献 38">[38]</a></sup>。FA1 在这两个量之外还保留局部输出<sup class="citation"><a href="#ref-37" aria-label="参考文献 37">[37]</a></sup>。

* $m$ 是这行目前见过的最大分数，$\ell$ 是各分数减去 $m$ 后的指数和。
* $O$ 是这行已归一化的局部输出。要与下一块合并，先用 $\ell O$ 还原分子。

假设新块的最大分数是 5，之前的最大值是 2。

* 旧分数现在要多减 3。旧分母 $\ell$ 和旧分子 $\ell O$ 都乘 $e^{-3}$，就换到了同一个基准上。
* 把按 5 计算的新块贡献分别加进分子和分母，再相除得到这轮写回的 $O$。处理完所有 K/V 块后，精确算术下的结果等于整行做 softmax 后再对 V 加权求和<sup class="citation"><a href="#ref-37" aria-label="参考文献 37">[37]</a></sup>。

固定 head 维度，反向所需的额外缓存随序列长度线性增长。全量 attention 仍要计算每一对 query 和 key，计算量随序列长度平方增长<sup class="citation"><a href="#ref-37" aria-label="参考文献 37">[37]</a></sup>。

### FlashAttention-2 and Work Partitioning

A100 上跑 FA1 前向时，只沿 batch 和 head 分 CTA。两者的乘积很小时，可能有一部分 SM 没活干<sup class="citation"><a href="#ref-39" aria-label="参考文献 39">[39]</a></sup>。

FA1 的 split-K 还会让几个 warp 算同一组输出行。它们各读一段 K/V，算完再经共享内存合并<sup class="citation"><a href="#ref-39" aria-label="参考文献 39">[39]</a></sup>。

![FA1 的 warp 按 K/V 拆分后合并部分结果，FA2 的 warp 分别负责自己的完整输出行](../../shared/gpu-architecture-and-kernel-design/warp-ownership.svg)

* FA2 把 Q 块放到外层，沿序列拆出更多 CTA。各 CTA 固定负责一组 Q 行，自己遍历所需的 K/V，输出算完才写回<sup class="citation"><a href="#ref-39" aria-label="参考文献 39">[39]</a></sup>。
* CTA 内也按 Q 行分工。官方 C++ CuTe 实现沿矩阵乘的 M 维排 warp，各 warp 复用 K/V，各算自己的完整输出行，省下跨 warp 合并<sup class="citation"><a href="#ref-39" aria-label="参考文献 39">[39]</a></sup><sup class="citation"><a href="#ref-32" aria-label="参考文献 32">[32]</a></sup>。
* 早期的 Triton 实现每读一块 K/V 就归一化一次。FA2 在循环里保留未归一化的分子，等最后一块 K/V 用完才除以行和<sup class="citation"><a href="#ref-21" aria-label="参考文献 21">[21]</a></sup><sup class="citation"><a href="#ref-39" aria-label="参考文献 39">[39]</a></sup>。

沿 Q 拆 CTA 可能让多个 CTA 重复读同一块 K/V，但同一组 Q 行的输出能一直留在片上。遇到新的最大值时，FA2 仍要调整旧分子和行和的尺度<sup class="citation"><a href="#ref-39" aria-label="参考文献 39">[39]</a></sup>。

据 FA2 论文 §3.2，最早在 Triton 里把 Q 块换到外层、再沿 Q 序列分 CTA 的是 Phil Tillet<sup class="citation"><a href="#ref-39" aria-label="参考文献 39">[39]</a></sup><sup class="citation"><a href="#ref-21" aria-label="参考文献 21">[21]</a></sup>。

论文在 A100 80 GB SXM4 上测得，FA2 的 attention kernel 吞吐约为 FA1 的两倍<sup class="citation"><a href="#ref-39" aria-label="参考文献 39">[39]</a></sup>。

### FlashAttention-3 and Asynchrony

H100 上，同一块 Q 的两次矩阵乘之间要等 softmax 算出权重。这段时间里，FA3 可以让 Tensor Core 算另一块 Q，也可以用 TMA 同时准备下一块 K/V<sup class="citation"><a href="#ref-6" aria-label="参考文献 6">[6]</a></sup><sup class="citation"><a href="#ref-12" aria-label="参考文献 12">[12]</a></sup>。

FA3 的 CUTLASS 实现让一组生产者用 TMA 把 K/V 搬进共享内存。两个消费者 warpgroup 各管一块 Q，用 WGMMA 异步提交矩阵乘<sup class="citation"><a href="#ref-12" aria-label="参考文献 12">[12]</a></sup><sup class="citation"><a href="#ref-33" aria-label="参考文献 33">[33]</a></sup>。

* 组间交错时，一组做 softmax，另一组算矩阵乘，随后互换。两组用完当前 K/V，再把缓冲区交还生产者<sup class="citation"><a href="#ref-12" aria-label="参考文献 12">[12]</a></sup><sup class="citation"><a href="#ref-33" aria-label="参考文献 33">[33]</a></sup>。
* 同一个 warpgroup 可以先提交下一块的 $QK^\mathsf{T}$ 和本块的 $\widetilde{P}V$。新分数就绪后，下一块的 softmax 就能和仍在执行的 $\widetilde{P}V$ 重叠，代价是寄存器要多留一块分数<sup class="citation"><a href="#ref-12" aria-label="参考文献 12">[12]</a></sup><sup class="citation"><a href="#ref-33" aria-label="参考文献 33">[33]</a></sup>。

![Hopper 上两个消费 warpgroup 交错执行矩阵乘与 softmax 的示意](../../shared/gpu-architecture-and-kernel-design/warpgroup-timeline.svg)

论文单独比较了组间交错的效果。H100 上的 FP16 前向在 head 维度为 128、序列长度为 8192 时，吞吐从约 570 TFLOP/s 升到 620 至 640 TFLOP/s<sup class="citation"><a href="#ref-12" aria-label="参考文献 12">[12]</a></sup>。

FP8 路径在两次矩阵乘之间还要改布局，因为第一次 WGMMA 写出的分片与第二次要求的寄存器分片不同。

* 各线程在自己的寄存器内重排 P 的列，省去线程间交换 P 的指令。
* 生产者转置 V 时，按相同次序重排 V 的行。第二次矩阵乘仍能把对应元素乘在一起<sup class="citation"><a href="#ref-12" aria-label="参考文献 12">[12]</a></sup><sup class="citation"><a href="#ref-33" aria-label="参考文献 33">[33]</a></sup>。

FA3 给每块数据各选一份 FP8 缩放因子，离群值只会拉大本块的量化范围。量化前还可以对 Q 和 K 施加同一个正交变换，把离群值摊到多个坐标上，同时保持两者的点积<sup class="citation"><a href="#ref-12" aria-label="参考文献 12">[12]</a></sup><sup class="citation"><a href="#ref-33" aria-label="参考文献 33">[33]</a></sup>。

### FlashAttention-4 and Asymmetric Scaling

从 Hopper H100 到 Blackwell B200，单个 SM 每周期的 BF16 矩阵乘峰值从 4,096 FLOP 增到 8,192 FLOP。同一个 SM 的共享内存读带宽仍是每周期 128 字节，硬件 FP32 指数吞吐仍是每周期 16 次<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup>。

单个 SM 更早算完一块时，Tensor Core 在前向更容易等 softmax，反向更容易等共享内存送操作数<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup>。

取开头 $128\times128$ 的分数块和 128 的 head 维度，按 B200 单个 SM 的峰值吞吐估算，两次 BF16 矩阵乘合计约 1,024 个周期，整块求指数也约 1,024 个周期。一个 CTA 要是顺着这块做完才开始下一块，Tensor Core 在 softmax 期间就会空下来<sup class="citation"><a href="#ref-1" aria-label="参考文献 1">[1]</a></sup><sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup>。

FA4 前向继续在一个 CTA 里交错算两块 Q。Tensor Core 把一块的分数写进 TMEM 后就去算另一块，两组 softmax 线程轮着取分数，每个线程负责一整行。

FA4 用 Python CuTe DSL 写成。布局决定每个线程读 TMEM 的哪一行，流水线在依赖的片段就绪后放行<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup>。

* 行最大值只升一点时，softmax 可以沿用旧基准。有必要换基准时，它把缩放因子交给单独的 correction warpgroup，由这组线程缩放旧输出。
* 一部分指数交给浮点乘加单元（FMA）做多项式近似，其余仍走硬件指数单元。两个单元可以同时算。
* 未归一化的权重 $\widetilde{P}$ 转成 BF16 后分两次写回 TMEM。前 3/4 就绪便可发起 $\widetilde{P}V$，剩下 1/4 随后交接<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup>。

行指数和单独维护，全部 K/V 块处理完再用它归一化输出<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup>。

![同一个 SM 上，Tensor Core 交错处理两块 Q。两组 softmax 线程经 TMEM 分两次交回未归一化权重，前四分之三就绪即可发起输出矩阵乘，独立的 correction warpgroup 负责重缩放旧输出。](../../shared/gpu-architecture-and-kernel-design/flashattention-4.svg)

论文实测，单颗 B200 上的 BF16 前向最高约 1.6 PFLOP/s<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup>。

反向每轮有五次矩阵乘，十个操作数里只有两个能从 TMEM 取，其余八个都要从共享内存读。

FA4 用 Blackwell 的双 CTA 矩阵乘，让每个 CTA 只在本地共享内存暂存一半的操作数 B。这一项的流量约减半<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup><sup class="citation"><a href="#ref-14" aria-label="参考文献 14">[14]</a></sup>。

还有一笔流量来自查询梯度 $dQ$。设 head 维度 $d=128$，两个 CTA 各固定一块 128 个 token 的 K/V，处理同一组 128 行 Q。

$dS$ 是损失对分数的梯度，$dQ=dS\,K/\sqrt{d}$ 要沿 K/V 序列相加<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup>。

* 用两个独立 CTA 时，每个 CTA 先算出一份 128 行的 $dQ$ 贡献，再各自向全局内存原子累加。
* 双 CTA 用分布式共享内存（DSMEM）互换半块 $dS$。一个 CTA 凑齐上 64 行，另一个凑齐下 64 行，每边都拿到了这 64 行在两块 K/V 上的全部 256 列。
* 联合矩阵乘沿这 256 列相加，每个 CTA 得到一块 $64\times128$ 的 $dQ$。对每个输出元素，这对 K/V 块的两份贡献已在片上合并，只需原子累加一次，其他 K/V 块再各自累加<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup>。

![单 CTA 与双 CTA 反向每个 SM 的理想资源周期对比。双 CTA 经 DSMEM 交换半块 dS 后，各算 64 行 dQ，合并这对 KV 块的贡献再写回。](../../shared/gpu-architecture-and-kernel-design/flashattention-4-backward.svg)

FA4 论文表 3 用工作量除以峰值吞吐，估算每个 SM 的理想资源周期<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup>。

* 单 CTA 的共享内存需要 3,328 个周期，比矩阵乘的 2,560 多约 30%。
* 双 CTA 的共享内存降到 2,688 个周期，比同样的 2,560 多约 5%。

双 CTA 省下的操作数读取和 $dQ$ 暂存读写抵消了交换的开销。交换一项的 384 个周期由额外的 DSMEM 流量折算而来<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup>。

为了让交换和计算重叠，FA4 把本轮的 $dP$ 矩阵乘移到上轮的 $dQ$ 矩阵乘之前。这样，本轮逐元素计算 $dS$ 时，Tensor Core 可以继续算上轮的 $dQ$<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup>。

因果 mask 下，序列开头的 Q 块只看少数 K/V 块，末尾的 Q 块几乎要读完整段。按位置从小到大发任务，最后可能只剩少数 SM 忙着。

FA4 先安排耗时长的 tile，同时控制一起调度的 head 数，让反复用到的 K/V 尽量留在 L2。这种排法也在 Hopper 上验证过<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup>。

### Insight

<div class="table-scroll" role="region" aria-label="Insight" tabindex="0">

| 工作 | 方向 | 方法 | 启示 |
| --- | --- | --- | --- |
| FlexAttention + FA4<sup class="citation"><a href="#ref-40" aria-label="参考文献 40">[40]</a></sup> | 自定义打分与稀疏 mask | Inductor 将打分和 mask 接进 CuTe DSL kernel。Blackwell 前向的一个 CTA 交错处理两块 Q，因此最小可跳过的块是 256×128，Triton 路径为 128×128。 | 两张 mask 即使留下同样多的分数，成块屏蔽也可能更容易省掉整块计算。反向若要用原分数计算打分函数的导数，线程还得把用得到的 $S$ 片段留在寄存器里。 |
| Modal 的 FA4 小页路径<sup class="citation"><a href="#ref-41" aria-label="参考文献 41">[41]</a></sup> | Paged KV decode | 一个 tile 跨多个分散的物理页时，一次 TMA 搬运收不齐。小页路径改用 `cp.async` 分段拷贝，再让各线程分摊寻址并在 warp 内交换地址。 | 以 PR 1999 的小页 kernel 为基线，PR 2104 在 1 token 页上达到 2.40× 的吞吐，32 token 页为 1.21×。调页大小时还可以测 decode 延迟和同等显存下的并发数，因为页大小也决定了请求按多大的粒度共享 KV。 |

</div>

## Agentic Kernel Generation

FA4 作者改写了 softmax 里算指数的代码，让 FMA 分担一部分运算<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup>。常见的 autotune 在预设的 tile 大小里试跑，选一个快的配置<sup class="citation"><a href="#ref-22" aria-label="参考文献 22">[22]</a></sup>。工程师定好算子语义和数值容差后，也可以让 coding agent 提出另一种 softmax 实现，改源码，在目标 GPU 上试。

### The Optimization Loop

比如要缩短 B200 上变长因果 attention 的前向延迟，可以从一个分步执行的 Triton 实现改起。

* 工程师定好输入布局、因果 mask 的语义和输出容差，给一份 PyTorch 参考实现。输入覆盖常见的长短序列和不满一个 tile 的尾块，再限定 GPU 时间和尝试次数。
* Agent 可以先把 softmax 并进分块 attention，用在线归约维护行最大值和指数和。在 B200 上逐个输入对照参考结果，通过后用相同输入给基线和候选预热、重复计时。
* 如果长序列仍慢，调度器常发不出指令，就看 Nsight Compute（NCU）的停顿采样和访存吞吐。假如等待全局加载结果的 `long_scoreboard` 样本集中在使用 K/V 的指令上，而 HBM 带宽还有余量，可以试着提前一轮加载下一块 K/V<sup class="citation"><a href="#ref-42" aria-label="参考文献 42">[42]</a></sup>。
* 改完后用原来的输入重验数值，检查这些停顿是否减少，再关掉 profiler 复测前向耗时。

CUDA Agent 在 H20 上测了 KernelBench 的 250 题<sup class="citation"><a href="#ref-42" aria-label="参考文献 42">[42]</a></sup><sup class="citation"><a href="#ref-43" aria-label="参考文献 43">[43]</a></sup>。每题最多交互 200 轮，从轨迹里挑相对 `torch.compile` 最快的正确候选。98.8% 的题通过正确性检查，96.8% 的题既正确又快过 `torch.compile`<sup class="citation"><a href="#ref-43" aria-label="参考文献 43">[43]</a></sup>。

### The FlashInfer Contest

MLSys 2026 的 FlashInfer 比赛在 B200 上测，Full-Agent 组由 agent 写提交代码。HAN Lab Kernel Mafia 的工程师与 Claude、Codex 一起定计划，Claude 写候选、验证和计时，Codex 复核证据<sup class="citation"><a href="#ref-44" aria-label="参考文献 44">[44]</a></sup><sup class="citation"><a href="#ref-46" aria-label="参考文献 46">[46]</a></sup>。

![工程师与 Claude、Codex 参考 KernelWiki 定计划和验收条件，Claude 写候选并用 B200 验证、计时和采集 NCU 数据，Codex 复核后退回修改或接受。通过的实现按输入形状实测后编入同一个入口，以 GDN prefill 为例，整批至多 64 个 token 走 CUDA 短路径，超过 64 个走融合门控和 CuTe DSL 主计算。](../../shared/gpu-architecture-and-kernel-design/han-lab-kernel-generation.svg)

候选通过复核后，团队还会换不同形状的输入计时，再根据实测结果生成运行时选路的入口<sup class="citation"><a href="#ref-46" aria-label="参考文献 46">[46]</a></sup><sup class="citation"><a href="#ref-47" aria-label="参考文献 47">[47]</a></sup>。

名次来自官方获奖榜，各算子的加速比来自参赛报告 §4.2 表 1<sup class="citation"><a href="#ref-44" aria-label="参考文献 44">[44]</a></sup><sup class="citation"><a href="#ref-46" aria-label="参考文献 46">[46]</a></sup>。

<div class="table-scroll" role="region" aria-label="The FlashInfer Contest" tabindex="0">

| 赛道 | Full-Agent 名次 | 提交版相对官方基线的平均加速比 |
| --- | ---: | --- |
| Fused MoE（FP8 专家计算） | 第 1 | 0.6504× |
| DeepSeek 稀疏注意力（DSA） | 第 2 | indexer 19.0758×，attention 4.5425× |
| Gated Delta Net（GDN） | 第 3 | decode 0.8023×，prefill 1.9158× |

</div>

*表注*　用 PyTorch 参考实现验正确性，用优化基线耗时除以提交耗时。同一算子取算术平均，任一输入验证失败即记零，DSA 和 GDN 的两项等权。赛后 KDA 0.5 用冷 L2 计时，各项耗时比取几何平均<sup class="citation"><a href="#ref-45" aria-label="参考文献 45">[45]</a></sup><sup class="citation"><a href="#ref-47" aria-label="参考文献 47">[47]</a></sup>。

* DSA indexer 的基线用 DeepGEMM 给分页的 KV 打分，再用 FlashInfer 选出前 2048 项。128 项测试中有 69 项的页表容量不超过 2048 个 token，提交版直接经页表写出所有有效索引。这条路径省去了打分，贡献了 19.0758× 平均加速的一部分<sup class="citation"><a href="#ref-45" aria-label="参考文献 45">[45]</a></sup><sup class="citation"><a href="#ref-46" aria-label="参考文献 46">[46]</a></sup>。
* MoE 在组内排第一，相对调用 TensorRT-LLM FP8 GEMM 的优化基线却只有 0.6504×。团队没能在赛前调好 CUDA 方案，转而让 agent 试 Triton 3.6。Agent 检查生成的 PTX 并实测几个候选，最后只在大 prefill 的第二个 GEMM 保留原生分块缩放 FP8<sup class="citation"><a href="#ref-46" aria-label="参考文献 46">[46]</a></sup>。
* GDN prefill 按一次调用打包后的 token 总数分流，整批至多 64 个 token 走 CUDA 短路径，更长的输入走通用流水线<sup class="citation"><a href="#ref-47" aria-label="参考文献 47">[47]</a></sup>。

H20 的 CUDA Agent 和 B200 的 FlashInfer 参赛方案来自不同团队，跑的也是不同负载。要检验搜索方法能否用到 H100 或 B200，可以用同一批题和相同的尝试预算，测它能否在新卡上搜到快过该卡优化基线的正确实现。要复用同一份 H20 源码，则要在目标卡上重新编译、验正确性，再对同一基线计时。

### Insight

<div class="table-scroll" role="region" aria-label="Insight" tabindex="0">

| 工作 | 方向 | 方法 | 启示 |
| --- | --- | --- | --- |
| Warpline<sup class="citation"><a href="#ref-50" aria-label="参考文献 50">[50]</a></sup> | 定位 kernel 内的等待 | 把 warp 事件和硬件利用率放在同一条时间线上。在 B200 的 10 道 Triton 题上，Warpline 组和可调用 NCU 的裸 agent 各跑 6 轮。Warpline 组第 4 轮的总体成绩已超过裸 agent 第 6 轮。 | 固定模型、起点和预算，一组只给总耗时，另一组额外给时间线。比较各组首次定位瓶颈并经无插桩复测证实所用的轮数。 |
| KernelOPT<sup class="citation"><a href="#ref-51" aria-label="参考文献 51">[51]</a></sup> | 调用处的实现选择 | 从 `torch.compile` 的产物里找可替换的 kernel，并测整题耗时。L2-034 的单 kernel 相对独立基线为 30.75×，整题相对 `torch.compile` 为 0.994×。论文的计时无法拆出差距成因。 | 把同一批候选放回原调用点，用真实布局、计入必要转换重测，看最后选中的实现会不会变。 |

</div>

## Conclusion

* **硬件演进会改变 kernel 的优化重点。** 从 Ampere 到 Rubin，计算与数据搬运能力的增长并不同步。同一个 kernel 换一代 GPU，瓶颈也可能改变。
* **选 DSL，就是决定哪些工作交给编译器。** 作者需要直接控制哪些布局和调度，取决于要解决什么性能问题。
* **四代 FlashAttention 都在求解同一个 attention 问题。** 它们的演进说明，算法设计也包括如何在目标硬件上组织计算。
* **Agent 逐步接管 kernel 开发是不可逆的趋势。** 算子有可验证的输出和可实测的性能，agent 可以据此反复改进实现。

## References

- <span id="ref-1">[1]</span> Zadouri et al. (2026). [FlashAttention-4 作者的资源估算](https://tridao.me/blog/2026/flash4/ "Feeds and Speeds，M=N=D=128 的 B200 每 SM 理想周期数")。
- <span id="ref-2">[2]</span> Zadouri et al. (2026). [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](https://arxiv.org/pdf/2603.05451 "§2 资源吞吐，§3.1 前向，§3.2 反向，§4 CuTe DSL，§5 B200 BF16 评测")。[HTML 版](https://arxiv.org/html/2603.05451v1)。
- <span id="ref-3">[3]</span> ENCCS. [Introduction to GPU Architecture](https://enccs.github.io/openmp-gpu/gpu-architecture/ "GPU Programming Model、Thread Hierarchy、Memory Types")。NVIDIA. [CUDA Programming Guide: Programming Model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html#gpu-hardware-model "SM、线程块与 grid、SIMT 和内存层次")。[Efficient GEMM in CUDA](https://docs.nvidia.com/cutlass/4.5.2/media/docs/cpp/efficient_gemm.html "Threadblock Tile、Pipelining、Hopper Warp Specialization")。[PTX ISA: Cache Operators](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#cache-operators "全局内存访问的缓存选项")。
- <span id="ref-4">[4]</span> Bauer, Cook, and Khailany (2011). [CudaDMA: Optimizing GPU Memory Bandwidth via Warp Specialization](https://ppl.stanford.edu/papers/sc11-bauer.pdf "§1、§3、§5，warp 角色、缓冲交接与 Tesla C2050 实验")。
- <span id="ref-5">[5]</span> NVIDIA. [NVIDIA Ampere Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/ "A100 SM architecture，稠密 FP16/FP32 每 SM 每周期吞吐、TF32、BF16 和异步拷贝")。[Ampere Tuning Guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html#asynchronous-data-copy-from-global-memory-to-shared-memory "从全局内存到 shared memory 的异步拷贝")。
- <span id="ref-6">[6]</span> NVIDIA. [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/ "H100 Tensor Core architecture 比较每 SM 内 Tensor Core 合计的每周期吞吐，表 3 列出 BF16 输入、FP32 累加口径，图 15、16 比较 TMA 描述符与 A100 的逐线程寻址")。
- <span id="ref-7">[7]</span> NVIDIA. [Warpgroup MMA Programming Guide](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/mma/wgmma_programming.html "四个 warp 组成 warpgroup，集体执行 WGMMA")。
- <span id="ref-8">[8]</span> NVIDIA. [Hopper 架构与 H100 发布稿](https://nvidianews.nvidia.com/news/nvidia-announces-hopper-architecture-the-next-generation-of-accelerated-computing "2022 年 3 月 22 日宣布数据中心架构 Hopper 及 H100")。[GeForce RTX 40 Series 发布稿](https://nvidianews.nvidia.com/news/nvidia-delivers-quantum-leap-in-performance-introduces-new-era-of-neural-rendering-with-geforce-rtx-40-series/ "2022 年 9 月 20 日公布 Ada Lovelace GeForce RTX 40 系列，以 RTX 4090 为首")。[NVIDIA L4 产品页](https://www.nvidia.com/en-us/data-center/l4/ "基于 Ada Lovelace，面向服务器的 AI 推理、视频和图形加速")。[L4 发布稿](https://nvidianews.nvidia.com/news/nvidia-launches-inference-platforms-for-large-language-models-and-generative-ai-workloads "2023 年 3 月 21 日发布 NVIDIA L4")。
- <span id="ref-9">[9]</span> NVIDIA. [NVIDIA Ada GPU Architecture v2.02](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf#page=30 "表 2，GeForce RTX 4090 的 FP8 Tensor Core，FP16 和 FP32 累加")。
- <span id="ref-10">[10]</span> NVIDIA. [CUDA GPU Compute Capability](https://developer.nvidia.com/cuda/gpus "GeForce RTX 4090 为 8.9，H100 为 9.0")。[CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html#features-and-technical-specifications "表 32，TMA 的最低计算能力为 9.0")。[PTX ISA，warp 级 MMA](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma "FP8 E4M3 和 E5M2 的 mma 要求 sm_89 或更新的目标")。[PTX ISA，warpgroup 级 WGMMA](https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-matrix-instructions-wgmma-mma "wgmma.mma_async 的 sm_90a 目标")。
- <span id="ref-11">[11]</span> NVIDIA. [CUTLASS Ada FP8 GEMM 示例](https://github.com/NVIDIA/cutlass/blob/main/examples/58_ada_fp8_gemm/ada_fp8_gemm.cu "Sm89 FP8 GEMM，矩阵乘与缩放")。[CUTLASS 的 Sm89 MMA 指令封装](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/arch/mma_sm89.h "Ada 的 mma.sync FP8 路径")。
- <span id="ref-12">[12]</span> Shah et al. (2024). [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/html/2407.08608v2 "§3.1–3.2 Algorithm 1 与 Figures 1–2，§3.3 FP8 与打散离群值")。Dao-AILab. [FlashAttention-2 的 NVIDIA CUDA 支持列表](https://github.com/Dao-AILab/flash-attention#nvidia-cuda-support "Ada RTX 4090 支持 FP16 和 BF16")。
- <span id="ref-13">[13]</span> NVIDIA (2024). [NVIDIA Blackwell Platform](https://nvidianews.nvidia.com/news/nvidia-blackwell-platform-arrives-to-power-a-new-era-of-computing "2024 年 3 月发布 Blackwell 架构")。
- <span id="ref-14">[14]</span> NVIDIA. [tcgen05 MMA Programming Guide](https://docs.nvidia.com/cutlass/4.8.0/media/docs/pythonDSL/guides/mma/tcgen05_programming.html "Blackwell TMEM、操作数、2-CTA 与数据流")。
- <span id="ref-15">[15]</span> NVIDIA. [Introducing NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/ "FP4 编码及两级缩放")。
- <span id="ref-16">[16]</span> NVIDIA. [NVIDIA Blackwell Datasheet，第 8 页](https://dam-cdn.nvd.orangelogic.com/AssetLink/01dyp27s6aj4e0483cs5goo15354m438.pdf#page=8 "Individual Blackwell GPU Specifications 的 HGX B200 列，180 GB HBM3e、7.7 TB/s")。按表下注释将单颗 B200 的 FP4 和 BF16 稀疏峰值各除以二，稠密峰值为 9 和 2.25 PFLOP/s。[NVIDIA Vera Rubin NVL72 规格](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/#specs "NVIDIA Rubin GPU 单颗列，NVFP4 Training 与 FP16/BF16 是稠密峰值，分别为 35 和 4 PFLOP/s，288 GB HBM4、19.2 TB/s")。补充资料见 [B200 的 STAC-AI 测试配置](https://developer.nvidia.com/blog/nvidia-blackwell-sets-stac-ai-record-for-llm-inference-in-finance/#hardware_and_software_stack "该配置以约 8 TB/s 表述 B200 的 HBM3e 带宽")。NVIDIA、Oracle 于 2026 年 10 月 27 日[宣布 Vera Rubin NVL72 在 OCI 正式可用](https://investor.nvidia.com/news/press-release-details/2026/NVIDIA-and-Oracle-Expand-NVIDIA-Vera-Rubin-to-Multi-Gigawatt-Scale-and-Bring-NVIDIA-Vera-CPU-to-Oracle-Cloud-Infrastructure/default.aspx)。
- <span id="ref-17">[17]</span> NVIDIA. [Inside NVIDIA Rubin GPU Architecture](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/ "多步推理与数据搬运，图 3 TMA 描述符复用，图 4 增加单条指令的 K，表 1 指数吞吐，图 7 NVLink counted writes，内存部分介绍 HBM4")。[CUTLASS Rubin Feature Support](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/rubin_support.html#support-matrix "支持矩阵列出 FP8 搭配 FP4 或 FP6 的 K=64 分块缩放矩阵乘，以及低精度指数指令")。
- <span id="ref-18">[18]</span> NVIDIA. [Data-Driven Synchronization using CUTLASS Operator API](https://docs.nvidia.com/cutlass/latest/media/docs/operators/tutorials/011_data_driven_sync.html "Rubin 双 GEMM，同 stream 与多 stream 示范")。
- <span id="ref-21">[21]</span> Triton. [早期 Fused Attention 教程](https://github.com/triton-lang/triton/blob/v2.0.0/python/tutorials/06-fused-attention.py#L28-L69 "按 Q 行分 program，逐轮归一化")。[现行 Fused Attention 教程](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html "FA2 算法的 Triton 实现，Q 行分 program，末次归一化")。
- <span id="ref-22">[22]</span> Triton. [Programming Model](https://triton-lang.org/main/programming-guide/chapter-1/introduction.html "program 内的块级数据流与编译器分工")。[Triton Config](https://triton-lang.org/main/python-api/generated/triton.Config.html "num_warps 默认值与 num_ctas")。[Autotune](https://triton-lang.org/main/python-api/generated/triton.autotune.html "试跑作者指定的配置")。[Triton range](https://triton-lang.org/main/python-api/generated/triton.language.range.html "自动 warp 分工")。Triton v3.9.0. [NVIDIA 后端](https://github.com/triton-lang/triton/blob/v3.9.0/third_party/nvidia/backend/compiler.py#L523-L526 "将 warp 总数写入启动元数据")。[NVIDIA 启动器](https://github.com/triton-lang/triton/blob/v3.9.0/third_party/nvidia/backend/driver.c#L998 "按 warp 总数设置每块线程数")。
- <span id="ref-23">[23]</span> Triton v3.9.0. [NVIDIA 编译后端](https://github.com/triton-lang/triton/blob/v3.9.0/third_party/nvidia/backend/compiler.py#L660-L670 "从中间表示到 PTX、cubin")。[PTX 汇编](https://github.com/triton-lang/triton/blob/v3.9.0/third_party/nvidia/backend/compiler.py#L576-L617 "调用 ptxas")。[JIT 运行时](https://github.com/triton-lang/triton/blob/v3.9.0/python/triton/runtime/jit.py#L733-L787 "签名与特化、缓存、grid 与 stream 启动")。
- <span id="ref-24">[24]</span> TileLang v0.1.16. [Language Basics](https://github.com/tile-ai/tilelang/blob/v0.1.16/docs/programming_guides/language_basics.md#L87-L115 "grid 与每块线程数")。[缓冲区与块拷贝](https://github.com/tile-ai/tilelang/blob/v0.1.16/docs/programming_guides/language_basics.md#L177-L212 "共享缓冲区与 fragment")。[自动生产者与消费者分工](https://github.com/tile-ai/tilelang/blob/v0.1.16/src/cuda/transform/producer_consumer_ws.cc#L1962 "生产者与消费者的 warp 数共同决定线程块大小")。
- <span id="ref-25">[25]</span> Wang et al. [TileLang: A Composable Tiled Programming Model for AI Systems](https://arxiv.org/html/2504.17577v2#S3 "§3，显式内存分配与块级数据流，§4，布局、线程绑定推断与流水线")。[图 8](https://arxiv.org/html/2504.17577v2#S4.F8 "块拷贝的线程绑定推断")。TileLang v0.1.16. [Parallel](https://github.com/tile-ai/tilelang/blob/v0.1.16/tilelang/language/loop.py#L13-L65 "并行迭代与可选布局标注")。[显式缓冲区布局](https://github.com/tile-ai/tilelang/blob/v0.1.16/docs/programming_guides/instructions.md#L218-L223)。[Software Pipeline Annotations](https://www.tilelang.com/programming_guides/software_pipeline.html "流水线调度与依赖")。
- <span id="ref-26">[26]</span> NVIDIA. [CuTe DSL Overview](https://docs.nvidia.com/cutlass/4.5.0/media/docs/pythonDSL/overview.html "C++ CuTe 与 Python CuTe DSL 的关系")。[CuTe DSL Introduction](https://docs.nvidia.com/cutlass/4.4.0/media/docs/pythonDSL/cute_dsl_general/dsl_introduction.html#kernel "使用 grid 和 block 启动")。
- <span id="ref-27">[27]</span> NVIDIA. [CuTe Layouts](https://docs.nvidia.com/cutlass/4.5.2/media/docs/cpp/cute/01_layout.html "逻辑坐标到索引的映射")。[CuTe Atom](https://docs.nvidia.com/cutlass/4.5.2/media/docs/cpp/cute/0t_mma_atom.html "MMA atom 的硬件约束、布局和线程切片")。[TiledMma](https://docs.nvidia.com/cutlass/4.8.1/media/docs/pythonDSL/cute_dsl_api/cute.html#cutlass.cute.make_tiled_mma "Python CuTe DSL 的 MMA atom 及铺排")。[TiledCopy](https://docs.nvidia.com/cutlass/4.8.1/media/docs/pythonDSL/cute_dsl_api/cute.html#cutlass.cute.make_tiled_copy_tv "用线程与值布局铺排 copy atom")。
- <span id="ref-28">[28]</span> Cris Cecka (2026). [CuTe Layout Representation and Algebra](https://arxiv.org/pdf/2603.02298v2#page=25 "v2 §3.3.4，p. 25，图 6，Ampere FP64 Tensor Core 要求的线程–值布局")。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- <span id="ref-32">[32]</span> Tri Dao (2023). [FlashAttention-2 发布说明](https://www.together.ai/blog/tri-dao-flash-attention "以 CUTLASS 3.x 和 C++ CuTe 重写")。[FA2 前向 TiledMMA 布局](https://github.com/Dao-AILab/flash-attention/blob/v2.2.0/csrc/flash_attn/src/kernel_traits.h#L76-L79 "在矩阵的 M 维排列 warp")。
- <span id="ref-33">[33]</span> Tri Dao (2024). [FlashAttention-3 实现说明](https://tridao.me/blog/2024/flash3/ "Hopper 指令、CUTLASS、组间与组内的流水线")。
- <span id="ref-34">[34]</span> Triton. [Gluon Tensor Layouts](https://triton-lang.org/main/getting-started/tutorials/gluon/layouts.html "布局转换的代价与 assert_trivial 检查")。
- <span id="ref-35">[35]</span> NVIDIA. [Simplify GPU Programming with NVIDIA CUDA Tile in Python](https://developer.nvidia.com/blog/simplify-gpu-programming-with-nvidia-cuda-tile-in-python/ "cuTile Python、CUDA Tile IR 与编译器分工")。
- <span id="ref-36">[36]</span> NVIDIA. [cuTile Python: Architecture-specific configuration](https://docs.nvidia.com/cuda/cutile-python/performance.html#architecture-specific-configuration "按目标 GPU 架构用 ByTarget 配置 num_ctas 等编译提示")。
- <span id="ref-37">[37]</span> Dao et al. (2022). [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/html/2205.14135#S3.SS1 "§3.1 Algorithm 1，§3.2 IO，§E.4 Apex FMHA 对照")。
- <span id="ref-38">[38]</span> Milakov & Gimelshein (2018). [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867 "逐元素更新行最大值与稳定的指数和")。
- <span id="ref-39">[39]</span> Tri Dao (2023). [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/html/2307.08691#S3.SS2 "§3.1 末次归一化，§3.2 CTA 分工及早期 Triton 实现来源，§3.3 Figure 3 warp 分工，§4 A100 性能")。
- <span id="ref-40">[40]</span> PyTorch (2026). [FlexAttention + FlashAttention-4: Fast and Flexible](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/ "CuTeDSL score/mask 扩展、分块稀疏粒度和反向寄存器压力")。
- <span id="ref-41">[41]</span> Modal (2026). [Making FlashAttention-4 faster for inference](https://modal.com/blog/flash-attention-4-faster "PR 1999 引入小页路径，PR 2104 分摊寻址，各页大小相对 PR 1999 的吞吐")。
- <span id="ref-42">[42]</span> Ouyang et al. (2025). [KernelBench: Can LLMs Write Efficient GPU Kernels?](https://arxiv.org/html/2502.10517v1 "§3.3 fast_p、§5.1 执行反馈")。NVIDIA. [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#warp-stall-reasons "§2.4.7，停顿采样、访存依赖与等待指令的对应关系")。
- <span id="ref-43">[43]</span> Dai et al. (2026). [CUDA Agent: Large-Scale Agentic RL for High-Performance CUDA Kernel Generation](https://arxiv.org/pdf/2602.24286 "§4.1 与表 1，H20、评测轮数、候选选择与整体结果")。
- <span id="ref-44">[44]</span> MLSys & FlashInfer (2026). [NVIDIA Track: FlashInfer AI Kernel Generation Contest](https://mlsys26.flashinfer.ai/#winners "两组分别排名，三赛道官方获奖名单")。
- <span id="ref-45">[45]</span> FlashInfer (2026). [Contest Evaluation](https://github.com/flashinfer-ai/flashinfer-bench-starter-kit/blob/main/EVALUATION.md#scoring "按算子设置的 FlashInfer 性能基线、两级算术平均与正确性记零规则")。[DSA indexer 性能基线](https://huggingface.co/datasets/flashinfer-ai/mlsys26-contest/blob/main/solutions/baseline/dsa/dsa_topk_indexer_fp8_h64_d128_topk2048_ps64/flashinfer_deepgemm_wrapper_2ba145.json "DeepGEMM 分页打分与 FlashInfer top-k 索引选择")。[Contest Starter Kit FAQ](https://github.com/flashinfer-ai/flashinfer-bench-starter-kit/blob/main/FAQ.md#submission--evaluation "Python/PyTorch 数值参考与优化后的 FlashInfer 性能基线")。
- <span id="ref-46">[46]</span> HAN Lab Kernel Mafia (2026). [Developing GPU Kernels with Agentic Loops](https://github.com/flashinfer-ai/mlsys26-contest/blob/main/writeups/HANLabKernelMafia_FullAgent.pdf "第 4 页图 2、第 5 页图 3 和算法 1 为工作流程，§4.2 表 1 为比赛提交版，§4.3 记录 DSA、GDN 和 MoE 的实现选择")。[五月版 DSA indexer 源码](https://github.com/mit-han-lab/mlsys2026-flashinfer-contest-solution/blob/mlsys26-may-2026/submissions/dsa-topk-indexer/solution/python/kernel.cu#L399-L432 "以页表宽乘页大小判断整批上界")。[比赛的 DSA indexer 工作负载](https://huggingface.co/datasets/flashinfer-ai/mlsys26-contest/blob/5e832ce88dd1013032b22a0e942979d7d2769cc3/workloads/dsa_paged/dsa_topk_indexer_fp8_h64_d128_topk2048_ps64.jsonl "共 128 项，69 项页表容量至多 2048 token")。
- <span id="ref-47">[47]</span> MIT HAN Lab (2026). [公开的优化流程与验证入口](https://github.com/mit-han-lab/mlsys2026-flashinfer-contest "流程文档、提示与验证示例")。[五项比赛提交快照](https://github.com/mit-han-lab/mlsys2026-flashinfer-contest-solution/tree/mlsys26-may-2026/submissions "五月版源码")。[五月版 GDN prefill 入口](https://github.com/mit-han-lab/mlsys2026-flashinfer-contest-solution/blob/mlsys26-may-2026/submissions/gdn-prefill/solution/python/main.py#L115-L135 "按整批 token 总数分流，长路融合 CUDA 门控并复用 CuTe DSL 主计算")。[五月版 CuTe DSL 主计算](https://github.com/mit-han-lab/mlsys2026-flashinfer-contest-solution/blob/mlsys26-may-2026/submissions/gdn-prefill/solution/python/gdn_blackwell/gdn.py#L61-L74 "GDN 默认启用 persistent 模式")。[赛后 KDA 0.5 结果](https://github.com/mit-han-lab/mlsys2026-flashinfer-contest-solution#results "主分支 README 的计时方法与汇总口径")。
- <span id="ref-50">[50]</span> Yin et al. (2026). [Warpline: Binary-Level Tracing and Unified Evidence for Agentic GPU Kernel Optimization](https://arxiv.org/html/2611.04331v2 "§4.3 表 2 与图 5a，十道 B200 Triton 题的六轮对照和各轮进度")。
- <span id="ref-51">[51]</span> Poddar et al. (2026). [KernelOPT: Dispatch-Aware Agentic Search for GPU Kernel Optimization](https://arxiv.org/html/2609.30059v3 "§6.4 与附录 E 表 7，L2-034 的单 kernel 和整题计时")。
- <span id="ref-52">[52]</span> NVIDIA. [Inside the NVIDIA Vera Rubin Platform](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/ "Rubin GPU 专节写明训练、后训练与推理，以及计算、内存和通信之间的吞吐")。Nebius. [MLPerf Training v6.1 提交](https://nebius.com/blog/posts/mlperf-training-v6-1-results "64 颗 Rubin GPU 上的 gpt-oss 20B 预训练与 Qwen3.5-397B GRPO 后训练基准，后者交替生成候选答案和更新模型")。
- <span id="ref-53">[53]</span> Panferov et al. (2026). [Quartet II: Accurate LLM Pre-Training in NVFP4 by Improved Unbiased Gradient Estimation](https://arxiv.org/html/2601.22813v2#S7 "§7，反向再量化、延后对齐量化范围及 B200 实测")。[块尺度校正源码](https://github.com/IST-DASLab/Quartet-II/blob/5f2a47e8f464b17ef4b1cac78db8d14edd1f3f7d/kernels/csrc/group_transform_and_eden.cu#L210-L265)。
- <span id="ref-54">[54]</span> DeepSeek (2026). [DeepSeek-V4 技术报告](https://arxiv.org/html/2606.19348v1#S3.SS1 "§3.1，专家并行的分波流水及开源 Mega MoE")。[DeepGEMM 每波专家数的选择逻辑](https://github.com/deepseek-ai/DeepGEMM/blob/7f2a703ed51ac1f7af07f5e1453b2d3267d37d50/csrc/jit_kernels/heuristics/mega_moe.hpp#L64-L92)。
- <span id="ref-55">[55]</span> FlashInfer (2026). [PrimTS 的 Rubin 稠密 attention 前向优化](https://github.com/flashinfer-ai/flashinfer/pull/6568 "2026 年 10 月合并，含 VR200 实测")。[成对求指数、FP32 行和与 E4M3 打包的源码](https://github.com/flashinfer-ai/flashinfer/blob/d9c9d4ce43b220057f182514f3eaebb34a3e9f24/flashinfer/attention/prims_ts/kernels/fmha_context/fmha_resources.py#L4475-L4526)。
