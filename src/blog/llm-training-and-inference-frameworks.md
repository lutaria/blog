---
title: LLM Training and Inference Frameworks
description: LLM 训推框架设计与取舍
pubDate: 2026-11-28
tags: [llm, training, inference, moe, quantization]
draft: false
---

## Training Parallelism

<div class="table-scroll" role="region" aria-label="并行记号" tabindex="0">

| 符号 | 含义 |
| --- | --- |
| $N$；$L$ | 全模型参数量；Transformer block 数 |
| $d_{\mathrm{model}}$；$d_{\mathrm{ff}}$ | 模型宽度；FFN 中间宽度 |
| $S$；$b$；$m$ | 序列 token 数；一个 microbatch 的序列数；一次更新内的 microbatch 数 |
| $n_D,n_T,n_P,n_C,n_E$ | DP、TP、PP、CP、EP 的并行度 |

</div>

显存口径：BF16 权重、梯度各 2 B，FP32 master 4 B，Adam 两矩各 4 B，共 16 B/参数；激活另算。不计 CPU/NVMe offload、临时 all-gather、通信桶、workspace 与碎片，表中为解析估算，不是运行时峰值。

### State Sharding

DP 把同一份状态复制到每个 rank。记每参数权重、梯度与优化器状态字节数为 $w,g,o$，单 rank 常驻模型状态为 $M_{\mathrm{state}}$：

$$
M_{\mathrm{state}}=(w+g+o)N .
$$

16 B 基线下，70B 的复制状态为 1120 GB，超过单卡 80 GB。

ZeRO 依次分片优化器状态、梯度、参数，单 rank 常驻量见下表<sup class="citation"><a href="#ref-1" aria-label="参考文献 1">[1]</a></sup>。

<div class="table-scroll" role="region" aria-label="ZeRO 分片状态" tabindex="0">

| 策略 | 分片对象 | 单 rank 常驻状态 | $N=70\times10^9,n_D=64$ |
| --- | --- | --- | ---: |
| 复制 DP | 无 | $16N$ | 1120 GB |
| ZeRO-1 | 优化器状态 | $(4+12/n_D)N$ | 293.1 GB |
| ZeRO-2 | 优化器状态、梯度 | $(2+14/n_D)N$ | 155.3 GB |
| ZeRO-3 | 优化器状态、梯度、参数 | $16N/n_D$ | 17.5 GB |

</div>

* **16 B 不是常数。** 梯度改 FP32 即为 $18N$；换优化器或改矩精度，$w,g,o$ 都要重设。
* **ZeRO-3 的 17.5 GB 只是常驻状态。** 每层前向之前 all-gather 该层参数，用完释放，反向再取一次；峰值还要加瞬时完整层与激活。
* **通信换显存。** ZeRO-3 通信量约为 DP 的 1.5 倍；先确认峰值放得下，再算这笔账。
* **FSDP2 是另一种粒度。** 以 module 为单位 all-gather，反向结束立即 reshard<sup class="citation"><a href="#ref-2" aria-label="参考文献 2">[2]</a></sup>；CPU offload 用 PCIe 换 HBM，只适合带宽不敏感场景。

![ZeRO States](assets/zero.svg)

### Tensor and Sequence Parallelism

一层本身放不下，或者单层计算太慢时，要切这一层。张量并行（TP）切层内矩阵。取 $x$ 为行向量，FFN 写成

$$
y=\sigma(xW_1)W_2 .
$$

$W_1$ 按列切，$W_2$ 按行切，每个 rank 只算一部分中间维度，最后把各块结果相加<sup class="citation"><a href="#ref-3" aria-label="参考文献 3">[3]</a></sup>。

* **代价是 all-reduce。** 一个 FFN 前向、反向各一次；一个 block 各两次。
* **发送量与计算量之比约为 $n_T/d_{\mathrm{ff}}$。** 固定 $n_T$、忽略 collective 常数，每 rank 每次消息是 $S\times d_{\mathrm{model}}$ 激活，局部 GEMM 主项为 $O(Sd_{\mathrm{model}}d_{\mathrm{ff}}/n_T)$，两者相比还带 $n_T$。
* **所以 TP 通常留在单机 NVLink 域。** 跨节点 InfiniBand 只改变有效带宽与延迟；算法字节数与 FLOPs 不变，变的是通信时间占比。

SP 减少逐 token 算子在 TP 下的重复激活：LayerNorm、dropout 等本来每卡各算一份，结果重复。SP 沿 $S$ 切开，通信从 all-reduce 换成 reduce-scatter 加 all-gather，字节数不变，这部分激活按 $n_T$ 下降<sup class="citation"><a href="#ref-4" aria-label="参考文献 4">[4]</a></sup>。

![TP and SP](assets/tp-sp.svg)

<div class="table-scroll" role="region" aria-label="并行方式对照" tabindex="0">

| 方式 | 常驻模型状态 | 激活 | 主要代价 |
| --- | --- | --- | --- |
| TP | 被切矩阵约 $16N/n_T$；未切参数仍复制 | 只切层内部分激活，不能把完整激活一概除以 $n_T$ | 每个子层一次 all-reduce |
| TP+SP | 收益仍来自 TP | Norm/dropout 等序列激活按 $n_T$ 下降 | reduce-scatter 与 all-gather |
| PP | 层数均衡时约 $16N/n_P$；embedding/output 可能使首尾不均衡 | 第 $r$ 级约 $(L/n_P)\mu_r A_{\mathrm{layer}}$ | 气泡与在途激活 |
| CP | 不分权重与优化器状态 | 序列局部的线性激活约除以 $n_C$；KV 交换与 workspace 另计 | 跨片取 KV |
| EP | 只切 routed 专家：约 $16(N_{\mathrm{rep}}+N_{\mathrm{routed}}/n_E)$ | 路由、容量、负载斜度与缓冲决定 | all-to-all 与负载不均衡 |

</div>

表中的 $\mu_r$ 是第 $r$ 个 stage 同时驻留的 microbatch 激活份数，由调度决定；$A_{\mathrm{layer}}$ 是一层的激活。$N_{\mathrm{rep}}$ 是在该 EP 组内每个 rank 复制的参数量，含 attention、Norm、embedding/output 与共享专家；$N_{\mathrm{routed}}$ 只计被 EP 切分的 routed 专家，两者不重叠。

对标准 Transformer，记 $H$ 为注意力头数，按一层、一个本地 microbatch、16-bit 网络与激活、dropout mask 1 B、dense MHA、GeLU、$d_{\mathrm{ff}}=4d_{\mathrm{model}}$ 计算，忽略小缓冲，保存激活的字节数为<sup class="citation"><a href="#ref-4" aria-label="参考文献 4">[4]</a></sup>：

<div class="table-scroll" role="region" aria-label="每层激活占用" tabindex="0">

| 方法 | 每层保存激活 $A_{\mathrm{layer}}$ |
| --- | --- |
| 无并行 | $C(34+5HS/d_{\mathrm{model}})$ |
| TP | $C(10+24/n_T+5HS/(d_{\mathrm{model}}n_T))$ |
| TP+SP | $C(34+5HS/d_{\mathrm{model}})/n_T$ |
| TP+选择性重计算 | $C(10+24/n_T)$ |
| TP+SP+选择性重计算 | $34C/n_T$ |

</div>

这里 $C=bSd_{\mathrm{model}}$ 是一个隐藏状态的元素数，表中已经是字节。它是解释模型，不是峰值预测：FlashAttention 不物化 $S^2$ 矩阵，GQA、MLA、SwiGLU、MoE 与融合 kernel 都会改常数。

### Pipeline Parallelism

PP 按层切：前一 stage 把激活发给下一个，反向再传梯度。填充与排空期有 stage 空闲，稳态时各 stage 处理不同 microbatch。$n_P$ 个 stage、$m$ 个 microbatch、每步均衡且不交错时，气泡占比约为<sup class="citation"><a href="#ref-5" aria-label="参考文献 5">[5]</a></sup>

$$
\frac{n_P-1}{m+n_P-1}.
$$

* **加大 $m$ 是最直接的解法。** $n_P=4$ 时，$m=4,16,64$ 对应 42.9%、15.8%、4.5%；$m=16$ 时，$n_P=2,4,8$ 对应 5.9%、15.8%、30.4%。
* **$m$ 不能无限加。** 它受全局 batch、梯度累积与收敛约束；气泡变小不等于训练更快。
* **在途激活取决于调度。** GPipe 先完成所有前向再反向，留住约 $m$ 份；1F1B 交替执行，首级通常驻留至多约 $n_P$ 份。这就是 $\mu_r$ 的来源<sup class="citation"><a href="#ref-5" aria-label="参考文献 5">[5]</a></sup>。
* **虚拟 stage 再拆层。** 同一张卡交替处理不同 stage，可进一步填气泡；Kimi K3 的 2.8T 预训练用了 PP 加 virtual stages<sup class="citation"><a href="#ref-6" aria-label="参考文献 6">[6]</a></sup>。

![Pipeline Bubbles](assets/pipeline.svg)

### Context Parallelism

CP 切序列：长序列的 token 分给多卡，attention 需要其他分片的 KV，只能由通信满足。Ring Attention 让每个 rank 保留本地 Q block，K/V block 沿环逐轮传递，本地 blockwise attention 与传输重叠<sup class="citation"><a href="#ref-7" aria-label="参考文献 7">[7]</a></sup>；DeepSpeed Ulysses 用 all-to-all 在序列分片与头分片间转换<sup class="citation"><a href="#ref-8" aria-label="参考文献 8">[8]</a></sup>。

* **没有通用的 $1/n_C$ 峰值。** 单轮消息长度 $S/n_C$ 不等于总通信量按 $n_C$ 等分；注意力实现、头数、KV 布局都会改总量。
* **长上下文先撞注意力。** 全量 attention 对 $S$ 有 $O(S^2)$ 计算，朴素实现还要写出 $O(S^2)$ 分数矩阵。FlashAttention 分块计算，在片上完成 softmax 归约，不向 HBM 写完整矩阵<sup class="citation"><a href="#ref-9" aria-label="参考文献 9">[9]</a></sup>。
* **滑窗减少计算。** 每个 query 只看最近 $w$ 个位置，计算降到 $O(Sw)$，KV 只留一个窗口<sup class="citation"><a href="#ref-9" aria-label="参考文献 9">[9]</a></sup>。
* **激活仍随 $S$ 线性增长。** 残差流与 MLP 中间量要留给反向。完整的激活重计算通常用约 30% 的额外算力换显存；选择性重计算的比例不同<sup class="citation"><a href="#ref-10" aria-label="参考文献 10">[10]</a></sup>。

![Context Parallelism](assets/context.svg)

DeepSeek-V4 的 CSA 是另一个例子：每 $G$ 个 token 的 KV 压成一个 entry，再用 DSA 选 top-$k$<sup class="citation"><a href="#ref-11" aria-label="参考文献 11">[11]</a></sup>。压缩组可能跨相邻分片，因此先补边界、再共享压缩 KV：后一 rank 收前一 rank 的尾部 KV，算出跨边界条目，组内 all-gather 并重排<sup class="citation"><a href="#ref-11" aria-label="参考文献 11">[11]</a></sup>。前一步是小额点对点，后一步通信按 $1/G$ 缩小；索引器与重排成了新的常数开销。

### Hybrid Parallelism

先看瓶颈，再按场景调整；下表是评估顺序，不是固定配方。EP 常复用 DP 的 rank，不能把五轴度数相乘当总卡数。

<div class="table-scroll" role="region" aria-label="训练约束与并行选择" tabindex="0">

| 训练约束 | 优先评估 | 收益与代价 |
| --- | --- | --- |
| 训练状态放不下 | DP + ZeRO/FSDP | 分片常驻；增加聚合与梯度通信 |
| 单层太大或太慢 | TP + SP，优先高速互联域 | 切层内状态与部分激活；每子层同步 |
| 层多、需跨节点扩展 | PP + 虚拟 stage | 分层分摊；付气泡与在途激活 |
| MoE 专家权重放不下 | EP + DP | 分 routed 专家；付 all-to-all 与负载不均 |
| 长序列激活放不下 | CP，必要时重计算 | 分序列激活；付远端 KV 通信或重算 |
| 更换卡或互联 | 重评估 TP/PP 边界 | 带宽、延迟与可重叠计算改变取舍 |

</div>

<div class="table-scroll" role="region" aria-label="训练场景与并行调整" tabindex="0">

| 训练场景 | 优先调整 | 选择依据 |
| --- | --- | --- |
| dense<br>预训练 | DP/状态分片起步，按需加 TP/PP | 放下状态后看算力利用率与同步开销 |
| MoE<br>预训练 | 增加 EP；attention/专家层可不同映射 | 专家容量、路由负载与通信重叠 |
| 长上下文<br>续训 | 加 CP、评估重计算 | 激活占用与跨片 KV 依赖 |
| 大规模 RL | 共置或分池 | 生成长度波动、权重同步与策略滞后 |

</div>

宽度也影响取舍：固定扩展比时，FFN 每 token 算量与参数量随 $d_{\mathrm{model}}^2$ 增长；比较并行方案时要固定并行度与模型规模。

<div class="table-scroll" role="region" aria-label="训练配置" tabindex="0">

| 模型与版本 | 阶段 | 规模与硬件 | TP / PP / CP | EP / DP 与状态 | 披露边界 |
| --- | --- | --- | --- | --- | --- |
| Llama 3 405B<sup class="citation"><a href="#ref-12" aria-label="参考文献 12">[12]</a></sup> | 8K 预训练 | 16,384 GPU | 8 / 16 / 1 | 不适用 / DP128，FSDP | 历史完整对照 |
| Llama 3 405B<sup class="citation"><a href="#ref-12" aria-label="参考文献 12">[12]</a></sup> | 128K 长上下文 | 16,384 GPU | 8 / 16 / 16 | 不适用 / DP8，FSDP | 不能与 8K 行拼接 |
| DeepSeek-V3<sup class="citation"><a href="#ref-13" aria-label="参考文献 13">[13]</a></sup> | 主预训练 | 2048 H800，FP8 | 1 / 16 / 未披露 | EP64 / DP 未披露，ZeRO-1 | 历史对照；部署配置另计 |
| DeepSeek-V4.1-Flash-1017<sup class="citation"><a href="#ref-14" aria-label="参考文献 14">[14]</a></sup> | V4.1 报告 v1 | 未披露 | 机制确认，度数未披露 | 机制确认，度数未披露 | 不套用 V3 的 EP64/PP16 |
| Kimi-K3.1-Pro<sup class="citation"><a href="#ref-15" aria-label="参考文献 15">[15]</a></sup> | 模型卡；K3 v2 报告 | 未披露 | PP+VP、CP 机制确认，度数未披露 | EP、ZeRO-1、pipeline ZeRO-2 机制确认 | K3 报告不等于 Pro 的确定配置 |
| Qwen3.8-2.4T-A95B<sup class="citation"><a href="#ref-16" aria-label="参考文献 16">[16]</a></sup> | 模型卡 | 未披露 | 未披露 | 未披露 | 原厂五项均未披露 |
| GLM-5.3<sup class="citation"><a href="#ref-17" aria-label="参考文献 17">[17]</a></sup> | 基于 5.2 base 的后训练 | 未披露 | 未披露 | 未披露 | 不把 NeMo GRPO 写成原厂预训练 |
| Nemotron 3.5 Super<sup class="citation"><a href="#ref-18" aria-label="参考文献 18">[18]</a></sup> | 1M 上下文 CPT | GB300，35B tokens | 8 / 未披露 / 16 | EP64 / DP 未披露 | 同一 recipe 的 9B-token 恢复另计 |
| Nemotron 3.5 Lightning<sup class="citation"><a href="#ref-18" aria-label="参考文献 18">[18]</a></sup> | 1M 上下文 CPT | GB200，21B tokens | 8 / 2 / 8 | EP8 / DP 未披露 | 不能外推到所有阶段 |
| Qwen3.8-Flash-Next<sup class="citation"><a href="#ref-19" aria-label="参考文献 19">[19]</a></sup> | NeMo AutoModel r0.7.0 SFT | 64 H100，100 steps | 1 / 1 / 1 | EP64，FSDP2 / DP 不从 EP 乘出 | 第三方框架 recipe |
| GLM-5.2<sup class="citation"><a href="#ref-20" aria-label="参考文献 20">[20]</a></sup> | NeMo RL GRPO，6144 token | 64×8 H100 | 2 / 8 / 8 | EP64 / DP 未列出，SP=true | 第三方 recipe，非 Z.ai 预训练 |

</div>

缺失的字段写“未披露”，不要填成 1；某一轴不参与时写 1，稠密模型的 EP 写“不适用”。Gemma 4 的原生 mesh 是 Data、Seq、Replica 三维，如 31B 的 16×16×40<sup class="citation"><a href="#ref-21" aria-label="参考文献 21">[21]</a></sup>，不能按字面改成 Megatron 的 DP/CP/TP。Llama 4 Maverick<sup class="citation"><a href="#ref-22" aria-label="参考文献 22">[22]</a></sup>、ERNIE-5.5-Flash<sup class="citation"><a href="#ref-23" aria-label="参考文献 23">[23]</a></sup>、Mistral Large 4<sup class="citation"><a href="#ref-24" aria-label="参考文献 24">[24]</a></sup> 只给了模型卡或总卡数，没有完整五轴，表中不补。

### Insight

<div class="table-scroll" role="region" aria-label="Training insight" tabindex="0">

| 工作 | 方向 | 方法 | 启示 |
| --- | --- | --- | --- |
| LIBRA<sup class="citation"><a href="#ref-25" aria-label="参考文献 25">[25]</a></sup> | <span style="white-space:nowrap">训练布局</span> | 以到达目标 loss 的时间为目标，联合选 global batch 与布局，计入重配置成本 | 最高 tokens/s 不一定最短训练时间；原文最多 256 GPU，非万卡验证。 |
| Dynamic Context Parallelism<sup class="citation"><a href="#ref-26" aria-label="参考文献 26">[26]</a></sup> | <span style="white-space:nowrap">变长序列</span> | 按 packed microbatch 实际长度选 CP 组，而非固定度 | 固定 CP 会让短样本 rank 空转；比较需固定 GPU 数与每步 token 数。 |
| Generalized Tensor Parallelism<sup class="citation"><a href="#ref-27" aria-label="参考文献 27">[27]</a></sup> | <span style="white-space:nowrap">参数重建</span> | 把 all-gather 从整块边界细化到消费它的 GEMM | 按消费者调度减少无关等待；预取提前量与 collective 合并粒度决定峰值与启动开销。 |

</div>

## Distributed MoE Execution

MoE 每 token 只执行少数 FFN 专家；EP 把专家分到不同 rank，度数是 rank 数。

### Routing and Load Balance

router 对每个 token 的候选专家打分，再选 top-$k$<sup class="citation"><a href="#ref-28" aria-label="参考文献 28">[28]</a></sup>。每 token 选 $k$ 个，不代表专家接得一样多；热门专家挤在同一 rank，其他 rank 要等它。

**符号。** 专家 $i$ 收到 $n_i$ 个 token–expert 对；rank $r$ 的专家集为 $\mathcal E_r$，负载 $T_r=\sum_{i\in\mathcal E_r}n_i$。专家数 $E$、EP 度 $n_E$；$U$ 个 token 产生 $Uk$ 个任务，均匀时 $n_i\approx Uk/E$。

**前提。** 只有单任务代价相近、硬件可比、专家计算是瓶颈时，最忙 rank 的 $T_r$ 才可作耗时代理，而不是 $\sum_i n_i$，也不是端到端定律。

**EP。** 集合与任务量固定时，$n_E$ 越大，每 rank 专家越少，波动越难摊薄。

**辅助损失（训练）。** 任务损失外加均衡项：本批各专家的 token 占比与 router 概率质量越偏，惩罚越大<sup class="citation"><a href="#ref-29" aria-label="参考文献 29">[29]</a></sup>。梯度回传更新 router 参数，后续批次更愿选冷门专家。不是当前批硬配额；系数小了不起作用，大了伤质量。

**动态 bias（训练）。** router 给每个专家一个可调 bias；按已完成批次负载，过热降、偏冷升<sup class="citation"><a href="#ref-30" aria-label="参考文献 30">[30]</a></sup>。router 后续打分因此改变，可能改选专家；不回改已执行路由，统计可能滞后。

教学例：A/B/C/D 原分数 0.90/0.60/0.59/0.10，原 top-2 为 A/B。按负载给 B 减 0.05、C 加 0.05，选择分数变 0.90/0.55/0.64/0.10，改选 A/C<sup class="citation"><a href="#ref-13" aria-label="参考文献 13">[13]</a></sup>。bias 只决定选谁；混合权重仍用原分数 0.90、0.59 归一化，不用 0.64。教学构造，非通用；与后图 8 专家、24 对例无关，不保证均衡或免费提质。

**放置与副本（训练/推理）。** 它们不改 router 选择，只改专家所在 rank 或副本分担；每对执行一次。成本见下节，目标是在质量与设备预算内压低最大负载。

grouped GEMM 与通信重叠提高既定效率，不改变 $T_r$，不算负载均衡。

### Token Dispatch and Expert Computation

一层 MoE 分三段：dispatch 按目标专家把 token 排序打包、发往对应 rank；grouped GEMM 让每个专家对分到的 token 做矩阵乘；combine 把结果按原顺序发回并加权求和。

记 $U$ 为整个 EP 组当前层当前 microbatch 的原始 token 数，$k$ 为每 token 的 routed top-$k$，$d_e$ 为 dispatch 特征宽度，$f_e$ 为单专家中间宽度，$q_D,q_C$ 为 dispatch 与 combine 每元素字节数。普通 MoE 取 $d_e=d_{\mathrm{model}}$，LatentMoE 不能直接代入模型宽度。下表假设每对执行一次、无丢 token 与 padding、专家内 TP=1，不计共享专家、router 与非 GEMM 算子<sup class="citation"><a href="#ref-31" aria-label="参考文献 31">[31]</a></sup>。

<div class="table-scroll" role="region" aria-label="MoE 通信量" tabindex="0">

| 项目 | 整个 EP 组的工作量 | 口径与条件 |
| --- | --- | --- |
| dispatch | $q_DUkd_e$ bytes | 单向；逐对复制的逻辑基线，未扣本地路由与目标组去重 |
| combine | $q_CUkd_e$ bytes | 单向返回并加权归并 |
| 一次前向的往返 | $(q_D+q_C)Ukd_e$ bytes | 同精度时为 $2qUkd_e$，是两个阶段，不是两次完整往返 |
| 前向加反向 | 约 $4qUkd_e$ bytes | 同精度且反向布局相同；不含副本梯度同步、重计算重发与 DP 通信 |
| 双矩阵 GeLU 专家前向 | $4Ukd_e f_e$ FLOPs | $d_e\to f_e\to d_e$，每乘加计 2 FLOPs |
| 三矩阵 GLU 专家前向 | $6Ukd_e f_e$ FLOPs | gate、up、down 三个 GEMM |
| 专家训练 F+B | 约为前向 GEMM 的 3 倍 | 要算输入与权重梯度，不是 wall time 的精确 3 倍 |

</div>

取 $U=4096$、$k=8$、$d_e=7168$、$f_e=2048$、BF16 双向、EP8 且均衡分工：逻辑 dispatch 448 MiB，combine 448 MiB，GLU 前向 2.886 TFLOPs。若逐对发送并扣掉本 rank 的 $1/8$，平均每 rank 出站 dispatch 49 MiB，前向往返共 98 MiB，专家前向 0.361 TFLOPs。节点分布未指定，所以这 98 MiB 不能全叫跨机流量。

* **实际网络字节按拓扑重算。** 远端 rank 对占比 $\rho_{\rm rank}$ 时，前向出站总量是 $\rho_{\rm rank}(q_D+q_C)Ukd_e$。若 token 均匀随机路由并逐对发送，每 rank 有 $1/n_E$ 的专家，$\rho_{\rm rank}\approx1-1/n_E$；真实路由与去重会改变它，要实测。
* **去重发生在目标组，不减少专家计算。** top-8 都在同一远端节点时，跨机只传该 token 一份；节点内仍要分发，8 次专家计算都要做。
* **bytes 与 FLOPs 不能直接比大小。** 估时间用最忙 rank 或链路：$t_{\rm comm}\approx\alpha+V_{\max}/B_{\rm eff}$，$t_{\rm GEMM}\approx F_{\max}/P_{\rm eff}$；不重叠时接近三段之和，充分重叠才可能接近主项最大值。

图用 157 token、top-2 的小例子画数据流，与上面的 4096 token 算例只各自内部守恒。

![MoE Dispatch](assets/moe-dispatch.svg)

### Expert Placement and Replication

路由不变时，可重新放置专家或复制热点。

![Expert Placement](assets/expert-placement.svg)

* **重新放置改变 rank 上的任务组合。** 同一批 8 个专家、24 个 token–expert 对，按插入顺序负载是 11、7、4、2；把 A 与 H、B 与 G、C 与 E、D 与 F 配对后变成 7、6、6、5，总量仍是 24。
* **副本把热点拆开。** 给 A 加副本 A′，6 个对按 3、3 分给两份，负载变成 8、7、4、5，最忙 rank 从 11 降到 8。副本只削一个热点，不承诺均衡；数字是示意<sup class="citation"><a href="#ref-32" aria-label="参考文献 32">[32]</a></sup>。
* **每个 token–expert 对只执行一次。** top-2 落在 A、C 的 token，复制后仍各做一次，不能乘副本数；24 个对守恒。
* **成本分开看。** 重新放置只搬权重，不增加常驻副本；副本多占一份专家权重。训练每步归并副本梯度；推理副本只读，仅在权重更新或迁移时对齐版本。

热点能否提前发现、能持续多久，决定选重新放置还是复制。MoonEP 在 Kimi K3 的 microbatch 内决策：路由在 dispatch 前已知，可按目标 GPU 在线规划冗余专家、预取权重，让每 rank 的计算形状保持静态；反向要归并副本梯度<sup class="citation"><a href="#ref-33" aria-label="参考文献 33">[33]</a></sup>。DeepInfer 在推理侧只能靠统计：prefill 用最近 $W=100$ 步负载、每 $R=1000$ 步重排，decode 的 $W$、$R$ 为 1000、10000；prefill 在 EP4、DP4 下 `moe_lb` 为 1.074，即最慢 rank 与均值之比<sup class="citation"><a href="#ref-34" aria-label="参考文献 34">[34]</a></sup>。

* **迁移/复制要能摊销。** 权重搬运成本须在热点持续期内收回。
* **工程实现看版本。** DeepEP 所引固定版本支持 BF16/FP8 dispatch、BF16 combine、冗余映射、权重预取与副本 FP32 梯度归并；EP 的 RDMA 路径占用 SM，不能称所有路径 zero-SM<sup class="citation"><a href="#ref-35" aria-label="参考文献 35">[35]</a></sup>。

### Insight

<div class="table-scroll" role="region" aria-label="MoE 路由与负载均衡 insight" tabindex="0">

| 工作 | 方向 | 方法 | 启示 |
| --- | --- | --- | --- |
| Quantile Balancing<sup class="citation"><a href="#ref-36" aria-label="参考文献 36">[36]</a></sup> | 训练均衡 | 用 score margin 分位数更新专家 bias，替代固定步长符号更新 | 当前 batch 统计更新下一步 bias，推理冻结；不能画成同 batch 看完负载再改路由。 |
| PlaceMoE<sup class="citation"><a href="#ref-31" aria-label="参考文献 31">[31]</a></sup> | 训练布局/副本 | 联合物理 layout、source-aware token-to-copy mapping、层次去重与副本梯度同步 | 通信可去重，专家计算不可；实验 32 GPU/64 NPU，不能把 MoE 层 A2A 提升当整训练提速。 |
| OverlapAdvisor<sup class="citation"><a href="#ref-37" aria-label="参考文献 37">[37]</a></sup> | 推理重叠 | 启动时按硬件、EP 度与每 rank token 数选重叠后端 | 同一后端在不同 GPU 与 MoE 配置上排序会变；比较同一延迟目标下的 goodput。 |

</div>

## KV Cache and Request Scheduling

长上下文、多并发时，KV 容量约束请求接纳；吞吐还取决于复用与拼批。

### Paged KV Cache and Continuous Batching

KV 随 token 线性增长。以 GQA 为例，每层每 token 缓存 $2H_{kv}d_h$ 个元素，总字节数为

$$
c_{kv}=2LH_{kv}d_h q_{kv},
$$

其中 $H_{kv}$ 是 KV 头数，$d_h$ 是每个头的维度，$q_{kv}$ 是每个元素的字节数。DeepSeek-V3 用 MLA，不套上式：61 层，每层 512 维潜在表示加 64 维 RoPE key，BF16 下每 token 为 $61(512+64)\times2=70{,}272$ B，约 70 KB，未计管理开销<sup class="citation"><a href="#ref-13" aria-label="参考文献 13">[13]</a></sup>。10 万 token 就是 7.0272 GB。

PagedAttention 将 KV 分块，请求用 block table 映射逻辑位置到物理块，按需分配、结束回收；浪费从最大长度预留降到最多一块<sup class="citation"><a href="#ref-38" aria-label="参考文献 38">[38]</a></sup>。

![Paged KV](assets/paged-kv.svg)

图中 A 释放两块，B 多要一块，C 新加入。

Continuous batching 每轮 decode 移出结束请求、接纳新请求，受两项预算约束。

* **KV 块数。** 满一块再申请下一块；剩余块数限制并发。
* **本轮 token 预算。** 每步最多处理多少 token（chunked prefill 含 prefill token），决定单步计算时间；输出长度未知时，接纳与抢占按当轮预算和实现决定，而不是“够不够它跑完”。

先只看 KV 容量，并发的近似上限为：

$$
N_{\mathrm{conc}}\approx\frac{M_{\mathrm{HBM}}-M_{\mathrm{weights}}-M_{\mathrm{act}}}{\bar S\,c_{kv}},
$$

$M_{\mathrm{HBM}}$ 是显存，$M_{\mathrm{weights}}$、$M_{\mathrm{act}}$ 是权重与激活，$\bar S$ 是平均上下文长度。KV 受限时容量决定并发与吞吐；实际接纳另受 token 预算与调度，调大预算提高单步利用率，却拉长首 token 与逐 token 延迟<sup class="citation"><a href="#ref-39" aria-label="参考文献 39">[39]</a></sup>。

### Speculative Decoding and DSpark

**先起草，再验证。** 草稿提议 `[a,b,c,d]`，目标模型并行验证<sup class="citation"><a href="#ref-40" aria-label="参考文献 40">[40]</a></sup>。`c` 首拒时只接受连续通过的 `[a,b]`，按拒绝采样纠正 `c`、丢弃 `d`：`d` 以含 `c` 的草稿前缀起草，当时不知 `c` 能否通过验证，纠正 `c` 后旧后缀不再成立<sup class="citation"><a href="#ref-40" aria-label="参考文献 40">[40]</a></sup>。

**DSpark 改善草稿。** 并行草稿缺块内依赖，后缀易拒；DeepInfer 的 DSpark 以较重主干一次算出各位置基础 logits，轻量顺序头按已采样前缀修正 logits 并逐位采样<sup class="citation"><a href="#ref-40" aria-label="参考文献 40">[40]</a></sup>。

**按请求分长度。** 条件接受概率累乘为前缀通过概率，调度据此与引擎成本选总预算。异步 ZOS 由 CPU 用较早置信度估总预算，GPU 按待验证草稿的较新置信度分长度；变的是验证多少，不按后缀任意回改前位决策<sup class="citation"><a href="#ref-41" aria-label="参考文献 41">[41]</a></sup>。置信度是接受概率，非事实正确率。

<div class="table-scroll" role="region" aria-label="推测解码长度选择" tabindex="0">

| 请求 | 条件接受概率 | 前缀通过概率 |
| --- | --- | --- |
| A | 0.9、0.8 | 0.9、0.72 |
| B | 0.8 | 0.8 |

</div>

A2 的 $0.72=0.9\times0.8$。额外仅两位、成本相同、基础位置另计，选 A1、B1；A2 不能越过 A1。

* **要扣成本。** 低概率后缀占容量，整块草稿成本不退；还需校准、变长执行，无成本曲线时回退验证完整草稿<sup class="citation"><a href="#ref-41" aria-label="参考文献 41">[41]</a></sup>。
* **负载定收益。** 官方 Open-PerfectBlend、EP64/DP64 估算，相对固定 5 草稿，60 seq/rank 为 +5.4%，16 seq/rank 为 −1.5%<sup class="citation"><a href="#ref-34" aria-label="参考文献 34">[34]</a></sup>；公开版是限定模型/硬件的 offline 核心<sup class="citation"><a href="#ref-41" aria-label="参考文献 41">[41]</a></sup>。

推测解码分配的是未来 token 的预算；下一节复用历史 KV、选 worker，都不是 MoE 专家均衡。

### Prefix Reuse and Request Routing

SGLang 面向多次调用组成的语言模型程序；agent、多轮聊天、few-shot 和 RAG 都有前缀复用机会，不只适用于 agent<sup class="citation"><a href="#ref-42" aria-label="参考文献 42">[42]</a></sup>。例如下一轮对话继续携带系统提示与历史，工具结果又追加在末尾。相同模型的相同 token 前缀不必重新 prefill，新后缀与 decode 仍要计算。

**单 worker：复用什么。** RadixAttention 用前缀树保存跨请求的 KV，匹配已有前缀、复用对应 KV，只计算分叉后的新部分<sup class="citation"><a href="#ref-42" aria-label="参考文献 42">[42]</a></sup>。它只解决本地重复计算；请求该送往哪台 worker 是下一段的事。

**多 worker：请求送哪。** 各 worker 缓存与排队负载不同，router 结合前缀命中与负载选落点<sup class="citation"><a href="#ref-43" aria-label="参考文献 43">[43]</a></sup>。只轮询可能错过缓存，只追最高命中又可能排满热门 worker；这里路由的是完整请求，不是 MoE 的 token。

一个教学算例：A 命中后计算 2 ms、需排队 10 ms；B 未命中计算 8 ms、排队 1 ms，其余成本相同。A 共 12 ms，B 共 9 ms，应选 B；A 不排队时则只需 2 ms。数字不是 SGLang 的实测或内部评分公式。原论文的 meta-tree 与当前固定提交 router 的策略路径不是同一版本实现，正文只讲共同取舍<sup class="citation"><a href="#ref-43" aria-label="参考文献 43">[43]</a></sup>。

HiCache 把 KV 分到显存、主机内存和外部存储<sup class="citation"><a href="#ref-44" aria-label="参考文献 44">[44]</a></sup>。对已选 worker，命中 $h$ 个 token，每 token 重算耗时 $t_p$、整段读回 $t_t$；仅当 $h t_p>t_t$ 才值得读回（简化估算）。层级读回与跨 worker 路由是两种决策，后者还要比较排队与传输。

### Disaggregated Serving

prefill 通常受算力限制，decode 的常见瓶颈是逐 token 读取带宽；长 prompt 的 prefill 会打断 decode，拆开就能各自配卡。

<div class="table-scroll" role="region" aria-label="分离式部署对照" tabindex="0">

| 分离方式 | 独立配卡的依据 | 跨池传什么、多久传一次 |
| --- | --- | --- |
| Prefill–Decode（P/D） | prefill 通常算力受限、decode 常见带宽受限，两阶段的最优并行度也不同 | 传 KV，每个请求一次；长 prompt 时单次可达数百 MB |
| Attention–FFN（AFD） | attention 的压力随上下文、并发和 KV 占用变化，MoE FFN 的压力随 token 数与路由变化 | 传激活与输出，每拆一个层往返一次，频率等于层数 |

</div>

P/D 的基线是共置加 chunked prefill：长 prompt 切块插入 decode，减干扰但每步变长；拆池改付一次 KV 传输<sup class="citation"><a href="#ref-45" aria-label="参考文献 45">[45]</a></sup>。AFD 的 KV 留在 attention 侧。

* **FFN 输出接回本层残差。** FFN 结果传回 attention worker，与本层保留状态组成层输出，再进入下一层，不重算当前层 attention。概念链为 $\mathrm{Attention}_l\to h_l\to\mathrm{FFN}_l\to x_{l+1}\to\mathrm{Attention}_{l+1}$；最后一层接 final norm/head，不是再多一层 attention。
* **跨池对象。** 出站传 FFN 输入激活与 layer/stage 元数据，返回同 shape 输出；KV 与调度状态留在 attention 侧。拆开的是执行资源，层的依赖顺序没变。
* **图的简化。** norm 与残差分开画，实现可以融合，不必各用独立 kernel。

vLLM 的 AFD 插件在 DeepSeek-V3.2 上做过饱和 decode 实验：Ascend 910C、W8A8、强制均衡路由，并用物理配置模拟更大规模。同为 64 rank，48 attention + 16 FFN 的吞吐低于纯 EP64<sup class="citation"><a href="#ref-46" aria-label="参考文献 46">[46]</a></sup>；作者强调配比，拆池不保证提速。

![Serving Split](assets/serving-split.svg)

### Insight

<div class="table-scroll" role="region" aria-label="Serving insight" tabindex="0">

| 工作 | 方向 | 方法 | 启示 |
| --- | --- | --- | --- |
| PARK<sup class="citation"><a href="#ref-47" aria-label="参考文献 47">[47]</a></sup> | 缓存 · 工具调用期间的空闲 KV | 按复用概率与可省重算量决定逐出优先级，而非 LRU | SWE 单副本 8 GPU 消融中，前缀 token 丢失率 13.26%→2.17%。 |
| Evolving Infra<sup class="citation"><a href="#ref-48" aria-label="参考文献 48">[48]</a></sup> | 按负载配池 | 按在线 prefill/decode 工作量调整 P:D 比例 | 九节点对称引擎上，Putnam 与 OSWorld 最佳固定配比为 2P7D 与 8P1D。 |
| Shared KV Layout<sup class="citation"><a href="#ref-49" aria-label="参考文献 49">[49]</a></sup> | 共享布局 | 共享 K/V 在 serving layout 只存一份 | 16-bit 31B/A100 原型有边界；代数等价不等于逐 token bit-identical，减字节不等于延迟按比例下降。 |

</div>

## Sparsity, Pruning, and Quantization for Inference

前面几章处理“放在哪、传多远”，这一章处理“能不能少算、少读”：按位置或专家跳过计算，随输入跳过中间通道，永久删掉部分结构，把数存得更小。

激活稀疏与通道裁剪共用一个最小 FFN：宽度 $2\to4\to2$，$a=\sigma(xW_1)$，$y=aW_2$，$W_1$ 是 $2\times4$，$W_2$ 是 $4\times2$，$a$ 各分量对应 $W_2$ 的一行。Wanda 与量化另用独立算例。kernel 是实际执行乘加的 GPU 算子，需看它是否少读、少算。

### Sparse Execution

* **Attention sparsity：按位置少读 KV。** decode 时每个 query 只选 $k_{\mathrm{attn}}$ 个位置，FlashMLA 按索引读取分页 KV，读取量由 $O(S)$ 降为 $O(k_{\mathrm{attn}})$<sup class="citation"><a href="#ref-50" aria-label="参考文献 50">[50]</a></sup>；这只描述已选位置后的读取，索引选择与访问布局开销另计。
* **MoE sparsity：只算选中的专家。** 每 token 仅执行 top-$k$ 专家的 FFN；dispatch 把同专家的 token 聚合给 grouped GEMM，combine 加权合回。这里选的是专家，不是专家内部通道；通信与 rank 均衡仍有成本，见 MoE 章。

**FFN activation sparsity。**

**原始数据。** 取某一步算出的 $a=[2,0,0.02,-1]$，$W_2$ 四行依次为 $[1,0]$、$[0,3]$、$[4,1]$、$[2,-2]$。输出是四行权重各乘一个分量再相加：$y=2[1,0]+0[0,3]+0.02[4,1]-[2,-2]=[0.08,2.02]$。

**如何改变。** 阈值可以随 token 变，这里取 $\tau=0.1$，把 $|a_j|<\tau$ 的分量置零。第 2 通道本来就是零，去掉它对这次点积是精确的；第 3 通道原值 0.02，置零是近似，丢掉 $[0.08,0.02]$ 的贡献。得到 $\tilde a=[2,0,0,-1]$、$\tilde y=[0,2]$。

**实际执行。** 此时只需第 1、4 行：$2[1,0]-[2,-2]$。但这是“只需”，不是“已省”。dense kernel 仍按原 shape 读四行；支持跳读的实现要先确定通道，再只取第 1、4 行累加。掩码有开销，$W_1$ 和算出 $a$ 的乘加一步没少，不能说整个 FFN 省一半。

![Activation Sparsity](assets/activation-sparsity.svg)

**收益条件。** 三条同时成立：跳读粒度与权重布局对得上、索引成本能被摊薄、质量可接受。batch 会稀释它：若某实现为复用同一块权重，对整个 batch 共用一份通道集合，第二个 token 保留的可能是第 2、3 通道，一合并就一行也省不下。逐 token 的稀疏 kernel 另有做法，代价是不规则访存。TEAL 量过稀疏率随 batch 的衰减：Llama-2-7B 第 16 块 down projection 维持相近误差时，单序列可跳读约 60%，batch=4 只剩约 38%，该节没有报告延迟<sup class="citation"><a href="#ref-51" aria-label="参考文献 51">[51]</a></sup>。

### Pruning and Kernel Support

激活稀疏随 token 变化，权重一行没删；剪枝相反，离线决定删什么，之后每个输入都少这部分结构。

**为什么可以删一部分。** 权重小不等于影响小：连接经常很大的输入时，贡献仍可能很大。Wanda 用校准集估计每个输入特征的幅度，乘以对应权重幅值，优先置零分数较低的那些<sup class="citation"><a href="#ref-52" aria-label="参考文献 52">[52]</a></sup>；这是启发式，不是误差上界。

按本篇行向量记法 $Y=XW$，$X$ 是 $[\text{token 数},d_{\mathrm{in}}]$，$W$ 是 $[d_{\mathrm{in}},d_{\mathrm{out}}]$：

$$
s_{io}=|W_{io}|\,\lVert X_{:,i}\rVert_2 .
$$

范数沿校准 token 轴聚合，不是当前 token 的激活；固定输出列 $o$，在该列内比较输入行并按稀疏率删最低分项。

**一个可复算的小例。** 校准输入 $[6,0.6]$、$[8,0.8]$ 的两列 L2 范数是 $[10,1]$；单输出权重 $[0.2,1]$，分数为 $2$ 与 $1$。删 50% 时，只看幅值删 $0.2$，Wanda 删分数更低的 $1$。原校准输出 $[1.8,2.4]$：前者误差范数 $2$，后者 $1$。输入幅度会改变选择，但不保证整模型最优；单权重置零也不改 shape。

![Pruning Scores](assets/wanda-scores.svg)

**选出低分项，不代表 GPU 自动省时。** 还要看权重怎样存、kernel 怎样跑。

* **置零后仍跑原 shape 的 dense GEMM。** 矩阵尺寸与读取范围没变，dense kernel 不因遇到零就跳过乘加；选择规则改善质量，不自动提速。
* **压成受支持的稀疏格式。** 值之外还存位置元数据，由匹配 dtype/shape/layout 的 kernel 取激活。2:4 还要求沿归约轴每连续 4 个权重至少 2 个为零；合规只是 eligible，后端仍可能选稠密 tactic。
* **删掉完整通道后跑更小的 dense GEMM。** 仍用这个 FFN，删中间第 2、3 通道：$W_1$ 两列与 $W_2$ 两行一起删，两矩阵都缩成 $2\times2$，中间向量 4 维变 2 维，输出宽度仍是 2<sup class="citation"><a href="#ref-53" aria-label="参考文献 53">[53]</a></sup>。门控 FFN 还要同时删 gate/up 的列与 down 的行。这是结构改动，需另行质量验证。

![Pruning and Kernels](assets/pruning-kernels.svg)

权重 $(0,7,0,-2)$ 压成值 $(7,-2)$ 与位置 $(1,3)$，索引用来挑激活<sup class="citation"><a href="#ref-54" aria-label="参考文献 54">[54]</a></sup>。50% 为零不等于加速：TensorRT 构建器仍可能选稠密实现（示例 53 层合规、22 层走稀疏）<sup class="citation"><a href="#ref-55" aria-label="参考文献 55">[55]</a></sup>；压缩还留 metadata，PyTorch 某 2:4 实现占用 $9/16$，不是一半<sup class="citation"><a href="#ref-56" aria-label="参考文献 56">[56]</a></sup>。裁层省的是串行层计算，收益也要实测<sup class="citation"><a href="#ref-57" aria-label="参考文献 57">[57]</a></sup>。判据是格式是否真被 kernel 执行、质量与延迟是否达标；Wanda 掩码不能当作删通道的依据。

### Weight, Activation, and KV Quantization

这一节改一个数用多少位表示。

**一个数怎么被近似。** 取反量化步长 $s=0.1$：$0.73/0.1=7.3$，四舍五入成码 $q=7$，读回 $sq=0.7$，差的 0.03 就是量化误差。对称量化不带 zero-point，非对称另存一个，读回 $s(q-z)$。

**整数乘加怎样落到输出。** 设 $a=[1,2]$、$w=[-1,1.5]$，$s_A=0.5$、$s_W=0.25$、$z=0$，得 $q_A=[2,4]$、$q_W=[-4,6]$。整数乘加 $C=2(-4)+4(6)=16$，反量化 $y=s_As_WC=2$，恰等于原点积。$C$ 只是 INT32 中间和，不是最终的浮点 16；一般输入有舍入误差。这组数与前面 FFN 无关。

**四条路径。** 关键是把“存多少位”与“乘加精度”分开：$W$ 是权重存储位宽，$A$ 是该 GEMM 的激活精度，都不是硬件乘法指令的位宽。

* **W4A16，weight-only。** 权重离线量化为 INT4 并打包，激活保持高精度；读取后在同一 fused kernel 内按块解包成 FP16，与 FP16 激活相乘、FP32 累加，输出 FP16<sup class="citation"><a href="#ref-58" aria-label="参考文献 58">[58]</a></sup>。无完整 FP16 权重副本，省搬运字节；小 batch 的稠密 decode 常受权重读取带宽限制。
* **INT8 W8A8。** 权重部署前、激活运行时量化，各带 scale；乘法为 INT8×INT8，INT32 累加，epilogue 施加 $s_As_W$ 后输出 FP16，下一层未必是 INT8。SmoothQuant 用标定通道缩放压低激活 outlier，让两边都进 INT8，但缩放只在实数上等价，round 后误差仍在<sup class="citation"><a href="#ref-59" aria-label="参考文献 59">[59]</a></sup>。FP8 是浮点编码，不能套整数累加。
* **W4A8。** 权重按 4 bit 打包，另存整型组尺度、组零点与外层 FP16 尺度。激活运行时量化为 INT8，带 per-token scale，可与前一 norm 或激活算子融合，不是 GEMM 把 FP16 指针当 INT8。

  固定 OmniServe per-group 路径在寄存器内把 W4 重建为整型 W8，不先还原 FP16 权重：INT8×INT8 → INT32 累加 → FP32 乘权重与激活尺度 → FP16 写回<sup class="citation"><a href="#ref-60" aria-label="参考文献 60">[60]</a></sup>。

  省的是权重读取，并复用受支持的 8-bit GEMM；代价是解包重建、激活量化与两处尺度处理，还受 shape 约束，不能按位宽推速度倍数。
* **KV 量化。** 当步 Q 由当前计算产生，K/V 来自历史缓存；写入时编码成 INT4 码与 scale、zero-point，读时在 kernel 内还原，或由低精度 attention 消费。以固定的 QServe 路径为例：Q 与还原的 K 用半精度 FMA 局部点积再转 float 归约，QK 分数与 softmax 在 float 里算，概率转半精度，PV 用半精度输入、FP32 累加，最后写半精度<sup class="citation"><a href="#ref-60" aria-label="参考文献 60">[60]</a></sup>。“缓存 4 位”不等于“QK、PV 都用 4 位整数”，也没少读历史 token。FP8 cache 是另一支：FA3 后端把当步 Q 也量化，attention 在 FP8 域算<sup class="citation"><a href="#ref-61" aria-label="参考文献 61">[61]</a></sup>。

W4A8 是线性层 GEMM 路径，KV4 是缓存与 attention 路径，不是同一条流。同一系统可用 W4A8KV4，QK/PV 精度仍按 attention 后端确定。

<div class="table-scroll" role="region" aria-label="量化精度" tabindex="0">

| 路径 | 存储 | 乘法输入 | 累加/归约 | 输出 |
| --- | --- | --- | --- | --- |
| W4A16 | INT4 W + scale | FP16 | FP32 | FP16 |
| INT8 W8A8 | INT8 W，运行时量化 INT8 A | INT8 | INT32 | FP16，按需再量化 |
| W4A8 | 打包 W4 + 整型组尺度/零点 + FP16 外层尺度 | INT8×INT8 | INT32 | FP32 缩放后 FP16 |
| KV4 attention | INT4 K/V + scale、zero-point | FP16（Q、还原 K、P、V） | QK 局部 FP16 FMA→FP32 归约；softmax FP32；PV FP16 输入、FP32 累加 | FP16 |

</div>

![Quantized Compute](assets/quantized-compute.svg)

**收益分三层看。** 少读权重、低精度 GEMM 的算力、KV 容量是三种不同的收益来源，按负载决定先要哪个。KV 位宽下降主要换容量与读取量，反量化与精度损失是成本；QServe 的对照里，朴素 KV4 直接替换在 A100 上可能更慢，优化后的 QServe 路径不同<sup class="citation"><a href="#ref-60" aria-label="参考文献 60">[60]</a></sup>。70B 的 BF16 权重约 140 GB，两张 H100 SXM 读权重下界约 20.9 ms；W4 只把 payload 除以 4，不含 metadata 与未量化层。

### Insight

<div class="table-scroll" role="region" aria-label="Compression insight" tabindex="0">

| 工作 | 方向 | 方法 | 启示 |
| --- | --- | --- | --- |
| SpQt<sup class="citation"><a href="#ref-62" aria-label="参考文献 62">[62]</a></sup> | <span style="white-space:nowrap">量化跳读</span> | 改变量化权重分块方向，让同一输入通道的权重可整块跳读 | Llama-3-8B、WikiText-2、单序列 decode、50% 目标下，按行每 256 列分块只跳读 0.18% 层权重字节，换布局后 48.8%（比例，非提速）。 |
| AutoCompress<sup class="citation"><a href="#ref-63" aria-label="参考文献 63">[63]</a></sup> | <span style="white-space:nowrap">结构剪枝</span> | 用目标设备实测代价搜索每层专家数与 FFN 宽度 | RTX 5080 上匹配恢复训练与部署预算，八项基准平均比 Minitron++ 高 2.35 个百分点。 |
| TileQuant<sup class="citation"><a href="#ref-64" aria-label="参考文献 64">[64]</a></sup> | <span style="white-space:nowrap">分块精度</span> | 以二维 tile 为精度单元，离线留部分 16-bit、其余 8-bit，由匹配 kernel 执行 | 效率实验为 A100-40GB、Llama-3.2-3B、指定合成网格；不把最高 2.66× 外推到新卡或大 MoE。 |

</div>

## Post-Training Systems

后训练要协调训练端的数据等待与生成端的权重同步，负载不规则。

### SFT and Offline Preference Training

* **packing 省 padding。** 把多条变长样本拼进一个序列；仍要按样本边界屏蔽跨样本注意力。
* **默认值按版本核对。** TRL 的 SFTTrainer 默认关闭 packing<sup class="citation"><a href="#ref-65" aria-label="参考文献 65">[65]</a></sup>，不能写成所有框架的共同默认。
* **DPO：固定数据与参考策略。** 两条回答的策略与参考 log-prob 构成偏好目标；固定参考项可训练前预计算<sup class="citation"><a href="#ref-66" aria-label="参考文献 66">[66]</a></sup>，移除参考权重和重复前向。
* **策略仍需训练。** 参考模型本来不反向；当前策略仍对 chosen/rejected 算 log-prob 并更新，前向与激活保留。SmolLM2 Instruct 公开了 SFT+DPO 配方<sup class="citation"><a href="#ref-67" aria-label="参考文献 67">[67]</a></sup>。

### Trainer and Rollout Placement

在线 RL 是一个环：生成端产出轨迹，训练端消费样本，新权重再回到生成端。谁在等谁是主要问题。

* **生成端产出轨迹。** rollout engine 按指定策略版本生成 token，多轮任务还要与工具或环境交互。
* **编排端分配任务。** orchestrator 管请求、工具调用与完成状态，不做参数更新。
* **评分端补反馈。** 规则或验证器可以给奖励；只有任务用 reward model 时才需要它。
* **训练端消费样本。** 带奖励的样本进缓冲区，trainer 更新策略并把新权重送回生成端。

以 GLM-5 的 slime 为例<sup class="citation"><a href="#ref-68" aria-label="参考文献 68">[68]</a>, <a href="#ref-69" aria-label="参考文献 69">[69]</a></sup>：生成端 SGLang、训练端 Megatron，多任务 rollout 由 orchestrator 分派。

* **两侧的对应关系要保留。** TITO 让网关保留原始 token 序列，避免训练端重新分词；生成与训练不在同一版本时，off-policy 比值也不能默认是 1<sup class="citation"><a href="#ref-68" aria-label="参考文献 68">[68]</a></sup>。

布局有两种，verl V1 都实现了<sup class="citation"><a href="#ref-70" aria-label="参考文献 70">[70]</a></sup>：

* **共置：同池分时。** 同一批 GPU，切换要重分片或搬权重；没有跨池传输，但不免费。
* **分离：各占资源池。** 两端可重叠，也能按负载扩缩；代价是权重同步（每次约一个模型大小）、预算与调度。
* **布局不等于同步语义。** 两种布局都可同步或异步；频率是配置：verl 的 `parameter_sync_step`<sup class="citation"><a href="#ref-70" aria-label="参考文献 70">[70]</a></sup>，GLM-5 每 $K$ 次梯度更新推一次<sup class="citation"><a href="#ref-68" aria-label="参考文献 68">[68]</a></sup>。

轨迹长短差异大、又需等同批完成时，trainer 可能等待。长度接近时等待较少；仍需比较共置切换、权重同步与资源成本。

![Training Loop](assets/post-training-loop.svg)

图只画在线 RL 的 GRPO 例：任务、样本与参数走三条箭头，observation 不是动作，组就绪门与 partial rollout 属特定实现。

### Asynchronous Rollouts and Policy Lag

* **同步的等待在哪里。** 更新要等同批轨迹齐备时，先完成的样本得等最慢一条。
* **异步改变提交时机。** 就绪样本先入队，trainer 不必等整批，但样本可能来自旧策略。
* **partial rollout 跨版本。** 生成中断时保留已有 token，换权重后继续；若前段出自 v3、后段在 v4 续写、训练时已是 v5，则最早版本差 2、最新为 1。保留的采样 log-prob 不能重算冒充，旧权重下的前缀 KV 也不能沿用，要在新版本下重建再续写<sup class="citation"><a href="#ref-70" aria-label="参考文献 70">[70]</a></sup>。
* **版本差逐段记录。** 至少记最早与最近版本，达阈值时等在途组、丢弃过旧组或补采，按实现定。
* **参考不等于旧策略。** 固定 reference 的 log-prob 用于 DPO/KL 参考项，可预计算；behavior log-prob 必须来自真正采样的策略。
* **组完成也是屏障。** GRPO 要同一 prompt 的多条轨迹到齐才算组内 advantage，单条完成不等于一组可用。
* **先推进哪些组是调度问题。** VenusRL 用长度预测排序；异步系数 1.5 时吞吐比先来先服务最高提升 58%<sup class="citation"><a href="#ref-71" aria-label="参考文献 71">[71]</a></sup>。
* **评价不只看生成速度。** 同时看 trainer 等待、补采量、丢弃率与每小时可用完整组数。

### Insight

<div class="table-scroll" role="region" aria-label="Post-training insight" tabindex="0">

| 工作 | 方向 | 方法 | 启示 |
| --- | --- | --- | --- |
| 训推一致性<sup class="citation"><a href="#ref-72" aria-label="参考文献 72">[72]</a></sup> | 训推对齐 | 训练前向直接复用对齐后的推理算子 | 100 步数学 RL 中，基线训推 KL 从 0.002 升到 29.9，对齐组每步为 0；基线单一、未调优、未做 TIS/MIS 校正。 |
| VenusRL<sup class="citation"><a href="#ref-71" aria-label="参考文献 71">[71]</a></sup> | 异步 GRPO 组优先 | 按预测剩余长度，优先推进能让下一批就绪的组 | 固定 GPU 数、每组采样数与版本差上限时，同看 trainer 等待、补采量与丢弃率。 |
| ARC<sup class="citation"><a href="#ref-73" aria-label="参考文献 73">[73]</a></sup> | 采样组准入/完成 | 决定哪些组继续、何时补采与恢复，而不只排优先级 | 跨更新恢复仍要记录样本版本并屏蔽旧 prefix 的 loss；实验 8/16 H20、数学任务。 |

</div>

## Conclusion

* **参数分片省显存。** 每张卡只常驻部分参数；跨卡取参数时，通信与计算重叠得越多，训练等待越少。
* **权重量化为 KV 缓存腾出空间。** 同一张卡能容纳更多请求。解码提速与否，取决于少读权重省下的时间能否抵消解包开销。
* **请求调度看有效吞吐。** 连续批处理让新请求及时补位；比较调度方案时，用同一延迟目标下每秒完成的达标请求数。
* **异步采样减少训练端等待。** 训练端不必等整批轨迹，代价是样本可能来自旧策略，过旧的要重采。收益看每小时实际用于更新的样本组数。

## References

- <span id="ref-1">[1]</span> Rajbhandari et al. (2020). [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/html/1910.02054 "§5、Figure 1；16 B 基线；Table 1 为 7.5B/128B/1T，70B 为本文代入")
- <span id="ref-2">[2]</span> PyTorch. [FSDP2 教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html "module 粒度 all-gather、reshard 与 CPU offload")
- <span id="ref-3">[3]</span> Shoeybi et al. (2019). [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/html/1909.08053 "列/行切分 §3、Figure 3；子层 all-reduce 次数 Figure 4")
- <span id="ref-4">[4]</span> Korthikanti et al. (2022). [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/html/2205.05198 "每层激活 Table 2；16-bit、dropout mask 1 B、f=4d，bytes")
- <span id="ref-5">[5]</span> Narayanan et al. (2021). [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/html/2104.04473 "GPipe、1F1B §2.2.1、Figures 3–4；气泡与在途激活 §2.2.2")
- <span id="ref-6">[6]</span> Kimi Team (2026). [Kimi K3: Open Frontier Intelligence](https://arxiv.org/html/2607.24653v2 "2.8T 预训练用 PP+VP、EP、ZeRO-1、pipeline ZeRO-2、CP，§5.2")
- <span id="ref-7">[7]</span> Liu et al. (2023). [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889 "本地 Q、K/V 环传递与重叠 Figure 2；CP 实现")
- <span id="ref-8">[8]</span> DeepSpeed. [Ulysses 序列并行](https://www.deepspeed.ai/tutorials/ulysses-alst-sequence-parallelism/ "all-to-all 转换序列/头")
- <span id="ref-9">[9]</span> Dao et al. (2022). [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135 "IO 复杂度 §3")。滑窗参数见 [FlashAttention 仓库说明](https://github.com/Dao-AILab/flash-attention#23-local-ie-sliding-window-attention)。
- <span id="ref-10">[10]</span> NVIDIA. [Context Parallel Overview](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/context_parallel.html "序列分片、跨片依赖；完整重计算约 30%")
- <span id="ref-11">[11]</span> DeepSeek-AI (2026). [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/html/2606.19348v1 "CSA §2.3.1；CP 两阶段通信 §3.4.3：先传边界 KV 再 all-gather")
- <span id="ref-12">[12]</span> Grattafiori et al. (2024). [The Llama 3 Herd of Models](https://arxiv.org/html/2407.21783 "405B 的 8K/128K 配置 §3.3.2 Table 4")
- <span id="ref-13">[13]</span> DeepSeek-AI (2024). [DeepSeek-V3 Technical Report](https://arxiv.org/html/2412.19437 "MLA 512+64 维 §2.1.1；每 token KV §4.2；主预训练 §3.1–3.3；§2.1.2 Eq. 16：bias 参与 top-k 选择，混合权重仍用原分数")
- <span id="ref-14">[14]</span> DeepSeek-AI (2026). [DeepSeek-V4.1-Flash 报告 v1](https://arxiv.org/html/2609.19969v1 "§3.1 确认 PP/CP；未给五轴")。模型卡：[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)。
- <span id="ref-15">[15]</span> Moonshot AI. [Kimi-K3.1-Pro 模型卡](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)。机制见 [Kimi K3 报告 v2 §5.2](https://arxiv.org/html/2607.24653v2 "K3 机制≠Pro 确定配置")。
- <span id="ref-16">[16]</span> Qwen Team. [Qwen3.8-2.4T-A95B 模型卡](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B)。方法报告：[Qwen3.8 Flash-Next](https://arxiv.org/html/2608.30320v1)。未给五轴。
- <span id="ref-17">[17]</span> Z.ai. [GLM-5.3 模型卡](https://huggingface.co/zai-org/GLM-5.3 "基于 5.2 base 后训练；未给五轴")。机制另见 [GLM-5 报告 v1 §2.4](https://arxiv.org/html/2602.15763v1)。
- <span id="ref-18">[18]</span> NVIDIA (2026). [NVIDIA Nemotron 3.5 Super and Lightning Technical Report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf "1M CPT 的 TP/PP/CP/EP §2.4、p9；Lightning 21B、Super 35B")
- <span id="ref-19">[19]</span> NVIDIA NeMo. [Qwen3.8-Flash-Next HellaSwag SFT recipe，r0.7.0](https://github.com/NVIDIA-NeMo/Automodel/blob/r0.7.0/examples/llm_finetune/qwen/qwen3_8_flash_next_180b_hellaswag_ep64.yaml "64 H100、100 steps、TP1/PP1/CP1/EP64、FSDP2")
- <span id="ref-20">[20]</span> NVIDIA NeMo RL. [GLM-5.2 GRPO recipe，固定 revision 5e012b45](https://github.com/NVIDIA-NeMo/RL/blob/5e012b45e8206bc293c4882abe5c205e5c6e2d09/examples/configs/recipes/llm/grpo-glm5.2-64n8g-megatron-6K-colocated.yaml "6144-token GRPO；TP2/PP8/CP8/EP64、SP，DP 未列出")
- <span id="ref-21">[21]</span> Gemma Team (2026). [Gemma 4 Technical Report v1](https://arxiv.org/html/2607.02770v1 "JAX/Pathways/GSPMD；31B mesh 16×16×40、10,240 TPUv6e；不能改成 Megatron 五轴")
- <span id="ref-22">[22]</span> Meta. [Llama 4 Maverick 17B-128E 模型卡](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct "模型卡未给五轴度数")
- <span id="ref-23">[23]</span> Baidu. [ERNIE-5.5-Flash-Base 模型卡](https://huggingface.co/baidu/ERNIE-5.5-Flash-Base "模型卡与报告未给五轴；部署命令不计训练")
- <span id="ref-24">[24]</span> Mistral AI (2026). [Mistral Large 4 发布文](https://mistral.ai/news/mistral-large-4/ "从头训练，3800 Grace Blackwell GPU；只有总卡数")
- <span id="ref-25">[25]</span> LIBRA (2026). [论文 v1](https://arxiv.org/html/2611.32008v1 "以到达目标 loss 时间为目标，联合选 batch/布局；最多 256 GPU")
- <span id="ref-26">[26]</span> NVIDIA. [Megatron Bridge 的 Dynamic Context Parallelism](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/dynamic-context-parallel.html "按 packed 样本长度选 CP 组")
- <span id="ref-27">[27]</span> Fan et al. (2026). [Generalized Tensor Parallelism: Powering Trillion-Parameter LLM Training at 10+ EFLOP/s](https://arxiv.org/abs/2611.32057 "线性层参数预取粒度与聚合时机")
- <span id="ref-28">[28]</span> NVIDIA. [Megatron Core MoE](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html "路由均衡与专家负载统计")
- <span id="ref-29">[29]</span> Fedus et al. (2022). [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://jmlr.org/papers/volume23/21-0998/21-0998.pdf "§2.2、PDF p6、Eq. 4–6：辅助均衡损失把过载纳入训练目标；容量与溢出见 p5 Figure 3")
- <span id="ref-30">[30]</span> Wang et al. (2024). [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/html/2408.15664v1 "§3、Algorithm 1、Eq. 3：按历史批次负载更新下一批 bias，不回改已执行路由")
- <span id="ref-31">[31]</span> PlaceMoE (2026). [论文 v1](https://arxiv.org/html/2610.14798v1 "通信可去重、专家计算不可；实验 32 GPU/64 NPU")
- <span id="ref-32">[32]</span> DeepSeek-AI. [Expert Parallelism Load Balancer (EPLB)](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/README.md "每层 12 个逻辑专家、4 个冗余副本；上下两行为两层")
- <span id="ref-33">[33]</span> Kimi Team (2026). [Kimi K3 报告 v2 §5.2.1](https://arxiv.org/html/2607.24653v2#S5.SS2.SSS1 "冗余专家在线规划、静态形状、零拷贝通信；反向归并梯度")
- <span id="ref-34">[34]</span> DeepSeek-AI. [DeepInfer 部署设计问答](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md "prefill W=100/R=1000，decode W=1000/R=10000，EP4DP4 的 moe_lb=1.074")；推测解码对照表见[同文 Speculative decoding 节，固定提交 a679bb86](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/doc/inference_deployment_qa.md#speculative-decoding "Open-PerfectBlend、EP64/DP64 下动态长度验证对固定 5 草稿：60 seq/rank 13730→14466 tok/s/rank，16 seq/rank 4891→4816；按 benchmark 数据估算吞吐，非独立复现的 live 试验，表未逐行列芯片与上下文；该文亦说明 KV 管理与负载均衡组件未随公开版全部开源")
- <span id="ref-35">[35]</span> DeepSeek-AI. [DeepEP，固定 revision 091d5083](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md "BF16/FP8 dispatch、BF16 combine、冗余映射、权重预取、副本梯度归并；RDMA 占 SM")
- <span id="ref-36">[36]</span> Kimi Team (2026). [Kimi K3 报告 v2 §2.3.3](https://arxiv.org/html/2607.24653v2#S2.SS3.SSS3 "score margin 分位数更新 bias，下一步生效，推理冻结")
- <span id="ref-37">[37]</span> Ding et al. (2026). [OverlapAdvisor: Modeling and Adapting Computation-Communication Overlap for Distributed MoE Serving](https://arxiv.org/html/2611.11857v1 "按硬件、EP 度、每 rank token 选后端")
- <span id="ref-38">[38]</span> Kwon et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://vllm.ai/blog/2023-06-20-vllm "逻辑块、block table、物理块")
- <span id="ref-39">[39]</span> vLLM. [优化与调度配置](https://docs.vllm.ai/en/stable/configuration/optimization/ "KV 块数、token 预算与并发/延迟")
- <span id="ref-40">[40]</span> DeepSeek-AI & 北京大学 (2026). [DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/html/2607.05147v1 "§3.1 半自回归生成：较重并行主干加轻量顺序头，补齐块内依赖；Figure 1（PDF p5）草稿 EFGH 只送 EFG，目标接受 EF、拒 G；§3.2.1 置信度需后校准；§3.2.2 按前缀通过概率与硬件成本排程；接受规则保持目标分布，但分布等价不等于同 seed 逐 token 同文本")
- <span id="ref-41">[41]</span> DeepSeek-AI. DeepInfer 固定提交 [`a679bb86`](https://github.com/deepseek-ai/DeepInfer/tree/a679bb86ce36e883a98a97733492b686e5b9a08e)：[`csrc/engine/mtp_varlen.hpp`](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/csrc/engine/mtp_varlen.hpp "L153–158 无 decode 性能曲线时回退验证完整草稿；L160–168 后位置信度不影响前位是否被验证；总预算按 N−2 轮、每请求长度按 N−1 轮的置信度累乘估计；非 ZOS 在 CPU 分配，ZOS 在 GPU 修正；L229–265 以期望通过 token 数与估计耗时选 best_bsz，并分配 seqlens_q")、[`schedule_mtp_varlen.py`](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py "GPU 侧累乘待验证草稿的条件置信度后按全局排序分配，各请求只保留连续前缀")；accept_rates 是 confidence head 的累乘估计，不是实测历史接受率；论文排程假设本轮置信度可用，固定实现用相邻两轮；不按后缀任意回改前位的验证决策。[README](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/README.md "公开版支持 DeepSeek-V4.1-Flash、NVIDIA SM100、Ascend 950，仅 offline 核心；公开版提供 offline 推理核心")
- <span id="ref-42">[42]</span> Zheng et al. (2023). [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/html/2312.07104 "RadixAttention 前缀树复用 KV，§3、A.4")
- <span id="ref-43">[43]</span> SGLang. [Router，固定提交 4791be0](https://github.com/sgl-project/sglang/blob/4791be0149a4e1513eee19539bc74703a5e71ac2/sgl-router/README.md "前缀亲和、负载、回退")
- <span id="ref-44">[44]</span> SGLang. [HiCache](https://www.sglang.io/blog/hicache "显存、主机内存、外部存储的分层 KV")
- <span id="ref-45">[45]</span> Hao AI Lab. [DistServe 设计分析](https://haoailab.com/blogs/distserve/ "以共置加 chunked prefill 为基线分析 P/D")
- <span id="ref-46">[46]</span> vLLM (2026). [vLLM AFD 插件设计与实验](https://vllm.ai/blog/2026-07-23-vllm-afd-plugin "DeepSeek-V3.2、Ascend 910C、W8A8；48A+16F vs EP64")
- <span id="ref-47">[47]</span> Miao et al. (2026). [Routing and Cache Retention for Multi-Turn LLM Inference: Theory and Implementation](https://arxiv.org/html/2611.34584v1#S6.SS3 "逐出优先级 §6.3；SWE 8 GPU 前缀丢失 13.26%→2.17%")
- <span id="ref-48">[48]</span> Kang et al. (2026). [Evolving Infra: Agent-Adaptive LLM Serving at Scale](https://arxiv.org/html/2611.12304v2 "九节点引擎：Putnam 2P7D、OSWorld 8P1D")
- <span id="ref-49">[49]</span> Bainsla (2026). [compact K=V cache 论文 v1 §3–6、§8](https://arxiv.org/html/2611.23035v1 "独立作者对 Gemma 4 31B 的 serving 原型，非 Gemma 原厂实现；共享 K=V layout；16-bit 31B/A100 原型；≠逐 token bit-identical")
- <span id="ref-50">[50]</span> DeepSeek-AI. [FlashMLA 的稀疏 decode](https://github.com/deepseek-ai/FlashMLA#deepseek-sparse-attention-dsa-decoding "按选中位置索引读取分页 KV")
- <span id="ref-51">[51]</span> Liu et al. (2024). [Training-Free Activation Sparsity in Large Language Models](https://arxiv.org/html/2408.14690#S5.SS4.SSS4 "TEAL batch 对照 §5.4.4；未报告延迟")
- <span id="ref-52">[52]</span> Sun et al. (2024). [Wanda: A Simple and Effective Pruning Approach for Large Language Models](https://arxiv.org/html/2306.11695v3 "Figure 1（PDF p2）；§3、式 (1)(2)（PDF p3）：|W_ij|·‖X_:,i‖₂，范数在 N×L 个校准 token 上聚合，按输出分组比较；逐权重掩码不改 shape")
- <span id="ref-53">[53]</span> Ma et al. (2023). [LLM-Pruner: On the Structural Pruning of Large Language Models](https://arxiv.org/pdf/2305.11627v3 "Figure 2（p4）Group Type A：删中间通道需同时处理上下游参数")
- <span id="ref-54">[54]</span> NVIDIA. [Exploiting Ampere Structured Sparsity with cuSPARSELt](https://developer.nvidia.com/blog/exploiting-ampere-structured-sparsity-with-cusparselt/ "Figure 2：2:4 权重压成保留值与索引 metadata，再选激活；Figure 3 workflow")
- <span id="ref-55">[55]</span> NVIDIA. [TensorRT 结构化稀疏](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/data-formats-tensors.html#sparsity "按形状选稠密/稀疏实现")
- <span id="ref-56">[56]</span> PyTorch. [Sparse tensors 文档](https://docs.pytorch.org/docs/stable/sparse "某 FP16/BF16 2:4 实现占用 9/16；shape 约束非通用")
- <span id="ref-57">[57]</span> NVIDIA. [Model Optimizer 剪枝示例](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/pruning/README.md "裁层与裁通道")
- <span id="ref-58">[58]</span> NVIDIA. [TensorRT-LLM Numerical Precision](https://nvidia.github.io/TensorRT-LLM/reference/precision.html "支持 on-the-fly dequant、FP16/BF16 激活")；每项累加与输出精度的依据见 [QServe Figure 5(b)](https://arxiv.org/html/2405.04532v3 "图为 FP16 代表路径，非全部 W4A16 规定")。
- <span id="ref-59">[59]</span> Xiao et al. (2023). [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/html/2211.10438v7 "通道缩放 §2、Figures 3–5；实数等价，round 后仍有误差")
- <span id="ref-60">[60]</span> Lin et al. (2024). [QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving](https://arxiv.org/pdf/2405.04532v3 "Figure 5（p5）、Figure 11（p8）、§5.1：KV4 attention 走 FP16；§5.3、Table 1 的 A100 变慢对照朴素 KV4")。f16x2 局部累加、float 归约、PV 的 FP32 累加与非量化输出分支取自 [OmniServe attention 模板，固定提交 02b2925a](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/fused_attention/fused_attention_fine_grained/dense_attention/decoderMaskedMultiheadAttentionTemplate.hpp "所选 dense attention 分支事实")。W4A8 的打包存储、整型组尺度/零点与 FP16 外层尺度见同提交 [`w4a8_linear.py`](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/layers/quantized_linear/w4a8_linear.py "qweight 为打包 int8、s1_scales 为 FP16、per-group 的 s2_scales/s2_zeros 为 INT8")；寄存器内 W4→整型 W8 重建、`s32.s8.s8.s32` MMA 与 int→float 缩放后写 FP16 见 [`w4a8_per_group/gemm_cuda.cu`](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu "L135–145 MMA、L622–627 epilogue")；激活量化发生在 norm 层见 [`layernorm.py`](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/layers/layernorm.py "量化 buffer 接口")。
- <span id="ref-61">[61]</span> vLLM. [Quantized KV Cache](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/ "存储与读取；低精度 KV 因后端而异")
- <span id="ref-62">[62]</span> Wang, Shu & Lin (2025). [Practical Activation Sparsity for Quantized LLMs on Personal Devices](https://arxiv.org/html/2511.04477v2 "50% 目标下可跳读权重字节 Table 1；0.18%/48.8% 为比例，非提速")
- <span id="ref-63">[63]</span> Liang et al. (2026). [AutoCompress: Automated Hardware-Guided Model Compression](https://arxiv.org/html/2611.08290v1 "目标设备实测代价驱动搜索；RTX 5080 精度 §5.1")
- <span id="ref-64">[64]</span> TileQuant (2026). [论文 v1](https://arxiv.org/html/2611.07217v1 "按二维硬件 tile 分配精度；实验 A100-40GB、Llama-3.2-3B、指定合成网格")
- <span id="ref-65">[65]</span> Hugging Face. [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer "packing、序列隔离；默认关闭")
- <span id="ref-66">[66]</span> Hugging Face. [TRL DPOTrainer](https://huggingface.co/docs/trl/en/dpo_trainer "参考 log-prob 预计算、参考模型可选")
- <span id="ref-67">[67]</span> Hugging Face. [SmolLM 后训练配方](https://github.com/huggingface/smollm/blob/main/text/finetuning/README.md "TRL 完成 SFT/DPO 的公开配方")
- <span id="ref-68">[68]</span> GLM-5 Team (2026). [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/html/2602.15763v1 "slime、解耦 rollout §3.5–3.6；TITO、双侧重要性采样 §3.3、§4.1.2")
- <span id="ref-69">[69]</span> THUDM. [slime 架构](https://github.com/THUDM/slime "SGLang 生成与 Megatron 训练衔接")
- <span id="ref-70">[70]</span> verl. [V1 异步训练与执行模式](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html "共置/分离布局、partial rollout、版本差")
- <span id="ref-71">[71]</span> Zhang et al. (2026). [VenusRL: A Fully Disaggregated Agentic RL System with Priority Scheduling and Scalable Interaction](https://arxiv.org/html/2610.03286v1 "按预测剩余长度排组优先级；异步系数 1.5 最高 58%")
- <span id="ref-72">[72]</span> vLLM (2026). [训推数值一致性实验](https://vllm-project.github.io/2026/10/14/train-inference-consistency.html "DeepSeek-V4-Flash 基线训推 KL 0.002→29.9，对齐组 0；基线未做 TIS/MIS 校正")
- <span id="ref-73">[73]</span> ARC (2026). [论文 v1](https://arxiv.org/html/2611.29156v1 "准入与完成控制；恢复时记录样本版本、屏蔽旧 prefix；8/16 H20")
