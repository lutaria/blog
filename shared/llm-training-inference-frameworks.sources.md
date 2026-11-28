# 配图查阅与设计记录

本文件逐图记录新版正文所用十三张 SVG 的实际查阅来源（固定版本、链接、页码/图号）、从原图得到的表达关系、本篇如何独立设计，以及每张图的验证结果。核查与绘图日期：2026-11-27；合并记录日期：2026-11-27；第二轮可读性重制与三张压缩章新图合并日期：2026-11-27；终审定点修正合并日期：2026-11-27；第四轮 AF/Wanda/W4A8/后训练修订与两张新图合并日期：2026-11-28；MORI-42 局部纠错合并与图源复核日期：2026-11-28；MORI-45 量化图去重合并日期：2026-11-28；MORI-46 DSpark 正文插入与图源冻结复核日期：2026-11-28；MORI-51 全文修正落地与三图定点修改日期：2026-11-28。

本文件不作“十三图均在绘制前已实际查阅”的一揽子断言：查阅声明只在各图条目及“MORI-42 局部纠错合并与图源复核”“MORI-45 量化图去重合并与图源复核”两节的记录范围内成立，未单列的图沿用此前记录。`quantized-compute.svg` 原候选的绘制前查图时序**未证实**：恢复材料中的 MORI-37 来源记录（16:26:48 UTC）晚于原候选 SVG（16:18:52 UTC）与 700 px PNG（16:19:20 UTC）；mtime 既不能证明也不能否定作者当时是否查看。MORI-42 的接续者在该轮修改前已实际打开用户讲义 p49–p51、QServe v3 的 Figure 5/6/11 与固定 OmniServe wrapper/kernel，并据此更正存储符号；MORI-45 的去重候选作者在写入去重图之前又实际查看了同一批 Figure 5/6/11、讲义 p49–p51 与固定提交的 wrapper/kernel/attention 模板，据此只删除重复总览、保留独有机制。这些查看都不能倒推为原候选的绘制前记录。其余图的查阅声明沿用此前条目；本文不把量化图的单例结论扩展成其余所有图都已证实或都未证实。

十三张图均为本篇手写 SVG，没有嵌入或裁切任何外部图片。查阅方式：先把下列 PDF、原图或动画按固定提交下载，再逐页渲染放大查看（不是只看摘要或二手描述），据此确定构图；没有打开另一篇博客（《LLM, a Top-Down Approach》）的配图或 SVG 作为参照。

| 图号 | 文件 | 可见题名 | 所在小节 |
| --- | --- | --- | --- |
| 图 1 | `zero.svg` | ZeRO States | State Sharding |
| 图 2 | `tp-sp.svg` | TP and SP | Tensor and Sequence Parallelism |
| 图 3 | `pipeline.svg` | Pipeline Bubbles | Pipeline Parallelism |
| 图 4 | `context.svg` | Context Parallelism | Context Parallelism |
| 图 5 | `moe-dispatch.svg` | MoE Dispatch | Token Dispatch and Expert Computation |
| 图 6 | `expert-placement.svg` | Expert Placement | Expert Placement and Replication |
| 图 7 | `paged-kv.svg` | Paged KV | Paged KV Cache and Continuous Batching |
| 图 8 | `serving-split.svg` | Serving Split | Disaggregated Serving |
| 图 9 | `activation-sparsity.svg` | Activation Sparsity | Sparse Execution |
| 图 10 | `wanda-scores.svg` | Pruning Scores | Pruning and Kernel Support |
| 图 11 | `pruning-kernels.svg` | Pruning and Kernels | Pruning and Kernel Support |
| 图 12 | `quantized-compute.svg` | Quantized Compute | Weight, Activation, and KV Quantization |
| 图 13 | `post-training-loop.svg` | Training Loop | Trainer and Rollout Placement |

Markdown 图片名、SVG `<title>` 与上表可见题名一致；文件名与图号一一对应，正文只引用这十三个文件。MORI-27 的十文件中间包只有前八图；MORI-33 包收齐十一图；MORI-39 包按第四轮正文实际引用补入 Pruning Scores 与 Training Loop，收齐十三图。

## 0. 共同查阅的固定版本

| 来源 | 固定版本 | 实际查看的页/图 |
| --- | --- | --- |
| Stanford CS336 `lecture_08.pdf` | GitHub commit `38b1c8b8630652c758e98d7e07739c57932ae6a9`；SHA-256 `4c4d7674b333693f20f328935d84dd8a073362c9725c5e05302b6650751ad4d1`；73 页 | p17–21（模型状态与 ZeRO）、p36–37（PP 时间线与调度）、p46–49（激活与 TP/SP）、p54–55（Ring Attention 与并行 recap）、p72（配置表） |
| Rajbhandari et al., *ZeRO* | arXiv:1910.02054，24 页 PDF | Figure 1，PDF p3；p19 的 stage 1 图 |
| Korthikanti et al., *Reducing Activation Recomputation* | arXiv:2205.05198，17 页 PDF | Figure 4，PDF p5；Figure 5，PDF p6；与 CS336 p48 对照 |
| Narayanan et al., *Megatron-LM* | arXiv:2104.04473，13 页 PDF | Figures 3–4，PDF p3；与 CS336 p36–37 对照 |
| Liu et al., *Ring Attention* | arXiv:2310.01889，16 页 PDF | Figure 2，PDF p4；与 CS336 p54 对照 |
| GShard | arXiv:2006.16668 | Figure 3(c)（Figure 1 是 BLEU 与成本曲线，不是架构图） |
| DeepSeek EPLB | 提交 `d52c72d5b2f2fb4c41afbf8eb21366820239913d` | `example.png` 与同提交 `README.md` |
| vLLM PagedAttention | 2023-06-20 博客 | 生成动画 `annimation1.gif` 第 3 帧、`annimation2.gif`；文档 *Optimization* 页 |
| vLLM AFD 插件 | 2026-07-23 博客 | 架构图（该文 Figure 1）与实验说明 |
| afd-plugin 固定提交 | `e4ddab1762a4ba5fee5da492fc13b470d1ff872a`；上游 vLLM v0.32.0 / `5df63a7203cdb9328d824a27b682e77c7b9928be` | `model_executor/ffn/remote.py`（`_send_attention_output`、`RemoteFFNProxy`）、`models/deepseek_v2.py` L310；上游 `deepseek_v2.py` 层循环与 fused residual/norm |
| Wanda | arXiv:2306.11695v3（ICLR 2024 版，本地 PDF SHA-256 `f64206d0698bb09ae36e906065205af135bb1c34a7a65ab9a94aee989edb7aa4`）；代码 `locuslab/wanda` @ `8e8fc87b4a2f9955baa7e76e64d5fce7fa8724a6` | Figure 1（PDF p2）、§3 式 (1)(2)（PDF p3）；`lib/prune.py` L150–200、`lib/layerwrapper.py` L23–36 |
| QServe 论文 v3 | arXiv:2405.04532v3；本地 PDF SHA-256 `2e8ff61b02bd6a0f0a4a55f94b1c77095905bfb53b77d3a324df43d789a7286d` | Figure 5（p5）、Figure 6（p5）、Figure 11（p8） |
| OmniServe | 固定提交 `02b2925aa6fa3b92b06316a1524b7f38922cd9c8` | `w4a8_linear.py`（存储与 per-group 调用）、`kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu`（L135–145 MMA、L622–627 epilogue）、`layers/layernorm.py:69–83` |
| slime | 固定提交 `e3b669fd1919b12e9c30749cbb11becfd6a271ce` | README `imgs/arch.png`（Architecture Overview）、`train.py:L88–93`、`update_weight_from_distributed.py:L104–145` |
| GLM-5 报告 v1 | arXiv:2602.15763v1 | §3.6 slime、§4.1.1 异步 RL 与每 K 次梯度更新推送权重 |
| verl V1 Async Trainer | 文档 updated 2026-11-07 | 共置/分离布局、partial rollout 与版本差、`parameter_sync_step`、`max_off_policy_threshold` |
| DistServe | arXiv:2401.09670 | Figure 2（共置干扰实验曲线） |
| DeepEP | 固定 revision `091d508330867de3e77c00c2c1afda14bb6e1219` | `README.md`（BF16/FP8 dispatch、BF16 combine、冗余映射、权重预取、副本梯度归并） |
| PlaceMoE | arXiv:2610.14798v1 | §II-A–C（通信可去重、专家计算不可去重） |

## 图 1 `zero.svg` — ZeRO States

**查阅来源**

1. Rajbhandari et al., *ZeRO*（arXiv:1910.02054），**Figure 1，PDF p3**；核对 p19 对应的 stage 1 图。原图每个 rank 有参数、梯度、优化器状态三段；Baseline 全复制，`P_os` 只分优化器状态，`P_os+g` 再分梯度，`P_os+g+p` 三者都分。示例 `Ψ=7.5B, N_d=64, K=12` 只用于理解，不搬进本篇。
2. CS336 p18–21：ZeRO 三阶段、reduce-scatter/all-gather 与 DDP 对照。

**采用的表达**

- 第一轮为四列横向排 `DP → ZeRO-1 → ZeRO-2 → ZeRO-3`；第二轮改 2×2 面板，每面板四行仍是同一 rank 组的 `r0–r3`，避免把不同策略画成不同设备集合。
- 每行固定三条轨道：参数（2 B，墨色）、梯度（2 B，暖色）、优化器状态（12 B，蓝色）。复制画满轨；分片画 8 个示意槽，每 rank 填不同槽，并写明 `n_D=64`、8 槽只是示意，不把 1/64 画成 1/8。
- DP 只在本图作复制基线；分片对象与正文公式 `(4+12/n_D)N`、`(2+14/n_D)N`、`16N/n_D` 对齐。
- 底部写每 rank 常驻状态 `1120 / 293.1 / 155.3 / 17.5 GB`，ZeRO-3 下注明“plus one transient layer”，并说明峰值还要加激活、all-gather 缓冲、workspace 与分配器余量，避免把 17.5 GB 读成完整训练峰值。
- 精度口径写在图题副行：BF16 权重/梯度、FP32 master、Adam 一阶/二阶矩，共 16 B/参数。

**验证。** 按 `N=70×10^9, n_D=64` 重算：`16N=1120.0 GB`、`(4+12/64)N=293.125 GB`、`(2+14/64)N=155.3125 GB`、`16N/64=17.5 GB`，与图中数字及正文表一致；XML 可解析。第二轮 700 单位重排后为 700×715，浏览器 700 px、DPR=1 实测最小字号 12 px、出画布文字 0；em 框仅标题/副标题 2.5 px 与 `17.5 GB`/说明 7 px，截图字面不相碰、无裁切。

## 图 2 `tp-sp.svg` — TP and SP

**查阅来源**

1. Korthikanti et al.（arXiv:2205.05198），**Figure 4，PDF p5**；**Figure 5，PDF p6**。TP 切 attention/MLP 内的矩阵，LayerNorm、dropout、残差输入仍复制；TP+SP 把逐 token 区域沿序列切，前向 `g` 是 all-gather、`ḡ` 是 reduce-scatter，反向共轭。
2. CS336 p46–49：每层激活公式、TP/SP 的 `g`/`ḡ` 与汇总表；`10sbh` 项由 LayerNorm、dropout 和 attention/MLP 输入组成。

**采用的表达**

- 两列共用同一个有向链：`LN → [AG 或 no-AG] → attention + out proj → [AR/RS] → dropout → +residual → LN → [AG] → FFN W1σW2 → [AR/RS] → dropout → +residual`。左列 TP-only，右列 TP+SP，差异画在同一位置，读者可直接对照。
- 三种张量布局分开标注：复制区浅暖底 `[S,d_model]`；TP 区白底 `heads/n_T` 或 `d_ff/n_T`；SP 区浅蓝底 `[S/n_T,d_model]`；collective 用蓝框。TP-only 的 LN、dropout、残差保留复制并画 `no AG`；TP+SP 在进入 TP 区前 all-gather、出来 reduce-scatter。
- collective 在真实子层边界：TP 子层的全宽部分和先 `AR`（TP+SP 为 `RS`），再 dropout、再本地加残差。残差框只写 `local add`，不重复标 collective；两列共 6 个链上 collective（AR×2、AG×2、RS×2）。
- 底部 inset 按行向量画 `x → W1（列切）→ σ → W2（行切）→ y_a/y_b → Σ(AR)`，切分方向与正文数学约定一致，且与链上是同一次归约，不只画一个孤立 FFN 方框。
- FFN 输出写 `[S,d_model] partial`：row-parallel W2 在每个 rank 上产生全宽部分和，再聚合，不是只有 `d_model/n_T` 的完整输出。

**验证。** 按最终 SVG 逐框核对 24 个链上框与 22 段箭头：两列各 11 段，左列 `no AG` 为虚线缺失步；`AG` 前为 `[S/n_T,d_model]`、TP 区内为 `heads/n_T`、`RS` 后回到 `[S/n_T,d_model]`；`W1` 划分线是竖线、`W2` 是横线。浏览器 700 px、DPR=1 实测：700×1150，最小字号 12 px，出画布文字 0；`getBBox()` 仅标题/副标题 em 框重叠 2.5 px、inset 标题/副标题 1.5 px，属原图同款基线，截图中字面不相碰。XML 可解析。

## 图 3 `pipeline.svg` — Pipeline Bubbles

**查阅来源**

1. Narayanan et al.（arXiv:2104.04473），**Figures 3–4，PDF p3**。Figure 3 是 GPipe 全前向后全反向；Figure 4 是默认 1F1B 与交错 1F1B，图中明确 stage、device、microbatch 编号、前向/反向色块和灰色气泡，图注给出 `m`、`p` 与 `t_pb` 的关系。
2. CS336 p36–37：batch size 对 PP 的影响、1F1B 与虚拟 stage。正文公式改用 `n_P`，不用原图的 `p`。

**采用的表达**

- 主调度画 `n_P=4, m=4` 的 1F1B：14 个等长 slot、四行 stage，格内写 `F1…F4`/`B1…B4`，空格用虚线。逐 stage 数过：每行 4 个 F、4 个 B、6 个 idle；总气泡 24/56 = 6/14 = 42.9%。
- 主调度下方并列两组横向条：固定 `n_P=4` 时 `m=4/16/64` 的 42.9%/15.8%/4.5%，以及固定 `m=16` 时 `n_P=2/4/8` 的 5.9%/15.8%/30.4%。“增加 m”和“增加 stage”两个方向在同一张图里可直接比较，数字与正文一致。
- 两组条形共用**同一条 0–100% 量尺**（背景轨道 150 px，填充宽 `150×β`），不再让左组以 50%、右组以 35% 为满幅。六条填充宽依次为 64.285714、23.684211、6.716418、8.823529、23.684211、45.652174；两个 15.8% 同为 23.684211，长度相同。图内新增一行可见说明 “Both groups share one 0–100% scale; bar length = 150 px × β, so equal β is equally long.”，`<desc>` 同步。上方 4 stage×4 microbatch 调度、全部 F/B 依赖、编号与 42.9% 公式未改。
- 图内假设写清楚：一个 F 与一个 B 等长、stage 均衡、无通信、同步 flush；气泡公式 `β=(n_P−1)/(m+n_P−1)`。标为解析示例，不是实测，也不声称增加 m 没有全局 batch 与收敛代价。
- 依赖关系写在图下：`F_i` 在 stage `s+1` 必须晚于 `s` 的 `F_i`；`B_i` 在 `s` 必须晚于 `s+1` 的 `B_i`；每个 `B_i` 晚于自己的 `F_i`；optimizer step 在 flush 之后。

**验证。** 用独立脚本按上述依赖重放 `n_P=4, m=4` 的 1F1B 调度，逐 stage 断言 `(F,B,idle)=(4,4,6)`，并检查每条 F 的跨 stage 前驱、每条 B 的跨 stage 后继和同 stage 的 F→B 顺序，全部通过；按 `fill/150` 复算六条 β，最大误差 3.16e-9，两个 15.8% 同长。XML 可解析；700×650，浏览器 700 px、DPR=1 实测最小字号 12 px、出画布文字 0，仅标题/副标题 em 框 2.5 px，无字面重叠。

## 图 4 `context.svg` — Context Parallelism

**查阅来源**

1. Liu et al., *Ring Attention*（arXiv:2310.01889），**Figure 2，PDF p4**。(a) 每个 device 保留本地 query block，K/V block 沿环从一个 host 传到下一个，blockwise attention/FFN 与传输重叠；(b) 外层 query loop、内层 K/V loop，每个 device 只持有一个本地 KV block 和当前传入 block。
2. CS336 p54：同一张图的简化版。

**采用的表达**

- 主面板画 `n_C=4` 的环：四个 rank 横排，顶部箭头表示 K/V 向右传一跳，底部回流箭头表示 `r3 → r0`。每个节点内固定画 `Q local`、`KV local`，再画斜线的 `KV from rX`；图中是 step 1，所以 `r0` 收到 `r3`，`r1` 收到 `r0`，依此类推。
- 节点下方写“blockwise attention / overlaps the send”，对应原图的通信–计算重叠；图下说明每个 rank 只常驻本地 KV 加一个传入块，`n_C−1` 跳后每个 Q 块见过所有 K/V，输出留在本地。
- 明确 CP 只切序列激活，不切权重和优化器状态；说明 Ulysses 是另一种 CP，用 all-to-all 转成头分片，避免把 Ring 当成 CP 的全部。
- 辅面板只画因果滑窗的特例：序列切四段，query 在 `r1` 起点后 27 单位（x=222），窗口 108 单位 ≤ 分片 153，覆盖带 114–222 只跨 `r0`/`r1` 边界 x=195，所以仍只需 `r0` 尾部；注明连续分片的前提，以及“这不是一般 CP，一般 CP 不只交换边界”。
- 最后三行区分：图中不画投影、softmax 和 partial-output 累加；不声称通信在所有块大小下都能完全隐藏；不把示例当实测时间线。

**验证。** 检查四个节点、环箭头方向、step 1 的 `KV from` 对应关系，以及滑窗面板的几何：括号 114–222、query 222、边界 195，`w=108 ≤ 分片 153`。浏览器 700 px、DPR=1 实测：700×760，最小字号 12 px，出画布文字 0；query 标签 bbox 为 y=527.5–546.5，下一行说明 561.5–578.5，间隔 15 px；仅标题/副标题 em 框重叠 2.5 px。XML 可解析。

## 图 5 `moe-dispatch.svg` — MoE Dispatch

**查阅来源**

1. GShard（arXiv:2006.16668），**Figure 3(c)**：`Gating → All-to-All Dispatch → 各 device 上的 experts → All-to-All Combine`。据此画 dispatch / combine 两段，而不是一条双向“往返”箭头。
2. PlaceMoE（arXiv:2610.14798v1）**§II-A–C**：通信可去重、专家计算不可去重。
3. DeepEP 固定 revision `091d508330867de3e77c00c2c1afda14bb6e1219` 的 README：BF16/FP8 dispatch、BF16 combine 输入，据此不把双向都画成同精度。

**采用的表达**

- 上半部分按“token 列 → 虚线设备边界 → 4 个 rank × 2 个专家 → combine”横向展开，dispatch 与 combine 各画一条**单程**箭头，分别标阶段名，避免出现“每层两次往返”的读法。
- 每个 token 只画 top-2 的两个标签，并直接写 `U=157`、`k=2`、`Uk=314`，让“原始 token 数”与“token–expert 对数”分开；这是小规模示意，正文的 `U=4096, k=8` 是另一组解析算例。
- 下半部分负载柱不是第二套数字：四个柱值等于上半部分该 rank 两个专家的 token 数之和（58=26+32，72=30+42，118=60+58，66=30+36），合计 314 与 `U×k` 一致；虚线均值 78.5。最高柱只在**单对成本相近、硬件可比且专家计算为瓶颈**时才是耗时代理；通信、重叠与调度另算，图底与 `<desc>` 都写明该条件，不再写无条件的“最忙 rank 决定该层耗时”。
- 字节口径按正文量化表的边界写：整个 EP 组的 payload 为 `q_D·U·k·d_e` 与 `q_C·U·k·d_e`，注明“逐对复制的逻辑基线、未扣本地路由与按目标组去重、不含 GEMM 与反向”，并写明“专家内 TP=1、无丢 token/padding、共享专家与 router 另计”，与正文表格假设逐条对齐。

**验证。** XML 可解析；第二轮为 700×730，`<title>`/`<desc>` 齐全；数值自洽：柱值之和 314 = 2×157，每柱等于对应 rank 两专家计数之和。终审后把暖色 combine 返回箭头由 y=330 移到 y=304，绕开 “each token has two labels” 一行；浏览器 700 px、DPR=1 实测最小字号 12 px、出画布文字 0，仅标题/副标题 em 框重叠 2.5 px。MORI-51 把底部结论改为两行带前提的 12.5 px 注（bbox 666.5–705.5，未裁切），`<desc>` 同步；314 守恒、四 rank 负载、78.5、双向箭头与 payload 口径未改。

## 图 6 `expert-placement.svg` — Expert Placement

**查阅来源**

1. DeepSeek 官方 EPLB 仓库的 `example.png`，固定提交 `d52c72d5b2f2fb4c41afbf8eb21366820239913d`，本轮实际下载并打开查看：每层 12 个逻辑专家加 4 个冗余副本共 16 个物理槽，放在 2 节点 × 4 GPU 上；上下两行是**两个 MoE 层**而不是两个时刻；重复编号表示同一逻辑专家的不同副本；浅蓝是 GPU、浅黄是节点。
2. 同提交 `README.md` 的算法说明：副本与物理槽分离、按负载决定哪些专家需要冗余。
3. 训练侧约束：Kimi K3 报告 v2 §5.2.1 的 MoonEP 冗余专家与梯度归并；DeepEP 固定 revision 提供的副本 FP32 梯度归并接口。

原图能证明“逻辑专家 ≠ 物理槽”，但没有展示放置前后负载的变化，也没有把“额外权重内存”作为成本画出来。因此本图是独立设计，不是原图的简化复刻。

**采用的表达（三面板、同一批逻辑任务）**

- 统一构造：一层 MoE、4 个 rank、每 rank 2 个逻辑专家槽、8 个逻辑专家 A–H，共 24 个 token–expert 对（A 6、B 5、C 4、D 3、E 2、F 2、G 1、H 1）。三面板只用同一批任务，总量恒为 24，均值线固定在 6。
- **A 原布局**：按插入顺序放置，A 与 B 同 rank，负载 11/7/4/2，最忙 11，额外权重 0。
- **B 重新放置**：仍只有一份专家权重，但改变“哪些专家同处一个 rank”——A 与 H、B 与 G、C 与 E、D 与 F 配对，负载 7/6/6/5，最忙 7。改的是 rank 上的任务**组合**；仅把每 rank 一个专家整体换位不会改变任何 rank 的负载。
- **C 热点副本**：保持 A 原布局，另给 A 一个虚线物理槽 A′，把 A 的 6 个对拆成 3+3 分给两份副本，负载 8/7/4/5，最忙 8，代价是**多一份专家权重的内存**（右侧“额外权重 1 份 A”）。副本只削掉一个热点，不承诺均衡，这一点写在面板脚注里。
- B 与 C 并列，不画箭头，脚注明确“两条独立路线，不是先后步骤”；三图底部写明“每个对一个只在一个副本上执行一次，不随副本数相乘”。
- 训练与推理分开写：训练时副本梯度必须归并回 owner、权重与 owner 保持同步；推理没有梯度，副本是只读的静态权重，请求之间无需同步，只有权重更新或再次迁移时才需要对齐版本。

**验证。** 24 守恒：三面板各 rank 负载之和均为 24；专家计数 A6/B5/C4/D3/E2/F2/G1/H1 在 B 面板保持不变，C 面板中 A 的两份分别为 3 与 3；最忙 rank 11 → 7（重新放置）、11 → 8（热点副本），与右侧统计一致；逻辑槽为实线 cream 底、副本槽为红色虚线并标 A′，图例与脚注各说明一次。XML 可解析；终审后画布由 700×1060 增至 700×1080，浏览器 700 px、DPR=1 实测末行 bbox 底 1062.5，留白 17.5，出画布文字 0，最小字号 12 px；em 框重叠均落在标题/副标题 2.5 px 或框内 `A`/`6 pairs` 3 px，原图即如此，截图无墨迹相碰。数据全部为示意值，图右上角与 `<desc>` 均标注“示意数据 · 非实测”，未引用任何 EPLB 实测数字。

## 图 7 `paged-kv.svg` — Paged KV

**查阅来源**

1. vLLM，*Efficient Memory Management for LLM Serving with PagedAttention*（2023-06-20 博客）的生成动画：逻辑块 / block table（物理块号 + 已填槽位）/ 物理块池的三段结构，一个块容纳多个 token。
2. vLLM 文档 *Optimization* 页：`max_num_batched_tokens`、KV 块数与并发的关系，用于“按当轮预算接纳”的措辞。

**采用的表达**

- 由本篇已验收的重绘版本派生，只做三处改动：加可见题名 `Paged KV`、把 `<desc>` 补全为“每块 16 个位置、各有唯一属主”，并在底部追加一行守恒说明（`ceil(tok/16)` 与接纳判据）。
- 保留已验收的内容与数字：A 的 32 token 占两块并映射到物理块 3、7；B 从 32 增至 33 时保留原两块、再追加第三块（图中写 `2 kept + 1 new`，无替换、无斜线新块）；C 带 18 token 拿两个空块；A 结束释放两块与 C 是否被接纳无关，接纳取决于当轮 token 预算。
- 块大小固定 16，块属主声明限定在“本例未共享”，不暗示前缀共享或跨请求复用。
- 两条蓝色折线从 block table 右缘出发，终点分别落在 P3 上边 (627,157) 与 P7 下边 (636,275)，不再指向 P0；`<desc>` 写明 “a full block is never overwritten; a new block is appended when the current one fills”。

**验证。** 块数核对：A 32→2、B 32→33 由 2→3、C 18→2，均等于 `ceil(tok/16)`；物理块池的 16/16 与 0/16 与映射一致。block table 的 physical 3/7 与箭头落点一一对应：P3 矩形 x=588–666、y=160–210，终点 (627,157) 指上边；P7 矩形 y=222–272，终点 (636,275) 指下边；两条绕线与 P0–P2、P4–P6 无交叠。浏览器 700 px、DPR=1 实测：700×760，最小字号 12 px，出画布文字 0，仅标题/副标题 em 框重叠 2.5 px。XML 可解析。

## 图 8 `serving-split.svg` — Serving Split

**查阅来源**

1. vLLM AFD 插件博客的运行时架构图（2026-07-23，网页无图号；本节按本地 1280×720 渲染实际查看）：Attention Role 含 EngineCore/Executor、Scheduler、KV Cache 与 AFD Metadata；FFN Role 只有 FFNEngineCore/Worker/ModelRunner，无 scheduler 与 KV cache；AFDConnector 独立一层。该图是服务组成图，没有逐层编号与 residual 节点。
2. `vllm-project/afd-plugin` @ `e4ddab1762a4ba5fee5da492fc13b470d1ff872a`：`afd_plugin/model_executor/ffn/remote.py` 的 `_send_attention_output`（L87 起，按 `layer_idx`/`stage_idx`/`seq_len` 发送本层 FFN 输入）与 `RemoteFFNProxy`（L112 起，先 send 再 `recv_ffn_output`）；`models/deepseek_v2.py` L310 的完整 `RemoteFFNProxy` 分支。
3. 上游 `vllm-project/vllm` @ `5df63a7203cdb9328d824a27b682e77c7b9928be`：`deepseek_v2.py` 层循环 L1569 起逐层传 `hidden_states, residual`，`DeepseekV2DecoderLayer.forward` L1352 起把加残差与下一步 norm 融合，最后 `self.norm(hidden_states, residual)`。
4. DistServe（arXiv:2401.09670）**Figure 2** 与 vLLM AFD 实验说明（Ascend 910C、W8A8、饱和 decode、强制均衡路由）只用于 P/D 与 AFD 的动机和实验条件，图中不画实验结论。

**采用的表达**

- 上半个 P/D 面板保留已验收版本：请求进入 prefill 泳道，**每请求一次** KV 交接，从 decode 泳道出 token；小格表示资源 rank（各 8 个）。瓶颈标签改为常见负载下的限定：prefill `compute-bound · long prompts`、decode `bandwidth-bound · dense, small batch`；图下另写一行 12 px 例外 “Bounds are typical cases: high batch, sparse MoE, or long-context attention can shift either.”，`<desc>` 同步为 “in common dense-model serving … usually …”。
- 下半个 AF 面板按第四轮要求重画为 Attention pool / FFN pool 两条资源泳道，层序沿 Attention 侧向下递增：
  `Attention_l → residual state h_l → LN → FFN_l（远端）→ layer output x_(l+1)=h_l+ffn_l → LN → Attention_(l+1) → … → final norm → LM head`。
- 出站箭头标 `LN(h) [tokens,d] + layer/stage meta`，返回箭头标 `FFN output, same shape`，并落在独立的 `x_(l+1)` 状态节点，**不落进 `Attention_l` 算子框**；KV 与 scheduler 只在 Attention 侧，FFN 侧注明 `no request state`。
- 频率仍是每拆分层一次往返；图注写明返回供 `x_(l+1)` 与 `Attention_(l+1)` 使用、`never Attention_l`，最后一层接 final norm/head（末层输出为 $x_L$，不再写 $x_{L+1}$），并给出共同约定的残差复算例（norm 视为恒等：`x_l=[1,2]`、`attn=[2,1]`、`h_l=[3,3]`、`ffn=[1,−1]`、`x_(l+1)=[4,2]`）。
- 图注说明 residual 与 norm 按概念分开画，固定实现会融合，故每个框不都是独立 kernel。

**验证。** 700×1112（较基线 700×670 增高，未缩小整图）；700 px、DPR=1 实测 56 个 `<text>` 最小字号 12 px、出画布 0；MORI-51 只给上半 P/D 标签加负载限定并把两池各 8 个 rank 方块右移让位（x=260–456，仍在 500 宽池框内），下半 AF 面板坐标未动；两层往返与最后层终点可连续追踪；底注与 `<desc>` 已统一为末层输出 `x_L`，全文不再出现 `x_(L+1)`；XML 可解析；SVG SHA-256 `d1a9d679…`（MORI-51 合并后）。

## 图 9 `activation-sparsity.svg` — Activation Sparsity

**查阅来源**

1. 用户部署讲义 `Lec13-LLM-Deployment.pdf`（EfficientML.ai Lecture 13，Song Han，MIT 6.5940），84 页，47,722,243 bytes，SHA-256 `af65f84f81286792969922f91f1f4816c47fab957b76f8d3efe2ebf5f96689d3`，**p58** DejaVu 的输入相关稀疏与预测器。
2. TEAL v3（arXiv:2408.14690v3），**Figure 1，PDF p2**：阈值化激活与不必搬入寄存器的对应权重通道。

**采用的表达。** 按统一约定重画为本文行向量 `y=aW2`：`a=[2,0,0.02,−1]`、`W2` 四行 `[1,0]/[0,3]/[4,1]/[2,−2]`、阈值 `|a|<0.1`。第 2 通道标原生零（精确跳过），第 3 通道标近似置零；第 1、4 行标 load，第 2、3 行标 skip；并列出 dense 的 8 次乘加与跳读的 4 次。原输出 `[0.08,2.02]`、近似输出 `[0,2]`、差值 `0.02·[4,1]` 直接可复算。图内保留“全部权重仍存储、W1 与掩码成本已付出”，底部写收益三条件；不声称 4×2 矩阵有实测提速。

**验证。** 数值复算一致；`W1` 与 `xW1` 不在跳读路径上；XML 可解析；700×724，浏览器 700 px、DPR=1 实测最小字号 12 px、出画布文字 0；em 框仅标题/副标题 3.5 px 与阈值标题/通道标签 8.5 px，字面不碰撞。

## 图 10 `wanda-scores.svg` — Pruning Scores

**查阅来源**

1. Wanda（ICLR 2024 版，本地 PDF 23 页，SHA-256 `f64206d0698bb09ae36e906065205af135bb1c34a7a65ab9a94aee989edb7aa4`；证据记录引 arXiv:2306.11695v3），**Figure 1（PDF p2）**、**§3 式 (1)(2)（PDF p3）**：`S_ij = |W_ij|·‖X_:,j‖₂`，范数在 `N×L` 个校准 token 上聚合，比较组限定在同一输出（原图标注 “grouped per output”）。
2. 用户部署讲义 **p56**：`|weight| * ||activation||`，权重重要性按输出分组，与 Wanda Figure 1 同一示意，用于交叉核对。
3. `locuslab/wanda` @ `8e8fc87b4a2f9955baa7e76e64d5fce7fa8724a6`：`lib/prune.py` L150–200 从输入 hook 收集统计并按输出行排序置零，`lib/layerwrapper.py` L23–36 将 batch/token 展平累计 FP32 平方范数（样本数归一化是公共因子，不改变同输出内排序）。

**采用的表达。** 按本篇行向量约定 `Y=XW` 画单输出列：`X=[[6,0.6],[8,0.8]]`，两列 L2 范数 `[10,1]`（`√(6²+8²)=10`、`√(0.6²+0.8²)=1`），单输出权重 `[0.2,1]`，分数 `[2,1]`。50% 稀疏时只看幅值删 `0.2`，Wanda 删分数更低的 `1`；原校准输出 `[1.8,2.4]`，两种删除的误差 L2 分别为 `2` 与 `1`。图内标 “single output; illustrative”，并写明范数沿校准 token 轴、按输出列比较、单权重置零保留 shape、这是校准数据上的启发式而非误差上界、单权重掩码不能当作删通道依据。

**验证。** 分数与误差范数复算一致（`2/1` 与 `2/1`）；未采用编辑草稿的另一套 `[0.2,2]`、`[10,0.1]` 数字；XML 可解析；700×880，700 px、DPR=1 实测最小字号 12 px、出画布 0，仅标题/副标题 em 框 3.5 px，字面不碰撞。SVG SHA-256 `f361373a…`。

## 图 11 `pruning-kernels.svg` — Pruning and Kernels

**查阅来源**

1. LLM-Pruner v3（arXiv:2305.11627v3；本地 PDF 20 页，SHA-256 `8b2292dddcaa88f3801acf4d91f7aa276f2affc141215f5990a1af02984ce514`），**Figure 2，PDF p4**，Group Type A：删中间通道要同时处理 MLP 的 Gate/Up/Down 与 attention 的 Q/K/V、输出投影。
2. NVIDIA cuSPARSELt 官方博客 **Figure 2**：权重压成“非零值 + indices”，索引选激活，再交给稀疏 Tensor Core。
3. Wanda 式 (1)(2)（见 图 10）用于说明“逐权重掩码不改 shape，不选出要删的通道”。

**采用的表达。** 主面板仍是 `2→4→2`：删第 2、3 通道后 `W1` 删两列、`W2` 删两行，两者都变 `2×2`，中间向量 `4→2`，输出宽度仍为 2。第二节把三条执行路径改为并列卡片，每路都写 `Input`（输入表示）、`Operator`（实际算子）、`Saved`（省什么）：原 shape 置零仍跑 dense GEMM（`Saved: nothing`）、`2:4` 的值 `[7,−2]` 与 0-based 索引 `[1,3]` 交匹配 dtype/shape/layout 的稀疏 kernel（`eligible ≠ selected tactic`）、以及新 shape 的小 dense GEMM。第一节明写“删哪两个通道是结构选择，Wanda 掩码选的是单个权重，不是这两个通道”。副标题为 `Three deployment patterns; illustrative weights differ`，`<desc>` 同时写明三条路径是独立示例、示例权重不同，不是同一张量的三种等价编码；Path 1 的置零通道、Path 2 的独立 `2:4` 例与 Path 3 的结构缩维各自保留原数值，不为统一说明重造例子。底部判据保留“50% 零 ≠ 2× 提速”、2:4 沿归约轴检查、删通道需质量验证、最终看端到端延迟。删通道后 `W2=[[1,0],[2,−2]]`、`a=[2,−1]→[0,2]` 与基线一致。

**验证。** shape 与索引复算一致；三条路径的输入表示、算子与节省项逐条与正文三个 `*` 一致；旧副标题 `same pruned weights` 已不存在，新副标题在 700 px 内完整显示；XML 可解析；700×920（较基线 816 增高，未缩字），700 px、DPR=1 实测 107 个 `<text>` 最小字号 12 px、出画布 0，仅标题/副标题 em 框 3.5 px，字面不碰撞。SVG SHA-256 `6c362477…`。

## 图 12 `quantized-compute.svg` — Quantized Compute

**查阅来源**

1. 用户部署讲义 **p34**（INT4 packing）、**p35**（fused kernel 内 INT4→FP16）、**p49**（W8A8 的 INT32→FP16 与 epilogue 缩放）、**p50**（W4A16/W4A4 的反量化开销）、**p51**（四方案并列，QServe W4A8 的 INT4→INT8 寄存器级重建）、**p52**（K 的量化难度向 Q 迁移）。
2. QServe 论文 v3（arXiv:2405.04532v3；本地 PDF SHA-256 `2e8ff61b02bd6a0f0a4a55f94b1c77095905bfb53b77d3a324df43d789a7286d`），**Figure 5（p5）**、**Figure 6（p5）**、**Figure 11（p8）**：W4A16/W8A8/W4A8 的存储、乘法、累加与缩放顺序，progressive group quantization 的产物，KV4 的块内 GEMM 与激活量化位置。
3. OmniServe 固定提交 `02b2925aa6fa3b92b06316a1524b7f38922cd9c8`：
   - `omniserve/modeling/layers/quantized_linear/w4a8_linear.py`：`qweight` 为打包 `int8`（每字节 2 个 4-bit 码），`s1_scales` 为 **FP16** 外层尺度，per-group 的 `s2_scales` 为 **INT8** 组尺度，`s2_zeros` 为 **INT8** 有符号 scaled offset。打包零点在 L257–282：先 `s2_zero = -s2_zero`，再 `.int()` 转二补码，随后乘 `s2_scale` 写入 `s2_zeros`；存的不是正零点本身，也不是正 4。
   - `kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu`：L135–145 `mma.sync...s32.s8.s8.s32`；`share_to_reg_one_stage_B`（L278–330）先 `code × int8_scale` 再 `__vadd4` **加**存储的 signed offset（负值）；L622–627 epilogue 用 `__half22float2`/`__half2float`/`__int2float_rn` 后乘尺度，`__float22half2_rn` 写回。
   - `omniserve/modeling/layers/layernorm.py:69–83`：`rms_norm_general` 直接写 per-token 的量化 buffer 与 scale，支持“激活量化在 norm/激活处、可与前一算子融合”。
   - `kernels/csrc/fused_attention/.../decoderMaskedMultiheadAttentionTemplate.hpp`：`qk_hmma_dot_simple` 的 `fma.rn.f16x2` 局部累加后转 float 归约（L455–471）、FP32 logits/softmax 后概率转半精度（L1764–1828）、PV 半精度输入 FP32 累加（L61–71、1879–1886、1969–1975）、非量化输出分支写半精度（L2207–2226）。

**采用的表达。** 四条路径并列，共用一个读图顺序：storage → read/convert → multiply → accumulate → scale/cast → output；副标题写明 “Four alternative paths, not four steps of one pipeline.”。重复的 “All four paths at a glance” 四路摘要表已在 MORI-45 删除（见下节），四条独立数据流与 KV4 独有的分段精度表保留。前三行走 dtype 链：W4A16 为 INT4 权重 + FP16 scale → kernel 内解包 FP16 → FP16×FP16 → FP32 → cast → FP16；INT8 W8A8 为 INT8×INT8 → INT32 → `× s_w s_x` → FP16；新增 W4A8 为打包 W4 + INT8 组尺度/零点 + FP16 外层尺度 → 寄存器内重建整型 W8（不还原完整 FP16 权重）→ INT8×INT8 → INT32 → `INT32→FP32 × s_W·s_A` → FP16。第四路 KV4 保持分支数据流：K 只进 QK，V 绕过 QK/softmax 直接进 PV，P 从 softmax 进 PV，当步 Q 与 new-token 的 append 各自独立；四段精度与固定提交逐条对应。保留 W4A8 专属算例：4-bit 码 `[0,5]`、组尺度 `g=2`、数学零点 `z=2`；固定 wrapper 先取负再乘组尺度，存的是 int8 signed offset `−z·g = −4`，kernel 在 `code·g` 之后用 `__vadd4` **加**该 offset，所以 `W8 = 2·code + (−4) = [−4,6]`，数学零点仍是 `2`；`s_W=0.25` → 近似权重 `[−1,1.5]`；`A=[1,2]`、`s_A=0.5` → `A8=[2,4]`；`C=16`（INT32）；`16×0.25×0.5=2` 写 FP16。旧研究附件与旧共同约定中“kernel 预乘尺度存成正 4”的说法**明确撤回**，不能继续作为依据；历史附件原字节保留，仅标注已更正。图内注明 “Not a native INT4×INT8 GEMM.” 与 “K=2 仅演示算术”。

**验证。** 四条路径的存储/转换/乘法输入/累加/缩放/输出六段 dtype 分开；KV4 的 6 个对象与 7 条数据箭头、1 条 append 保持基线逐一对应（K 不进 PV，V 不进 QK/softmax，P 只进 PV）；W4A8 算例复算一致，图中已无 `pre-scaled as 4`，负 offset 与 `2·code+(−4)` 均在；重复摘要表已删除，“Precision inside this fixed KV4 path” 分段表仍在；XML 可解析；700×1326（去重前 1576，仅上移算例并收紧留白，未缩小整图），700 px、DPR=1 实测 112 个 `<text>` 最小字号 12 px、出画布 0，em 框重叠全部为同框相邻行或标题/副标题（最大 3.5 px，与基线同型）。SVG SHA-256 `286a26cf…`。

## 图 13 `post-training-loop.svg` — Training Loop

**查阅来源**

1. slime 固定提交 `e3b669fd1919b12e9c30749cbb11becfd6a271ce` 的 README **Architecture Overview**：原图 `imgs/arch.png`（3474×1926，无编号），实际打开查看。关系为 `data buffer → custom rollout generation`、`data buffer → megatron`、`megatron → sglang server(s)` 三类不同流向。
2. 同提交 `train.py:L88–93`：先 `pause_rollout_admission`，再 `update_weights()`，之后恢复；`slime/backends/megatron_utils/update_weight/update_weight_from_distributed.py:L104–145`：`weight_version += 1`、暂停生成、按配置 flush cache、发送权重、继续生成（支持分桶/分片同步）。
3. verl V1 Async Trainer 文档（updated 2026-11-07）：共置/分离布局、partial rollout 与 staleness、`parameter_sync_step`、`max_off_policy_threshold`（默认 8 个版本）与 drop/wait、`colocate_async`/`separate_async` 是资源布局而非同步语义。
4. GLM-5 v1（arXiv:2602.15763v1）**§3.6**（slime 角色拆分、orchestrator 管理多任务 rollout 与统一 message-list）与 **§4.1.1**（每 K 次梯度更新向推理引擎推送权重、异步带来的 policy lag）。

**采用的表达。** 只画在线 RL 的 GRPO 例，五个角色泳道：orchestrator、rollout engine、environment/verifier、trajectory buffer、trainer。三类箭头用文字命名（颜色只辅助）：task/interaction（`prompt·task·group ID`、`action/tool-call tokens`、`observation text (not model action)`）、samples/reward/behavior（token IDs、mask、behavior log-prob、生成版本、step vs final reward）、parameters/version（`new θ + version v+1`，旁注 weight sync）。样本边从 rollout 下行进入 buffer 顶边，再经组就绪门下行到 trainer；reward/verifier score 边从 environment/verifier 下沿折到 buffer 右边，终点在 buffer 矩形内；参数与版本边从 trainer 上行返回 rollout 底部。buffer 与 trainer 之间画虚线 `Group-ready gate`，注明 `all k samples of one prompt` 与 `GRPO example · not universal`。environment 框写 `reward model only if the task has one`；右下注记 critic/reward model/reference 是算法相关、非普遍必备。副标题说明 SFT/DPO 不在这条环上。下方面板写共置/分池只是资源映射、`co-located ≠ synchronous`、同步频率是配置；partial rollout 旁注保留 v3 前缀（t1–t2）、v4 续写（t3–t5）、trainer v5、`KV rebuild boundary`、最早/最新版本差 2/1，并区分固定 reference log-prob 与 behavior log-prob。

**验证。** 三类箭头已按实际落点复测：样本边从左上进入 buffer 顶边；reward/verifier score 边为折线 `(620,450)→(620,560)→(460,560)`，终点落在 buffer 右边 `x=460` 且 `y=560∈[498,646]`，不再停在 `(560,494)` 空白；参数/版本边从 trainer 上行进 rollout 底部，不指向样本框、不穿 buffer/gate 文本。旧“三类箭头可分别走通”的笼统声明已由上述实测落点替代。观察不是动作、单条完成不等于组就绪、一次工具调用不等于一次参数更新均在图面写明；XML 可解析；700×1300，700 px、DPR=1 实测 86 个 `<text>` 最小 12 px、出画布 0，仅标题/副标题与分面标题/副标题 em 框约 2.5 px，字面不碰撞。SVG SHA-256 `6a020d19…`。

## 第二轮可读性重制（MORI-30）

前八图在 MORI-27 中按 760 单位画布设计，文章 700 px 宽度下整体缩至约 0.92 倍，辅助文字实际约 6 px。本轮在不改变机制、调度依赖与任务量守恒的前提下重排并简化版面：

- 画布统一改为 700 单位宽，显示时 1:1；所有文字（含轴标签、图内说明）最小 12 单位，即 700 px 下实际 12 px。必要矩阵值、dtype、箭头、收益条件不再用小号脚注承载。
- 原先四列并排的 ZeRO 图改为 2×2 面板，分片格放大；TP/SP 改为左右两列纵向 block 链加底部 FFN 切分 inset；Pipeline 网格单元加宽到 43 单位并下移迷你条形图；Context 的四个 rank 改为横向环，滑窗辅面板单独占一行；MoE 的 token、rank 与负载柱分区重排；Expert Placement 三面板纵向排列；Paged KV 的映射与两步 decode 分区；Serving Split 的两条泳道与分层 attention/FFN 分开。
- 原图底部的长段英文说明压缩为两到三行 12 px 注，完整解释仍保留在 `<desc>`、图注或相邻正文；没有把非必要细节继续塞进图内。
- 三张压缩章新图本来就是 700 单位宽、最小 12 px，本轮只把可见的 section eyebrow 从 10.5 提升到 12，并复核与正文的数值、dtype 和文件名一致。

## 视觉系统与符号一致性

- 十三图统一 700 单位宽，沿用本篇重绘的系统：白底、方角、细线、墨色/暖色/蓝色三色、灰色斜线表示复制/分片、无卡片底、简短英文可见标题。
- 所有图内文字最小 12 单位；在文章 700 px 正文列宽下按 1:1 显示，实际字号不小于 12 px。
- 符号与正文一致：`N`、`L`、`d_model`/`d_ff`、`S`、`b`、`m`、`n_D`/`n_T`/`n_P`/`n_C`/`n_E`。MoE 图就地说明 `U`、`k`、`d_e`、`q_D`/`q_C`；Pipeline 图用正文的 `n_P` 而不是原图的 `p`；Zero 图用 `n_D`，TP/SP 图用 `n_T`，Context 图用 `n_C`。
- 图内标签以英文为主，避免渲染环境缺中文字体时出现方框；完整解释放在 `<desc>`。
- 十三图均含 `<title>` 与 `<desc>`，`<title>` 与正文 Markdown 图片名一致。

## 终审定点修正（MORI-32 改图，MORI-33 合并）

终审后只动机制与图文一致性相关的六张图，其余五张保持原样；所有图在合并后重新在 700 px、DPR=1、正常倍率下量测，未沿用旧检查结论：

- `tp-sp.svg`：700×1150。重建为 12 步有向链，collective 进链，残差框只写 `local add`；三种张量布局入框，FFN 输出改为 `[S,d_model] partial`。
- `context.svg`：700×760。滑窗例的 query 移到 r1 起点后 27 单位，窗口 108 ≤ 分片 153，覆盖带只跨 r0/r1 边界；副标题、图内说明与 `<desc>` 同步。
- `paged-kv.svg`：700×760。两条折线实际落到 P3 上边与 P7 下边；B 改为 `2 kept + 1 new`，满块保留、追加新块，全图无 “replace”。
- `quantized-compute.svg`：700×1040。KV4 改为分支流：K→QK、V→PV、Q→QK、P→PV，并加 new-token K/V 的 append 箭头；W4A16 与 INT8 两行未动，精度表与算例整体下移 182 单位。
- `expert-placement.svg`：700×1080。只加高 20 单位，末行 bbox 底 1062.5，留白 17.5。
- `moe-dispatch.svg`：700×730。combine 返回箭头移至 y=304，避开 “each token has two labels”。

## 第四轮定点修改（MORI-35～39 合并）

本轮只动用户点名的四处：Serving Split 的 AF 面板、剪枝选择与执行、量化新增 W4A8、后训练全章短句化与系统图。其余八图与 activation-sparsity 的正文、数值、TEAL 条件、脚注来源全部冻结；Serving Split、pruning-kernels、quantized-compute 三张改图的前后字节差异只落在本轮要求的区域内，activation-sparsity.svg 的 SHA-256 仍为 `300e5c2c…`。

- `serving-split.svg`：700×1112（基线 700×670）。P/D 面板与坐标不动；AF 面板重画为 Attention/FFN 两条资源泳道，FFN 返回落在独立 `x_(l+1)` 状态节点，再进 `Attention_(l+1)`，最后层接 final norm/head。
- `wanda-scores.svg`（新）：700×880。校准矩阵 → 列范数 → 乘权重 → 分数与删除对照；单输出教学例，分数 `2/1`、误差范数 `2/1`。
- `pruning-kernels.svg`：700×920（基线 816）。主面板与 2:4 数值保留；三条执行路径改为并列卡片，各写输入表示、算子与节省项，并声明 Wanda 掩码不是通道选择依据。
- `quantized-compute.svg`：700×1576（基线 1040）。新增 W4A8 独立路径、四路对照表与专属算例；W4A16/W8A8/KV4 三段原有坐标、箭头与 KV4 精度表全部保留。
- `post-training-loop.svg`（新）：700×1300。五个角色泳道、三类带文字标签的箭头、组就绪门、资源映射面板与 partial rollout 版本条；SFT/DPO 不入环。

## MORI-42 局部纠错合并与图源复核

固定基线为 `MORI-39-frameworks-review-pack.zip`（15 文件，SHA-256 `3171fe35f4a9b26f67e19fd86f4eb76f907877ffbbc1b23ee8c715bda1e13583`）。本轮只合并技术、编辑两份终审报告的定点修正：四张 SVG、正文七处候选替换与 VenusRL 引用、共同图源和自查记录；不重画已正确的 Wanda 等九图，不重写已通过的 Sparse Execution、两张选择表、配置表与路由解释。

本轮四图 final 哈希：

| 文件 | 基线 SHA-256 | 合并后 SHA-256 | 定点修改 |
| --- | --- | --- | --- |
| `serving-split.svg` | `391f210f…` | `019958290544ea541239c51b21032b8be92573738d45a7acb6b761795d5a22b6` | 末层注记 `x_(L+1)` → `x_L`；`<desc>` 同步 |
| `pruning-kernels.svg` | `6c0fb4dd…` | `6c362477d73637d90fd7533f42df64a31000a6e4d7afc163ca6a46e722ee84d6` | 副标题改为三条部署模式、示例权重不同；`<desc>` 同步 |
| `quantized-compute.svg` | `f38d2097…` | `577141778ea971b9b45964f84542c4e790b9011f6e88d7dad116aa40b71cde5f` | 存储改为 signed offset `−4`，`W8 = 2·code+(−4)`；`<desc>` 同步 |
| `post-training-loop.svg` | `14490d69…` | `6a020d197d9c5bf7eebf4b3ae16a23fe1d82ccab201c46e0e99a37995a6548f5` | reward/verifier score 折线真正接到 buffer 右边界 `(460,560)`；`<desc>` 同步 |

九张未改图与基线逐字节一致；`activation-sparsity.svg` 仍为 `300e5c2cc0aa001a75520c9204136ecd2e676612f325b9c432198636c1cd6961`。

### 本轮实际查看与修订顺序

以下为四图候选任务在本轮真实产生的文件与读取时间（UTC，2026-11-27；本地文件时间为 +08:00）。这些查看全部发生在对应图的最终写入之前，不是事后补写的侧录，也不用于倒推 MORI-37 原候选的绘制前时序。

| UTC 时间 | 材料与固定版本 | 实际查看位置 | 所见机制 | 对修订的作用 |
| --- | --- | --- | --- | --- |
| 17:48:01 | QServe v3（arXiv:2405.04532v3；PDF SHA-256 `2e8ff61b…`） | p5 **Figure 5**、**Figure 6**；p8 **Figure 11** | Fig 5(d)：INT4 码与组尺度/零点先在寄存器重建 INT8，INT8×INT8、INT32 累加，epilogue 乘尺度输出 FP16；Fig 6 的 `ŵ=(q−z)·s` 中零点是被减量；Fig 11 的 GEMM 走 W4A8、KV4 是缓存与 attention 路径 | 确认 W4A8 存储与 dtype 主链；确认零点在数学上被减，而非 kernel 存正 4 |
| 17:48:20–17:48:21 | 用户部署讲义 `Lec13-LLM-Deployment.pdf`（84 页，SHA-256 `af65f84f…`） | **p49、p50、p51** 逐页渲染放大 | p49：W8A8 的 epilogue 缩放；p50：W4A16/W4A4 的反量化开销；p51：四方案并列与 W4A8 的寄存器级 INT4→INT8 | 确立四路独立路径读法；确认 W4A8 不先还原 FP16 权重 |
| 17:48:35–17:48:36 | OmniServe 固定提交 `02b2925aa6fa3b92b06316a1524b7f38922cd9c8`；wrapper SHA-256 `17fd02cd…`，kernel SHA-256 `cd5cb374…` | `w4a8_linear.py` L45–135、L215–282；`gemm_cuda.cu` L278–330 | L257–282：`s2_zero = -s2_zero` → `.int()` → 乘 `s2_scale` 写入 `s2_zeros`；kernel 先 `code × int8_scale`，再 `__vadd4` 加该 offset | **−4 而非 +4** 的直接源码依据；`z=2, g=2` 时 `W8=[−4,6]` |
| 17:48:58 | slime 固定提交 `e3b669fd…` 的 `imgs/arch.png`（3474×1926，SHA-256 `83f7bf60…`） | 整图打开查看 | `data buffer → rollout`、`rollout → data buffer`、`buffer → megatron`、`megatron → sglang servers` 是不同流向 | 核对样本进入 buffer/trainer、参数从 trainer 返回 rollout；奖励应并入 buffer |
| 17:48:59 | `afd-plugin` 固定提交 `e4ddab17…` 的 `remote.py`（SHA-256 `c66ec1ec…`） | L87–110、L112–157 | 发送本层 attention 输出（FFN 输入）与 layer/stage 元数据，`RemoteFFNProxy` 先 send 再 recv，返回 FFN 输出 | 核对 Serving Split 的 AF 返回落点；本轮只改末层下标 |
| 17:49:03 | LLM-Pruner v3（arXiv:2305.11627v3；PDF SHA-256 `8b2292dd…`） | **Figure 2，PDF p4** 与 §3.1 依赖图 | 删中间通道同时牵动 MLP 的 Gate/Up/Down 与 attention 投影，结构剪枝改变 shape | 核对主面板 `2→4→2` 与通道/行列关系；本轮只改副标题 |
| 17:50:57 | 候选文件实际写入 | `serving-split.svg`、`pruning-kernels.svg` | 按上表证据做末层下标与副标题定点修改 | 先查看、后修改 |
| 17:54:55–17:55:20 | NVIDIA cuSPARSELt 博客 **Figure 2**（原图 SHA-256 `bcfbd15d…`） | 原图放大 | 2:4 权重压成“非零值 + indices”，索引选激活后交稀疏 Tensor Core | **改后复核** Path 2 的读法与副标题，不当作改前证据 |
| 17:56:31–17:56:49 | 候选文件实际写入与渲染 | `quantized-compute.svg` 及其 700 px 截图 | 写负 offset 与六行算例，重渲染 | 修改晚于 17:48 的 QServe/讲义/OmniServe 查看 |
| 17:57:06–17:57:07 | Wanda（arXiv:2306.11695v3；PDF SHA-256 `f64206d0…`） | **§3 式 (1)(2)，PDF p3** | `S_ij=|W_ij|·‖X_:,j‖₂`，范数沿校准 token 轴、按输出组织 | **改后复核**剪枝保留边界；`wanda-scores.svg` 未改 |
| 17:57:40–17:58:48 | 候选文件实际写入与渲染 | `post-training-loop.svg` 及其 700 px 截图 | reward 折线接 buffer 右边，重渲染并测量 | 修改晚于 17:48:58 的 slime 查看 |

### 来源时序的真实边界

- 恢复材料中确有 MORI-37 的 `sources.md`（原字节 SHA-256 `212914c6…`，原始 mtime 2026-11-27 16:26:48 UTC），但其记录时间晚于原候选 SVG（16:18:52 UTC）与原候选 700 px PNG（16:19:20 UTC）。本轮没有找到早于原候选产物的“实际打开原图/固定代码”记录。
- 因此只写两句：`quantized-compute.svg` 原候选的绘制前查图时序**未证实**；本轮接续者在修改该图之前**已实际查阅**（上表 17:48 的讲义/QServe/OmniServe 查看早于 17:56:31 的最终写入）。mtime 既不能证明也不能否定作者当时是否查看，不以事后审查或补侧录倒推历史。
- 其余图的查阅声明沿用各自条目；本次收窄不把量化图的单例结论扩展为所有图都已证实或都未证实，也不声称“十三图均在绘制前实际查阅”。

### 共同记录中已更正的旧说法

1. **零点的存储符号。** 旧研究附件与旧共同约定称 kernel 把零点预乘尺度存成正 `4`；本轮明确撤回。固定源码存的是 `s2_zero = -s2_zero` 后乘组尺度的 int8 signed offset，`z=2, g=2` 时为 `−4`，kernel 做加法：`W8 = 2·code + (−4)`；数学零点仍是 `2`，`[0,5]→[−4,6]`、`A8=[2,4]`、`C=16`、`16×0.25×0.5=2` 与 dtype 主链不变。历史附件的原字节保留，仅标注该说法已更正，不覆盖成“从未出错”。
2. **AF 末层下标。** 图与图源统一为末层输出 `x_L`，不再写 `x_(L+1)`；重复层范围仍是 `l+2 … L−1`。
3. **剪枝三条路径。** 图源不再暗示三条路径是同一组剪后权重；它们是三类部署/执行示例，示例权重不同，Path 1 的置零通道、Path 2 的独立 2:4 例、Path 3 的结构缩维各自保留。
4. **reward 箭头。** 旧图源称“三类箭头可分别走通”，但实物端点停在 `(560,494)` 空白；本轮把折线接到 buffer 右边界 `(460,560)` 并复测后才保留“走通”描述，落点与 buffer 范围 `x=240–460, y=498–646` 一致。

## MORI-45 量化图去重合并与图源复核

固定基线为 `MORI-42-frameworks-review-pack.zip`（15 文件，SHA-256 `c4e2406ce3be5b4c4cc7a476caccd90418450c16c0d4b77a49abd05f6ca9e680`）。本节只记录量化图这部分的合并：按用户对“图表是否与正文冲突”的追问，删除图内重复的四路摘要表，统一 KV4 精度口径，正文四路表保留；其余 12 张 SVG 与历史附件均不改。正文的 Routing 修订与量化表口径统一见正文及 `MORI-45-核验答案与剩余问题.md`，不在本节展开。

### 修改前实际查看（MORI-44 去重候选作者，UTC 2026-11-27）

| 时间 | 实际打开的材料 | 实际看到的内容 | 对本轮的作用 |
| --- | --- | --- | --- |
| 18:34 | 基线包、基线 `quantized-compute.svg`、正文 Weight/Activation/KV Quantization 段 | 四条独立数据流 + KV4 分段精度表 + “All four paths at a glance” 四路摘要表 + W4A8 算例；正文表 KV4 行为压缩口径 | 确定只删重复摘要、保留独有机制 |
| 18:35:14 | QServe v3 本地 PDF 的 **p5 Figure 5/Figure 6**、**p8 Figure 11** | Fig 5 的四条 Quantized GEMM 路径与 W4A8 寄存器重建；Fig 6 的 `(q−z)·s`；Fig 11 的 KV4 缓存/attention 分流 | 复核前三条 GEMM 主链和 KV4 独立路径，确认删摘要表不丢来源 |
| 18:35:15 | 用户部署讲义 **p49–p51** | p49 W8A8 epilogue；p50 W4A16/W4A4 反量化开销；p51 四方案并列与 W4A8 INT4→INT8 | 复核四路是并列读法，不是四步流水 |
| 18:35:37–18:35:40 | OmniServe 固定提交 `02b2925aa6fa3b92b06316a1524b7f38922cd9c8` 的 `w4a8_linear.py`、`gemm_cuda.cu`、attention 模板 | wrapper 先取负再乘组尺度；kernel 的 signed offset 加法；QK 局部 FP16 FMA→FP32 归约、softmax FP32、P→FP16、PV FP16 输入/FP32 累加 | 复核负偏置 `−4`、`2·code+(−4)`、KV4 四段精度均不变 |
| 18:36:06 | 写入去重候选 SVG | 只删摘要表、上移算例、缩短画布 | 修改发生在上述查看之后 |

### 删除与保留

- **只删除** `All four paths at a glance (same fixed backends as the rows above)` 及其四行摘要表、上下分隔线与 6 条竖向分栏线，共 56 行 SVG。该表把四条数据流已写出的六段 dtype 再压一遍，没有独立字段；其 KV4 格 `FP32 (PV, red.)` 还把 QK 局部 FP16、FP32 softmax 归约、P→FP16、PV FP32 累加混在同一格，粒度反而低于下方分段表。
- **保留** W4A16、INT8 W8A8、W4A8、KV4 四条独立数据流；保留 KV4 独有的 “Precision inside this fixed KV4 path” 四段精度表（QK `FP16 f16x2 FMA locally, then FP32 thread reduction`；softmax `FP32 scores, max/exp/sum; probabilities cast to FP16`；PV `FP16 inputs, FP32 accumulation`；输出 `FP16`）；保留标量编码、W4A8 六行算例与两条结尾注。正文四路表不删，KV4 行完整写“QK 局部 FP16 FMA→FP32 归约；softmax FP32；PV FP16 输入、FP32 累加”。
- **布局**：分隔线与算例整体上移 250 单位（分隔线 1340→1090，标题 1360→1110，末行 1558→1308）；画布 `width`/`height`/`viewBox`/白底矩形由 1576 同步改为 1326；未缩放整图、未改字号、未改 dtype/负 offset/整数算例/append 箭头。`<title>` 仍为 `Quantized Compute`，`<desc>` 仍描述四条独立数据流与 KV4 分支，未提摘要表，与去重后的图一致。

### 本轮最终核验

- 图 12：700×1326，SHA-256 `286a26cf9d6a2d6e83739522f409d45845923ead0e909c4b033d69fcb7b49376`；700 px、DPR=1 实测 112 个 `<text>`、最小字号 12 px、出画布 0，12 组 em 框重叠全部为同框相邻行或标题/副标题（最大 3.5 px），与去重前同型。
- 图内已无 `at a glance`；四路标题、KV4 分段表、W4A8 算例均可在 700 px 下独立读懂；图上每个 dtype 可在正文 L376/L382–L387 找到对应，不再与正文表冲突。
- 其余 12 张 SVG 与基线逐字节一致；本轮没有改正文其他章节，也没有新增历史查阅声明。

### 来源时序的真实边界

- 上述 18:34–18:36 的查看记录只证明 MORI-44 去重候选作者在写入该候选之前实际看过 QServe v3 Figure 5/6/11、讲义 p49–p51 与固定 OmniServe wrapper/kernel；不证明、也不否定 MORI-37 原候选在 16:18 绘制前是否看过。
- `quantized-compute.svg` 原候选的绘制前查图时序仍为**未证实**：MORI-37 来源记录（16:26:48 UTC）晚于原候选 SVG（16:18:52 UTC）与 700 px PNG（16:19:20 UTC）。本轮不覆盖历史旧附件，也不作“十三图均在绘制前已实际查阅”的一揽子声明。

## MORI-46 DSpark 正文插入与图源冻结复核

MORI-46 只在 `KV Cache and Request Scheduling` 章插入 `Speculative Decoding and DSpark` 小节（位于 `Paged KV Cache and Continuous Batching` 与 `Prefix Reuse and Request Routing` 之间），正文与 `References` 另有引用重编号。**本轮不改任何 SVG，也不新增、删除或移动图。**

- **十三图冻结。** 13 张 SVG 以 `MORI-45-frameworks-review-pack.zip` 为基线逐字节一致，已用 SHA-256 与 CRC32 逐文件比对（见交付包核验记录）。尤其 `quantized-compute.svg` 保持去重后状态：只去掉重复的四路总览，四条独立数据流、KV4 独有分段精度表、标量编码与 W4A8 算例、负偏置 `−4` 与整数 `16→2` 均未改。
- **图与节的对应关系不变。** 新节用 token 序列 `[a,b,c,d]` 与 A/B 两请求概率表作局部示意，不配图，也不把关键解释移入图内；图 7 仍在 `Paged KV Cache and Continuous Batching`，图 8 仍在 `Disaggregated Serving`，图号与上表一致。
- **本节的图源声明范围。** 本轮作者没有重新查阅外部原图，也没有改图，故不新增任何图的查阅时序声明；上文“十三图均为本篇手写 SVG”“不把量化图单例结论扩展成其余所有图都已证实”等边界继续有效，MORI-37 原候选绘制前时序仍为未证实。
- **渲染复核。** 最终交付的 Markdown 在生产样式副本中 700 px、DPR=1 正常倍率下复测：13/13 图加载且显示宽 700 px，图内最小字号仍为 12 px，未出现裁切或遮挡；新节与教学表在 700 px 下完整显示，表格未横向溢出。

## MORI-51 全文修正落地与三图定点修改

MORI-51 合并 MORI-47 技术复核（B1–B8）与 MORI-48 编辑复核（B1–B7）的去重清单 C1–C11：正文落地 C1/C2/C4/C5/C6 正文/C7/C8/C9/C11 及三处短语润色，本节记录三张图的合并部分 C3/C6 图/C10。基线为 `MORI-46-frameworks-review-pack.zip`（15 文件，SHA-256 `d9bd9692a93b4e6a8d51a1de2a7b9e99667d00eb42b92f726ac3a0631cc3a499`）。三图候选与正文候选均写在各自私有目录，本节是**唯一合并写入共同图源**的位置；其余十图（尤其 `activation-sparsity.svg`）与基线逐字节一致，其 SHA-256 见交付包核验记录。

### 修改前实际查看（MORI-50 三图候选作者，UTC 2026-11-27）

下表是本轮真实执行顺序：候选副本建立于 19:37:17Z，第一处编辑 19:37:48Z，全部外部原图/公式查看都在编辑之前；改后渲染（19:38:51Z 之后）只作复核，不冒充“改前查图”。

| UTC 时间 | 固定版本与文件 | 实际查看位置 | 所见 | 对本轮修改的作用 |
| --- | --- | --- | --- | --- |
| 19:36:08 | Megatron-LM，arXiv:2104.04473，13 页 PDF，本轮下载，SHA-256 `7d78344f7fd322c901ad14046eeeaa9fd798416ad35190ffc6a6ecca0f7f79b0` | **PDF p3，Figure 3 与 Figure 4**；同页 §2.2.1 文字 | Fig 3 是 GPipe 全 F 后全 B，灰色区为 pipeline bubble；Fig 4 上为默认 1F1B、下为交错 1F1B，均以 4 device、8 microbatch 编号画 F/B 色块与 flush；正文说明气泡由开头 `p−1` 个前向和结尾 `p−1` 个后向组成 | 确认上方 `n_P=4, m=4` 的 1F1B 与 14 个等长 slot 不需要改；确认下方六条只是同一 `β=(n_P−1)/(m+n_P−1)` 的解析示例，应共用一条 0–100% 量尺 |
| 19:36:12–19:36:20 | GShard，arXiv:2006.16668，35 页 PDF，本轮下载，SHA-256 `4078d81e9ef6db2e3a982e56d3d8816766d8d49f350e02f7410501ca496ad54e` | **PDF p5，Figure 3(c)**；p4 §2.1 与 p5 §2.2 文字 | Fig 3(c)：每 device 内 Gating → 红色 **All-to-all Dispatch** → 本 device 的 `FFN₁…FFN_E` → **All-to-all Combine** → `Add & Norm`；正文写每 token 只派往最多两个专家，热门专家会聚集大量 token、造成负载不均 | 保留现有 dispatch/combine 单向箭头、top-2、314 对与四 rank 负载；只在底部补“最忙 rank 只是耗时代理”的前提，不改数据流 |
| 19:36:35–19:36:50 | vLLM 官方博客 *vLLM AFD Plugin: Disaggregating Attention and FFN for Flexible MoE Serving*，2026-07-23；本轮重新下载页面与架构图 SVG（1280×720），并在 1280×720 下渲染打开 | **运行时架构图**（网页无图号）；博客 “Why Attention-FFN Disaggregation?” 与 “Inside the Architecture” 段落 | Attention Role 含 `EngineCore + Executor`、`Scheduler`、`KV Cache`、`AFD Metadata`；FFN Role 含 `FFNEngineCore`、`AFDFFNWorker`、`FFN ModelRunner`、`FFN Loop`、`Graph Support`，**没有 scheduler 与 KV cache**；中间是 `AFDConnector` | 确认现有 AF 链（本层 attention 输出 → FFN 远端 → `x_(l+1)` → 下一层、KV 留 attention 侧）无范围错误；本轮只给上半 P/D 瓶颈标签加“常见负载/稠密小 batch”限定，不动 AF 面板 |
| 19:36:52–19:37:05 | QServe v3，arXiv:2405.04532v3，19 页 PDF，本轮下载，SHA-256 `2e8ff61b02bd6a0f0a4a55f94b1c77095905bfb53b77d3a324df43d789a7286d` | **PDF p3，Figure 3**（A100 roofline）；同页 §3.1 文字 | Figure 3 按 batch size 画 GEMM roofline；正文明确：“当输入 batch 小，LLM 的 GEMM 是 memory bound，且访存带宽主要由权重流量占据；`m` 大时问题转为 compute bound。” | 为 decode 标签写“dense, small batch”提供直接依据；也说明高 batch 可翻转结论，故在图下补例外句，不把带宽受限写成普遍规律 |
| 19:37:10 | 三张现图（基线字节副本） | 逐行读取完整 SVG 源（几何、文字、`desc`）并核对上方调度/314 守恒/AF 链 | `pipeline.svg` 左组以约 50%、右组以约 35% 为满幅，两个 15.8% 填充 47.4 与 67.714，确为不同量尺；`moe-dispatch.svg` 底句无条件写“最忙 rank 决定该层耗时”；`serving-split.svg` 上半只写 `compute-bound` / `bandwidth-bound`，无负载限定 | 确认三处正是 C3/C6 图/C10 所指；修改前先记下需原样保留的调度、数字和 AF 链 |

### 三图改动与最终哈希

| 文件 | 基线 SHA-256 | 合并后 SHA-256 | 定点修改 |
| --- | --- | --- | --- |
| `pipeline.svg` | `75aa1d2f6b809f60c96839587eebd837a857f1e6fa9eede49e1e578e48379250` | `14ec53c1a031c114cc867abecc5e361b5748afddac21bb1e8d5c7a4ba059daf8` | 六条填充宽统一为 `150×β`：64.285714、23.684211、6.716418；8.823529、23.684211、45.652174；新增共用 0–100% 量尺说明行，`<desc>` 同步；分隔线与页脚下移 18–20 单位，画布仍 700×650 |
| `moe-dispatch.svg` | `e5e33f325e5d973386f073b1b6edb29aee9b7c6391c97730840ca77ca50bb188` | `b81359f293e11d0d7047c07b478ae995cd6db32023da1c57acfa01d34e9a9897` | 底注由无条件“最忙 rank 决定该层耗时”改为两行 12.5 px：`Σ=314=U·k` 后接“单对成本与硬件可比、且专家计算是瓶颈时才是耗时代理，通信与重叠另算”；`<desc>` 同步；画布仍 700×730 |
| `serving-split.svg` | `019958290544ea541239c51b21032b8be92573738d45a7acb6b761795d5a22b6` | `d1a9d679586235a8e0f3b620705a1b338942b721ec79beee658886d787c0efd9` | 上半 P/D 标签改为 `compute-bound · long prompts` 与 `bandwidth-bound · dense, small batch`，图下加一行例外（high batch / sparse MoE / long-context 可翻转），`<desc>` 同步；两池各 8 个 rank 方块右移让位；AF 面板、残差、KV 归属与每层往返未动；画布仍 700×1112 |

### 本轮最终核验

- 量尺复算（候选脚本 `records/checks.py`）：六条 `fill/150` 与真实 `β`（3/7、3/19、3/67、1/17、3/19、7/23）最大误差 3.16e-9；两个 15.8% 同为 23.684211，`two_15_8_equal=true`；图上百分数四舍五入与真实值差 ≤0.043 个百分点。
- 700 px、DPR=1 浏览器实测：`pipeline.svg` 700×650，量尺说明 bbox 顶 520.5 > 条形底 514；`moe-dispatch.svg` 700×730，两行底注 bbox 666.5–705.5 未裁切；`serving-split.svg` 700×1112，新例外行与上行间距 1 px（字形不接触）。三图最小字号仍 12 px、出画布文字 0；XML 均可解析。
- 未改任何机制、数值、箭头与上方调度：MoE 157×2=314、58/72/118/66、78.5；Pipeline 每 stage 4F+4B+6 idle 与 42.9%；Serving AF 链 `Attention_l → h_l → LN → FFN_l → x_(l+1) → Attention_(l+1)`、末层 `x_L → final norm → LM head`、残差例 `[4,2]`、KV 留在 attention 侧。
- 其余十张 SVG 与 MORI-46 基线逐字节一致，`activation-sparsity.svg` 仍为 `300e5c2cc0aa001a75520c9204136ecd2e676612f325b9c432198636c1cd6961`。

### 来源时序的真实边界

- 上表的 19:36–19:37 记录只证明 MORI-50 三图候选作者在本轮写入这些图之前实际查看了 Megatron Figure 3/4、GShard Figure 3(c)、vLLM AFD 架构图、QServe Figure 3 与三张现图 SVG；不追认更早候选或更早轮次的查图时序。
- `quantized-compute.svg` 原候选的绘制前查图时序仍为**未证实**：MORI-37 来源记录（16:26:48 UTC）晚于原候选 SVG（16:18:52 UTC）与 700 px PNG（16:19:20 UTC）。MORI-51 未改该图，不覆盖历史结论，也不作“十三图均在绘制前已实际查阅”的一揽子声明。
- 图号与各图条目不变：本轮没有新增、删除或移动图；旧来源与本文件此前的逐图记录继续有效，本节不取代前面各图条目。

## 检查与边界

| 检查项 | 结果 |
| --- | --- |
| SVG XML 解析 | 十三图通过（`xml.etree` / `xmllint`） |
| `width`/`height`/`viewBox` 一致 | 十三图一致，均为 700 宽；按正文顺序高度为 715、1150、650、760、730、1080、760、1112、724、880、920、1326、1300 |
| 图内最小字号 | 浏览器读取每个 `<text>` 的计算字号，十三图均为 12 px；未靠缩字换版面（Serving Split、pruning-kernels、quantized-compute 均以增高画布解决） |
| 文字 bbox 与越界 | 十三图出画布文字均为 0；重叠仅出现在标题/副标题 em 框（2.5–3.5 px）与同框内 13/12 px 标签（个别 7–8.5 px），逐张截图确认字面不相碰、无裁切 |
| 生产文章实际渲染 | 用最终交付 Markdown 原文在站点副本中 `npm run build`，Astro 生产页加载 13/13 图，`naturalWidth=700`、显示宽度均为 700 px；另在单文件 700 px 视口逐图复测 bbox 与截图 |
| 关键几何 | Paged：logical 0/1 → P3/P7，箭头终点 (627,157)、(636,275)；CP：窗口 114–222、query 222、边界 195；TP/SP：AR×2、AG×2、RS×2，残差无 collective；KV4：V 与 P 分别进入 PV；AF：返回落在 `x_(l+1)` 不落 `Attention_l`，末层输出 `x_L`；Training Loop：reward 边终点 `(460,560)` 在 buffer `x=240–460, y=498–646` 内，参数箭头进 rollout 底部、不穿 buffer/gate |
| 量守恒 | MoE：柱值和 = 314 = `Uk`；Placement：三面板各 24 个对；Paged KV：块数 = `ceil(tok/16)`；Pipeline：每 stage 4F+4B+6 idle |
| 与正文口径 | 单向 dispatch/combine、逐对基线未去重、副本只执行一次、每请求/每层一次传输、TP 子层一次 AR、PP 与正文 `n_P=4, m=4` 一致 |

限制：

- 本轮用最终交付的 Markdown 原文在独立 Astro 站点副本中渲染：`npm run build` 生产构建 + Chromium 截图，没有修改预览 HTML。六列配置表与五列量化表按站点既有文章的写法，在交付 md 中用 `<div class="table-scroll" role="region" tabindex="0">` 包裹；源文件与渲染输入完全一致。桌面 700 px 下两表宽度均为 700 px、无横向滚动，16 张表均无单元格溢出，移动端由该容器横向滚动而不是撑破页面。
- 本机 CairoSVG 不做逐字符字体回退，默认字体栈下的中文会渲染成方框；浏览器渲染使用站点字体栈，截图中的中文完整。
- 没有重跑训练、剪枝、量化 kernel 或推理实验；Wanda 误差范数、W4A8 整数点积、AF 残差例均为可复算的教学构造，不当作实测或质量保证。
- 第四轮把剪枝的“三种处理方式”摘要表并入三个 `*` 分点与 pruning-kernels 图，表格信息未丢；量化表新增 W4A8 一行，原有四列语义不变。
- `assets/` 中仍保留旧版 `parallelism-split-axes.svg`、`long-context-cp-remote-kv.svg`、`moe-dispatch-load.svg`、`paged-kv-continuous-batching.svg`、`pd-afd-pools.svg`；正文已不引用，按范围保留在原目录，不进入新版验收包。

## 与另一篇博客配图的关系

本轮重绘未打开另一篇博客的 SVG 源码或渲染图作为参照；视觉系统（方角、细线、刻度、斜线阴影、暖色强调、无卡片底）与那篇（圆角卡片、冷色柔和填充、粗箭头）不同。结构与取舍均来自上表列出的外部原图与正文内容。
