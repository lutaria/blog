# Agent harness 设计空间：图表来源

文章引用 [SVG 图表](agent-harness-design-space.svg)，[HTML 源文件](agent-harness-design-space.html) 用于编辑与独立预览。检索日期：2026-11-02。

此文件记录图表的资料依据与抽象边界，不是文章正文。当前图表采用 diagram-design 的 Flowchart 类型：从上往下阅读，圆角端点表示开始／结束，矩形表示步骤，菱形表示下一步行动的选择，汇合点连接工具和子任务的反馈，左侧回路表达 agent loop。不对应某一产品的完整实现。

| 编号 | 一手资料 | 对应图中内容 |
| --- | --- | --- |
| 1 | Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents), 2025-09-29 | context 是每次模型调用的有限输入；选择、检索、压缩、外部笔记与子任务独立上下文 |
| 2 | DeepSeek Harness, [Background Job Runtime](https://deepseek-harness.github.io/deepseek-harness/en/reference/subsystems/jobs) | 后台任务身份、状态、等待、取消与结算；本轮结束不代表所有后台任务结束 |
| 3 | Claude Code, [Create custom subagents](https://code.claude.com/docs/en/sub-agents) | 子 agent 的独立 context、工具和权限配置；前台等待或后台并发 |
| 4 | Hooper et al., [Building Interactive Real-Time Agents with Asynchronous I/O and Speculative Tool Calling](https://arxiv.org/html/2605.13360v1), 2026-05-13 | 核心推理循环与任务执行解耦、事件队列、等待或继续、生成中断与信息注入、推测调用与提交边界 |
| 5 | DeepSeek Harness, [Sessions](https://deepseek-harness.github.io/deepseek-harness/en/reference/subsystems/session) 与 [Session Persistence](https://deepseek-harness.github.io/deepseek-harness/en/reference/subsystems/persistence) | 保存会话交互记录与状态；从记录恢复并组装模型可见的 context |

补充资料：DeepSeek Harness 的 [架构参考](https://deepseek-harness.github.io/deepseek-harness/en/reference/)、[子 agent 接口](https://deepseek-harness.github.io/deepseek-harness/en/reference/subsystems/subagent) 与 [用户交互接口](https://deepseek-harness.github.io/deepseek-harness/en/reference/subsystems/user-questions)，用于核对消息接入、任务委派、会话日志与本轮请求之间的接口边界。

图中实线表示流程推进，虚线表示反馈与循环。同步执行等待结果；异步执行可先把运行状态作为反馈，让主循环推进无依赖工作，实际结果到达后再进入后续 context。为减少交叉连线，两者共用同一条反馈路径。

## 抽象边界

- 为保持表意，图中省略了事件队列、持久化存储格式、权限检查、并发调度和错误处理等实现细节。
- “梳理仓库登录流程”是用于图解的假设请求；“搜索代码”和“检查风险”是动作示例，不代表已执行分析或发现实际风险。
- 菱形的三条出口表示当轮选择回复、工具或子任务；模型调用可重复多轮，工具与 sub-agent 可跨轮组合使用，不要求每次请求都委派。图中省略同一轮输出多个调用的细节。
- context 节点概括模型调用所需的信息选择与更新，不表示完整会话历史都进入模型。
- 会话节点保存交互记录与相关状态，恢复时从中重建本轮 context；不是承诺将每轮模型输入或运行环境完整快照保存。“保存／恢复”连线概括会话读写，不表示仅在准备 context 时才写入，也不表示会话管理只有持久化职责。
- 生成中断、即时注入和推测调用是来源 4 中进一步的研究设计，本图未展开。
- 并行执行后等待整批结果，与后台执行期间继续主循环，是不同的调度选择。
- 子 agent 可采用独立或派生 context；传入哪些历史、如何返回结论、是否共享工作目录和产物，均需由具体 harness 定义。
- 本图没有断言异步是所有任务的最优选择，也没有采用来源 4 的性能数据。

## 视觉来源

配色与字体栈直接读取 `src/styles/global.css`：米白 `#faf9f5`、墨色 `#141413`、灰色 `#5e5d59`、陶土色 `#d97757`、深陶土色 `#a94f2c` 和浅陶土底 `#f6e9e1`。图中小字与重点描边使用深陶土色，避免浅陶土色承担小字的对比度要求。

字体使用博客现有的系统字体栈，不请求外部字体。`Inter` 未安装时按该栈回退；中文由系统可用的 CJK 字体渲染。
