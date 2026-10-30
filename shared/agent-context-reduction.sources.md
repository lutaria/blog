# Context reduction flowchart

- 可编辑源文件：`agent-context-reduction.html`；插图由 skill 的 `export_svg.py --system-fonts` 导出为同名 SVG，并由文章直接导入。
- 类型：Flowchart，无需附加 semantic pattern；fit 画布 960 × 960，8 个节点、10 条箭头、2 个陶土色焦点。沿用博客已经确认的米白、陶土色与系统字体，采用 16px / 12px 字号保持与已有插图一致。
- 无外部大标题；HTML 与文章中的图名居中。HTML 在窄屏保持图内横向滚动；博客沿用既有图片组件，点击可查看原尺寸。

## 来源

- [Effective context engineering for AI agents](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)：动态选择信息、按引用加载、压缩历史、裁剪冗余工具结果、在窗口外记笔记。
- [Manage tool context](https://platform.claude.com/docs/en/agents-and-tools/tool-use/manage-tool-context)：工具定义按需发现、在执行环境中处理工具中间结果、清理旧结果；prompt caching 降低重复输入的费用，不减少窗口中的 token 数。
- [Agent Skills](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)：元信息、主说明与附加资源按需逐级读取，用于文章 2.1 的提纲。
- [Scaling LLM Multi-turn RL with End-to-end Summarization-based Context Management](https://arxiv.org/abs/2510.06727)：用于 2.3 的研究提纲，联合优化摘要与工具使用。该文的压缩触发采用固定阈值，不能描述为已经学会决定何时压缩。

## 语义边界

- 图是管理方式的概念示意，不是某一产品的实现或固定流水线，也不规定必须等窗口接近容量才开始处理。
- 菱形表示如何处理某一部分信息；不同部分可以选择不同方式，裁剪、摘要与外部化可组合。图中三条路径并非整个会话必须互斥选择的全局模式。
- 筛选/裁剪路径只将保留部分带入当前 context；不表示必须把无关信息先读入再删掉。
- Compaction 用摘要替换当前窗口中的历史，不等同于删除会话日志。该路径没有宣称保留所有细节，也没有展开跨多轮反复压缩。
- Offloading 只有在原文未加载或移出当前 context、以较短引用替代时才减少窗口占用；仅将内容复制到文件而仍保留在 context 中不会释放容量。
- Offloading 的实线路径携带索引或引用；虚线路径表示需要原文细节时再进行 retrieval。取回的片段仍占用窗口，避免暗示外部存储可让模型免费读到无限内容。
- 为减少节点，外部存储与写出操作合并在 Offloading 节点；模型仅作为最终消费节点。工具协议、API 消息合法性和具体压缩阈值不在本图中展开。
