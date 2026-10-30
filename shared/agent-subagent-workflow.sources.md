# Plan, delegate & review

- 类型：Architecture，fit 画布 960 × 528，4 个节点、5 条箭头、1 个陶土色焦点。沿用博客样式，无外部大标题，图名居中。
- HTML 为可编辑源文件，由 skill 导出 SVG，供文章 3.2 导入。实线表示主 agent 读取计划或委派，虚线表示返回。
- [Claude Code subagents](https://code.claude.com/docs/en/sub-agents)：harness 提供 Agent 工具、独立 context 与结果返回。一般机制支持从委派消息构建输入，fork 也可继承父会话；独立 context 不必等于空白启动或独立工作目录。
- [Superpowers writing-plans](https://github.com/obra/superpowers/blob/main/skills/writing-plans/SKILL.md)：将需求拆成能独立测试与评审的任务，明确文件、接口输入输出与验证步骤。
- [Superpowers subagent-driven-development](https://github.com/obra/superpowers/blob/main/skills/subagent-driven-development/SKILL.md)：控制者为每项任务构造 context 并委派新的实现 sub-agent；每项任务做规格与质量评审，最后做整体评审。图表示该 skill 的具体工作流，因此实现者标为新 context，不把这一限制推广到所有产品的 sub-agent。
- [Superpowers executing-plans](https://github.com/obra/superpowers/blob/main/skills/executing-plans/SKILL.md)：这是当前会话自行逐项执行的另一条路径，不应与逐任务启动 sub-agent 混为一谈。本图只画 subagent-driven-development。
- 图将评审中的返工与推进下一项交给主 agent 表示，不展开每次修正、测试命令与最终分支收尾。Skill 是协作约定，实际启动与隔离由宿主 harness 提供。
