# Multica team coordination

- 类型：Architecture，fit 画布 960 × 736，6 个节点、9 条箭头、1 个陶土色焦点。沿用已确认的米白、陶土色和系统字体，无外部大标题，图名居中。
- HTML 是源文件，经 diagram-design 的 `export_svg.py --system-fonts` 导出同名 SVG，文章 3.3 直接导入。

## 设计依据

- 用户指定团队角色：Lead、Deep-researcher、Planner、Executor；角色可使用不同 harness、模型和初始提示词，团队提示词让 Lead 协调，用户只与 Lead 交流。图将其作为一套示例配置，不写成作者已经实际部署的经历，也不宣称是 Multica 的内置角色。
- [Multica squads](https://multica.ai/docs/squads)：squad 有一个 leader，成员可有不同职责；团队提示词含路由、协作规范与背景，并提供给 leader。Leader 通过 issue 评论委派成员，成员写回进度后可再次触发 leader。
- [Multica agents](https://multica.ai/docs/agents)：每个 agent 的职责与 instructions、runtime、编码工具、模型和 skills 可独立配置；agent 是可复用配置，不是永久运行的进程。
- [How Multica works](https://multica.ai/docs/how-multica-works)：通过 issue 与 run 连接工作和实际执行，进度与结果回写原 issue。

## 语义边界

- 本图展示逻辑协作，不是网络调用或部署拓扑。箭头表示通过 Multica 任务评论和执行记录委派、回传结果，不表示 Lead 直接使用宿主的 sub-agent 工具启动团队成员。
- 用户仅与 Lead 交流是这套示例的交互约定，Multica 本身仍支持直接联系其他 agent。
- L / R / P / E 标识各角色独立的配置项，不是具体产品名或模型版本，也不要求四组配置的每一项都必须互不相同。
- 每个角色的 context 分别维护；不同角色不自动共享完整会话。Lead 按需协调，三条成员分支不表示必然并行，也不规定调研、规划、执行只能各发生一次。
- 当前图只表现用户指定的四个角色，省略团队内进一步委派与 sub-agent、反复修订计划，以及底层部署和执行架构的细节。
