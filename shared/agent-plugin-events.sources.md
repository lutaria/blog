# Plugin coordination through session events

- 类型：Architecture，无匹配的附加 semantic pattern；doc-inline 画布 960 × 600，6 个节点、6 条箭头、1 个陶土色焦点。沿用博客米白、陶土色、系统字体与现有插图字号，无外部大标题，图名居中。
- HTML 是可编辑源文件，经 diagram-design 的 `export_svg.py --system-fonts` 导出 SVG，供文章 4.3 直接导入。HTML 窄屏在图内滚动，博客插图沿用点击查看原尺寸的组件。

## 来源

- [DeepSeek Harness architecture](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/architecture.md)：Session 事件是可持久保存的事实；Agent 与 capability 事件提供运行时扩展点，不能将所有事件都等同于 event sourcing。
- [Session package](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/core/session/README.md)：Session 是追加式事件日志；`append()` 提交事件并通知观察者，持久化插件订阅 `session/event` 保存日志；未装载后端时日志仅在内存中。需要落盘保证时必须等待 durability checkpoint，不把图中的“追加”当成同步落盘。
- [Session projection](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/session/session-projection/README.md)：领域注册同步投影，按已提交事件计算状态，消费者通过所属领域服务读取，界面载体获取快照与变更通知。恢复时可重放历史，也可从 checkpoint 加速恢复。
- [Goal service](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/goal/goal/README.md)：`goal/change` 保存目标状态快照，目标投影折叠状态变更与已进入历史的 goal round 消息；自动续轮是否 armed 属于进程内状态，不在事件日志中持久化。
- [Goal round driver](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/goal/goal-round-driver/README.md)：消费目标状态及运行时状态，在空闲、已启用续轮且未达到上限时调度下一轮；恢复历史不会自动重新启用续轮。

## 简化边界

- 图以“更新目标”说明角色之间的信息流，画的不是所有插件都必须经过的消息总线。Session、投影注册表与日志恢复的具体实现被合并成逻辑节点。
- 目标状态投影由 Goal 服务注册，它不是另一个独立业务插件；图将写入事实与派生状态拆开以解释 event sourcing。续轮插件实际通过 Goal 服务接口读取状态，不直接读取另一插件的内部变量。
- `goal/change` 是示例事件；已用轮数还根据进入历史的续轮消息计算，图中未列举全部事件类型。日志保存事实记录，部分事件携带完整状态快照，而非强制只记录字段差量。
- 持久化插件表示存储及恢复路径，恢复会话时历史不会被当成新的实时 `session/event` 重新广播。投影通过历史重放或 checkpoint 恢复，不重新执行历史工具副作用。
- 图省略直接服务调用、即时 hooks、模型调用与下一轮执行回路；“读取目标”不意味着仅靠目标日志就能触发调度，也不意味着所有进程内状态都能从日志恢复。
- 图中箭头是本例的信息流，不是插件通信白名单。正文补充 [scope 的边界](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/core/scope/README.md)：按作用域过滤注册和事件，但实现面向同进程可信插件，不提供沙箱或权限隔离。不能把该设计描述为所有插件实际互相广播，也不能把图误读为强制的模块访问边界。
