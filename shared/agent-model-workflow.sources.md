# Model-authored review workflow

- 类型：Flowchart，无匹配的附加 semantic pattern；fit 画布 960 × 640，7 个节点、8 条箭头、1 个陶土色焦点。沿用博客确认的米白、陶土色、系统字体与已有插图的 20px / 16px 字号。
- HTML 为可编辑源文件，经 diagram-design 的 `export_svg.py --system-fonts` 导出 SVG，供文章 4.2 直接导入。无外部大标题，图名居中；HTML 窄屏使用图内滚动，博客图片可点击查看原尺寸。

## 来源与边界

- [DeepSeek Harness workflow tool](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/workflow/tool-workflow/README.md)：模型提交 JavaScript 编排脚本；前台调用等待完成，只把最终结果交给主 agent；可配置后台执行，返回 job 标识并在完成时通知。
- [Workflow capability](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/workflow/workflow/README.md)：`agent()` 委派子任务，`parallel()` / `pipeline()` 组织执行，脚本返回 JSON 值。子任务可返回文本或经 schema 校验的结构化结果。
- 图是一个可按这些接口实现的 code review 示例，不是官方预置流程或完整架构；正确性、安全性、测试覆盖三个维度及筛选问题的汇总逻辑由示例脚本定义。
- 图示前台结果路径；后台投递、失败分支、脚本权限、并发上限与资源清理留在运行时，不展开。没有宣称此流程自动具备进程重启恢复能力，也没有保证审查结果正确或完整。
- 并行执行不代表共享 context；主 agent 收到脚本返回值，不逐项携带子任务的完整工具轨迹。运行时与脚本的调度职责合并表达在箭头与汇总节点中，避免增加实现细节。
