# Always-on execution cycle

- 类型：Flowchart，doc-inline 画布 960 × 600，5 个节点、5 条箭头、1 个陶土色焦点。沿用博客米白、陶土色与系统字体，无外部大标题，图名居中。
- HTML 为可编辑源文件，经 diagram-design 的 `export_svg.py --system-fonts` 导出 SVG，供文章 4.1 直接导入；没有额外 PNG 或预览文件需要保留。
- 图依据 Grok Bot 讲义抽象执行周期，不代表完整产品架构。将事件筛选、会话路由与排队并入唤醒步骤，将工具调用和 helper 并入 agent loop；省略并发、重试、投递和故障恢复细节。
- [How always-on agents work](https://drive.google.com/file/d/1b8WiBk_lcB3ue-jZMLijSUMLj6SDiF6Z/view)，Lee Robinson，Stanford CS146S，2026-10-08：第 14–17 页区分 triggers、按轮运行的 agent 进程、空闲休眠的云端电脑和始终保留的服务端状态；第 20 页说明每一步写入数据库。图中保存节点表示持久化与后续安排，不表示仅在本轮结束时保存。
- 同一讲义第 24 页说明 SendToUser 与静默执行，第 29 页说明主 agent 委派耗时任务给 helper 并继续与用户交流。这些内容在正文简述，不额外加入本图。讲义含未来计划声明，正文将其归因于讲义中的设计。
- “等待”表示本轮执行结束，系统保留状态等待后续信号，无需持续调用模型；完成或取消的任务记录为结束，下一次信号可以启动其他任务。Session 不等于完整 context 常驻窗口，每轮按需组装有限 context。
