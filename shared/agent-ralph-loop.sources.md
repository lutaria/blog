# Ralph loop

- 类型：Flowchart，fit 画布 960 × 464，4 个节点、5 条箭头、1 个陶土色焦点。沿用博客米白、陶土色与系统字体，无外部大标题，图名居中。
- HTML 为可编辑源文件，经 diagram-design 的 `export_svg.py --system-fonts` 导出 SVG，供文章 3.1 导入。
- [Ralph README](https://github.com/snarktank/ralph)：每轮新实例、干净 context；通过任务记录、进度文件、代码与 Git 记录交接。本文示意图将文件名简化为 `prd.md`、`progress.md`，与正文保持一致。Agent 选择最高优先级的未完成任务并实施检查。
- [ralph.sh](https://github.com/snarktank/ralph/blob/main/ralph.sh)：shell 逐轮启动编码工具，读取输出中的完成信号或在达到迭代上限后退出。图中菱形位于 agent 返回之后，表示外层循环的退出判断，不表示每次模型调用都检查任务完成。
- 达到迭代上限仅代表停止，不等于全部任务验收成功。虚线表示记录回写，实线表示读取与控制流程。
