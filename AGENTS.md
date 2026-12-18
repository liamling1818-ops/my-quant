# AGENTS.md — my_quant 项目交接与 AI 助手工作指南

> 当你在新设备打开本仓库并开启新对话时，AI 助手请**第一时间阅读本文件与 `.agents/skills/my-quant-tutor/SKILL.md`**，以恢复完整的教学进度、用户偏好与项目架构上下文。

## 快速恢复上下文必读文件
1. **导师记忆与规则**：`.agents/skills/my-quant-tutor/SKILL.md`
2. **课程大纲与实时进度**：`learning/00_syllabus_and_progress.md`
3. **系统技术架构**：`learning/notes/01_system_architecture.md`
4. **金融概念词典**：`learning/glossary.md`
5. **CNEquity 表结构与流向图**：`learning/notes/05_cnequity_schema_diagram.md`

## 核心约定
- 数据源只使用 **CNEquity（历史盘后本地数据湖） + tdxAIDATA（通达信官方盘中实时/分钟线）**，不要重新引入 AKShare / BaoStock。
- 严禁提交 `.env` 或任何真实 API Token。
- 讲金融与量化知识时保持**通俗大白话 + A 股个股举例**，边学边分层写代码，并同步更新 `learning/` 下的笔记与进度表。
