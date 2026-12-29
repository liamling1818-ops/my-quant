# AGENTS.md — my_quant 项目交接与 AI 助手工作指南

> 当你在新设备打开本仓库并开启新对话时，AI 助手请**第一时间阅读本文件、`.agents/skills/my-quant-tutor/SKILL.md` 与 `.agents/skills/live-trading-copilot/SKILL.md`**，以跨设备 100% 恢复完整的教学进度、盘中看盘战情格式、策略架构与当日盘前/盯盘状态。

## 快速恢复上下文必读文件
1. **导师记忆与规则**：`.agents/skills/my-quant-tutor/SKILL.md`
2. **盘中实时盯盘副驾驶 Skill（看盘必读）**：`.agents/skills/live-trading-copilot/SKILL.md`（附随 0 积分全维采集脚本 `.agents/skills/live-trading-copilot/scripts/live_snapshot.py`）
3. **跨设备同步的交易状态文件（随 Git 同步，不含密钥）**：
   - 盘前战略与板块锚定：`state/premarket_anchor_plan.json`
   - 个人 AI 盯盘队列镜像：`state/watch_radar_queue.json`（换设备 `git pull` 后启动工作台或调用 `watchlist_bus` 时自动无损恢复进本机 SQLite）
4. **课程大纲与实时进度**：`learning/00_syllabus_and_progress.md`
5. **系统技术架构**：`learning/notes/01_system_architecture.md`
6. **金融概念词典**：`learning/glossary.md`
7. **CNEquity 表结构与流向图**：`learning/notes/05_cnequity_schema_diagram.md`
8. **因子研究总库 & 注册表**：`learning/notes/11_factor_catalog_and_v26_research.md`、`quant/factor_catalog.json`

## 核心约定
- 数据源只使用 **CNEquity（历史盘后本地数据湖） + tdxAIDATA（通达信官方盘中实时/分钟线） + 腾讯免费 0 积分盘口**，不要重新引入 AKShare / BaoStock。
- 严禁提交 `.env` 或任何真实 API Token；仅将非私密的盘前策略与盯盘队列镜像放在 `state/` 目录下随 Git 跨设备同步。
- 讲金融与量化知识时保持**通俗大白话 + A 股个股举例**，边学边分层写代码，并同步更新 `learning/` 下的笔记与进度表。
- **盘中看盘输出铁律**：遵循 `live-trading-copilot` Skill —— 零幻觉全维采集、历史 K 线×分时均线 6 点位精准定价、触发即置顶喊明确操作建议、越到盘中信息越极简（10~15 行作战电报模式）。
- **因子沉淀铁律**：每次讨论、提出、验证或新增量化因子（无论已落地 `active` 还是待测试 `candidate`），必须同步记录到 `learning/notes/11_factor_catalog_and_v26_research.md` 与 `quant/factor_catalog.json`（含公式、交易直觉、参数与寻优网格），方便后续统一做单因子 IC 与分层回测研究。
