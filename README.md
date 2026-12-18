# my_quant — A 股个人量化研究与 AI 辅助工具

从零分层搭建的个人 A 股量化系统（边学量化金融知识、边做工程落地），内置完整的学习笔记与 AI 导师记忆 Skill，支持随时换设备无缝继续。

## 5 层技术架构
1. **`data_provider/`（已完成）**：纯净双引擎 —— `CNEquity`（本地 Parquet+DuckDB 数据湖，盘后历史与严谨回测） + `tdxAIDATA`（通达信官方接口，盘中实时快照与分钟线择时）。
2. **`storage/`（已完成）**：SQLite 单文件本地数据库，支持多粒度 `freq` 扩展、增量更新与除权除息自动校验。
3. **`quant/`（下一阶段）**：技术形态与因子库、多流派选股策略、A 股仿真回测引擎、独立风控层。
4. **`ai/`（规划中）**：可插拔 AI 投研简报、公告/新闻舆情打分与财报排雷（支持免费 Gemini / 本地 Ollama）。
5. **`app/`（规划中）**：纯 Python Streamlit 交互式看板 + 每日收盘自动选股推送。

## 换新设备 3 步一键恢复指南

```bash
# 1. 克隆仓库并重建 Python 虚拟环境
git clone https://github.com/liamling1818-ops/my-quant.git
cd my-quant
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 初始化本地环境变量（填入你的通达信 TDX_AIDATA_TOKEN）
cp .env.example .env

# 3. 1 分钟重建 CNEquity 本地演示数据湖（3年历史 + 复权因子）
cne init --profile demo --research \
  --config-out data/cnequity/cnequity.toml \
  --data-root data/cnequity-demo
```

> **在新设备恢复 AI 导师记忆**：打开 Antigravity（或 Cursor / Claude Code）加载本仓库后，直接说一句：**“读取 `.agents/skills/my-quant-tutor/SKILL.md` 和 `learning/00_syllabus_and_progress.md`，接着教我下一步”**，即可 100% 无缝接续进度！
