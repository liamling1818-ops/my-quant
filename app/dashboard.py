"""my_quant v2.0 双工作区主入口（app/dashboard.py）.

架构严格解耦：
- 本文件仅负责导航路由与后台情绪定时调度启动；
- 所有核心逻辑封装在 `data_provider/`、`quant/`、`monitor/`、`ai/` 纯 Python 引擎层，
  未来可零改动无缝加壳 FastAPI + React。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from ai.provider_runtime import load_ai_settings
from app.views.emotion_review_journal import render_emotion_review_journal
from app.views.live_screener_watch import render_screener_and_watch
from app.views.research_hub import render_research_hub
from app.views.settings_ai import render_ai_settings
from monitor.emotion_archive import start_background_emotion_scheduler

st.set_page_config(
    page_title="my_quant v2.0 · 量化研究与短线实战工作台",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 启动轻量后台 6 时点情绪快照 & 15:35 收盘归档线程（幂等防重）
start_background_emotion_scheduler()

with st.sidebar:
    st.markdown("## 📈 `my_quant` v2.0")
    st.caption("CNEquity 10年数据湖 · tdxAIDATA 实时引擎")
    st.divider()

    workspace = st.radio(
        "选择工作区",
        options=[
            "📡 实战：策略选股 & 实时盯盘",
            "📊 实战：6时点情绪 · 复盘 · 日志",
            "🔬 研究：时光机选股 & 10年回测",
            "🤖 系统：接入 AI（本地 / API）",
        ],
        index=0,
    )

    st.divider()
    ai_cfg = load_ai_settings()
    st.caption(
        f"🧠 当前 AI：`{ai_cfg.get('provider')}` "
        f"{'✅' if ai_cfg.get('verified') else '⚠️待测试'}"
    )
    st.caption("🕒 盘中 6 时点情绪后台定时：已开启")
    st.caption("🔒 交易日志：纯本机隔离，绝不发 AI")

if workspace == "📡 实战：策略选股 & 实时盯盘":
    render_screener_and_watch()
elif workspace == "📊 实战：6时点情绪 · 复盘 · 日志":
    render_emotion_review_journal()
elif workspace == "🔬 研究：时光机选股 & 10年回测":
    render_research_hub()
elif workspace == "🤖 系统：接入 AI（本地 / API）":
    render_ai_settings()
