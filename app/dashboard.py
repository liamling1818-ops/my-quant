"""A 股全市场题材轮动选股 & 次日竞价/盘中实时盯盘工作台（纯 Python Streamlit + Plotly）.

设计边界：
- 完全独立于 `quant/` 量化回测板块，专注“盘后热点题材/强股/断板选股 + 消息面催化 + 次日实时盯盘排行”。
- 私人主观策略隔离在 `custom_strategies/` 中，绝不污染项目核心库。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from ai.guru_analyzer import (
    extract_entities_from_review,
    fetch_public_article,
    is_llm_configured,
    load_guru_reviews,
    save_guru_review,
    summarize_with_llm,
)
from custom_strategies.my_market_view import get_available_screeners
from custom_strategies.protocol import DailyWatchPlan, SectorWatchItem, StockWatchItem
from monitor.data_service import MonitorDataService
from monitor.live_radar import LiveMonitorRadar
from monitor.market_scanner import ALL_LAKE_CONFIG, AllMarketThemeScanner
from monitor.news_service import (
    fetch_sina_live_news,
    load_manual_catalyst,
    match_news_by_keywords,
    save_manual_catalyst,
)
from monitor.plan_store import load_watch_plan, save_watch_plan
from monitor.sector_catalog import DEFAULT_CATALOG
from monitor.zt_summary import (
    STANDARD_THEMES,
    build_daily_zt_summary,
    build_weekly_zt_rotation,
    delete_theme_override,
    load_theme_overrides,
    save_theme_override,
)

st.set_page_config(
    page_title="A 股全市场选股与实时盯盘工作台",
    page_icon="📡",
    layout="wide",
)


@st.cache_resource
def get_services():
    svc = MonitorDataService()
    radar = LiveMonitorRadar(svc)
    scanner = AllMarketThemeScanner(ALL_LAKE_CONFIG)
    return svc, radar, scanner


svc, radar, scanner = get_services()
screeners = get_available_screeners()
manual_cat = load_manual_catalyst()
manual_kws: list[str] = manual_cat.get("focus_keywords", [])
saved_plan = load_watch_plan()

# ==================== 左侧边栏：全局状态与控制台 ====================
with st.sidebar:
    st.title("📡 选股盯盘控制台")
    selected_strategy_name = st.selectbox(
        "私人盯盘打分策略（custom_strategies/）",
        options=list(screeners.keys()),
    )
    screener = screeners[selected_strategy_name]
    st.caption(screener.description)

    st.divider()
    st.subheader("1. 全市场数据湖状态")
    if scanner.is_lake_ready():
        st.success("✅ 全 A 股本地数据湖已就绪（0 积分扫描）")
    else:
        st.warning("⏳ 全 A 股本地数据湖正在初始化，请稍候片刻再点击扫描。")

    st.divider()
    st.subheader("2. 当前《明日观察计划》")
    if saved_plan:
        st.info(
            f"📅 计划日期：`{saved_plan.plan_date}`\n\n"
            f"🔥 观察题材：{len(saved_plan.sectors)} 个\n\n"
            f"🎯 盯盘标的：{sum(1 for s in saved_plan.stocks if s.enabled)} 只\n\n"
            f"🕒 更新时间：{saved_plan.created_at}"
        )
    else:
        st.warning("暂无观察计划，请在「🔥 全市场选股雷达」一键生成并保存。")

    st.divider()
    st.subheader("3. 当前手动催化关键词")
    if manual_kws:
        st.success(" / ".join(manual_kws))
    else:
        st.caption("尚未输入晚间催化关键词，可在「📰 消息面与催化」页添加。")


# ==================== 主区：5 个实战页签 ====================
tab_live, tab_zt, tab_scan, tab_news, tab_chart = st.tabs(
    [
        "🚨 实时盯盘中心（竞价/盘中）",
        "📋 涨停原因与梯队复盘",
        "🔥 全市场题材 & 强股/断板选股",
        "📰 消息面与晚间催化（A+B）",
        "📈 K 线与计划线看盘",
    ]
)

# ------------------------------------------------------------------
# Tab 1: 实时盯盘中心
# ------------------------------------------------------------------
with tab_live:
    c_h1, c_h2 = st.columns([3, 1])
    with c_h1:
        st.subheader("次日集合竞价 & 盘中实时盯盘雷达")
    with c_h2:
        do_refresh = st.button("⚡ 立即刷新实时行情", type="primary", width="stretch")

    if manual_kws:
        st.info(f"⭐ **当前置顶催化关键词**：`{' 、 '.join(manual_kws)}`（命中标的与板块将自动高亮加权）")

    if do_refresh or "live_data" not in st.session_state:
        with st.spinner("正在批量拉取通达信实时快照（1 次请求，省积分）..."):
            st.session_state["live_data"] = radar.refresh(
                saved_plan, screener, DEFAULT_CATALOG, manual_keywords=manual_kws
            )
            st.session_state["live_time"] = datetime.now().strftime("%H:%M:%S")

    live = st.session_state.get("live_data")
    if live:
        st.caption(
            f"最近刷新时间：`{st.session_state.get('live_time', '-')}` ｜ "
            f"市场情绪：**{live['market_label']}**（情绪分 `{live['market_mood_score']}`，宽基均值 `{live['market_avg_pct']:+.2f}%`）"
        )

        # 大盘 5 宽基风向条
        mkt_df = live["market_df"]
        if not mkt_df.empty:
            cols = st.columns(len(mkt_df))
            for col, (_, row) in zip(cols, mkt_df.iterrows()):
                col.metric(
                    label=row["指数ETF"],
                    value=f"{row['现价']:.3f}",
                    delta=f"{row['涨跌幅(%)']:+.2f}%",
                    delta_color="inverse",
                )

        st.divider()
        st.markdown("### 🏆 观察池实时关注度排行（按综合关注度降序）")
        watch_df = live["watch_df"]
        if watch_df.empty:
            st.info("暂无盯盘标的。请切到「🔥 全市场题材 & 强股/断板选股」挑好标的并保存为明日计划。")
        else:
            st.dataframe(
                watch_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "关注度": st.column_config.ProgressColumn(
                        "关注度", min_value=0, max_value=100, format="%.1f"
                    ),
                    "现价": st.column_config.NumberColumn(format="%.2f"),
                    "涨跌幅(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                    "竞价/开盘(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                    "主动买盘(%)": st.column_config.NumberColumn(format="%.1f%%"),
                },
            )

        st.divider()
        st.markdown("### 🔥 当日板块实时热度排行（基础行业 ETF + 你的主线题材指数）")
        sec_df = live["sector_df"]
        if not sec_df.empty:
            st.dataframe(
                sec_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "热度分": st.column_config.ProgressColumn(
                        "热度分", min_value=0, max_value=100, format="%.1f"
                    ),
                    "涨跌幅(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                    "竞价/开盘(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                    "涨速(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                    "主动买盘(%)": st.column_config.NumberColumn(format="%.1f%%"),
                },
            )

# ------------------------------------------------------------------
# Tab 2: 每日热门板块墙 + 分板块独立趋势小图 + 单日涨停梯队复盘
# ------------------------------------------------------------------
with tab_zt:
    st.subheader("一周板块热度与情绪周期追踪 · 4 维逐日判定（高度 / 占比 / 掉队率 / 核心反包）")

    r_c1, r_c2, r_c3 = st.columns([1, 1, 2])
    rot_days = r_c1.slider("观察最近几个交易日", 3, 7, 5)
    rot_top_n = r_c2.slider("跟踪 Top 几个主线趋势", 4, 12, 8)
    load_rot_btn = r_c3.button("🔄 刷新板块情绪与趋势", type="primary", width="stretch")

    rot_cache_key = f"v5_{rot_days}_{rot_top_n}"
    if (
        load_rot_btn
        or "zt_rotation_res" not in st.session_state
        or st.session_state.get("zt_rotation_key") != rot_cache_key
    ):
        with st.spinner(f"正在按 4 维情绪周期、龙头与亏钱效应分析最近 {rot_days} 个交易日..."):
            st.session_state["zt_rotation_res"] = build_weekly_zt_rotation(
                days=rot_days,
                top_n=rot_top_n,
                manual_keywords=manual_kws,
            )
            st.session_state["zt_rotation_key"] = rot_cache_key

    rot_res = st.session_state.get("zt_rotation_res") or {}
    if "error" in rot_res:
        st.warning(rot_res["error"])
    elif rot_res and not rot_res["share_df"].empty:
        share_df = rot_res["share_df"]
        hover_map = rot_res["hover_map"]
        stage_map = rot_res["stage_map"]
        stage_path_map = rot_res["stage_path_map"]
        short_dates = rot_res["short_dates"]
        daily_leaders = rot_res.get("daily_market_leaders", {})
        daily_top = rot_res["daily_top_boards"]
        daily_weak = rot_res.get("daily_weak_boards", {})
        mkt_totals = rot_res["market_zt_totals"]

        # ---------- 视图 1：每日市场空间高标 + 当日最强 2 板块(龙1/2/3) + 当日最弱 2 板块 ----------
        st.markdown("#### 1️⃣ 每日复盘墙：空间高标 + 🏆最强 2 板块（龙1/2/3） + 🧊最弱 2 板块（跌停/大面避雷）")
        day_cols = st.columns(len(short_dates))
        for col, d_short in zip(day_cols, short_dates):
            with col:
                tot_zt = mkt_totals.get(d_short, 0)
                st.markdown(f"**📅 {d_short}**（涨停 {tot_zt} 家）")

                # A. 当日全市场空间总高标
                leaders = daily_leaders.get(d_short, [])
                if leaders:
                    leader_lines = "".join(
                        f"<div style='font-size:12px; margin-top:2px;'>"
                        f"<b>{ld['name']}</b> <span style='color:#b45309; font-weight:700;'>{ld['lbc']}连板</span>"
                        f"({ld['style_tag']}) · <span style='color:#4b5563;'>{ld['theme']}</span></div>"
                        for ld in leaders
                    )
                    st.markdown(
                        f"<div style='padding:6px 8px; margin-bottom:8px; border-radius:6px; "
                        f"background:rgba(245,158,11,0.12); border-left:4px solid #f59e0b;'>"
                        f"<div style='font-size:11px; font-weight:700; color:#b45309;'>👑 市场空间高标</div>"
                        f"{leader_lines}</div>",
                        unsafe_allow_html=True,
                    )

                # B. 当日最强 2 个板块（赚钱效应）
                boards = daily_top.get(d_short, [])[:2]
                for b_idx, b in enumerate(boards):
                    bar_pct = min(100, int(b["share"] * 2.5))
                    border_color = "#dc2626" if b_idx == 0 else "#ef4444"
                    bg_color = "rgba(220,38,38,0.10)" if b_idx == 0 else "rgba(239,68,68,0.05)"
                    crown = "🏆 " if b_idx == 0 else "🔥 "

                    dragons = b.get("dragons", [])
                    dragon_html = "".join(
                        f"<div style='font-size:11px; color:#374151; line-height:1.45;'>"
                        f"{dg['rank_label']} <b>{dg['name']}</b> ({dg['lbc']}板·{dg['style_tag']})</div>"
                        for dg in dragons
                    )
                    st.markdown(
                        f"<div style='padding:6px 8px; margin-bottom:6px; border-radius:6px; "
                        f"background:{bg_color}; border-left:4px solid {border_color};'>"
                        f"<div style='display:flex; justify-content:space-between; font-size:13px; font-weight:700;'>"
                        f"<span>{crown}{b['theme']}</span><span>{b['stage']}</span></div>"
                        f"<div style='background:#e5e7eb; height:4px; border-radius:3px; margin:4px 0 5px 0;'>"
                        f"<div style='background:{border_color}; width:{bar_pct}%; height:4px; border-radius:3px;'></div></div>"
                        f"{dragon_html}</div>",
                        unsafe_allow_html=True,
                    )

                # C. 当日最弱 2 个板块（亏钱效应：跌停 + 绿盘 > 5%）
                weak_boards = daily_weak.get(d_short, [])[:2]
                for wb in weak_boards:
                    dt_badge = f"跌停{wb['dt_cnt']}家 / " if wb["dt_cnt"] > 0 else ""
                    st.markdown(
                        f"<div style='padding:5px 8px; margin-bottom:5px; border-radius:6px; "
                        f"background:rgba(22,163,74,0.08); border-left:4px solid #16a34a;'>"
                        f"<div style='display:flex; justify-content:space-between; font-size:12px; font-weight:700; color:#15803d;'>"
                        f"<span>🧊 {wb['theme']}</span><span>{dt_badge}大面{wb['big_drop_cnt']}家</span></div>"
                        f"<div style='font-size:11px; color:#4b5563; margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;'>"
                        f"{wb['top_losers']}</div></div>",
                        unsafe_allow_html=True,
                    )

        st.divider()

        # ---------- 视图 2：分板块独立迷你趋势卡片（每行 4 个独立小图，绝不交叉！） ----------
        st.markdown("#### 2️⃣ 各主线独立趋势追踪（一板块一小图，零交叉；悬停看当天涨停股、反包与掉队率）")
        y_max = max(float(share_df.values.max()) * 1.15, 25.0)
        themes_list = list(share_df.index)
        cols_per_row = 4

        for row_start in range(0, len(themes_list), cols_per_row):
            grid_cols = st.columns(cols_per_row)
            batch = themes_list[row_start : row_start + cols_per_row]
            for col, theme_label in zip(grid_cols, batch):
                vals = list(share_df.loc[theme_label])
                latest_stage = stage_map.get(theme_label, "")
                # 根据最新阶段选配色：高潮/强启动红，回流/发酵橙，分歧蓝，退潮灰
                if "高潮" in latest_stage or "启动" in latest_stage:
                    line_color, fill_color = "#ef4444", "rgba(239, 68, 68, 0.16)"
                elif "回流" in latest_stage or "发酵" in latest_stage:
                    line_color, fill_color = "#f97316", "rgba(249, 115, 22, 0.16)"
                elif "分歧" in latest_stage:
                    line_color, fill_color = "#3b82f6", "rgba(59, 130, 246, 0.14)"
                else:
                    line_color, fill_color = "#6b7280", "rgba(107, 114, 128, 0.12)"

                fig_mini = go.Figure(
                    go.Scatter(
                        x=short_dates,
                        y=vals,
                        mode="lines+markers",
                        fill="tozeroy",
                        fillcolor=fill_color,
                        line=dict(width=2.5, color=line_color, shape="spline", smoothing=0.5),
                        marker=dict(size=7, color=line_color),
                        customdata=hover_map[theme_label],
                        hovertemplate="%{customdata}<extra></extra>",
                    )
                )
                fig_mini.update_layout(
                    title=dict(
                        text=f"<b>{theme_label}</b>  {latest_stage}",
                        font=dict(size=13),
                        x=0.02,
                        y=0.92,
                    ),
                    height=185,
                    margin=dict(l=8, r=8, t=34, b=22),
                    yaxis=dict(range=[0, y_max], showticklabels=False, showgrid=False, zeroline=False),
                    xaxis=dict(showgrid=False, tickfont=dict(size=10)),
                    showlegend=False,
                )
                with col:
                    st.plotly_chart(fig_mini, width="stretch", config={"displayModeBar": False})
                    st.caption(stage_path_map.get(theme_label, ""))

        # ---------- 视图 3：5 日情绪演变路径总表 ----------
        with st.expander("🧭 查看全部主线 5 日情绪演变路径汇总表"):
            st.dataframe(
                rot_res["rotation_summary_df"],
                width="stretch",
                hide_index=True,
                column_config={
                    "最新占比(%)": st.column_config.ProgressColumn(
                        "最新占比(%)", min_value=0, max_value=35, format="%.1f%%"
                    ),
                    "5日峰值(%)": st.column_config.NumberColumn(format="%.1f%%"),
                },
            )

        # ---------- 视图 4：下拉选项式个股主线纠偏（严格限制在标准主线选项内） ----------
        with st.expander("✏️ 纠偏个股主线归属（下拉选项模式，改完立即重算整周图表）"):
            ov_c1, ov_c2, ov_c3 = st.columns([1.2, 1.5, 1])
            ov_code = ov_c1.text_input(
                "输入 6 位股票代码",
                placeholder="如 002432 / 600797",
                key="ov_code_input",
            ).strip()
            ov_theme = ov_c2.selectbox(
                "选择归属的标准主线（仅限系统选项）",
                options=STANDARD_THEMES,
                key="ov_theme_select",
            )
            if ov_c3.button("💾 保存纠偏并重算", type="primary", width="stretch"):
                if len(ov_code) == 6 and ov_code.isdigit():
                    save_theme_override(ov_code, ov_theme)
                    st.session_state.pop("zt_rotation_res", None)
                    st.session_state.pop("zt_summary_res", None)
                    st.success(f"已将 `{ov_code}` 归入 `{ov_theme}`，正在重算图表...")
                    st.rerun()
                else:
                    st.error("请输入正确的 6 位数字股票代码。")

            current_ovs = load_theme_overrides()
            if current_ovs:
                st.caption("当前已生效的人工纠偏（最高优先级）：")
                ov_rows = [{"代码": k, "指定主线": v} for k, v in current_ovs.items()]
                st.dataframe(pd.DataFrame(ov_rows), width="stretch", hide_index=True)
                del_c1, del_c2 = st.columns([2, 1])
                del_code = del_c1.selectbox(
                    "选择要恢复自动归类的股票",
                    options=list(current_ovs.keys()),
                    key="ov_del_select",
                )
                if del_c2.button("🗑️ 恢复自动归类", width="stretch"):
                    delete_theme_override(del_code)
                    st.session_state.pop("zt_rotation_res", None)
                    st.session_state.pop("zt_summary_res", None)
                    st.rerun()

    st.divider()
    st.subheader("单日涨停原因总结与连板梯队明细（东方财富涨停池 + 通达信官方归因）")

    z_c1, z_c2 = st.columns([2, 1])
    zt_date_input = z_c1.text_input(
        "查询交易日（留空自动取最近有效交易日，格式 YYYY-MM-DD）",
        value="",
        placeholder="例如 2026-12-18，留空默认最近交易日",
    ).strip()
    load_zt_btn = z_c2.button("🔄 拉取该日涨停复盘", type="primary", width="stretch")

    if load_zt_btn or "zt_summary_res" not in st.session_state:
        with st.spinner("正在融合东方财富涨停池与通达信官方涨停原因..."):
            st.session_state["zt_summary_res"] = build_daily_zt_summary(
                trade_date=zt_date_input or None,
                manual_keywords=manual_kws,
            )

    zt_res = st.session_state.get("zt_summary_res") or {}
    if "error" in zt_res:
        st.warning(zt_res["error"])
    elif zt_res:
        st_info = zt_res["stats"]
        st.caption(f"复盘交易日：**`{zt_res['trade_date']}`**（数据 100% 源自东财公开涨停池 + 通达信官方归因）")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("涨停总家数(非ST)", f"{st_info['total_zt']} 家")
        m2.metric("连板股家数(≥2板)", f"{st_info['lianban_cnt']} 家")
        m3.metric("空间最高连板", f"{st_info['max_streak']} 连板")
        m4.metric("一字顶死", f"{st_info['yizi_cnt']} 家")
        m5.metric("全市场总封单", f"{st_info['total_fund_yi']:.2f} 亿")

        st.divider()
        st.markdown("### 1️⃣ 按主线题材分组 · 涨停梯队总结")
        tg_df = zt_res["theme_group_df"]
        if not tg_df.empty:
            st.dataframe(
                tg_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "板块总封单(亿)": st.column_config.NumberColumn(format="%.2f"),
                },
            )

        st.divider()
        st.markdown("### 2️⃣ 涨停个股原因与封板强度明细（点击「主线归类」单元格可直接下拉修改）")
        dt_df = zt_res["detail_df"]
        if not dt_df.empty:
            # 3 个并排筛选项：主线归类 + 板数 + 板型
            f_c1, f_c2, f_c3 = st.columns(3)

            all_th_set = sorted(
                {str(v).strip() for v in dt_df["主线归类"].dropna().tolist() if str(v).strip()}
            )
            picked_theme_f = f_c1.selectbox(
                "按主线归类筛选",
                options=["全部主线"] + all_th_set,
                key="zt_filter_theme",
            )

            board_nums = sorted(dt_df["连板"].dropna().astype(int).unique().tolist(), reverse=True)
            board_opts = ["全部板数", "2连板及以上"] + [f"{n}板" for n in board_nums]
            picked_board_f = f_c2.selectbox(
                "按板数筛选",
                options=board_opts,
                key="zt_filter_board",
            )

            # 板型按大类归类筛选（兼容“烂板回封(炸5)”等带次数的标签）
            style_opts = ["全部板型", "一字板", "早盘秒板", "换手封板", "分歧回封", "烂板回封", "T字/一字回封", "尾盘板"]
            picked_style_f = f_c3.selectbox(
                "按板型筛选",
                options=style_opts,
                key="zt_filter_style",
            )

            show_dt = dt_df.copy()
            if picked_theme_f != "全部主线":
                show_dt = show_dt[show_dt["主线归类"] == picked_theme_f]
            if picked_board_f == "2连板及以上":
                show_dt = show_dt[show_dt["连板"] >= 2]
            elif picked_board_f != "全部板数":
                target_n = int(picked_board_f.replace("板", ""))
                show_dt = show_dt[show_dt["连板"] == target_n]
            if picked_style_f != "全部板型":
                show_dt = show_dt[show_dt["板型"].astype(str).str.startswith(picked_style_f)]

            show_dt = show_dt.reset_index(drop=True)
            st.caption(f"当前筛选命中 **{len(show_dt)}** 只涨停股（双击/点击「主线归类」列即可直接切换标准主线）")

            # 只允许修改“主线归类”列，其它列全部只读
            disabled_cols = [c for c in show_dt.columns if c != "主线归类"]
            edited_zt = st.data_editor(
                show_dt,
                width="stretch",
                hide_index=True,
                disabled=disabled_cols,
                key="zt_detail_editor",
                column_config={
                    "主线归类": st.column_config.SelectboxColumn(
                        "主线归类 ✏️",
                        options=STANDARD_THEMES,
                        required=True,
                    ),
                    "封单(万)": st.column_config.NumberColumn(format="%.1f"),
                    "换手(%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "现价": st.column_config.NumberColumn(format="%.2f"),
                    "涨幅(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                },
            )

            # 检测用户是否在表中直接修改了某只或多只个股的主线
            changed_pairs = []
            for orig_row, new_row in zip(
                show_dt.to_dict(orient="records"),
                edited_zt.to_dict(orient="records"),
            ):
                if orig_row["主线归类"] != new_row["主线归类"]:
                    changed_pairs.append((str(new_row["代码"]), str(new_row["名称"]), str(new_row["主线归类"])))

            if changed_pairs:
                preview_txt = "、".join(f"{nm}({c})→{th}" for c, nm, th in changed_pairs)
                st.info(f"检测到 **{len(changed_pairs)}** 项主线修改：{preview_txt}")
                if st.button("💾 保存表格中的主线修改并重算整周图表", type="primary"):
                    for c, _, th in changed_pairs:
                        save_theme_override(c, th)
                    st.session_state.pop("zt_rotation_res", None)
                    st.session_state.pop("zt_summary_res", None)
                    st.success("已保存修改，正在重算整周图表...")
                    st.rerun()

# ------------------------------------------------------------------
# Tab 3: 全市场涨停热点题材 & 强股/断板雷达 + 大牛复盘提炼
# ------------------------------------------------------------------
with tab_scan:
    st.subheader("全 A 股（除 ST）盘后选股：涨停定主线 → 强股回踩/N字/底部 + 断板低吸")

    # ---------- 新增：大牛复盘提炼模块（放在选股模块内，支持网页读取/粘贴 + 可插拔 AI） ----------
    with st.expander("🧠 大牛复盘提炼（自动读公开网页 / 粘贴淘股吧正文 → 提取主线与标的 / AI 总结）", expanded=False):
        g_u1, g_u2 = st.columns([3, 1])
        guru_url = g_u1.text_input(
            "复盘文章链接（公开网页支持自动抓正文；淘股吧等需登录站点请直接复制正文到下方）",
            placeholder="https://shuo.tgb.cn/shuo/toViewShuo?shuoID=...",
            key="guru_url_input",
        )
        if g_u2.button("🌐 自动读取网页", width="stretch"):
            with st.spinner("正在尝试读取网页正文..."):
                f_res = fetch_public_article(guru_url)
            if f_res.get("ok"):
                st.session_state["guru_title_val"] = f_res.get("title", "")
                st.session_state["guru_body_val"] = f_res.get("text", "")
                st.success(f"抓取成功：《{f_res.get('title', '')}》（共 {len(f_res.get('text', ''))} 字）")
            else:
                st.warning(f_res.get("error", "读取失败"))

        guru_title = st.text_input(
            "大牛 / 标题备注",
            value=st.session_state.get("guru_title_val", ""),
            placeholder="例如：淘股吧XX大佬 12-20 盘后复盘",
            key="guru_title_input",
        )
        guru_body = st.text_area(
            "复盘正文（可直接粘贴）",
            value=st.session_state.get("guru_body_val", ""),
            height=160,
            placeholder="把大牛复盘正文粘贴到这里...",
            key="guru_body_input",
        )

        g_b1, g_b2 = st.columns([1, 1])
        use_ai = g_b1.checkbox(
            "同时调用外部 AI API 总结（需先在 .env 配 LLM_API_KEY）",
            value=is_llm_configured(),
            disabled=not is_llm_configured(),
        )
        if g_b2.button("🔍 提炼主线、标的与核心观点", type="primary", width="stretch"):
            if not guru_body.strip():
                st.error("请先读取网页或粘贴大牛复盘正文。")
            else:
                extracted = extract_entities_from_review(guru_body)
                ai_summary = summarize_with_llm(guru_body) if use_ai else ""
                st.session_state["guru_last_res"] = {
                    "title": guru_title or "未命名大牛复盘",
                    "url": guru_url.strip(),
                    "themes": extracted["themes"],
                    "theme_details": extracted.get("theme_details", []),
                    "stocks": extracted["stocks"],
                    "key_sentences": extracted["key_sentences"],
                    "ai_summary": ai_summary,
                }

        g_res = st.session_state.get("guru_last_res")
        if g_res:
            st.markdown(f"**🎯 识别到的标准主线**：`{' 、 '.join(g_res['themes']) or '未命中'}`")
            if g_res["stocks"]:
                stk_tags = " 、 ".join(f"{s['name']}({s['code']})" for s in g_res["stocks"])
                st.markdown(f"**📌 大牛点名标的（共 {len(g_res['stocks'])} 只）**：{stk_tags}")
            if g_res.get("ai_summary"):
                st.markdown("#### 🤖 AI 结构化总结")
                st.markdown(g_res["ai_summary"])
            elif g_res.get("key_sentences"):
                st.markdown("#### 📝 核心策略观点速览（本地提取）")
                for sent in g_res["key_sentences"]:
                    st.markdown(f"- {sent}")

            act_c1, act_c2 = st.columns(2)
            if act_c1.button("⭐ 将大牛主线与标的加入我的晚间催化", width="stretch"):
                existing_kws = list(manual_kws)
                add_kws = g_res["themes"][:4] + [s["name"] for s in g_res["stocks"][:6]]
                merged_kws = list(dict.fromkeys(existing_kws + add_kws))
                new_note = (manual_cat.get("notes", "") + f"\n[大牛复盘:{g_res['title']}] 主线:{','.join(g_res['themes'][:4])}").strip()
                save_manual_catalyst(", ".join(merged_kws), new_note)
                st.success("已合并进你的晚间催化关键词，全站已自动高亮加权！")
                st.rerun()
            if act_c2.button("💾 归档本篇大牛复盘", width="stretch"):
                save_guru_review(g_res)
                st.success("已保存到本地 data/guru_reviews.json！")

        hist_reviews = load_guru_reviews()
        if hist_reviews:
            st.caption(f"📚 已归档大牛复盘（最近 {len(hist_reviews)} 篇）：")
            for hr in hist_reviews[:5]:
                st.markdown(
                    f"- `{hr.get('saved_at', '')}` **{hr.get('title', '')}** ｜ 主线：`{'、'.join(hr.get('themes', [])[:4])}` ｜ 标的：{len(hr.get('stocks', []))} 只"
                )

    st.divider()

    s_c1, s_c2, s_c3 = st.columns([1, 1, 2])
    recent_zt_days = s_c1.slider("统计近几日涨停定热点题材", 1, 10, 5)
    max_meta_queries = s_c2.slider("通达信归因查询上限（带缓存省积分）", 30, 150, 80, step=10)
    do_full_scan = s_c3.button("🚀 一键扫描全 A 股（除 ST）", type="primary", width="stretch")

    if do_full_scan:
        if not scanner.is_lake_ready():
            st.error("全市场数据湖尚未就绪，请等后台初始化完成后再点扫描。")
        else:
            with st.spinner("正在用本地 DuckDB 扫描全 A 股（除 ST）日线并归因热点题材..."):
                try:
                    st.session_state["scan_res"] = scanner.scan(
                        recent_zt_days=recent_zt_days,
                        manual_keywords=manual_kws,
                        max_meta_queries=max_meta_queries,
                    )
                except Exception as exc:
                    st.error(f"扫描失败：{exc}")

    scan_res = st.session_state.get("scan_res")
    if scan_res and "error" not in scan_res:
        st.success(
            f"扫描完成！最新交易日：`{scan_res['latest_date']}` ｜ "
            f"有效扫描非 ST A 股：**{scan_res['total_stocks_scanned']} 只** ｜ "
            f"当日涨停：**{len(scan_res['zt_today_df'])} 只** ｜ "
            f"连板断板低吸：**{len(scan_res['broken_board_df'])} 只** ｜ "
            f"强股形态命中：**{len(scan_res['strong_pullback_df'])} 只**"
        )

        # 1. 热点题材榜
        st.markdown("### 1️⃣ 近期涨停归因 · 热点主线题材排行")
        ht_df = scan_res["hot_themes_df"]
        if ht_df.empty:
            st.info("近期未归因出热点题材。")
        else:
            st.dataframe(
                ht_df.drop(columns=["原始题材名"], errors="ignore"),
                width="stretch",
                hide_index=True,
            )

        # 2. 强股形态池（缩量回踩 / N字放量再攻 / 阶段性底部）
        st.markdown("### 2️⃣ 热点强股池（涨停基因 + 缩量回踩 / N字再攻 / 阶段底部）")
        sp_df = scan_res["strong_pullback_df"]
        if sp_df.empty:
            st.info("当前窗口未筛出符合形态的强股。")
        else:
            show_cols = [
                "代码", "名称", "形态", "综合分", "所属题材", "现价",
                "今日涨幅(%)", "量比(5日)", "距上次涨停", "买入区间", "止损/止盈", "涨停原因", "最新公告",
            ]
            st.dataframe(
                sp_df[[c for c in show_cols if c in sp_df.columns]],
                width="stretch",
                hide_index=True,
            )

        # 3. 连板断板低吸池
        st.markdown("### 3️⃣ 连板股断板低吸池（昨日 ≥ 2 连板、今日断板未封住）")
        bb_df = scan_res["broken_board_df"]
        if bb_df.empty:
            st.info("最新交易日无昨日 ≥ 2 连板的断板标的。")
        else:
            st.dataframe(bb_df, width="stretch", hide_index=True)

        # 4. 当日涨停与连板高标全景
        with st.expander(f"📌 查看最新交易日全部涨停与连板高标（共 {len(scan_res['zt_today_df'])} 只）"):
            st.dataframe(scan_res["zt_today_df"], width="stretch", hide_index=True)

        st.divider()
        # 一键导入《明日观察计划》
        if st.button("📥 一键将 Top 热点题材 + Top 8 强股 + 断板低吸股 导入下方《明日观察计划》"):
            picked_secs: list[SectorWatchItem] = []
            if not ht_df.empty:
                for _, r in ht_df.head(6).iterrows():
                    picked_secs.append(
                        SectorWatchItem(
                            sector=str(r["原始题材名"]),
                            etf_symbol=str(r.get("板块代码", "")),
                            etf_name=str(r["原始题材名"]),
                            score=float(r["热度分"]),
                            mom5_pct=0.0,
                            mom20_pct=0.0,
                            reason=f"近{recent_zt_days}日涨停{r[f'近{recent_zt_days}日涨停人次']}次，代表：{r['涨停代表股']}",
                        )
                    )

            picked_stks: list[StockWatchItem] = []
            seen_codes = set()
            if not sp_df.empty:
                for _, r in sp_df.head(8).iterrows():
                    code = str(r["代码"])
                    seen_codes.add(code)
                    picked_stks.append(
                        StockWatchItem(
                            symbol=code,
                            name=str(r["名称"]),
                            sector=str(r.get("所属题材", "")),
                            base_score=float(r["综合分"]),
                            last_close=float(r["现价"]),
                            buy_low=float(r["buy_low"]),
                            buy_high=float(r["buy_high"]),
                            stop_loss=float(r["stop_loss"]),
                            take_profit=float(r["take_profit"]),
                            reason=f"[{r['形态']}] {r.get('涨停原因', '')}",
                            sell_plan=f"跌破 {r['stop_loss']:.2f} 止损；冲高 {r['take_profit']:.2f} 分批止盈",
                        )
                    )
            if not bb_df.empty:
                for _, r in bb_df.head(5).iterrows():
                    code = str(r["代码"])
                    if code in seen_codes:
                        continue
                    seen_codes.add(code)
                    px = float(r["现价"])
                    bl = round(px * 0.94, 2)
                    bh = round(px * 0.99, 2)
                    sl = round(px * 0.90, 2)
                    tp = round(px * 1.10, 2)
                    picked_stks.append(
                        StockWatchItem(
                            symbol=code,
                            name=str(r["名称"]),
                            sector=str(r.get("热点概念", "")),
                            base_score=80.0,
                            last_close=px,
                            buy_low=bl,
                            buy_high=bh,
                            stop_loss=sl,
                            take_profit=tp,
                            reason=f"[{r['昨日连板']}连板断板低吸] {r.get('涨停原因(官方)', '')}",
                            sell_plan=f"仅看深水低吸，跌破 {sl:.2f} 放弃/止损；反抽 {tp:.2f} 止盈",
                        )
                    )

            st.session_state["draft_plan"] = DailyWatchPlan(
                plan_date=scan_res["latest_date"],
                strategy_name="全市场涨停热点 + 强股形态 + 断板低吸",
                sectors=picked_secs,
                stocks=picked_stks,
            )
            st.success("已导入草稿计划，请在下表微调买点/止损位后点击保存！")

    # 可编辑的《明日观察计划》表格（随时增删改买点/止损）
    st.divider()
    st.markdown("### 📝 编辑并保存《明日观察计划》（次日 Tab 1 实时盯盘直接读取本表）")
    plan_to_edit = st.session_state.get("draft_plan") or saved_plan
    if plan_to_edit and plan_to_edit.stocks:
        edit_df = pd.DataFrame([s.to_dict() for s in plan_to_edit.stocks])
        edited = st.data_editor(
            edit_df,
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            column_config={
                "enabled": st.column_config.CheckboxColumn("盯盘", default=True),
                "symbol": st.column_config.TextColumn("代码"),
                "name": st.column_config.TextColumn("名称"),
                "sector": st.column_config.TextColumn("题材/板块"),
                "base_score": st.column_config.NumberColumn("盘后分", format="%.1f"),
                "last_close": st.column_config.NumberColumn("昨收", format="%.2f"),
                "buy_low": st.column_config.NumberColumn("买入下沿", format="%.2f"),
                "buy_high": st.column_config.NumberColumn("买入上沿", format="%.2f"),
                "stop_loss": st.column_config.NumberColumn("止损价", format="%.2f"),
                "take_profit": st.column_config.NumberColumn("止盈价", format="%.2f"),
                "reason": st.column_config.TextColumn("入选理由"),
                "sell_plan": st.column_config.TextColumn("卖出纪律"),
            },
        )
        if st.button("💾 保存为《明日观察计划》", type="primary"):
            clean_rows = [
                r for r in edited.to_dict(orient="records") if str(r.get("symbol", "")).strip()
            ]
            plan_to_edit.stocks = [StockWatchItem.from_dict(r) for r in clean_rows]
            save_watch_plan(plan_to_edit)
            st.session_state["draft_plan"] = plan_to_edit
            st.session_state.pop("live_data", None)
            st.success("✅ 已保存！切到「🚨 实时盯盘中心」即可立即盯盘排行。")
    else:
        st.info("点击上方「🚀 一键扫描全 A 股（除 ST）」即可自动生成明日观察计划。")

# ------------------------------------------------------------------
# Tab 3: 消息面与晚间催化（A+B 双结合）
# ------------------------------------------------------------------
with tab_news:
    st.subheader("消息面与晚间催化（A 自动真实财经快讯 + B 你的手动催化输入）")

    col_b, col_a = st.columns([1, 2])
    with col_b:
        st.markdown("#### ✍️ B. 手动输入你的晚间催化与复盘重点")
        st.caption("填入你看好的题材/政策/个股关键词（逗号或空格分隔），全站热点榜和次日盯盘关注度会自动高亮加权！")
        kw_input = st.text_area(
            "重点催化关键词",
            value=manual_cat.get("raw_keywords_text", ""),
            placeholder="例如：量子科技, 信息安全, 机器人, 端侧AI, 汽车零部件, 国光电器",
            height=90,
        )
        notes_input = st.text_area(
            "你的晚间消息面复盘笔记（仅本地留存）",
            value=manual_cat.get("notes", ""),
            placeholder="例如：今晚工信部发了机器人/AI安全相关利好，明天重点看前排高标是否一字顶死，关注后排缩量回踩低吸...",
            height=180,
        )
        if st.button("💾 保存我的催化重点", type="primary", width="stretch"):
            updated = save_manual_catalyst(kw_input, notes_input)
            st.session_state.pop("live_data", None)
            st.success(f"已保存 {len(updated['focus_keywords'])} 个催化关键词！已自动同步到盯盘中心。")
            st.rerun()
        if manual_cat.get("updated_at"):
            st.caption(f"上次保存：`{manual_cat['updated_at']}`")

    with col_a:
        c_n1, c_n2 = st.columns([2, 1])
        with c_n1:
            st.markdown("#### 📡 A. 真实 7×24 财经电报快讯（新浪财经公开源，零编造）")
        with c_n2:
            refresh_news = st.button("🔄 刷新最新快讯", width="stretch")

        if refresh_news or "sina_news" not in st.session_state:
            with st.spinner("正在拉取最新真实财经快讯..."):
                st.session_state["sina_news"] = fetch_sina_live_news(limit=50)

        only_matched = st.checkbox(
            "只看命中我手动催化关键词的快讯",
            value=False,
            disabled=not bool(manual_kws),
        )
        news_items = st.session_state.get("sina_news", [])
        if only_matched and manual_kws:
            news_items = match_news_by_keywords(news_items, manual_kws)

        if not news_items:
            st.info("暂无匹配快讯（可取消勾选过滤查看全部最新 50 条真实电报）。")
        else:
            for it in news_items[:30]:
                hit_badge = f" 🎯 命中: `{it['matched_keywords']}`" if it.get("matched_keywords") else ""
                st.markdown(f"**`{it['time']}`**{hit_badge}  \n{it['text']}")
                st.divider()

# ------------------------------------------------------------------
# Tab 4: K 线与计划线看盘
# ------------------------------------------------------------------
with tab_chart:
    st.subheader("标的 K 线形态 + 计划买卖/止损线直观对照")

    plan_for_chart = st.session_state.get("draft_plan") or saved_plan
    c_k1, c_k2 = st.columns([2, 1])
    selected_item: StockWatchItem | None = None
    manual_code = c_k2.text_input("或直接输入任意 6 位代码看图", placeholder="如 002045 / 600519").strip()

    if manual_code and len(manual_code) == 6:
        sym_to_plot = manual_code
        title_label = f"{manual_code}（自定义查询）"
    elif plan_for_chart and plan_for_chart.stocks:
        options = {f"{s.symbol} {s.name} ({s.sector})": s for s in plan_for_chart.stocks}
        choice = c_k1.selectbox("从观察池选择标的", options=list(options.keys()))
        selected_item = options[choice]
        sym_to_plot = selected_item.symbol
        title_label = choice
    else:
        sym_to_plot = ""
        title_label = ""

    if sym_to_plot:
        df_k = svc.get_cached_daily(sym_to_plot, lookback_days=150)
        if df_k.empty:
            with st.spinner(f"本地缓存暂无 {sym_to_plot} 日线，正在通过通达信即时拉取..."):
                svc.sync_daily_bars([sym_to_plot], lookback_days=120)
                df_k = svc.get_cached_daily(sym_to_plot, lookback_days=150)

        if df_k.empty:
            st.warning(f"未能获取到 {sym_to_plot} 的日线数据。")
        else:
            df_k = df_k.sort_values("date").reset_index(drop=True)
            df_k["ma5"] = df_k["close"].rolling(5).mean()
            df_k["ma10"] = df_k["close"].rolling(10).mean()
            df_k["ma20"] = df_k["close"].rolling(20).mean()

            fig = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.04,
                row_heights=[0.75, 0.25],
            )
            fig.add_trace(
                go.Candlestick(
                    x=df_k["date"],
                    open=df_k["open"],
                    high=df_k["high"],
                    low=df_k["low"],
                    close=df_k["close"],
                    name="K线",
                    increasing_line_color="#ef4444",
                    decreasing_line_color="#22c55e",
                ),
                row=1,
                col=1,
            )
            for col_name, color in [("ma5", "#f59e0b"), ("ma10", "#3b82f6"), ("ma20", "#a855f7")]:
                fig.add_trace(
                    go.Scatter(
                        x=df_k["date"],
                        y=df_k[col_name],
                        mode="lines",
                        name=col_name.upper(),
                        line=dict(width=1.4, color=color),
                    ),
                    row=1,
                    col=1,
                )

            if selected_item:
                fig.add_hrect(
                    y0=selected_item.buy_low,
                    y1=selected_item.buy_high,
                    fillcolor="rgba(34, 197, 94, 0.14)",
                    line_width=0,
                    annotation_text=f"计划买区 {selected_item.buy_low:.2f}~{selected_item.buy_high:.2f}",
                    annotation_position="top left",
                    row=1,
                    col=1,
                )
                fig.add_hline(
                    y=selected_item.stop_loss,
                    line_dash="dash",
                    line_color="#ef4444",
                    annotation_text=f"止损位 {selected_item.stop_loss:.2f}",
                    row=1,
                    col=1,
                )
                fig.add_hline(
                    y=selected_item.take_profit,
                    line_dash="dash",
                    line_color="#8b5cf6",
                    annotation_text=f"止盈位 {selected_item.take_profit:.2f}",
                    row=1,
                    col=1,
                )

            vol_colors = [
                "#ef4444" if c >= o else "#22c55e"
                for c, o in zip(df_k["close"], df_k["open"])
            ]
            fig.add_trace(
                go.Bar(x=df_k["date"], y=df_k["volume"], name="成交量", marker_color=vol_colors),
                row=2,
                col=1,
            )
            fig.update_layout(
                title=title_label,
                height=620,
                xaxis_rangeslider_visible=False,
                margin=dict(l=20, r=20, t=40, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig, width="stretch")
            if selected_item:
                st.info(f"**入选理由**：{selected_item.reason} ｜ **卖出纪律**：{selected_item.sell_plan}")
    else:
        st.info("请先在「🔥 全市场题材 & 强股/断板选股」生成观察计划，或直接在右上角输入任意 6 位股票代码看图。")
