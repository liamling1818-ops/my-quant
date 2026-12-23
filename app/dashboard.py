"""A 股全市场题材轮动选股 & 次日竞价/盘中实时盯盘工作台（纯 Python Streamlit + Plotly）.

设计边界：
- 完全独立于 `quant/` 量化回测板块，专注“盘后热点题材/强股/断板选股 + 消息面催化 + 次日实时盯盘排行”。
- 私人主观策略隔离在 `custom_strategies/` 中，绝不污染项目核心库。
"""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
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
    analyze_review_with_ai,
    delete_guru_review,
    fetch_public_article,
    get_llm_status,
    is_llm_configured,
    load_guru_reviews,
    parse_guru_review,
    save_guru_review,
)
from custom_strategies.my_market_view import get_available_screeners
from custom_strategies.protocol import DailyWatchPlan, SectorWatchItem, StockWatchItem
from monitor.data_service import MonitorDataService
from monitor.live_radar import LiveMonitorRadar
from monitor.market_scanner import ALL_LAKE_CONFIG, AllMarketThemeScanner
from monitor.plan_store import load_watch_plan, save_watch_plan
from monitor.portfolio_journal import (
    ai_diagnose_position_with_llm,
    analyze_position_intraday,
    compute_technical_levels,
    delete_trade_record,
    load_portfolio,
    record_trade,
    resolve_stock_by_name_or_code,
    update_position_levels,
)
from monitor.sector_catalog import DEFAULT_CATALOG
from monitor.tactical_radar import TacticalClosedLoopRadar, grade_signal_journal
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


def _build_ths_ocr_png(items: list[tuple[str, str]], title: str = "自选股清单") -> bytes:
    """生成专为同花顺「识图导入自选」优化的高对比度纯白底黑字 PNG（仅代码 + 名称两列）."""
    from PIL import Image, ImageDraw, ImageFont

    clean_items: list[tuple[str, str]] = []
    seen = set()
    for code, name in items:
        c6 = str(code).strip().split(".")[0]
        nm = str(name).strip().replace(" ", "")
        if len(c6) == 6 and c6.isdigit() and c6 not in seen:
            seen.add(c6)
            clean_items.append((c6, nm))

    font_path = r"C:\Windows\Fonts\msyh.ttc"
    bold_path = r"C:\Windows\Fonts\msyhbd.ttc"
    if not Path(font_path).exists():
        font_path = r"C:\Windows\Fonts\simhei.ttf"
        bold_path = font_path

    font_title = ImageFont.truetype(bold_path, 28)
    font_hdr = ImageFont.truetype(bold_path, 24)
    font_row = ImageFont.truetype(font_path, 28)

    width = 560
    pad_x = 40
    top_h = 110
    row_h = 52
    height = max(240, top_h + len(clean_items) * row_h + 36)

    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    # 顶部标题与表头（干净利落，不影响 OCR 识别）
    draw.text((pad_x, 22), f"{title}（共{len(clean_items)}只）", fill=(20, 20, 20), font=font_title)
    draw.line([(pad_x, 66), (width - pad_x, 66)], fill=(200, 200, 200), width=2)
    draw.text((pad_x, 74), "股票代码", fill=(90, 90, 90), font=font_hdr)
    draw.text((pad_x + 210, 74), "股票名称", fill=(90, 90, 90), font=font_hdr)
    draw.line([(pad_x, 108), (width - pad_x, 108)], fill=(180, 180, 180), width=2)

    y = top_h + 8
    for idx, (c6, nm) in enumerate(clean_items):
        if idx % 2 == 1:
            draw.rectangle([(pad_x - 8, y - 6), (width - pad_x + 8, y + row_h - 10)], fill=(248, 250, 252))
        draw.text((pad_x, y), c6, fill=(0, 0, 0), font=font_row)
        draw.text((pad_x + 210, y), nm, fill=(0, 0, 0), font=font_row)
        draw.line([(pad_x, y + row_h - 10), (width - pad_x, y + row_h - 10)], fill=(235, 235, 235), width=1)
        y += row_h

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_ths_txt(codes: list[str]) -> bytes:
    """生成同花顺 PC/手机端通用的纯 6 位代码 .txt（每行一个代码，CRLF 换行）."""
    clean = [str(c).strip().split(".")[0] for c in codes if str(c).strip()]
    uniq = list(dict.fromkeys(c for c in clean if len(c) == 6 and c.isdigit()))
    return ("\r\n".join(uniq) + ("\r\n" if uniq else "")).encode("utf-8")


def _build_ebk_txt(codes: list[str]) -> bytes:
    """生成同花顺/通达信通用的 .ebk 板块导入文件（沪市 1+6位，深市 0+6位，北交所 2+6位）."""
    clean = [str(c).strip().split(".")[0] for c in codes if str(c).strip()]
    uniq = list(dict.fromkeys(c for c in clean if len(c) == 6 and c.isdigit()))
    lines = []
    for c in uniq:
        if c.startswith(("6", "5", "9")):
            lines.append(f"1{c}")
        elif c.startswith(("4", "8")):
            lines.append(f"2{c}")
        else:
            lines.append(f"0{c}")
    return ("\r\n".join(lines) + ("\r\n" if lines else "")).encode("utf-8")


@st.cache_resource
def get_services():
    svc = MonitorDataService()
    radar = LiveMonitorRadar(svc)
    scanner = AllMarketThemeScanner(ALL_LAKE_CONFIG)
    tactical = TacticalClosedLoopRadar(svc)
    return svc, radar, scanner, tactical


svc, radar, scanner, tactical = get_services()
screeners = get_available_screeners()
guru_reviews = load_guru_reviews()
# 自动将最新一篇高手复盘识别出的主线作为全局高亮关注词
manual_kws: list[str] = guru_reviews[0].get("themes", [])[:5] if guru_reviews else []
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
    st.subheader("3. 最新高手复盘主线")
    if guru_reviews:
        latest_g = guru_reviews[0]
        st.success(f"🧠 **{latest_g.get('title', '高手复盘')}** ({latest_g.get('review_date', '')})\n\n" + " / ".join(manual_kws))
    else:
        st.caption("暂无高手复盘归档，可在「🧠 每日高手复盘拆解」页录入解析。")


# ==================== 主区：6 个实战页签 ====================
tab_live, tab_pos, tab_zt, tab_scan, tab_guru, tab_chart = st.tabs(
    [
        "🚨 实时盯盘中心（竞价/盘中）",
        "💼 我的持仓与复盘",
        "📋 涨停原因与梯队复盘",
        "🔥 全市场题材 & 强股/断板选股",
        "🧠 每日高手复盘拆解",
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
        st.info(f"🧠 **最新高手复盘重点主线**：`{' 、 '.join(manual_kws)}`（命中标的与板块已自动加星标加权）")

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
        sub_line1, sub_line2 = st.tabs(
            [
                "⚡ 战线1：大神盘前锚定 & 竞价雷达（09:25~11:00 盘中用）",
                "🏆 战线2：盘后自选观察池 · 模型A/B（盘后选明天低吸）",
            ]
        )

        # ==================== 战线 1：大神盘前锚定 + 竞价/早盘战术雷达 ====================
        with sub_line1:
            t_c1, t_c2 = st.columns([3, 1])
            t_c1.markdown("### 🎯 战线 1 高质量实时盯盘池（点选任意标的直接展开历史 K 线）")
            run_tactical = t_c2.button("🎯 刷新战线 1 全套雷达", type="primary", width="stretch")

            if run_tactical or "tactical_res" not in st.session_state:
                with st.spinner("正在锁定核心主线并扫描战线 1 高质量标的 / 向量锚定 / 排雷 / 看 A 做 B..."):
                    ctx = tactical.build_context_from_lake(top_themes=4)
                    st.session_state["tactical_res"] = tactical.run_live_scan(ctx, auto_log=True)
                    st.session_state["premarket_vec_res"] = tactical.evaluate_premarket_vector_anchors()

            t_res = st.session_state.get("tactical_res") or {}
            if "error" in t_res:
                st.warning(t_res["error"])
            elif t_res:
                if t_res.get("is_afternoon"):
                    st.warning("🛡️ 当前已进入下午时段（13:00+）：按缩量市纪律，系统已切为防守观望提示，尽量不打下午板！")

                b1_df = t_res.get("battle1_picks_df", pd.DataFrame())
                if b1_df.empty:
                    st.info("当前暂无满足战线 1 高质量盯盘条件的标的。")
                else:
                    st.caption("已自动剔除策略 3 骗炮雷股，汇集「盘前锚定 + 预期差抢筹 + 核心主线前排」；点击表格任意一行即刻看历史 K 线")
                    b1_secs = sorted(b1_df["所属主线"].dropna().astype(str).unique().tolist())
                    b1_picked_secs = st.multiselect(
                        "按主线筛选战线 1 高质量盯盘池（留空显示全部）",
                        options=b1_secs,
                        default=[],
                        key="b1_picks_sector_filter",
                    )
                    b1_show = (
                        b1_df[b1_df["所属主线"].astype(str).isin(b1_picked_secs)].reset_index(drop=True)
                        if b1_picked_secs
                        else b1_df
                    )
                    b1_codes = b1_show["代码"].astype(str).tolist() if "代码" in b1_show.columns else []
                    b1_pairs = (
                        list(zip(b1_show["代码"].astype(str).tolist(), b1_show["名称"].astype(str).tolist()))
                        if ("代码" in b1_show.columns and "名称" in b1_show.columns)
                        else []
                    )
                    b1_exp1, b1_exp2, _ = st.columns([1.6, 1.3, 3])
                    today_tag = datetime.now().strftime("%Y%m%d")
                    b1_exp1.download_button(
                        label=f"🖼️ 导出同花顺识图 PNG ({len(b1_pairs)}只)",
                        data=_build_ths_ocr_png(b1_pairs, title=f"战线1盯盘池 {today_tag}"),
                        file_name=f"ths_battle1_{today_tag}.png",
                        mime="image/png",
                        type="primary",
                        width="stretch",
                        key="dl_b1_ths_png",
                    )
                    b1_exp2.download_button(
                        label=f"📥 导出代码 .txt ({len(b1_codes)}只)",
                        data=_build_ths_txt(b1_codes),
                        file_name=f"ths_battle1_{today_tag}.txt",
                        mime="text/plain",
                        width="stretch",
                        key="dl_b1_ths_txt",
                    )
                    b1_sel = st.dataframe(
                        b1_show,
                        width="stretch",
                        hide_index=True,
                        on_select="rerun",
                        selection_mode="single-row",
                        key="b1_picks_table_select",
                        column_config={
                            "质量分": st.column_config.ProgressColumn("质量分", min_value=0, max_value=100, format="%.1f"),
                            "现价": st.column_config.NumberColumn(format="%.2f"),
                            "开盘(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                            "涨跌幅(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                            "主动买(%)": st.column_config.NumberColumn(format="%.1f%%"),
                        },
                    )
                    b1_sel_rows = b1_sel.selection.rows if (b1_sel and hasattr(b1_sel, "selection")) else []
                    if b1_sel_rows:
                        brow = b1_show.iloc[b1_sel_rows[0]]
                        bcode = str(brow.get("代码", "")).strip()
                        bname = str(brow.get("名称", bcode)).strip()
                        with st.container(border=True):
                            st.markdown(f"#### 📈 {bcode} {bname}（{brow.get('所属主线', '')}）· 近 90 日历史 K 线与涨停标记")
                            df_lake_b1 = tactical.scanner.load_all_recent_bars(lookback_calendar_days=90)
                            df_kb1 = df_lake_b1[df_lake_b1["code6"] == bcode].sort_values("trade_date").copy() if not df_lake_b1.empty else pd.DataFrame()
                            if df_kb1.empty:
                                st.warning(f"暂无 {bcode} 本地日线数据。")
                            else:
                                df_kb1["ma5"] = df_kb1["close"].rolling(5).mean()
                                df_kb1["ma10"] = df_kb1["close"].rolling(10).mean()
                                df_kb1["ma20"] = df_kb1["close"].rolling(20).mean()
                                fig_b1 = make_subplots(
                                    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.74, 0.26]
                                )
                                fig_b1.add_trace(
                                    go.Candlestick(
                                        x=df_kb1["trade_date"],
                                        open=df_kb1["open"],
                                        high=df_kb1["high"],
                                        low=df_kb1["low"],
                                        close=df_kb1["close"],
                                        name="K线",
                                        increasing_line_color="#ef4444",
                                        decreasing_line_color="#22c55e",
                                    ),
                                    row=1, col=1,
                                )
                                for mc, mcolor in [("ma5", "#f59e0b"), ("ma10", "#3b82f6"), ("ma20", "#a855f7")]:
                                    fig_b1.add_trace(
                                        go.Scatter(
                                            x=df_kb1["trade_date"], y=df_kb1[mc], mode="lines",
                                            name=mc.upper(), line=dict(width=1.4, color=mcolor),
                                        ),
                                        row=1, col=1,
                                    )
                                # 标出历史涨停日（红色倒三角）
                                zt_pts = df_kb1[df_kb1["is_zt"]] if "is_zt" in df_kb1.columns else pd.DataFrame()
                                if not zt_pts.empty:
                                    fig_b1.add_trace(
                                        go.Scatter(
                                            x=zt_pts["trade_date"],
                                            y=zt_pts["high"] * 1.02,
                                            mode="markers",
                                            name="涨停日",
                                            marker=dict(symbol="triangle-down", size=9, color="#dc2626"),
                                        ),
                                        row=1, col=1,
                                    )
                                v_cols_b1 = ["#ef4444" if c >= o else "#22c55e" for c, o in zip(df_kb1["close"], df_kb1["open"])]
                                vol_f_b1 = "volume" if "volume" in df_kb1.columns else "amount"
                                fig_b1.add_trace(
                                    go.Bar(x=df_kb1["trade_date"], y=df_kb1[vol_f_b1], name="量能", marker_color=v_cols_b1),
                                    row=2, col=1,
                                )
                                fig_b1.update_layout(
                                    height=440,
                                    xaxis_rangeslider_visible=False,
                                    margin=dict(l=16, r=16, t=24, b=16),
                                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                                )
                                st.plotly_chart(fig_b1, width="stretch")
                                st.info(f"**信号标签**：{brow.get('信号标签', '')} ｜ **实时操作提示**：{brow.get('实时操作提示', '')}")

            st.divider()
            st.markdown("### 🧭 盘前策略向量距离锚定雷达（告别 0/1 制，实时测算距锚定点贴合度）")
            vec_res = st.session_state.get("premarket_vec_res") or {}
            if "error" in vec_res:
                st.info(vec_res["error"])
            elif vec_res:
                st.caption(f"当前锚定基准：**{vec_res.get('strategy_title', '')}**（{vec_res.get('strategy_date', '')}）")
                if not vec_res["sector_df"].empty:
                    st.dataframe(
                        vec_res["sector_df"],
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "预期贴合度(%)": st.column_config.ProgressColumn(
                                "预期贴合度(%)", min_value=0, max_value=100, format="%.1f%%"
                            ),
                            "向量距离D": st.column_config.NumberColumn(format="%.3f"),
                        },
                    )
                with st.expander("🔎 展开盘前策略「个股级」向量距离与预期贴合度明细"):
                    if not vec_res["stock_df"].empty:
                        st.dataframe(
                            vec_res["stock_df"],
                            width="stretch",
                            hide_index=True,
                            column_config={
                                "预期贴合度(%)": st.column_config.ProgressColumn(
                                    "预期贴合度(%)", min_value=0, max_value=100, format="%.1f%%"
                                ),
                                "向量距离D": st.column_config.NumberColumn(format="%.3f"),
                                "开盘(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                                "现涨(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                                "主动买(%)": st.column_config.NumberColumn(format="%.1f%%"),
                            },
                        )

            if t_res and "error" not in t_res:
                st.divider()
                st.markdown("#### 1️⃣ 当前核心主线（历史 3 因子 + 盘前策略新主线并入）")
                st.dataframe(t_res["core_themes_df"], width="stretch", hide_index=True)

                tc_left, tc_right = st.columns(2)
                with tc_left:
                    st.markdown("#### 2️⃣ 🚀 策略2 · 预期差抢筹机会（开盘 -1%~+5.5%）")
                    opp_df = t_res["opportunity_df"]
                    if opp_df.empty:
                        st.info("当前暂无同时满足开盘甜区与主动抢筹条件的标的。")
                    else:
                        st.dataframe(opp_df, width="stretch", hide_index=True)
                with tc_right:
                    st.markdown("#### 3️⃣ ☠️ 策略3 · 量+板块三维联合排雷")
                    trap_df = t_res["trap_df"]
                    if trap_df.empty:
                        st.success("核心主线池内暂无触发骗炮/过热红灯的标的。")
                    else:
                        st.dataframe(trap_df, width="stretch", hide_index=True)

                st.markdown("#### 4️⃣ 🔗 策略4 · 看 A 做 B 同板块/近概念联动盯盘组")
                link_df = t_res["link_df"]
                if not link_df.empty:
                    st.dataframe(link_df, width="stretch", hide_index=True)

                with st.expander("📊 闭环信号台账与盘后胜率批改（data/signal_journal.json）"):
                    if st.button("📝 用最新收盘价批改历史信号作业"):
                        st.session_state["journal_grade"] = grade_signal_journal()
                    jg = st.session_state.get("journal_grade") or grade_signal_journal()
                    if jg["summary"]:
                        st.markdown("**历史触发信号真实胜率统计：**")
                        st.dataframe(
                            pd.DataFrame.from_dict(jg["summary"], orient="index").reset_index().rename(columns={"index": "信号类型"}),
                            width="stretch",
                            hide_index=True,
                        )
                    if jg["records"]:
                        st.dataframe(pd.DataFrame(jg["records"][:30]), width="stretch", hide_index=True)
                    else:
                        st.caption("明日 9:25~11:00 刷新战术雷达触发信号后，会自动记录到此台账供盘后批改校准。")

        # ==================== 战线 2：三方向随机应变选股池 + 每日观察池 ====================
        with sub_line2:
            st.markdown("### 🧭 三方向随机应变选股池（全备好！盘中看大盘强/平/弱秒切对应方向）")
            r3_c1, r3_c2 = st.columns([3, 1.3])
            r3_c1.caption("同时生成「🔥进攻 / 🌤️回调修复 / 🛡️逆指数」3 个独立不重复选股池（含实时盘口、点股直看 K 线、一键导同花顺 PNG）")
            run_3pool_btn = r3_c2.button("🔄 生成/刷新三方向池", type="primary", width="stretch", key="btn_refresh_3pools")

            if run_3pool_btn or "three_regime_pools" not in st.session_state:
                with st.spinner("正在全市场扫描三大方向（进攻 / 回调修复 / 逆指数）并拉取实时盘口..."):
                    st.session_state["three_regime_pools"] = tactical.scan_three_regime_pools(top_n_each=8, with_live_quotes=True)

            p3_res = st.session_state.get("three_regime_pools") or {}
            if "error" in p3_res:
                st.warning(p3_res["error"])
            elif p3_res:
                st.caption(
                    f"数据基准日：`{p3_res.get('latest_date', '')}` ｜ "
                    f"🔥进攻：`{'/'.join(p3_res.get('attack_themes', []))}` ｜ "
                    f"🌤️修复：其余 {len(p3_res.get('repair_themes', []))} 个主线全覆盖 ｜ "
                    f"🛡️逆指数(动态实测)：`{' 、 '.join(p3_res.get('defense_detail') or p3_res.get('defense_themes', []))}`"
                )
                tab_pa, tab_pb, tab_pc = st.tabs(
                    [
                        f"🔥 方向A · 大盘强进攻 ({len(p3_res.get('attack_df', pd.DataFrame()))}只)",
                        f"🌤️ 方向B · 震荡回调修复 ({len(p3_res.get('repair_df', pd.DataFrame()))}只)",
                        f"🛡️ 方向C · 大盘弱逆指数 ({len(p3_res.get('defense_df', pd.DataFrame()))}只)",
                    ]
                )

                def _render_regime_pool_tab(pool_df: pd.DataFrame, tab_key: str, png_title: str, tip_text: str):
                    st.caption(tip_text)
                    if pool_df is None or pool_df.empty:
                        st.info("该方向当前暂无满足严苛形态条件的标的。")
                        return
                    show_cols = [c for c in pool_df.columns if not c.startswith("_")]
                    show_df = pool_df[show_cols]
                    pairs = list(zip(show_df["代码"].astype(str).tolist(), show_df["名称"].astype(str).tolist()))
                    e1, e2, _ = st.columns([1.6, 1.3, 3])
                    t_tag = datetime.now().strftime("%Y%m%d")
                    e1.download_button(
                        label=f"🖼️ 导出同花顺识图 PNG ({len(pairs)}只)",
                        data=_build_ths_ocr_png(pairs, title=f"{png_title} {t_tag}"),
                        file_name=f"ths_{tab_key}_{t_tag}.png",
                        mime="image/png",
                        width="stretch",
                        key=f"dl_png_{tab_key}",
                    )
                    e2.download_button(
                        label=f"📥 导出代码 .txt ({len(pairs)}只)",
                        data=_build_ths_txt([c for c, _ in pairs]),
                        file_name=f"ths_{tab_key}_{t_tag}.txt",
                        mime="text/plain",
                        width="stretch",
                        key=f"dl_txt_{tab_key}",
                    )
                    sel_p = st.dataframe(
                        show_df,
                        width="stretch",
                        hide_index=True,
                        on_select="rerun",
                        selection_mode="single-row",
                        key=f"tbl_3pool_{tab_key}",
                        column_config={
                            "评分": st.column_config.ProgressColumn("评分", min_value=0, max_value=100, format="%.1f"),
                            "现价": st.column_config.NumberColumn(format="%.2f"),
                            "开盘(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                            "实时(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                            "主动买(%)": st.column_config.NumberColumn(format="%.1f%%"),
                            "形态与选股原因": st.column_config.TextColumn("形态与选股原因", width="large"),
                        },
                    )
                    s_rows = sel_p.selection.rows if (sel_p and hasattr(sel_p, "selection")) else []
                    if s_rows:
                        r_idx = s_rows[0]
                        full_row = pool_df.iloc[r_idx]
                        sc6 = str(full_row["代码"]).strip()
                        snm = str(full_row["名称"]).strip()
                        with st.container(border=True):
                            st.markdown(f"#### 📈 {sc6} {snm}（{full_row['所属主线']}）· K 线与买卖计划线")
                            df_l3 = tactical.scanner.load_all_recent_bars(lookback_calendar_days=90)
                            df_k3 = df_l3[df_l3["code6"] == sc6].sort_values("trade_date").copy() if not df_l3.empty else pd.DataFrame()
                            if df_k3.empty:
                                st.warning(f"暂无 {sc6} 本地日线数据。")
                            else:
                                df_k3["ma5"] = df_k3["close"].rolling(5).mean()
                                df_k3["ma10"] = df_k3["close"].rolling(10).mean()
                                df_k3["ma20"] = df_k3["close"].rolling(20).mean()
                                fig3 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.74, 0.26])
                                fig3.add_trace(
                                    go.Candlestick(
                                        x=df_k3["trade_date"], open=df_k3["open"], high=df_k3["high"],
                                        low=df_k3["low"], close=df_k3["close"], name="K线",
                                        increasing_line_color="#ef4444", decreasing_line_color="#22c55e",
                                    ),
                                    row=1, col=1,
                                )
                                for mc, mcolor in [("ma5", "#f59e0b"), ("ma10", "#3b82f6"), ("ma20", "#a855f7")]:
                                    fig3.add_trace(
                                        go.Scatter(x=df_k3["trade_date"], y=df_k3[mc], mode="lines", name=mc.upper(), line=dict(width=1.4, color=mcolor)),
                                        row=1, col=1,
                                    )
                                b_lo, b_hi = float(full_row.get("_buy_low", 0)), float(full_row.get("_buy_high", 0))
                                sl_v, tp_v = float(full_row.get("止损位", 0)), float(full_row.get("止盈位", 0))
                                if b_lo > 0 and b_hi > b_lo:
                                    fig3.add_hrect(y0=b_lo, y1=b_hi, fillcolor="rgba(34, 197, 94, 0.14)", line_width=0, annotation_text=f"买区 {b_lo:.2f}~{b_hi:.2f}", annotation_position="top left", row=1, col=1)
                                if sl_v > 0:
                                    fig3.add_hline(y=sl_v, line_dash="dash", line_color="#ef4444", annotation_text=f"止损 {sl_v:.2f}", row=1, col=1)
                                if tp_v > 0:
                                    fig3.add_hline(y=tp_v, line_dash="dash", line_color="#8b5cf6", annotation_text=f"止盈 {tp_v:.2f}", row=1, col=1)
                                vc3 = ["#ef4444" if c >= o else "#22c55e" for c, o in zip(df_k3["close"], df_k3["open"])]
                                vf3 = "volume" if "volume" in df_k3.columns else "amount"
                                fig3.add_trace(go.Bar(x=df_k3["trade_date"], y=df_k3[vf3], name="量能", marker_color=vc3), row=2, col=1)
                                fig3.update_layout(height=440, xaxis_rangeslider_visible=False, margin=dict(l=16, r=16, t=24, b=16), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
                                st.plotly_chart(fig3, width="stretch")
                                st.info(f"**形态原因**：{full_row['形态与选股原因']} ｜ **计划买区**：{full_row['计划买区']} ｜ **止损**：{sl_v:.2f} ｜ **止盈**：{tp_v:.2f}")

                with tab_pa:
                    _render_regime_pool_tab(
                        p3_res.get("attack_df"), "attack", "方向A-大盘强进攻池",
                        "🔥 大盘强/午后V反拉升时优先看这里：当前最强主线内，近1月连板/强股缩量回踩止跌 + 低位多头蓄势。",
                    )
                with tab_pb:
                    _render_regime_pool_tab(
                        p3_res.get("repair_df"), "repair", "方向B-回调修复池",
                        "🌤️ 大盘窄幅震荡/高低切轮动时优先看这里：近几日充分回调的老主线内，缩量回踩均线+止跌信号低吸。",
                    )
                with tab_pc:
                    _render_regime_pool_tab(
                        p3_res.get("defense_df"), "defense", "方向C-逆指数防御池",
                        "🛡️ 大盘弱/高潮次日强分歧时优先看这里：大消费/海南/医药逆指数方向内，强股缩量回踩止跌(含强首板)与多头蓄势。",
                    )

            st.divider()
            st.markdown("### 🏆 持久化每日观察池（全市场模型 A/B 自动选股 · 可与自选长期跟踪）")
            w_c1, w_c2 = st.columns([3, 1.3])
            w_c1.caption("每日盘后一键扫全市场 5300+ 非 ST 股，选出「N字缩量回踩 / 断板缩量企稳」强股；点击任意一行直看 K 线与计划线")
            run_swing_btn = w_c2.button("🔍 运行盘后选股并同步观察池", type="primary", width="stretch")

            if run_swing_btn:
                with st.spinner("正在全市场扫描「N字缩量回踩(模型A) + 断板缩量企稳(模型B)」并同步至观察池..."):
                    sw_res = tactical.scan_tomorrow_swing_picks(top_n=25, auto_sync_watch_plan=True)
                    if "error" in sw_res:
                        st.warning(sw_res["error"])
                    else:
                        st.success(f"已选出 {len(sw_res['picks_df'])} 只明日观察标的，并自动加载 {sw_res['synced_count']} 只到每日观察池！")
                        st.session_state["live_data"] = radar.refresh(
                            load_watch_plan(), screener, DEFAULT_CATALOG, manual_keywords=manual_kws
                        )
                        st.session_state["live_time"] = datetime.now().strftime("%H:%M:%S")
                        st.rerun()

            watch_df = live["watch_df"]
            if watch_df.empty:
                st.info("暂无观察标的。请点击右上角「🔍 运行盘后选股并同步观察池」自动生成明日观察标的。")
            else:
                # 从 watch_plan.json 补齐「选股原因」与「风控/卖出条件」列，直接展示在表格中
                cur_plan_obj = load_watch_plan()
                plan_map = {
                    str(x.symbol).strip(): x for x in (cur_plan_obj.stocks if cur_plan_obj else [])
                }
                display_watch = watch_df.copy()
                if "代码" in display_watch.columns:
                    display_watch["选股原因"] = display_watch["代码"].astype(str).map(
                        lambda c: (plan_map[c].reason.replace("[自动选股] ", "") if c in plan_map else "手动自选")
                    )
                    display_watch["风控/卖出"] = display_watch["代码"].astype(str).map(
                        lambda c: (plan_map[c].sell_plan if c in plan_map else "-")
                    )

                sec_col = "所属板块" if "所属板块" in display_watch.columns else ("板块" if "板块" in display_watch.columns else None)
                filtered_watch = display_watch
                if sec_col:
                    all_secs = sorted(filtered_watch[sec_col].dropna().astype(str).unique().tolist())
                    picked_secs = st.multiselect(
                        "按板块筛选观察池（留空默认显示全部）",
                        options=all_secs,
                        default=[],
                        key="watch_pool_sector_filter",
                    )
                    if picked_secs:
                        filtered_watch = filtered_watch[filtered_watch[sec_col].astype(str).isin(picked_secs)].reset_index(drop=True)

                w_codes = filtered_watch["代码"].astype(str).tolist() if "代码" in filtered_watch.columns else []
                w_pairs = (
                    list(zip(filtered_watch["代码"].astype(str).tolist(), filtered_watch["名称"].astype(str).tolist()))
                    if ("代码" in filtered_watch.columns and "名称" in filtered_watch.columns)
                    else []
                )
                w_exp1, w_exp2, _ = st.columns([1.6, 1.3, 3])
                today_tag_w = datetime.now().strftime("%Y%m%d")
                w_exp1.download_button(
                    label=f"🖼️ 导出同花顺识图 PNG ({len(w_pairs)}只)",
                    data=_build_ths_ocr_png(w_pairs, title=f"每日观察池 {today_tag_w}"),
                    file_name=f"ths_watchpool_{today_tag_w}.png",
                    mime="image/png",
                    type="primary",
                    width="stretch",
                    key="dl_watch_ths_png",
                )
                w_exp2.download_button(
                    label=f"📥 导出代码 .txt ({len(w_codes)}只)",
                    data=_build_ths_txt(w_codes),
                    file_name=f"ths_watchpool_{today_tag_w}.txt",
                    mime="text/plain",
                    width="stretch",
                    key="dl_watch_ths_txt",
                )

                watch_sel = st.dataframe(
                    filtered_watch,
                    width="stretch",
                    hide_index=True,
                    on_select="rerun",
                    selection_mode="single-row",
                    key="watch_pool_table_select",
                    column_config={
                        "关注度": st.column_config.ProgressColumn(
                            "关注度", min_value=0, max_value=100, format="%.1f"
                        ),
                        "现价": st.column_config.NumberColumn(format="%.2f"),
                        "涨跌幅(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                        "竞价/开盘(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                        "主动买盘(%)": st.column_config.NumberColumn(format="%.1f%%"),
                        "选股原因": st.column_config.TextColumn("选股原因", width="large"),
                        "风控/卖出": st.column_config.TextColumn("风控/卖出", width="medium"),
                    },
                )

                # 点股直接看 K 线与买卖计划线（0 积分从本地数据湖秒开）
                sel_rows = watch_sel.selection.rows if (watch_sel and hasattr(watch_sel, "selection")) else []
                if sel_rows:
                    sel_row = filtered_watch.iloc[sel_rows[0]]
                    sel_code = str(sel_row.get("代码", "")).strip()
                    sel_name = str(sel_row.get("名称", sel_code)).strip()
                    plan_item = plan_map.get(sel_code)
                    with st.container(border=True):
                        st.markdown(f"#### 📈 {sel_code} {sel_name} · K 线与自动买卖计划线")
                        df_all_lake = tactical.scanner.load_all_recent_bars(lookback_calendar_days=90)
                        df_k = df_all_lake[df_all_lake["code6"] == sel_code].sort_values("trade_date").copy() if not df_all_lake.empty else pd.DataFrame()
                        if df_k.empty:
                            df_k = data_service.get_cached_daily(sel_code, lookback_days=90)
                            if not df_k.empty and "date" in df_k.columns:
                                df_k = df_k.rename(columns={"date": "trade_date"})
                        if df_k.empty:
                            st.warning(f"暂无 {sel_code} 本地日线数据。")
                        else:
                            df_k["ma5"] = df_k["close"].rolling(5).mean()
                            df_k["ma10"] = df_k["close"].rolling(10).mean()
                            df_k["ma20"] = df_k["close"].rolling(20).mean()
                            fig_k = make_subplots(
                                rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.74, 0.26]
                            )
                            fig_k.add_trace(
                                go.Candlestick(
                                    x=df_k["trade_date"],
                                    open=df_k["open"],
                                    high=df_k["high"],
                                    low=df_k["low"],
                                    close=df_k["close"],
                                    name="K线",
                                    increasing_line_color="#ef4444",
                                    decreasing_line_color="#22c55e",
                                ),
                                row=1, col=1,
                            )
                            for mc, mcolor in [("ma5", "#f59e0b"), ("ma10", "#3b82f6"), ("ma20", "#a855f7")]:
                                fig_k.add_trace(
                                    go.Scatter(
                                        x=df_k["trade_date"], y=df_k[mc], mode="lines",
                                        name=mc.upper(), line=dict(width=1.4, color=mcolor),
                                    ),
                                    row=1, col=1,
                                )
                            if plan_item:
                                fig_k.add_hrect(
                                    y0=plan_item.buy_low, y1=plan_item.buy_high,
                                    fillcolor="rgba(34, 197, 94, 0.14)", line_width=0,
                                    annotation_text=f"计划买区 {plan_item.buy_low:.2f}~{plan_item.buy_high:.2f}",
                                    annotation_position="top left", row=1, col=1,
                                )
                                fig_k.add_hline(
                                    y=plan_item.stop_loss, line_dash="dash", line_color="#ef4444",
                                    annotation_text=f"止损位 {plan_item.stop_loss:.2f}", row=1, col=1,
                                )
                                fig_k.add_hline(
                                    y=plan_item.take_profit, line_dash="dash", line_color="#8b5cf6",
                                    annotation_text=f"止盈位 {plan_item.take_profit:.2f}", row=1, col=1,
                                )
                            v_cols = ["#ef4444" if c >= o else "#22c55e" for c, o in zip(df_k["close"], df_k["open"])]
                            vol_field = "volume" if "volume" in df_k.columns else "amount"
                            fig_k.add_trace(
                                go.Bar(x=df_k["trade_date"], y=df_k[vol_field], name="量能", marker_color=v_cols),
                                row=2, col=1,
                            )
                            fig_k.update_layout(
                                height=460,
                                xaxis_rangeslider_visible=False,
                                margin=dict(l=16, r=16, t=24, b=16),
                                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                            )
                            st.plotly_chart(fig_k, width="stretch")
                            if plan_item:
                                st.info(f"**选股原因与买点**：{plan_item.reason.replace('[自动选股] ', '')} ｜ **风控止盈**：{plan_item.sell_plan}")

# ------------------------------------------------------------------
# Tab 2: 我的持仓与买卖复盘（极简录入名字+成本 -> 自动算压力/止盈/止损 + 1分钟自动刷新盘面分析 + API预留）
# ------------------------------------------------------------------
with tab_pos:
    p_h1, p_h2, p_h3 = st.columns([2.6, 1.3, 1.0])
    p_h1.subheader("💼 我的持仓与盘中分钟级自动诊断")
    auto_1m_monitor = p_h2.toggle("⏱️ 盘中 1 分钟自动刷新分析", value=False, key="pos_auto_1m_toggle")
    manual_pos_refresh = p_h3.button("🔄 立即刷新", type="primary", width="stretch", key="pos_manual_refresh_btn")

    all_stock_names_map = tactical.scanner.meta_cache.get_all_non_st_stocks()
    df_pos_lake = tactical.scanner.load_all_recent_bars(lookback_calendar_days=90) if tactical.scanner.is_lake_ready() else pd.DataFrame()

    # ---------- 区块 1：极简录入（只需输“股票名字 + 成本”，自动分析得出压力位/止盈/止损） ----------
    pf_init = load_portfolio()
    with st.expander("➕ 快速录入持仓 / 记一笔买卖（只需输名字和成本，系统自动算止盈止损）", expanded=(len(pf_init.get("positions", [])) == 0)):
        c_in1, c_in2, c_in3, c_in4 = st.columns([1.4, 1.0, 1.0, 1.0])
        in_query = c_in1.text_input("股票名称（或 6 位代码）", placeholder="直接输名字，如 麦迪科技 / 金健米业", key="pos_in_query").strip()
        in_cost_val = c_in2.number_input("成本 / 成交价", min_value=0.0, value=0.0, step=0.01, format="%.3f", key="pos_in_price")
        in_shares = c_in3.number_input("股数（可选，默认100）", min_value=100, value=100, step=100, key="pos_in_shares")
        in_action = c_in4.selectbox("操作类型", options=["买入", "加仓", "减仓做T", "清仓卖出"], key="pos_in_action")

        matched_c6, matched_nm = resolve_stock_by_name_or_code(in_query, all_stock_names_map)
        auto_tech = None
        if matched_c6:
            sub_in = df_pos_lake[df_pos_lake["code6"] == matched_c6].sort_values("trade_date") if not df_pos_lake.empty else pd.DataFrame()
            auto_tech = compute_technical_levels(sub_in, cost_price=(in_cost_val if in_cost_val > 0 else 0.0))
            st.success(
                f"✅ 已识别：**{matched_c6} {matched_nm}**（最新收盘 `{auto_tech['last_close']}`）｜ "
                f"系统自动分析 → 短期压力位 **`{auto_tech['resistance']}`** ｜ 建议止盈 **`{auto_tech['take_profit']}`** ｜ 建议止损 **`{auto_tech['stop_loss']}`**\n\n"
                f"技术依据：`{auto_tech['level_note']}`"
            )
        elif in_query:
            st.warning(f"未在全市场名录中匹配到“{in_query}”，请检查名称或直接输入 6 位股票代码。")

        c_n1, c_n2, c_n3 = st.columns([1.1, 1.8, 1.5])
        in_date = c_n1.date_input("操作日期", value=datetime.now().date(), key="pos_in_date")
        in_reason = c_n2.text_input("买入/卖出理由（选填）", placeholder="如：机器人回踩5日线低吸", key="pos_in_reason")
        in_note = c_n3.text_input("复盘心得（选填）", placeholder="记录当时的盘面观察", key="pos_in_note")

        if st.button("💾 保存并自动生成止盈止损", type="primary", key="pos_save_btn"):
            if not matched_c6 or in_cost_val <= 0:
                st.error("请输入正确的股票名称（或代码）以及大于 0 的成本/成交价。")
            else:
                # 若是买入/加仓，自动用系统分析出的压力位、止盈位、止损位落盘
                t_res = auto_tech["resistance"] if auto_tech else None
                t_tp = auto_tech["take_profit"] if auto_tech else None
                t_sl = auto_tech["stop_loss"] if auto_tech else None
                record_trade(
                    code=matched_c6,
                    name=matched_nm,
                    action=in_action,
                    price=in_cost_val,
                    shares=int(in_shares),
                    trade_date=in_date.strftime("%Y-%m-%d"),
                    reason=in_reason,
                    review_note=in_note,
                    resistance=t_res,
                    take_profit=t_tp,
                    stop_loss=t_sl,
                )
                st.success(
                    f"已保存：{in_action} {matched_c6} {matched_nm} @ {in_cost_val:.3f}（自动标定压力 {t_res} / 止盈 {t_tp} / 止损 {t_sl}）"
                )
                st.rerun()

    # ---------- 区块 2：1 分钟局部自动刷新监控区（@st.fragment） ----------
    @st.fragment(run_every=(60 if auto_1m_monitor else None))
    def _render_live_portfolio_monitor():
        pf_data = load_portfolio()
        positions = pf_data.get("positions", [])
        trades = pf_data.get("trades", [])
        refresh_ts = datetime.now().strftime("%H:%M:%S")
        mode_hint = "🟢 盘中 1 分钟自动刷新已开启" if auto_1m_monitor else "⚪ 手动刷新模式（盘中可打开上方 1 分钟自动刷新开关）"
        st.caption(f"{mode_hint} ｜ 最近盘面诊断时间：`{refresh_ts}` ｜ AI 接口状态：`{'已接入API' if is_llm_configured() else '本地规则引擎(已预留API接口)'}`")

        pos_codes = [str(p.get("code", "")).strip() for p in positions if str(p.get("code", "")).strip()]
        pos_quotes = svc.fetch_live_quotes(pos_codes) if pos_codes else {}

        total_mv = 0.0
        total_cost = 0.0
        pos_rows = []
        tech_cache: dict[str, dict] = {}
        diag_cache: dict[str, dict] = {}

        for p in positions:
            c6 = str(p.get("code", "")).strip()
            nm = str(p.get("name", c6)).strip()
            sh = int(p.get("shares", 0) or 0)
            cost_p = float(p.get("cost_price", 0.0) or 0.0)
            q = pos_quotes.get(c6, {})
            df_c = df_pos_lake[df_pos_lake["code6"] == c6].sort_values("trade_date") if (not df_pos_lake.empty and c6) else pd.DataFrame()
            tech = compute_technical_levels(df_c, cost_price=cost_p)
            tech_cache[c6] = tech
            diag = analyze_position_intraday(p, q, tech)
            diag_cache[c6] = diag

            now_p = float(q.get("now", 0.0) or 0.0) or (tech["last_close"] if tech["last_close"] > 0 else cost_p)
            pct_today = float(q.get("pct_chg", 0.0) or 0.0)
            buy_p = float(q.get("buy_pressure_pct", 50.0) or 50.0)
            res_p = float(p.get("resistance", 0.0) or 0.0) or tech["resistance"]
            tp_p = float(p.get("take_profit", 0.0) or 0.0) or tech["take_profit"]
            sl_p = float(p.get("stop_loss", 0.0) or 0.0) or tech["stop_loss"]

            mv = now_p * sh
            cost_amt = cost_p * sh
            pnl_amt = mv - cost_amt
            pnl_pct = ((now_p / cost_p - 1.0) * 100.0) if cost_p > 0 else 0.0
            to_res_pct = ((res_p / now_p - 1.0) * 100.0) if (now_p > 0 and res_p > 0) else 0.0
            to_sl_pct = ((sl_p / now_p - 1.0) * 100.0) if (now_p > 0 and sl_p > 0) else 0.0

            total_mv += mv
            total_cost += cost_amt
            pos_rows.append(
                {
                    "实时操作信号": diag["action"],
                    "代码": c6,
                    "名称": nm,
                    "成本价": round(cost_p, 3),
                    "现价": round(now_p, 2),
                    "今日(%)": round(pct_today, 2),
                    "浮盈亏(%)": round(pnl_pct, 2),
                    "主动买(%)": round(buy_p, 1),
                    "短期压力位": round(res_p, 2),
                    "距压力(%)": round(to_res_pct, 1),
                    "止盈位": round(tp_p, 2),
                    "止损位": round(sl_p, 2),
                    "距止损(%)": round(to_sl_pct, 1),
                    "自动盘面分析": diag["summary"],
                }
            )

        total_pnl = total_mv - total_cost
        total_pnl_pct = (total_pnl / total_cost * 100.0) if total_cost > 0 else 0.0
        realized_total = sum(float(t.get("realized_pnl") or 0.0) for t in trades if t.get("realized_pnl") is not None)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("当前持仓总市值", f"¥{total_mv:,.1f}")
        m2.metric("当前总浮盈亏", f"¥{total_pnl:+,.1f}", delta=f"{total_pnl_pct:+.2f}%", delta_color="inverse")
        m3.metric("持仓只数", f"{len(positions)} 只")
        m4.metric("历史已结清盈亏", f"¥{realized_total:+,.1f}")

        st.markdown("### 📋 当前持仓实时监控（点击任意一行展开 K 线复盘、买卖点标记与 AI 诊断）")
        if not pos_rows:
            st.info("当前持仓为空。直接在上方输入「股票名字 + 成本价」即可自动分析止盈止损并开启盘中分钟级监控。")
            return

        pos_df = pd.DataFrame(pos_rows)
        pos_sel = st.dataframe(
            pos_df,
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="my_pos_table_select",
            column_config={
                "今日(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                "浮盈亏(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                "主动买(%)": st.column_config.NumberColumn(format="%.1f%%"),
                "距压力(%)": st.column_config.NumberColumn(format="%+.1f%%"),
                "距止损(%)": st.column_config.NumberColumn(format="%+.1f%%"),
                "自动盘面分析": st.column_config.TextColumn("自动盘面分析", width="large"),
            },
        )

        sel_idx = pos_sel.selection.rows[0] if (pos_sel and hasattr(pos_sel, "selection") and pos_sel.selection.rows) else 0
        sel_pos = positions[sel_idx]
        sel_c6 = str(sel_pos.get("code", "")).strip()
        sel_nm = str(sel_pos.get("name", sel_c6)).strip()
        sel_tech = tech_cache.get(sel_c6, {})
        sel_diag = diag_cache.get(sel_c6, {})
        sel_q = pos_quotes.get(sel_c6, {})
        cur_res = float(sel_pos.get("resistance", 0.0) or 0.0) or float(sel_tech.get("resistance", 0.0))
        cur_tp = float(sel_pos.get("take_profit", 0.0) or 0.0) or float(sel_tech.get("take_profit", 0.0))
        cur_sl = float(sel_pos.get("stop_loss", 0.0) or 0.0) or float(sel_tech.get("stop_loss", 0.0))
        cur_cost = float(sel_pos.get("cost_price", 0.0) or 0.0)

        with st.container(border=True):
            st.markdown(f"#### 📈 {sel_c6} {sel_nm} · 持仓 K 线复盘与实时盘面诊断")
            st.info(
                f"**{sel_diag.get('action', '')}** ｜ {sel_diag.get('summary', '')}\n\n"
                f"📐 技术参考：`{sel_tech.get('level_note', '')}` ｜ 五档委买 `{sel_diag.get('bid_wan', 0):.0f}万` vs 委卖 `{sel_diag.get('ask_wan', 0):.0f}万`"
            )

            # 预留的 AI 大模型一键深度诊断入口（接入 API 后自动启用）
            if st.button(f"🤖 AI 深度诊断 {sel_nm}（已预留大模型 API 接口）", key=f"ai_diag_btn_{sel_c6}"):
                with st.spinner("正在生成盘面诊断..."):
                    ai_res = ai_diagnose_position_with_llm(sel_pos, sel_q, sel_tech, sel_diag)
                if ai_res["ok"]:
                    st.success(f"**[{ai_res['mode']}]**：\n\n{ai_res['text']}")
                else:
                    st.warning(ai_res["text"])

            k_left, k_right = st.columns([2.8, 1.2])
            with k_left:
                df_pk = df_pos_lake[df_pos_lake["code6"] == sel_c6].sort_values("trade_date").copy() if not df_pos_lake.empty else pd.DataFrame()
                if df_pk.empty:
                    df_pk = svc.get_cached_daily(sel_c6, lookback_days=90)
                    if not df_pk.empty and "date" in df_pk.columns:
                        df_pk = df_pk.rename(columns={"date": "trade_date"})
                if df_pk.empty:
                    st.warning(f"暂无 {sel_c6} 本地日线数据。")
                else:
                    df_pk["ma5"] = df_pk["close"].rolling(5).mean()
                    df_pk["ma10"] = df_pk["close"].rolling(10).mean()
                    df_pk["ma20"] = df_pk["close"].rolling(20).mean()
                    fig_p = make_subplots(
                        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.74, 0.26]
                    )
                    fig_p.add_trace(
                        go.Candlestick(
                            x=df_pk["trade_date"],
                            open=df_pk["open"],
                            high=df_pk["high"],
                            low=df_pk["low"],
                            close=df_pk["close"],
                            name="K线",
                            increasing_line_color="#ef4444",
                            decreasing_line_color="#22c55e",
                        ),
                        row=1, col=1,
                    )
                    for mc, mcolor in [("ma5", "#f59e0b"), ("ma10", "#3b82f6"), ("ma20", "#a855f7")]:
                        fig_p.add_trace(
                            go.Scatter(
                                x=df_pk["trade_date"], y=df_pk[mc], mode="lines",
                                name=mc.upper(), line=dict(width=1.3, color=mcolor),
                            ),
                            row=1, col=1,
                        )
                    if cur_cost > 0:
                        fig_p.add_hline(y=cur_cost, line_dash="dot", line_color="#0ea5e9", annotation_text=f"成本 {cur_cost:.2f}", annotation_position="top left", row=1, col=1)
                    if cur_res > 0:
                        fig_p.add_hline(y=cur_res, line_dash="dash", line_color="#f97316", annotation_text=f"短期压力 {cur_res:.2f}", annotation_position="top right", row=1, col=1)
                    if cur_tp > 0:
                        fig_p.add_hline(y=cur_tp, line_dash="dash", line_color="#8b5cf6", annotation_text=f"止盈位 {cur_tp:.2f}", annotation_position="bottom right", row=1, col=1)
                    if cur_sl > 0:
                        fig_p.add_hline(y=cur_sl, line_dash="dash", line_color="#ef4444", annotation_text=f"止损位 {cur_sl:.2f}", annotation_position="bottom left", row=1, col=1)

                    stock_trades = [t for t in trades if str(t.get("code", "")).strip() == sel_c6]
                    buy_pts = [t for t in stock_trades if t.get("action") in ("买入", "加仓")]
                    sell_pts = [t for t in stock_trades if t.get("action") in ("减仓做T", "清仓卖出")]
                    if buy_pts:
                        fig_p.add_trace(
                            go.Scatter(
                                x=[t["trade_date"] for t in buy_pts],
                                y=[float(t["price"]) for t in buy_pts],
                                mode="markers+text",
                                name="买入点(B)",
                                text=[f"B {float(t['price']):.2f}" for t in buy_pts],
                                textposition="bottom center",
                                marker=dict(symbol="triangle-up", size=12, color="#16a34a"),
                            ),
                            row=1, col=1,
                        )
                    if sell_pts:
                        fig_p.add_trace(
                            go.Scatter(
                                x=[t["trade_date"] for t in sell_pts],
                                y=[float(t["price"]) for t in sell_pts],
                                mode="markers+text",
                                name="卖出点(S)",
                                text=[f"S {float(t['price']):.2f}" for t in sell_pts],
                                textposition="top center",
                                marker=dict(symbol="triangle-down", size=12, color="#dc2626"),
                            ),
                            row=1, col=1,
                        )
                    v_cols_p = ["#ef4444" if c >= o else "#22c55e" for c, o in zip(df_pk["close"], df_pk["open"])]
                    vol_f_p = "volume" if "volume" in df_pk.columns else "amount"
                    fig_p.add_trace(go.Bar(x=df_pk["trade_date"], y=df_pk[vol_f_p], name="量能", marker_color=v_cols_p), row=2, col=1)
                    fig_p.update_layout(
                        height=470,
                        xaxis_rangeslider_visible=False,
                        margin=dict(l=16, r=16, t=24, b=16),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    )
                    st.plotly_chart(fig_p, width="stretch")

            with k_right:
                st.markdown("**✏️ 微调点位与复盘笔记**")
                ed_cost = st.number_input("持仓成本", min_value=0.01, value=max(cur_cost, 0.01), step=0.01, format="%.3f", key=f"ed_cost_{sel_c6}")
                ed_sh = st.number_input("持仓股数", min_value=100, value=max(int(sel_pos.get("shares", 100)), 100), step=100, key=f"ed_sh_{sel_c6}")
                ed_res = st.number_input("短期压力位", min_value=0.0, value=float(cur_res), step=0.01, format="%.2f", key=f"ed_res_{sel_c6}")
                ed_tp = st.number_input("止盈位", min_value=0.0, value=float(cur_tp), step=0.01, format="%.2f", key=f"ed_tp_{sel_c6}")
                ed_sl = st.number_input("止损位", min_value=0.0, value=float(cur_sl), step=0.01, format="%.2f", key=f"ed_sl_{sel_c6}")
                ed_note = st.text_area(
                    "复盘记录",
                    value=str(sel_pos.get("review_note") or sel_pos.get("buy_reason") or ""),
                    height=100,
                    key=f"ed_note_{sel_c6}",
                )
                if st.button("💾 保存点位与复盘", type="primary", width="stretch", key=f"save_pos_{sel_c6}"):
                    update_position_levels(
                        code=sel_c6,
                        resistance=ed_res,
                        take_profit=ed_tp,
                        stop_loss=ed_sl,
                        review_note=ed_note,
                        cost_price=ed_cost,
                        shares=int(ed_sh),
                    )
                    st.success(f"已更新 {sel_c6} {sel_nm}！")
                    st.rerun()

    _render_live_portfolio_monitor()

    # ---------- 区块 3：历史买卖流水与交易复盘台账 ----------
    st.divider()
    st.markdown("### 🧾 历史买卖点流水与复盘日志")
    trades_all = load_portfolio().get("trades", [])
    if not trades_all:
        st.caption("暂无交易流水记录。")
    else:
        tr_rows = [
            {
                "日期": t.get("trade_date", ""),
                "操作": t.get("action", ""),
                "代码": t.get("code", ""),
                "名称": t.get("name", ""),
                "成交价": t.get("price", 0.0),
                "股数": t.get("shares", 0),
                "成交额": t.get("amount", 0.0),
                "已实现盈亏(元)": t.get("realized_pnl") if t.get("realized_pnl") is not None else "—",
                "买卖理由": t.get("reason", ""),
                "复盘心得": t.get("review_note", ""),
            }
            for t in trades_all
        ]
        st.dataframe(pd.DataFrame(tr_rows), width="stretch", hide_index=True)
        with st.expander("🗑️ 删除单条误录流水"):
            del_opts = {
                f"{t.get('trade_date')} {t.get('action')} {t.get('code')} {t.get('name')} @{t.get('price')} ({t.get('shares')}股)": t.get("id")
                for t in trades_all[:30]
            }
            pick_del = st.selectbox("选择要删除的流水记录", options=list(del_opts.keys()), key="pos_del_trade_sel")
            if st.button("确认删除该条流水", key="pos_del_trade_btn"):
                delete_trade_record(del_opts[pick_del])
                st.success("已删除该条流水。")
                st.rerun()

# ------------------------------------------------------------------
# Tab 3: 每日热门板块墙 + 分板块独立趋势小图 + 单日涨停梯队复盘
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
# Tab 3: 全市场涨停热点题材 & 强股/断板雷达
# ------------------------------------------------------------------
with tab_scan:
    st.subheader("全 A 股（除 ST）盘后选股：涨停定主线 → 强股回踩/N字/底部 + 断板低吸")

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
# Tab 4: 每日高手复盘拆解（分为「📝 每日复盘」与「🌅 盘前策略」两大板块）
# ------------------------------------------------------------------
with tab_guru:
    st.subheader("高手观点与策略拆解（分为「每日复盘」与「盘前策略」两大板块）")
    llm_st = get_llm_status()
    if llm_st["enabled"]:
        st.success(f"🤖 **AI 深度结构化拆解已就绪**：当前模型 `{llm_st['model']}`（{llm_st['provider']}）")
    else:
        st.info("💡 尚未在 `.env` 配置 AI Key（当前使用本地确定性拆解；填上 `GEMINI_API_KEY` 或 `LLM_API_KEY` 后立刻升级为 AI 深度结构化拆解）。")

    sub_review, sub_premarket = st.tabs(["📝 每日复盘（盘后大局观与战法总结）", "🌅 盘前策略（早盘分板块硬锚定与仓位纪律）"])

    # -------------------- 子板块 1：📝 每日复盘 --------------------
    with sub_review:
        with st.expander("➕ 录入新的「每日复盘」（自动去水，拆解大盘大局观、战法与分板块锚定）", expanded=not bool(guru_reviews)):
            g_r1, g_r2, g_r3 = st.columns([1, 1.5, 2.5])
            rev_date = g_r1.text_input(
                "复盘日期",
                value=datetime.now().strftime("%Y-%m-%d"),
                key="guru_rev_date",
            ).strip()
            rev_title = g_r2.text_input(
                "高手名称 / 标题",
                value=st.session_state.get("guru_title_val", ""),
                placeholder="例如：空空龙 盘后复盘",
                key="guru_rev_title",
            ).strip()
            rev_url = g_r3.text_input(
                "原文链接（公开网页支持自动抓正文）",
                placeholder="https://...",
                key="guru_rev_url",
            ).strip()

            u_c1, _ = st.columns([1, 3])
            if u_c1.button("🌐 自动读取网页正文", width="stretch", key="btn_fetch_rev"):
                with st.spinner("正在尝试读取网页正文..."):
                    f_res = fetch_public_article(rev_url)
                if f_res.get("ok"):
                    st.session_state["guru_title_val"] = f_res.get("title", "")
                    st.session_state["guru_body_val"] = f_res.get("text", "")
                    st.success(f"抓取成功：《{f_res.get('title', '')}》")
                else:
                    st.warning(f_res.get("error", "读取失败"))

            rev_body = st.text_area(
                "盘后复盘正文（自动过滤拉票/点赞/直播广告）",
                value=st.session_state.get("guru_body_val", ""),
                height=160,
                key="guru_rev_body",
            )

            b_c1, b_c2 = st.columns([1.2, 1.8])
            use_llm = b_c1.checkbox(
                "同时调用外部 AI API 总结（需先在 .env 配 LLM_API_KEY）",
                value=is_llm_configured(),
                disabled=not is_llm_configured(),
                key="chk_llm_rev",
            )
            if b_c2.button("🔍 一键拆解并保存「每日复盘」", type="primary", width="stretch"):
                if not rev_body.strip():
                    st.error("请先读取网页或粘贴盘后复盘正文。")
                else:
                    with st.spinner("正在去水并结构化拆解（已启用 AI 深度解析）..." if use_llm else "正在本地去水拆解..."):
                        parsed = (
                            analyze_review_with_ai(rev_body, category="每日复盘")
                            if use_llm
                            else {**parse_guru_review(rev_body), "ai_summary": ""}
                        )
                        record = {
                            "category": "每日复盘",
                            "review_date": rev_date or datetime.now().strftime("%Y-%m-%d"),
                            "title": rev_title or "高手盘后复盘",
                            "url": rev_url,
                            "themes": parsed["themes"],
                            "stocks": parsed["stocks"],
                            "market_points": parsed["market_points"],
                            "strategy_points": parsed["strategy_points"],
                            "sector_breakdown": [
                                {k: v for k, v in item.items() if k != "stocks_raw"}
                                for item in parsed["sector_breakdown"]
                            ],
                            "ai_summary": parsed.get("ai_summary", ""),
                        }
                        save_guru_review(record)
                        st.session_state.pop("live_data", None)
                    st.success("✅ 已拆解并归档到「每日复盘」（分板块锚定已同步到右侧「盘前策略」）。")
                    st.rerun()

        all_recs = load_guru_reviews()
        daily_recs = [
            (idx, r) for idx, r in enumerate(all_recs) if r.get("category", "每日复盘") == "每日复盘"
        ]
        if not daily_recs:
            st.info("暂无「每日复盘」归档，点击上方录入即可自动拆解。")
        else:
            sel_c1, sel_c2 = st.columns([4, 1])
            picked_pos = sel_c1.selectbox(
                "选择查看的「每日复盘」档案",
                options=list(range(len(daily_recs))),
                format_func=lambda i: f"{daily_recs[i][1].get('review_date', '')} ｜ {daily_recs[i][1].get('title', '')}（点名 {len(daily_recs[i][1].get('stocks', []))} 只）",
                key="guru_daily_select",
            )
            real_idx, cur_rev = daily_recs[picked_pos]
            if sel_c2.button("🗑️ 删除该篇复盘", width="stretch", key="del_daily_rev"):
                delete_guru_review(real_idx)
                st.rerun()

            st.caption(
                f"复盘日期：**`{cur_rev.get('review_date', '')}`** ｜ 核心主线：**`{' 、 '.join(cur_rev.get('themes', [])) or '—'}`**"
            )
            if cur_rev.get("ai_summary"):
                st.markdown("#### 🤖 AI 深度复盘总结")
                st.markdown(cur_rev["ai_summary"])
                st.divider()

            p_c1, p_c2 = st.columns(2)
            with p_c1:
                st.markdown("#### 📊 大盘大局观与量能判断")
                for pt in (cur_rev.get("market_points") or []):
                    st.markdown(f"- {pt}")
            with p_c2:
                st.markdown("#### 💡 核心战法与复盘要点")
                for pt in (cur_rev.get("strategy_points") or []):
                    st.markdown(f"- {pt}")

            all_stks = cur_rev.get("stocks") or []
            if all_stks:
                st.divider()
                st.markdown(f"#### 📌 复盘点名全 A 股标的汇总（共 {len(all_stks)} 只）")
                st.markdown(" 、 ".join(f"`{s['name']}({s['code']})`" for s in all_stks))

    # -------------------- 子板块 2：🌅 盘前策略 --------------------
    with sub_premarket:
        with st.expander("➕ 录入今日「盘前策略 / 早盘早报」（可选，不录则自动承接昨晚复盘的板块锚定）", expanded=False):
            pm_c1, pm_c2 = st.columns([1, 2])
            pm_date = pm_c1.text_input(
                "策略交易日",
                value=datetime.now().strftime("%Y-%m-%d"),
                key="pm_date_input",
            ).strip()
            pm_title = pm_c2.text_input(
                "盘前策略标题 / 来源",
                placeholder="例如：空空龙 12-21 早盘竞价前瞻",
                key="pm_title_input",
            ).strip()
            pm_body = st.text_area(
                "盘前策略正文（支持直接粘贴早盘消息、竞价预期或板块锚定）",
                height=140,
                key="pm_body_input",
            )
            if st.button("🔍 一键解析并保存「盘前策略」", type="primary"):
                if not pm_body.strip():
                    st.error("请先粘贴盘前策略正文。")
                else:
                    with st.spinner("正在用 AI 深度解析盘前板块锚定与重点标的..." if is_llm_configured() else "正在本地提取盘前板块锚定..."):
                        parsed_pm = (
                            analyze_review_with_ai(pm_body, category="盘前策略")
                            if is_llm_configured()
                            else {**parse_guru_review(pm_body), "ai_summary": ""}
                        )
                        save_guru_review(
                            {
                                "category": "盘前策略",
                                "review_date": pm_date or datetime.now().strftime("%Y-%m-%d"),
                                "title": pm_title or "盘前早盘策略",
                                "url": "",
                                "themes": parsed_pm["themes"],
                                "stocks": parsed_pm["stocks"],
                                "market_points": parsed_pm["market_points"],
                                "strategy_points": parsed_pm["strategy_points"],
                                "sector_breakdown": [
                                    {k: v for k, v in item.items() if k != "stocks_raw"}
                                    for item in parsed_pm["sector_breakdown"]
                                ],
                                "ai_summary": parsed_pm.get("ai_summary", ""),
                            }
                        )
                        st.session_state.pop("live_data", None)
                    st.success("✅ 今日盘前策略已保存！")
                    st.rerun()

        all_recs = load_guru_reviews()
        # 优先展示专门录入的“盘前策略”，同时允许切换查看昨晚“每日复盘”里拆出来的盘前锚定表
        pm_recs = [(idx, r) for idx, r in enumerate(all_recs) if r.get("sector_breakdown") or r.get("category") == "盘前策略"]
        if not pm_recs:
            st.info("暂无盘前策略锚定。请录入盘前策略或先在「📝 每日复盘」录入昨晚复盘。")
        else:
            pm_s1, pm_s2 = st.columns([4, 1])
            pm_pos = pm_s1.selectbox(
                "选择盘前策略来源（默认最新）",
                options=list(range(len(pm_recs))),
                format_func=lambda i: f"[{pm_recs[i][1].get('category', '每日复盘')}] {pm_recs[i][1].get('review_date', '')} ｜ {pm_recs[i][1].get('title', '')}",
                key="guru_pm_select",
            )
            pm_real_idx, cur_pm = pm_recs[pm_pos]
            if pm_s2.button("🗑️ 删除该条策略", width="stretch", key="del_pm_rev"):
                delete_guru_review(pm_real_idx)
                st.rerun()

            st.caption(
                f"适用策略：**`{cur_pm.get('title', '')}`**（{cur_pm.get('review_date', '')}） ｜ "
                f"主攻方向：**`{' 、 '.join(cur_pm.get('themes', [])) or '—'}`**"
            )

            # 1. 盘前核心：分板块早盘硬锚定验证表
            sec_bd = cur_pm.get("sector_breakdown") or []
            if sec_bd:
                st.markdown("#### 🔥 分板块早盘硬锚定验证表（开盘 15~20 分钟谁先达标，资金就真去哪）")
                st.dataframe(pd.DataFrame(sec_bd), width="stretch", hide_index=True)

            # 2. 仓位与早盘风控纪律
            m_pts = cur_pm.get("market_points") or []
            if m_pts:
                st.markdown("#### 🛡️ 早盘量能锚点与仓位铁律")
                for pt in m_pts:
                    st.markdown(f"- {pt}")

            if cur_pm.get("ai_summary"):
                st.markdown("#### 🤖 AI 盘前策略总结")
                st.markdown(cur_pm["ai_summary"])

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
