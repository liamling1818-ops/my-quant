"""极简四层选股与盯盘组合组件（不推倒重来，将原有 4 Tab / 8 池收口为 第一层页顶 + 2 模式 + 唯一盯盘台）."""

from __future__ import annotations

from datetime import datetime as _dt
import json
from pathlib import Path
import time
from typing import Callable

import pandas as pd
import streamlit as st

from config import BASE_DIR

from ai.sentiment_anchor_engine import (
    add_to_catalyst_pool,
    evaluate_anchors_and_sentiment_live,
    extract_news_bullish_themes,
    fetch_catalyst_pool_live,
    fetch_daily_news_brief,
    load_premarket_plan,
    parse_premarket_strategy,
    remove_from_catalyst_pool,
)
from monitor.auction_top20 import scan_auction_top20_scored
from monitor.intraday_anomaly_radar import scan_mainboard_anomalies
from monitor.sector_clock import (
    build_standard_theme_map,
    compute_dynamic_sector_clock,
    overlay_live_market_clock,
    run_three_scenarios_scanner,
    run_unified_mode1_screener,
)
from monitor.top8_funnel_engine import run_inner_top8_tick, run_outer_funnel_step
from monitor.watchlist_bus import push_to_watch_radar
from quant.export_image import render_picks_summary_png


def _ensure_layer1_and_plan_state() -> tuple[dict, dict, dict, dict]:
    """初始化第一层大盘周期时钟、盘前计划、早报与全局支撑/先锋核验状态."""
    if "sector_clock_res" not in st.session_state:
        with st.spinner("正在计算第一层大盘周期并拉取 0 积分实时盘面校准..."):
            st.session_state["sector_clock_res"] = overlay_live_market_clock(compute_dynamic_sector_clock())
    if "sent_premarket_plan" not in st.session_state:
        st.session_state["sent_premarket_plan"] = load_premarket_plan()
    if "sent_news_raw" not in st.session_state:
        try:
            raw_n = fetch_daily_news_brief()
            st.session_state["sent_news_raw"] = raw_n
            st.session_state["sent_news_ana"] = extract_news_bullish_themes(raw_n, use_ai=False) if raw_n.get("ok") else {}
        except Exception:
            st.session_state["sent_news_raw"] = {"ok": False}
            st.session_state["sent_news_ana"] = {}
    if "sent_live_eval" not in st.session_state:
        try:
            st.session_state["sent_live_eval"] = evaluate_anchors_and_sentiment_live(
                plan=st.session_state["sent_premarket_plan"],
                news_analysis=st.session_state.get("sent_news_ana") or {},
                simulate_prev_close=False,
            )
        except Exception:
            st.session_state["sent_live_eval"] = {}
    return (
        st.session_state.get("sector_clock_res") or {},
        st.session_state.get("sent_premarket_plan") or {},
        st.session_state.get("sent_news_ana") or {},
        st.session_state.get("sent_live_eval") or {},
    )


def render_layer1_global_header() -> tuple[dict, dict, dict, dict]:
    """第一层（全局固定）：大盘周期与仓位总闸 + 上证支撑破位监测 + 全市场情绪先锋与温度."""
    clk, plan, news_ana, ev_res = _ensure_layer1_and_plan_state()
    if not clk.get("ok"):
        st.error(clk.get("error") or "无法计算第一层大盘周期时钟")
        return clk, plan, news_ana, ev_res

    clk_df: pd.DataFrame = clk["clock_df"]
    live_ov = clk.get("live_overlay") or {}
    ma = (ev_res or {}).get("market_anchor_eval") or {}

    if live_ov:
        gate_short = live_ov["live_gate"]
        gate_sub = f"第一层大盘总闸 · {live_ov['phase_tag']} {live_ov['captured_at']}"
        style_short = live_ov["live_style"]
        style_sub = f"双创vs300 {live_ov['sc_vs_300']:+.2f}% | 涨停{live_ov['zt_live']}/跌停{live_ov['dt_live']}"
        top3_list = live_ov.get("live_top_inds") or (clk_df[clk_df["_is_active"]]["主线板块"].head(3).tolist() if not clk_df.empty else [])
        caption_line = f"📌 **{live_ov['detail']}** ｜ 第一层仓位规则：🟢≥60分满4仓 · 🟠冰点开2仓 · 🟡50~60分限1仓 · 🔴<50分关闸0仓(旧仓破MA5减)"
    else:
        top3_list = clk_df[clk_df["_is_active"]]["主线板块"].head(3).tolist() if not clk_df.empty else []
        gate_short = str(clk.get("gate_label") or "🟡 震荡防守")
        gate_sub = f"第一层大盘总闸 · 日线湖 {clk.get('as_of_date', '-')}"
        style_short = str(clk.get("style_compass") or "🔄 均衡轮动").split("（")[0]
        style_sub = f"双创5日超额 {float(clk.get('sc_excess_5d', 0.0) or 0.0):+.2f}%"
        caption_line = f"📌 **第一层纪律**：{clk.get('gate_reason', '')}"

    sup_txt = " / ".join(f"{x:.0f}" for x in (ma.get("supports") or [])) or "—"
    res_txt = " / ".join(f"{x:.0f}" for x in (ma.get("resistances") or [])) or "—"
    idx_pct_s = f" ({ma['index_pct']:+.2f}%)" if ma.get("index_pct") is not None else ""
    idx_status = str(ma.get("index_status") or style_short)
    pio = ma.get("pioneer") or {}
    temp_v = ma.get("premarket_temp")
    temp_str = f"🌡️{temp_v:.0f}°" if temp_v is not None else ""
    pio_str = f"{pio.get('name', '未配')} {pio.get('status', '')}".strip() if pio.get("name") else (" · ".join(top3_list) if top3_list else "暂无活跃主线")

    c1, c2, c3, c4 = st.columns([1.45, 1.55, 1.55, 0.85])
    with c1.container(border=True):
        st.caption(f"🚦 {gate_sub}")
        st.markdown(f"**{gate_short}**")
    with c2.container(border=True):
        st.caption(f"🧭 {style_sub} ｜ 支撑 `{sup_txt}` / 压 `{res_txt}`")
        st.markdown(f"**{idx_status}**{idx_pct_s}")
    with c3.container(border=True):
        st.caption(f"🔥 全局情绪先锋 {temp_str} ｜ 活跃主线：{'·'.join(top3_list[:3]) or '-'}")
        st.markdown(f"**{pio_str}**")
    with c4:
        st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 刷新第一层", use_container_width=True, key="l1_refresh_global"):
            st.session_state["sector_clock_res"] = overlay_live_market_clock(compute_dynamic_sector_clock(force_refresh=False))
            st.session_state["sent_live_eval"] = evaluate_anchors_and_sentiment_live(
                plan=plan,
                news_analysis=news_ana,
                simulate_prev_close=False,
            )
            st.rerun()

    st.caption(caption_line)
    fresh = clk.get("lake_freshness") or {}
    if fresh.get("is_stale"):
        sync_cmd = fresh.get("sync_cmd") or ""
        alert_txt = fresh.get("message") or "🚨 本地日线湖已滞后，请先同步最新日线！"
        if sync_cmd:
            alert_txt += f"\n\n一键补齐命令：`{sync_cmd}`"
        if fresh.get("severity") == "critical":
            st.error(alert_txt)
        else:
            st.warning(alert_txt)
    lvl = ma.get("index_level")
    if lvl == "severe_break":
        st.error(f"🚨 **全局大盘严重破位警报**：{ma.get('index_status')} —— {ma.get('index_action')}")
    elif lvl == "support_break":
        st.warning(f"⚠️ **全局大盘破位预警**：{ma.get('index_status')} —— {ma.get('index_action')}")

    with st.expander("📊 展开第二层 16 大主线板块时钟 & 行情源设置", expanded=False):
        p1, p2, p3 = st.columns([1.6, 1.2, 1.2])
        p1.selectbox("实时行情源", ["腾讯免费(0积分)", "通达信 tdxAIDATA"], index=0, key="s3_quote_src")
        only_active_clk = p2.checkbox("仅看活跃主线", value=True, key="s3_only_active")
        if p3.button("🔄 重算本地板块时钟", key="btn_refresh_clock", use_container_width=True):
            st.session_state["sector_clock_res"] = overlay_live_market_clock(compute_dynamic_sector_clock(force_refresh=True))
            st.rerun()
        ms = clk.get("market_summary") or {}
        st.caption(
            f"全A涨停/跌停：**{ms.get('mkt_zt', 0)} / {ms.get('mkt_dt', 0)}** | 3日跌停：**{ms.get('mkt_dt_3d', 0)}家** | "
            f"成交额：**{ms.get('total_amt_yi', 0):.0f}亿**（量比20日 `{ms.get('amt_ratio_20', 1.0)}x`）| 上涨占比：**{ms.get('up_ratio', 0)}%**"
        )
        show_cols = [
            "主线板块", "活跃", "高弹性活跃", "阶段判定", "10日涨停", "涨停密度(%)", "今日涨停", "炸板率(%)",
            "今日涨跌(%)", "回调天数", "自高点回撤(%)", "4维命中", "策略动作建议",
        ]
        show_cols = [c for c in show_cols if c in clk_df.columns]
        view_clk = clk_df[clk_df["_is_active"]] if only_active_clk else clk_df
        st.dataframe(view_clk[show_cols], use_container_width=True, hide_index=True)

    return clk, plan, news_ana, ev_res


def _load_qlib_ai_signals() -> tuple[dict, dict[str, dict]]:
    """读取 Qlib Golden26 盘后回流信号（latest JSON + 全市场最新交易日 Parquet 映射）."""
    latest_path = BASE_DIR / "data" / "qlib_ai_latest.json"
    parquet_path = BASE_DIR / "data" / "qlib_ai_signals.parquet"
    latest_payload: dict = {}
    ai_map: dict[str, dict] = {}
    try:
        if latest_path.exists():
            latest_payload = json.loads(latest_path.read_text(encoding="utf-8"))
    except Exception:
        latest_payload = {}
    try:
        if parquet_path.exists():
            pdf = pd.read_parquet(parquet_path, columns=["trade_date", "symbol", "ai_score", "ai_rank", "ai_pct_rank"])
            if not pdf.empty:
                max_dt = pdf["trade_date"].max()
                sub = pdf[pdf["trade_date"] == max_dt]
                for row in sub.itertuples(index=False):
                    ai_map[str(row.symbol)] = {
                        "ai_score": float(row.ai_score),
                        "ai_rank": int(row.ai_rank),
                        "ai_pct_rank": float(row.ai_pct_rank),
                    }
    except Exception:
        ai_map = {}
    return latest_payload, ai_map


def _fmt_qlib_ai_badge(symbol: str, ai_map: dict[str, dict]) -> str:
    """将全市场 AI_Score 分位格式化为模式一主榜双共振徽章."""
    info = ai_map.get(str(symbol))
    if not info:
        return "—"
    top_pct = max(0.1, round(100.0 - float(info["ai_pct_rank"]), 1))
    rank_i = int(info["ai_rank"])
    if top_pct <= 5.0:
        return f"🔥 AI前{top_pct:.1f}% (#{rank_i})"
    if top_pct <= 15.0:
        return f"🤖 AI前{top_pct:.1f}% (#{rank_i})"
    return f"AI前{top_pct:.0f}%"


def _render_qlib_ai_table_section(
    qlib_latest: dict,
    m1_symbols: set[str],
    clk: dict,
    render_kline_fn: Callable,
    render_ai_diag_fn: Callable,
    key_prefix: str = "m1_qai",
) -> None:
    """渲染独立 Qlib Golden26 AI 多因子选股榜单（支持双共振标注、推入盯盘台与 K 线查看）."""
    top30 = qlib_latest.get("top30") or []
    if not top30:
        st.info(
            "尚未检测到 Qlib AI 选股回流文件（`my_quant/data/qlib_ai_latest.json`）。\n\n"
            "收盘更新 CNEquity 后运行 Windows：`d:\\qlib\\examples\\my_quant_lab\\run_daily.ps1`"
            " 或 macOS：`../qlib/examples/my_quant_lab/run_daily.sh` 即可自动生成。"
        )
        return

    mt = qlib_latest.get("market_timing") or {}
    gate_lbl = mt.get("gate_label") or "—"
    v25_sc = mt.get("mkt_v25_score")
    sug_pos = mt.get("suggested_position_pct")
    dt_str = qlib_latest.get("trade_date") or "-"
    univ_cnt = qlib_latest.get("universe_count") or 0

    h1, h2 = st.columns([3.6, 1.0])
    h1.caption(
        f"🤖 **Qlib Golden26（11自研 + 15精选量价 · T+5 非线性打分）** ｜ 数据日 `{dt_str}`（活跃非ST主板 `{univ_cnt}` 只）｜ "
        f"V25闸门：**{gate_lbl}**（`{v25_sc}`分 · 建议仓位 `{sug_pos}%`）｜ 样本外实证：年化 `+18.45%` / 回撤 `-12.56%` / 夏普 `1.08`"
    )
    if h2.button("🔄 刷新本地AI表", use_container_width=True, key=f"{key_prefix}_reload_btn"):
        st.rerun()

    rows = []
    for item in top30:
        sym = str(item.get("symbol") or "")
        top_pct = max(0.1, round(100.0 - float(item.get("ai_pct_rank", 0.0)), 1))
        is_both = sym in m1_symbols
        rows.append({
            "AI排名": f"#{int(item['rank'])}",
            "双共振": "🌟 规则+AI双共振" if is_both else "🤖 AI独立精选",
            "名称(代码)": f"{item.get('name', '')} ({sym[:6]})",
            "AI打分": f"{float(item['ai_score']):+.4f}",
            "全市场分位": f"前 {top_pct:.1f}%",
            "收盘 / 涨跌": f"{float(item['close']):.2f} ({float(item['ret1_pct']):+.2f}%)",
            "20日均额": f"{float(item['amt20_yi']):.1f}亿",
            "急杀冰点分": f"{item['left_ice_score']:+.2f}" if item.get("left_ice_score") is not None else "—",
            "拉伸度(Z)": f"{item['stretch_z']:+.2f}" if item.get("stretch_z") is not None else "—",
            "20日套牢偏离": f"{float(item['chip_overhead_20']) * 100:+.1f}%" if item.get("chip_overhead_20") is not None else "—",
        })
    qdf = pd.DataFrame(rows)
    ev_q = st.dataframe(
        qdf,
        use_container_width=True,
        hide_index=True,
        height=min(460, 46 + 35 * len(qdf)),
        on_select="rerun",
        selection_mode="multi-row",
        key=f"{key_prefix}_df",
    )
    sel_q = (ev_q.get("selection") or {}).get("rows") or []
    if sel_q:
        qc1, _ = st.columns([1.8, 3.2])
        if qc1.button(f"📲 推入 AI 盯盘台 ({len(sel_q)}只 · Qlib AI选股)", type="primary", use_container_width=True, key=f"{key_prefix}_push_btn"):
            payload_q = []
            for i in sel_q:
                it = top30[i]
                px = float(it.get("close") or 0.0)
                payload_q.append({
                    "symbol": str(it["symbol"]),
                    "name": str(it.get("name") or it["symbol"]),
                    "source_strategy": f"🤖Qlib_Golden26 #{it['rank']} (AI {float(it['ai_score']):+.3f})",
                    "buy_price": px,
                    "defense_price": round(px * 0.94, 2) if px > 0 else 0.0,
                    "target_price": round(px * 1.07, 2) if px > 0 else 0.0,
                    "watch_mode": "盘中实时盯盘",
                    "risk_summary": f"Qlib Golden26 Top#{it['rank']} · 均额{it['amt20_yi']}亿 · 冰点{it.get('left_ice_score')}",
                })
            cnt_q = push_to_watch_radar(payload_q)
            st.session_state.pop("latest_watch_df", None)
            st.success(f"✅ 已推送 {cnt_q} 只 Qlib AI 选股标的至 Tab 2【🤖 唯一 AI 盯盘台】！")

    pick_it = top30[sel_q[-1]] if sel_q else top30[0]
    p_sym = str(pick_it["symbol"])
    p_name = str(pick_it.get("name") or p_sym)
    p_px = float(pick_it.get("close") or 0.0)
    with st.expander(f"📈 日K线 & 🤖 AI 诊断：{p_name} ({p_sym})", expanded=bool(sel_q)):
        qk1, qk2, qk3 = st.columns([2.2, 0.9, 1.3])
        qk1.caption(f"Qlib 排名：**#{pick_it['rank']}** ｜ AI打分 `{float(pick_it['ai_score']):+.4f}` ｜ 20日均额 `{pick_it['amt20_yi']}亿`")
        q_days = qk2.selectbox("周期", options=[60, 90, 120, 250], index=2, format_func=lambda x: f"近 {x} 日", key=f"{key_prefix}_kdays")
        run_ai_q = qk3.button(f"🤖 AI 分析 {p_name}", type="primary", use_container_width=True, key=f"{key_prefix}_ai_{p_sym}")
        render_ai_diag_fn(
            symbol=p_sym,
            name=p_name,
            row_context=pick_it,
            market_context=st.session_state.get("sector_clock_res") or clk,
            key_prefix=key_prefix,
            trigger_now=run_ai_q,
        )
        render_kline_fn(
            symbol=p_sym,
            name=p_name,
            buy_price=p_px,
            defense_price=round(p_px * 0.94, 2) if p_px > 0 else 0.0,
            target_price=round(p_px * 1.07, 2) if p_px > 0 else 0.0,
            days=int(q_days),
        )


def render_mode1_unified_panel(
    clk: dict,
    render_kline_fn: Callable,
    render_ai_diag_fn: Callable,
    scroll_anchor_fn: Callable,
) -> None:
    """模式一：日 K 优质股精选池（6合1统一排序 Top 8 + 盘中实时验真 + 独立🐉妖股弱转强早盘观察池）."""
    st.caption(
        "🌟 **模式一 V2.8.6（晚上日K选一版 → 早上全池叠加板块重排 → 尾盘准日K实时重算）**："
        "盘中全 4 大池（主榜 / `📈大N拐头` / `🏛️大中军` / `🐉妖股`）统一接入实时板块体温——**强共振板块正向加分突出前排，偏弱板块严守 0 扣分仅给 `❄️暂非买点` 标识**；"
        "特别看好的心水股可一键 **「⭐ 锁定为笃定埋伏」** 送入 AI 盯盘台，**免板块考核、到买点直上直拿止盈/止损**！"
    )
    if "m1_exclude_large" not in st.session_state:
        st.session_state["m1_exclude_large"] = False
    only_small_cap = bool(st.session_state["m1_exclude_large"])

    c1, c2, c3, c4, c5, c6, c7 = st.columns([1.25, 1.2, 1.35, 0.95, 0.9, 0.72, 0.88])
    run_m1 = c1.button("🚀 选股 / 早盘重排", type="primary", use_container_width=True, key="m1_run_btn")
    run_eod_live = c2.button(
        "🌇 尾盘准日K重算",
        use_container_width=True,
        key="m1_run_eod_btn",
        help="路2（14:30~14:55 尾盘专用）：0 积分 3 秒批量拉全主板今日实时行情拼成准日 K，提前 15 分钟重算今天完整走势下的最新全套排名！",
    )
    toggle_no_lc = c3.button(
        "✅ 已去大中军 · 恢复全池" if only_small_cap else "🚫 去掉大中军重排",
        use_container_width=True,
        key="m1_no_large_btn",
        help="一键剔除 ≥300亿 大市值中军，仅用中小盘高弹性股重新排名（主榜 + 大N雷达同步生效；大中军仍保留在独立 Tab 中）",
    )
    if toggle_no_lc:
        st.session_state["m1_exclude_large"] = not only_small_cap
        only_small_cap = bool(st.session_state["m1_exclude_large"])
    auto_m1 = c4.toggle(
        "🟢 1分钟重排",
        value=False,
        key="m1_auto_refresh",
        help="开启后每 60 秒按实时盘口与板块强弱全池动态重排",
    )
    hide_broken = c5.checkbox("🙈 隐藏破位", value=False, key="m1_hide_broken")
    top_n_m1 = c6.number_input("条数", min_value=8, max_value=30, value=20, step=2, key="m1_top_n")
    max_z_m1 = c7.slider("控高(Z)", min_value=1.0, max_value=2.2, value=1.5, step=0.1, key="m1_max_z")
    quote_src = "tencent" if "腾讯" in str(st.session_state.get("s3_quote_src", "腾讯")) else "tdx"

    def _render_m1_body(force_run: bool = False, is_auto: bool = False, use_live_bar: bool = False) -> None:
        now_ts = time.time()
        last_ts = float(st.session_state.get("m1_last_ts") or 0.0)
        prev_small_opt = st.session_state.get("m1_last_only_small")
        need_run = (
            force_run
            or use_live_bar
            or toggle_no_lc
            or (prev_small_opt is not None and prev_small_opt != bool(only_small_cap))
            or (is_auto and ("m1_res" not in st.session_state or (now_ts - last_ts) >= 55.0))
        )
        if need_run:
            spin_msg = (
                "🌇 正在 0 积分批量拉取全主板今日实时行情拼接准日K，重算全套策略排名（约 3~5 秒）..."
                if use_live_bar
                else ("🚫 正在去掉 ≥300亿 大中军并重新全池排优..." if only_small_cap else "正在运行 V2.8.6 全主板选股 & 盘中全池板块共振重排...")
            )
            with st.spinner(spin_msg):
                res_new = run_unified_mode1_screener(
                    quote_source=quote_src,
                    top_n=int(top_n_m1),
                    max_stretch_z=float(max_z_m1),
                    exclude_large_from_main=bool(only_small_cap),
                    use_live_bar=bool(use_live_bar),
                )
            st.session_state["m1_res"] = res_new
            st.session_state["m1_last_ts"] = time.time()
            st.session_state["m1_last_str"] = _dt.now().strftime("%H:%M:%S")
            st.session_state["m1_last_only_small"] = bool(only_small_cap)
            if res_new.get("ok") and res_new.get("clock"):
                st.session_state["sector_clock_res"] = overlay_live_market_clock(res_new["clock"])

        qlib_latest, qlib_ai_map = _load_qlib_ai_signals()
        m1_res = st.session_state.get("m1_res")
        last_str = st.session_state.get("m1_last_str") or "-"
        if not m1_res:
            st.info("晚上点击 **「🚀 选股 / 早盘重排」** 出日K预案；次日开盘再点一次（或开 1 分钟重排）按实时板块全池重排；点 **「🚫 去掉大中军重排」** 可随时剔除 ≥300亿 中军纯排弹性股；尾盘 14:35 可点 **「🌇 尾盘准日K重算」**。")
            if qlib_latest.get("top30"):
                with st.expander(f"🤖 Qlib Golden26 AI 选股独立榜单 Top {len(qlib_latest['top30'])}（最新 `{qlib_latest.get('trade_date', '-')}`）", expanded=True):
                    _render_qlib_ai_table_section(
                        qlib_latest=qlib_latest,
                        m1_symbols=set(),
                        clk=clk,
                        render_kline_fn=render_kline_fn,
                        render_ai_diag_fn=render_ai_diag_fn,
                        key_prefix="m1_qai_preview",
                    )
            return
        if not m1_res.get("ok"):
            st.error(m1_res.get("error") or "模式一选股失败")
            return

        if m1_res.get("live_bar_applied"):
            sess_tag = "🌇 尾盘准日K已重算（含今日实时K线）"
        elif m1_res.get("is_live_session"):
            sess_tag = "🟢 早盘/盘中全池板块共振重排已生效"
        else:
            sess_tag = "📋 盘后/盘前日K底池预案（开盘后自动全池重排）"
        cap_mode_tag = " · 🚫已去大中军(<300亿重排)" if only_small_cap else " · 🌐全池含大中军"
        if m1_res.get("live_bar_note"):
            st.info(f"🌇 **准日K模式提示**：{m1_res['live_bar_note']}")
        tc = m1_res.get("tag_counts") or {}
        l4_themes = m1_res.get("left_4d_themes") or []
        l4_s = f" · 4维板块冰点：`{'/'.join(l4_themes)}`" if l4_themes else ""
        live_res_themes = m1_res.get("live_resonating_themes") or []
        live_weak_themes = m1_res.get("live_weak_themes") or []
        res_s = f" · 🔥强共振加分：`{'/'.join(live_res_themes)}`" if live_res_themes else ""
        weak_s = f" · ❄️偏弱(仅标不扣分)：`{'/'.join(live_weak_themes)}`" if live_weak_themes else ""
        df_m1: pd.DataFrame = m1_res.get("df", pd.DataFrame())
        bn_df: pd.DataFrame = m1_res.get("bign_radar_df", pd.DataFrame())
        lc_df: pd.DataFrame = m1_res.get("large_cap_df", pd.DataFrame())
        ddf: pd.DataFrame = m1_res.get("dragon_df", pd.DataFrame())

        # 一键导出当前所有选股池（代码 + 名称）为高清 PNG 图片
        exp_sections: list[tuple[str, pd.DataFrame, str]] = [
            ("主榜优序 Top", df_m1, "#38BDF8"),
            ("自适应大N拐头雷达", bn_df, "#F59E0B"),
            ("大市值中军参考", lc_df, "#A78BFA"),
            ("妖股弱转强观察", ddf, "#F43F5E"),
        ]
        m2_cached = st.session_state.get("m2_scan_res") or {}
        m2_df_all = m2_cached.get("df") if isinstance(m2_cached, dict) else None
        if isinstance(m2_df_all, pd.DataFrame) and not m2_df_all.empty and "选股分层" in m2_df_all.columns:
            m2_sub = m2_df_all[m2_df_all["选股分层"].astype(str).str.contains("早盘热板", na=False)].head(12)
            if not m2_sub.empty:
                exp_sections.append(("模式二·盘中主攻", m2_sub, "#10B981"))

        png_bytes = render_picks_summary_png(
            sections=exp_sections,
            as_of_date=str(m1_res.get("as_of_date", "-")),
            captured_at=last_str,
            subtitle="已去大中军(<300亿)" if only_small_cap else "全池公平排序",
        )
        file_dt = str(m1_res.get("as_of_date", "")).replace("-", "") or _dt.now().strftime("%Y%m%d")
        cap_col, exp_col = st.columns([3.6, 1.2])
        cap_col.caption(
            f"📡 日K基准 `{m1_res.get('as_of_date', '-')}` · 刷新 `{last_str}` · {sess_tag}{cap_mode_tag}{l4_s}{res_s}{weak_s}"
            + (" · 🟢 1分钟自动重排运行中" if is_auto else "")
        )
        exp_col.download_button(
            "🖼️ 导出选股图片(代码+名称)",
            data=png_bytes,
            file_name=f"my_quant_picks_{file_dt}_{_dt.now().strftime('%H%M')}.png",
            mime="image/png",
            use_container_width=True,
            key="m1_export_png_btn",
        )

        # === 所有选股表格全部收纳在同一排 Tab 中一键切换（零向下滚动！） ===
        qlib_top30 = qlib_latest.get("top30") or []
        top8_cached = st.session_state.get("top8_funnel_res") or {}
        top8_n = len(top8_cached.get("top8_df", pd.DataFrame())) if isinstance(top8_cached, dict) else 0
        tab_top8, tab_main, tab_bign, tab_lc, tab_dragon, tab_qlib_ai = st.tabs([
            f"🎯 Top8高频靶心 ({top8_n}/8)",
            f"🌟 主榜优序 Top ({len(df_m1)})",
            f"📈 大N拐头雷达 ({len(bn_df)})",
            f"🏛️ 大市值中军 ({len(lc_df)})",
            f"🐉 妖股弱转强 ({len(ddf)})",
            f"🤖 Qlib AI选股 ({len(qlib_top30)})",
        ])

        with tab_top8:
            st.caption(
                "🎯 **双频优胜劣汰漏斗（持仓单列置顶 · Top 8 纯盯可买新机会）**："
                "外圈 60s 扫全部扩容母池（60~90只），**起飞股（≥+6.8%/涨停）自动转⚓板块锚定、不追飞，反向激活同板块高分辨识度补涨**；"
                "**放量异动股绝不追尖峰，先标『⏳放量异动·等缩量回踩』，回踩分时均价企稳才亮买点绿灯**；同板块硬限 ≤2 席 + 滞回防抖(+8分)。"
            )
            tc1, tc2, tc3, tc4 = st.columns([1.3, 1.3, 1.1, 1.3])
            run_t8_outer = tc1.button("🔄 外圈全池优胜劣汰", type="primary", use_container_width=True, key="t8_outer_btn")
            run_t8_inner = tc2.button("⚡ 内圈Top8极速盯盘", use_container_width=True, key="t8_inner_btn")
            auto_t8 = tc3.toggle("🟢 20s高频盯Top8", value=False, key="t8_auto_20s")
            force_t8_pool = tc4.checkbox("重建母池底座", value=False, key="t8_force_mother")

            def _render_top8_body(do_outer: bool = False, do_inner: bool = False) -> None:
                if do_outer or ("top8_funnel_res" not in st.session_state):
                    with st.spinner("正在执行全母池优胜劣汰 & 锚定起飞/异动回踩状态机..."):
                        st.session_state["top8_funnel_res"] = run_outer_funnel_step(
                            quote_source=quote_src,
                            exclude_large=bool(only_small_cap),
                            force_refresh_mother=bool(force_t8_pool),
                            m1_res_override=m1_res if not force_t8_pool else None,
                        )
                elif do_inner:
                    st.session_state["top8_funnel_res"] = run_inner_top8_tick()

                t8 = st.session_state.get("top8_funnel_res") or {}
                if not t8.get("ok"):
                    st.warning("Top 8 靶心尚未初始化，请点击上方「🔄 外圈全池优胜劣汰」。")
                    return

                st.caption(
                    f"⏱️ `{t8.get('captured_at', '-')}` ({t8.get('elapsed_s', 0)}s) · **{t8.get('phase_label', '')}** · "
                    f"母池 `{t8.get('mother_count', '-')}`只 ｜ ⚓起飞锚定 `{t8.get('anchor_count', 0)}`只 ｜ "
                    f"⏳异动等回踩 `{t8.get('pulse_watch_count', 0)}`只 ｜ 🔻已淘汰 `{t8.get('eliminated_count', 0)}`只"
                )
                t8_alerts = t8.get("alerts") or []
                if t8_alerts:
                    st.error("🚨 **当下触发动作**：\n\n" + "\n".join(f"- {a}" for a in t8_alerts[:6]))

                # 1) 实盘持仓单独置顶（不占 Top 8 名额）
                h_df: pd.DataFrame = t8.get("holdings_df", pd.DataFrame())
                if isinstance(h_df, pd.DataFrame) and not h_df.empty:
                    st.markdown(f"**🛡️ 实盘持仓独立置顶监控（{len(h_df)} 只 · 不占 Top 8 名额）**")
                    st.dataframe(h_df, use_container_width=True, hide_index=True, height=min(220, 44 + 35 * len(h_df)))

                # 2) 恒定 <= 8 只新机会高频靶心（支持点击直接展开 K 线）
                c_df: pd.DataFrame = t8.get("top8_df", pd.DataFrame())
                st.markdown(f"**🎯 恒定 Top 8 新买机会高频靶心（当前 {len(c_df)}/8 只 · 单板块限 ≤2 席）**")
                if isinstance(c_df, pd.DataFrame) and not c_df.empty:
                    ev_t8 = st.dataframe(
                        c_df,
                        use_container_width=True,
                        hide_index=True,
                        height=min(360, 46 + 36 * len(c_df)),
                        on_select="rerun",
                        selection_mode="single-row",
                        key="t8_top8_df",
                    )
                    t8_sel = (ev_t8.get("selection") or {}).get("rows") or []
                    t8_idx = t8_sel[-1] if t8_sel else 0
                    if 0 <= t8_idx < len(c_df):
                        pick_t8 = c_df.iloc[t8_idx].to_dict()
                        tk1, tk2, tk3 = st.columns([2.2, 1.0, 1.2])
                        tk1.caption(
                            f"已选靶心：**{pick_t8.get('名称', '')} ({pick_t8.get('symbol', '')})** ｜ "
                            f"{pick_t8.get('主线板块', '')} ｜ {pick_t8.get('信号状态', '')} ｜ {pick_t8.get('锚定协同', '')}"
                        )
                        t8_days = tk2.selectbox("周期", options=[60, 90, 120, 250], index=2, format_func=lambda x: f"近 {x} 日", key="t8_kline_days")
                        if tk3.button(f"➕ 加入盯盘 {pick_t8.get('名称', '')}", use_container_width=True, key=f"t8_push_{pick_t8.get('symbol', '')}"):
                            push_to_watch_radar(
                                symbol=str(pick_t8.get("symbol", "")),
                                name=str(pick_t8.get("名称", "")),
                                source_strategy=f"Top8高频靶心 | {pick_t8.get('信号状态', '')}",
                                buy_price=float(pick_t8.get("分时均价") or pick_t8.get("现价") or 0),
                                defense_price=float(pick_t8.get("防守位") or 0),
                                target_price=float(pick_t8.get("目标位") or 0),
                            )
                            st.toast(f"已推送 {pick_t8.get('名称', '')} 到 AI 盯盘队列")
                        render_kline_fn(
                            symbol=str(pick_t8.get("symbol", "")),
                            name=str(pick_t8.get("名称", "")),
                            buy_price=float(pick_t8.get("分时均价") or pick_t8.get("现价") or 0),
                            defense_price=float(pick_t8.get("防守位") or 0),
                            target_price=float(pick_t8.get("目标位") or 0),
                            days=int(t8_days),
                        )
                else:
                    st.info("当前时段暂无符合全部风控门槛的新机会标的，空仓等待也是纪律。")

                # 3) ⚓起飞锚定榜 & 🔄优胜劣汰日志（折叠不占屏）
                a_df: pd.DataFrame = t8.get("anchor_df", pd.DataFrame())
                ev_log = t8.get("event_log") or []
                if (isinstance(a_df, pd.DataFrame) and not a_df.empty) or ev_log:
                    with st.expander(f"⚓ 起飞锚定主线 ({len(a_df) if isinstance(a_df, pd.DataFrame) else 0}只) & 🔄 本日优胜劣汰日志 ({len(ev_log)}条)", expanded=False):
                        if isinstance(a_df, pd.DataFrame) and not a_df.empty:
                            st.markdown("**⚓ 已起飞转锚定股（不追高，仅用于激活同板块高分辨识度补涨）**")
                            st.dataframe(a_df, use_container_width=True, hide_index=True, height=min(200, 42 + 34 * len(a_df)))
                        if ev_log:
                            st.markdown("**🔄 最近晋级 / 淘汰 / 放量异动入镜记录**")
                            st.code("\n".join(ev_log[-12:]), language="text")

            if auto_t8:
                @st.fragment(run_every=20)
                def _auto_t8_frag() -> None:
                    # 每第 3 轮（约 60s）自动执行外圈优胜劣汰，其余轮执行 0.3s 内圈极速盯盘
                    cnt = int(st.session_state.get("t8_tick_cnt") or 0) + 1
                    st.session_state["t8_tick_cnt"] = cnt
                    _render_top8_body(do_outer=(cnt % 3 == 1), do_inner=(cnt % 3 != 1))

                _auto_t8_frag()
            else:
                _render_top8_body(do_outer=run_t8_outer, do_inner=run_t8_inner)

        with tab_main:
            if df_m1.empty:
                st.warning("当前日K湖下暂无同时通过全部排雷盾的优质标的。")
            else:
                tag_filter = st.radio(
                    "标签过滤",
                    options=["📋 全部优序 Top", "⚡假破位共振", "📈大N拐头", "🔥活跃回踩", "📐多头蓄势", "💎板块冰点", "❄️超级共振冰点", "🧊低位缩量底"],
                    index=0,
                    horizontal=True,
                    label_visibility="collapsed",
                    key="m1_tag_radio",
                )
                view_df = df_m1.copy()
                if tag_filter != "📋 全部优序 Top":
                    view_df = view_df[view_df["类型标签"] == tag_filter]
                if hide_broken:
                    view_df = view_df[~view_df["盘中验真"].astype(str).str.contains("破位", na=False)]
                view_df = view_df.reset_index(drop=True)

                if view_df.empty:
                    st.info("当前筛选条件下暂无标的。")
                else:
                    compact_rows = []
                    k_labels, k_map = [], {}
                    for idx_i, r in enumerate(view_df.to_dict(orient="records"), start=1):
                        buy_px = r["分时均价"] if r.get("分时均价", 0) > 0 else r["现价"]
                        lbl = f"#{idx_i} {r['name']} ({r['symbol']}) · {r['类型标签']}"
                        k_labels.append(lbl)
                        k_map[lbl] = r
                        delta_s = f"{r['验真修正']:+.0f}" if r.get("验真修正", 0) != 0 else ""
                        cap_v = float(r.get("总市值(亿)", 0) or 0)
                        cap_s = f"{cap_v:.0f}亿" if cap_v > 0 else "—"
                        compact_rows.append({
                            "排名": f"#{idx_i}",
                            "类型": r["类型标签"],
                            "板块体温": r.get("板块体温", "📋 待开盘探测"),
                            "盘中验真": r["盘中验真"],
                            "优序分": f"{r['综合分']:.1f} ({r['日K底分']:.0f}{delta_s})",
                            "🤖 AI共振": _fmt_qlib_ai_badge(r["symbol"], qlib_ai_map),
                            "名称(代码)": f"{r['name']} ({r['symbol'][:6]})",
                            "总市值": cap_s,
                            "主线板块": r["主线板块"],
                            "活跃底牌": r["活跃底牌"],
                            "现价 / 涨跌": f"{r['现价']:.2f} ({r['涨跌(%)']:+.2f}%)",
                            "买 / 防守 / 一止盈": f"{buy_px:.2f} / {r['建议防守位']:.2f} / {r['第一止盈位']:.2f}",
                            "四维拆解 & 出场纪律": r["选股理由"],
                        })
                    cdf = pd.DataFrame(compact_rows)
                    ev_m1 = st.dataframe(
                        cdf,
                        use_container_width=True,
                        hide_index=True,
                        height=min(580, 46 + 36 * len(cdf)),
                        on_select="rerun",
                        selection_mode="multi-row",
                        column_config={"四维拆解 & 出场纪律": st.column_config.TextColumn("四维拆解 & 出场纪律", width="large")},
                        key="m1_main_df",
                    )
                    sel_rows = (ev_m1.get("selection") or {}).get("rows") or []
                    prev_rows = st.session_state.get("m1_prev_sel", [])
                    added_rows = [i for i in sel_rows if i not in prev_rows]
                    st.session_state["m1_prev_sel"] = list(sel_rows)

                    should_scroll = False
                    if added_rows and 0 <= added_rows[-1] < len(k_labels):
                        st.session_state["m1_kline_pick"] = k_labels[added_rows[-1]]
                        should_scroll = True
                    elif st.session_state.get("m1_kline_pick") not in k_map and k_labels:
                        st.session_state["m1_kline_pick"] = k_labels[0]

                    b1, b2, b3 = st.columns([1.45, 1.55, 2.2])
                    if b1.button(f"📲 推入 AI 盯盘台 ({len(sel_rows)}只)", type="primary", use_container_width=True, key="m1_push_btn"):
                        if not sel_rows:
                            st.warning("请先勾选至少 1 只标的。")
                        else:
                            payload = []
                            for i in sel_rows:
                                r = view_df.iloc[i].to_dict()
                                payload.append({
                                    "symbol": r["symbol"],
                                    "name": r["name"],
                                    "source_strategy": f"模式一·{r['类型标签']} | 优序分{r['综合分']:.0f}",
                                    "buy_price": r["分时均价"] if r.get("分时均价", 0) > 0 else r["现价"],
                                    "defense_price": r["建议防守位"],
                                    "target_price": r["第一止盈位"],
                                    "watch_mode": "尾盘确认模式(14:45)" if "缩量守线" in str(r["盘中验真"]) else "盘中实时盯盘",
                                    "risk_summary": str(r.get("选股理由", ""))[:90],
                                })
                            cnt = push_to_watch_radar(payload)
                            st.session_state.pop("latest_watch_df", None)
                            st.success(f"✅ 已推送 {cnt} 只模式一优质股至 Tab 2【🤖 唯一 AI 盯盘台】！")
                    if b2.button(f"⭐ 锁定笃定埋伏 ({len(sel_rows)}只·免板块考核)", use_container_width=True, key="m1_ambush_btn"):
                        if not sel_rows:
                            st.warning("请先勾选心水埋伏股。")
                        else:
                            payload_am = []
                            for i in sel_rows:
                                r = view_df.iloc[i].to_dict()
                                payload_am.append({
                                    "symbol": r["symbol"],
                                    "name": r["name"],
                                    "source_strategy": f"⭐笃定埋伏(免板块考核) | 模式一·{r['类型标签']}",
                                    "buy_price": r["分时均价"] if r.get("分时均价", 0) > 0 else r["现价"],
                                    "defense_price": r["建议防守位"],
                                    "target_price": r["第一止盈位"],
                                    "watch_mode": "盘中实时盯盘",
                                    "risk_summary": f"⭐笃定埋伏免板块考核 · {str(r.get('选股理由', ''))[:75]}",
                                })
                            cnt_am = push_to_watch_radar(payload_am)
                            st.session_state.pop("latest_watch_df", None)
                            st.success(f"⭐ 已将 {cnt_am} 只心水股锁定为【笃定埋伏·免板块考核】送入 AI 盯盘台！")
                    b3.caption("🛡️ +7%先落一半、余仓保本、破移动止损才卖；`⭐笃定埋伏` 免疫板块偏弱劝退。")

                    st.markdown("<div id='m1-kline-anchor'></div>", unsafe_allow_html=True)
                    with st.expander("📈 本地日 K 线 & 🤖 一键 AI 深度诊断（勾选行自动同步）", expanded=bool(sel_rows)):
                        k1, k2, k3 = st.columns([2.2, 0.9, 1.3])
                        k_pick = k1.selectbox("当前查看标的", options=k_labels, key="m1_kline_pick")
                        k_days = k2.selectbox("周期", options=[60, 90, 120, 250], index=2, format_func=lambda x: f"近 {x} 日", key="m1_kline_days")
                        kr = k_map[k_pick]
                        k3.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                        run_ai_m1 = k3.button(f"🤖 AI 分析 {kr['name']}", type="primary", use_container_width=True, key=f"m1_ai_btn_{kr['symbol']}")
                        render_ai_diag_fn(
                            symbol=kr["symbol"],
                            name=kr["name"],
                            row_context=kr,
                            market_context=st.session_state.get("sector_clock_res") or clk,
                            key_prefix="m1",
                            trigger_now=run_ai_m1,
                        )
                        render_kline_fn(
                            symbol=kr["symbol"],
                            name=kr["name"],
                            buy_price=float(kr.get("分时均价") or kr.get("现价") or 0),
                            defense_price=float(kr.get("建议防守位") or 0),
                            target_price=float(kr.get("第一止盈位") or 0),
                            days=int(k_days),
                        )
                    if should_scroll:
                        scroll_anchor_fn("m1-kline-anchor")

        with tab_bign:
            st.caption(
                "💡 **自适应大 N 拐头雷达（全 ATR×CloseVol 真起爆阳 · 零硬编码）**：`≥75分` 顶级少数已同步入主榜；"
                "最佳买点是**次日早盘回踩分时均价线承接低吸**，或叠加早盘 `🔥板块强共振` 上车。"
            )
            if bn_df is None or bn_df.empty:
                st.caption("当前条件下暂无满足「主力真起爆阳 + 抬高底缩量洗盘 + 实体反包拐头」的自适应大 N 标的。")
            else:
                bn_view = []
                for idx_bn, r in enumerate(bn_df.to_dict(orient="records"), start=1):
                    cap_b = float(r.get("总市值(亿)", 0) or 0)
                    buy_b = float(r.get("分时均价") or r.get("现价") or 0)
                    b_sc = float(r.get("大N评分", 0))
                    b_base = float(r.get("日K大N分", b_sc))
                    b_sc_s = f"{b_sc:.1f} (日K{b_base:.0f})" if abs(b_sc - b_base) >= 0.5 else f"{b_sc:.1f}"
                    bn_view.append({
                        "排名": f"#{idx_bn}",
                        "分层": r.get("分层", ""),
                        "板块体温": r.get("板块体温", "📋 待开盘探测"),
                        "大N评分": b_sc_s,
                        "盘中承接状态": r.get("盘中承接状态", ""),
                        "名称(代码)": f"{r['name']} ({r['symbol'][:6]})",
                        "总市值": f"{cap_b:.0f}亿" if cap_b > 0 else "—",
                        "主线(热度)": f"{r['主线板块']} ({r.get('板块热度', '-')})",
                        "首阳拐头": r.get("首阳拐头", ""),
                        "抬底 / 缩峰": r.get("抬底/缩峰", ""),
                        "现价 / 涨跌": f"{float(r['现价']):.2f} ({float(r['涨跌(%)']):+.2f}%)",
                        "低吸均价 / 防守 / 一止盈": f"{buy_b:.2f} / {float(r['建议防守位']):.2f} / {float(r['第一止盈位']):.2f}",
                        "选股理由": r.get("选股理由", ""),
                    })
                ev_bn = st.dataframe(
                    pd.DataFrame(bn_view),
                    use_container_width=True,
                    hide_index=True,
                    height=min(420, 46 + 36 * len(bn_view)),
                    on_select="rerun",
                    selection_mode="multi-row",
                    column_config={"选股理由": st.column_config.TextColumn("选股理由", width="large")},
                    key="m1_bign_radar_df",
                )
                sel_bn = (ev_bn.get("selection") or {}).get("rows") or []
                if sel_bn:
                    bn_c1, bn_c2, _ = st.columns([1.6, 1.6, 2.0])
                    if bn_c1.button(f"📲 推入 AI 盯盘台 ({len(sel_bn)}只·回踩低吸)", type="primary", use_container_width=True, key="m1_bign_push_btn"):
                        payload_bn = []
                        for i in sel_bn:
                            rr = bn_df.iloc[i].to_dict()
                            payload_bn.append({
                                "symbol": rr["symbol"],
                                "name": rr["name"],
                                "source_strategy": f"📈自适应大N拐头 | {rr.get('大N评分', 0):.0f}分",
                                "buy_price": float(rr.get("分时均价") or rr.get("现价") or 0),
                                "defense_price": float(rr.get("建议防守位") or 0),
                                "target_price": float(rr.get("第一止盈位") or 0),
                                "watch_mode": "盘中实时盯盘",
                                "risk_summary": str(rr.get("选股理由") or "")[:90],
                            })
                        cnt_bn = push_to_watch_radar(payload_bn)
                        st.session_state.pop("latest_watch_df", None)
                        st.success(f"✅ 已推送 {cnt_bn} 只自适应大 N 拐头标的至 Tab 2【🤖 唯一 AI 盯盘台】！")
                    if bn_c2.button(f"⭐ 锁定笃定埋伏 ({len(sel_bn)}只·免板块考核)", use_container_width=True, key="m1_bign_ambush_btn"):
                        payload_ba = []
                        for i in sel_bn:
                            rr = bn_df.iloc[i].to_dict()
                            payload_ba.append({
                                "symbol": rr["symbol"],
                                "name": rr["name"],
                                "source_strategy": f"⭐笃定埋伏(免板块考核) | 📈大N拐头{rr.get('大N评分', 0):.0f}分",
                                "buy_price": float(rr.get("分时均价") or rr.get("现价") or 0),
                                "defense_price": float(rr.get("建议防守位") or 0),
                                "target_price": float(rr.get("第一止盈位") or 0),
                                "watch_mode": "盘中实时盯盘",
                                "risk_summary": f"⭐笃定埋伏免板块考核 · {str(rr.get('选股理由') or '')[:75]}",
                            })
                        cnt_ba = push_to_watch_radar(payload_ba)
                        st.session_state.pop("latest_watch_df", None)
                        st.success(f"⭐ 已锁定 {cnt_ba} 只大 N 拐头为【笃定埋伏·免板块考核】送入 AI 盯盘台！")
                pick_bn = bn_df.iloc[sel_bn[-1]].to_dict() if sel_bn else bn_df.iloc[0].to_dict()
                with st.expander(f"📈 日K线 & 🤖 AI 诊断：{pick_bn['name']} ({pick_bn['symbol']})", expanded=bool(sel_bn)):
                    b_k1, b_k2, b_k3 = st.columns([2.2, 0.9, 1.3])
                    b_k1.caption(f"主线：**{pick_bn['主线板块']}**（热度 `{pick_bn.get('板块热度', '-')}`）｜ 大N评分 `{pick_bn.get('大N评分', 0):.1f}`")
                    bn_days = b_k2.selectbox("周期", options=[60, 90, 120, 250], index=2, format_func=lambda x: f"近 {x} 日", key="m1_bn_kline_days")
                    run_ai_bn = b_k3.button(f"🤖 AI 分析 {pick_bn['name']}", type="primary", use_container_width=True, key=f"m1_bn_ai_{pick_bn['symbol']}")
                    render_ai_diag_fn(
                        symbol=pick_bn["symbol"],
                        name=pick_bn["name"],
                        row_context=pick_bn,
                        market_context=st.session_state.get("sector_clock_res") or clk,
                        key_prefix="m1_bn",
                        trigger_now=run_ai_bn,
                    )
                    render_kline_fn(
                        symbol=pick_bn["symbol"],
                        name=pick_bn["name"],
                        buy_price=float(pick_bn.get("分时均价") or pick_bn.get("现价") or 0),
                        defense_price=float(pick_bn.get("建议防守位") or 0),
                        target_price=float(pick_bn.get("第一止盈位") or 0),
                        days=int(bn_days),
                    )

        with tab_lc:
            st.caption("🏛️ ≥300亿 核心行业大中军独立精选池（点上方「🚫 去掉大中军重排」可让主榜和大 N 雷达仅排中小盘弹性股，中军始终保留在此）。")
            if lc_df is None or lc_df.empty:
                st.caption("当前日K底池中暂无满足条件的 ≥300亿 大市值中军标的。")
            else:
                lc_view = []
                for idx_lc, r in enumerate(lc_df.to_dict(orient="records"), start=1):
                    buy_px = r["分时均价"] if r.get("分时均价", 0) > 0 else r["现价"]
                    lc_view.append({
                        "中军": f"#{idx_lc}",
                        "类型": r["类型标签"],
                        "板块体温": r.get("板块体温", "📋 待开盘探测"),
                        "盘中验真": r["盘中验真"],
                        "优序分": f"{r['综合分']:.1f}",
                        "名称(代码)": f"{r['name']} ({r['symbol'][:6]})",
                        "总市值": f"{float(r.get('总市值(亿)', 0) or 0):.0f}亿",
                        "主线板块": r["主线板块"],
                        "现价 / 涨跌": f"{r['现价']:.2f} ({r['涨跌(%)']:+.2f}%)",
                        "买 / 防守 / 一止盈": f"{buy_px:.2f} / {r['建议防守位']:.2f} / {r['第一止盈位']:.2f}",
                        "选股理由": r["选股理由"],
                    })
                ev_lc = st.dataframe(
                    pd.DataFrame(lc_view),
                    use_container_width=True,
                    hide_index=True,
                    height=min(300, 46 + 36 * len(lc_view)),
                    on_select="rerun",
                    selection_mode="multi-row",
                    key="m1_large_cap_df",
                )
                sel_lc = (ev_lc.get("selection") or {}).get("rows") or []
                if sel_lc:
                    lc_c1, lc_c2, _ = st.columns([1.6, 1.6, 2.0])
                    if lc_c1.button(f"📲 推入 AI 盯盘台 ({len(sel_lc)}只)", use_container_width=True, key="m1_lc_push_btn"):
                        payload_lc = []
                        for i in sel_lc:
                            rr = lc_df.iloc[i].to_dict()
                            payload_lc.append({
                                "symbol": rr["symbol"],
                                "name": rr["name"],
                                "source_strategy": f"🏛️大市值中军·{rr['类型标签']} | 优序分{rr['综合分']:.0f}",
                                "buy_price": float(rr.get("分时均价") or rr.get("现价") or 0),
                                "defense_price": float(rr.get("建议防守位") or 0),
                                "target_price": float(rr.get("第一止盈位") or 0),
                                "watch_mode": "尾盘确认模式(14:45)" if "缩量守线" in str(rr.get("盘中验真", "")) else "盘中实时盯盘",
                                "risk_summary": str(rr.get("选股理由") or "")[:90],
                            })
                        cnt_lc = push_to_watch_radar(payload_lc)
                        st.session_state.pop("latest_watch_df", None)
                        st.success(f"✅ 已推送 {cnt_lc} 只大市值中军至 Tab 2【🤖 唯一 AI 盯盘台】！")
                    if lc_c2.button(f"⭐ 锁定笃定埋伏 ({len(sel_lc)}只·免板块考核)", use_container_width=True, key="m1_lc_ambush_btn"):
                        payload_la = []
                        for i in sel_lc:
                            rr = lc_df.iloc[i].to_dict()
                            payload_la.append({
                                "symbol": rr["symbol"],
                                "name": rr["name"],
                                "source_strategy": f"⭐笃定埋伏(免板块考核) | 🏛️大中军·{rr['类型标签']}",
                                "buy_price": float(rr.get("分时均价") or rr.get("现价") or 0),
                                "defense_price": float(rr.get("建议防守位") or 0),
                                "target_price": float(rr.get("第一止盈位") or 0),
                                "watch_mode": "盘中实时盯盘",
                                "risk_summary": f"⭐笃定埋伏免板块考核 · {str(rr.get('选股理由') or '')[:75]}",
                            })
                        cnt_la = push_to_watch_radar(payload_la)
                        st.session_state.pop("latest_watch_df", None)
                        st.success(f"⭐ 已锁定 {cnt_la} 只大中军为【笃定埋伏·免板块考核】送入 AI 盯盘台！")
                pick_lc = lc_df.iloc[sel_lc[-1]].to_dict() if sel_lc else lc_df.iloc[0].to_dict()
                with st.expander(f"📈 日K线 & 🤖 AI 诊断：{pick_lc['name']} ({pick_lc['symbol']})", expanded=bool(sel_lc)):
                    lc_k1, lc_k2, lc_k3 = st.columns([2.2, 0.9, 1.3])
                    lc_k1.caption(f"主线：**{pick_lc['主线板块']}** ｜ 市值 `{float(pick_lc.get('总市值(亿)', 0) or 0):.0f}亿` ｜ 优序分 `{float(pick_lc.get('综合分', 0)):.1f}`")
                    lc_days = lc_k2.selectbox("周期", options=[60, 90, 120, 250], index=2, format_func=lambda x: f"近 {x} 日", key="m1_lc_kline_days")
                    run_ai_lc = lc_k3.button(f"🤖 AI 分析 {pick_lc['name']}", type="primary", use_container_width=True, key=f"m1_lc_ai_{pick_lc['symbol']}")
                    render_ai_diag_fn(
                        symbol=pick_lc["symbol"],
                        name=pick_lc["name"],
                        row_context=pick_lc,
                        market_context=st.session_state.get("sector_clock_res") or clk,
                        key_prefix="m1_lc",
                        trigger_now=run_ai_lc,
                    )
                    render_kline_fn(
                        symbol=pick_lc["symbol"],
                        name=pick_lc["name"],
                        buy_price=float(pick_lc.get("分时均价") or pick_lc.get("现价") or 0),
                        defense_price=float(pick_lc.get("建议防守位") or 0),
                        target_price=float(pick_lc.get("第一止盈位") or 0),
                        days=int(lc_days),
                    )

        with tab_dragon:
            lhb_anc = m1_res.get("lhb_heat_anchor") or {}
            if lhb_anc.get("ok"):
                sec_tags = [
                    f"**{s['theme']}**(`{s['net_yi']:+.1f}亿` · {'/'.join(s['reps'])})"
                    for s in (lhb_anc.get("top_sectors") or [])
                ]
                sec_line = f"\n\n🧭 **游资净买认准方向**：{' ｜ '.join(sec_tags)}" if sec_tags else ""
                lhb_body = (
                    f"**{lhb_anc['heat_label']}**（`{lhb_anc['trade_date']}` 上榜 {lhb_anc['lhb_cnt']} 家 · "
                    f"总买 `{lhb_anc['tot_buy_yi']:.1f}亿` / 总卖 `{lhb_anc['tot_sell_yi']:.1f}亿` / 净 `{lhb_anc['tot_net_yi']:+.1f}亿` · *仅作超短热度锚定，不参与选股排序*）\n\n"
                    f"👉 {lhb_anc['action_hint']}{sec_line}"
                )
                if lhb_anc.get("heat_level") == "cold":
                    st.warning(lhb_body)
                elif lhb_anc.get("heat_level") == "hot":
                    st.success(lhb_body)
                else:
                    st.info(lhb_body)
            st.caption(
                "📌 **实证铁律（16,037 笔纯主板 10cm 盲测）**：前 3 日涨停 + 昨日放量阴线分歧守 MA20；"
                "**只在次日 `09:25~09:35` 果断决断**：①小低开 `-3.5%~-0.5%` 站稳均价 ②高开 `+2.5%~+6.0%` 不破开盘 ③平/微高开前 5 分钟放量涨超开盘 `+1.2%` 且站稳均价 —— **达标直接触发 `🚨 立即买入`，绝不拖到尾盘追！**"
            )
            d_alerts = m1_res.get("dragon_buy_alerts") or []
            if d_alerts:
                alert_lines = [
                    f"**{a['name']} ({a['symbol'][:6]})** · {a['竞价核验状态']} · 现价 `{a['现价']:.2f}` / 防守 `{a['建议防守位']:.2f}` / 一止盈 `{a['第一止盈位']:.2f}`"
                    for a in d_alerts
                ]
                st.error("🚨 **妖股弱转强触发早盘果断买入信号（09:25~09:35 窗口，博 T+1 溢价）**：\n\n" + "\n\n".join(alert_lines))
            if ddf is None or ddf.empty:
                st.info("昨日暂无满足条件的放量分歧妖股观察标的。")
            else:
                d_cols = ["执行指令", "板块体温", "竞价核验状态", "symbol", "name", "主线板块", "近3日板/60日板", "昨日分歧阴线", "开盘(%)", "现价", "涨跌(%)", "建议防守位", "第一止盈位"]
                d_cols = [c for c in d_cols if c in ddf.columns]
                ev_dr = st.dataframe(
                    ddf[d_cols],
                    use_container_width=True,
                    hide_index=True,
                    height=min(340, 46 + 36 * len(ddf)),
                    on_select="rerun",
                    selection_mode="multi-row",
                    key="m1_dragon_df",
                )
                sel_dr = (ev_dr.get("selection") or {}).get("rows") or []
                if sel_dr and st.button(f"📲 推送已选妖股 ({len(sel_dr)}只) 到唯一 AI 盯盘台", key="m1_dragon_push_btn"):
                    payload_d = []
                    for i in sel_dr:
                        rr = ddf.iloc[i].to_dict()
                        payload_d.append({
                            "symbol": rr["symbol"],
                            "name": rr["name"],
                            "source_strategy": "🐉妖股弱转强(限早盘竞价/T+1)",
                            "buy_price": float(rr.get("分时均价") or rr.get("现价") or 0),
                            "defense_price": float(rr.get("建议防守位") or 0),
                            "target_price": float(rr.get("第一止盈位") or 0),
                            "watch_mode": "盘中实时盯盘",
                            "risk_summary": str(rr.get("选股理由") or ""),
                        })
                    cnt_d = push_to_watch_radar(payload_d)
                    st.session_state.pop("latest_watch_df", None)
                    st.success(f"✅ 已推送 {cnt_d} 只妖股弱转强观察标的至 Tab 2【🤖 唯一 AI 盯盘台】！")
                pick_dr = ddf.iloc[sel_dr[-1]].to_dict() if sel_dr else ddf.iloc[0].to_dict()
                with st.expander(f"📈 日K线 & 🤖 AI 诊断：{pick_dr['name']} ({pick_dr['symbol']})", expanded=bool(sel_dr)):
                    dr_k1, dr_k2, dr_k3 = st.columns([2.2, 0.9, 1.3])
                    dr_k1.caption(f"主线：**{pick_dr['主线板块']}** ｜ {pick_dr.get('近3日板/60日板', '')} ｜ {pick_dr.get('执行指令', '')}")
                    dr_days = dr_k2.selectbox("周期", options=[60, 90, 120, 250], index=2, format_func=lambda x: f"近 {x} 日", key="m1_dr_kline_days")
                    run_ai_dr = dr_k3.button(f"🤖 AI 分析 {pick_dr['name']}", type="primary", use_container_width=True, key=f"m1_dr_ai_{pick_dr['symbol']}")
                    render_ai_diag_fn(
                        symbol=pick_dr["symbol"],
                        name=pick_dr["name"],
                        row_context=pick_dr,
                        market_context=st.session_state.get("sector_clock_res") or clk,
                        key_prefix="m1_dr",
                        trigger_now=run_ai_dr,
                    )
                    render_kline_fn(
                        symbol=pick_dr["symbol"],
                        name=pick_dr["name"],
                        buy_price=float(pick_dr.get("分时均价") or pick_dr.get("现价") or 0),
                        defense_price=float(pick_dr.get("建议防守位") or 0),
                        target_price=float(pick_dr.get("第一止盈位") or 0),
                        days=int(dr_days),
                    )

        with tab_qlib_ai:
            m1_syms: set[str] = set()
            for _sub in (df_m1, bn_df, lc_df, ddf):
                if isinstance(_sub, pd.DataFrame) and not _sub.empty and "symbol" in _sub.columns:
                    m1_syms.update(_sub["symbol"].astype(str).tolist())
            _render_qlib_ai_table_section(
                qlib_latest=qlib_latest,
                m1_symbols=m1_syms,
                clk=clk,
                render_kline_fn=render_kline_fn,
                render_ai_diag_fn=render_ai_diag_fn,
                key_prefix="m1_qai_tab",
            )

    if auto_m1:
        if run_m1 or run_eod_live or toggle_no_lc:
            st.session_state["m1_last_ts"] = 0.0
        if run_eod_live:
            _render_m1_body(force_run=True, is_auto=False, use_live_bar=True)
        else:
            @st.fragment(run_every=60)
            def _auto_m1_frag() -> None:
                _render_m1_body(force_run=False, is_auto=True, use_live_bar=False)

            _auto_m1_frag()
    else:
        _render_m1_body(force_run=bool(run_m1 or toggle_no_lc), is_auto=False, use_live_bar=run_eod_live)


def render_mode2_intraday_attack_panel(
    clk: dict,
    plan: dict,
    news_ana: dict,
    ev_res: dict,
    render_kline_fn: Callable,
    render_ai_diag_fn: Callable,
) -> None:
    """模式二：盘中进攻（动态资金方向 + 板块锚定/早报催化 + 轻量全主板个股突击点火）."""
    st.caption(
        "⚡ **模式二（盘中动态进攻 · 资金主攻方向 + 板块锚定 + 主板异动三合一）**："
        "盘前锚定与早报**只用来锚定板块方向**（兑现进主攻、证伪直接剔除，不给个股硬塞情绪分）；"
        "动态探测 Top 1~2 资金主攻方向（封板主攻 + 低开暴力反攻 + 异动聚集），方向内仅留 **🔥活跃股性 / 📈形态漂亮** 的 0~5 只标的。"
    )

    news_raw = st.session_state.get("sent_news_raw") or {}
    sec_df: pd.DataFrame = (ev_res or {}).get("sector_eval_df", pd.DataFrame())
    confirmed_themes: set[str] = set()
    vetoed_themes: set[str] = set()
    news_themes: set[str] = {str(x.get("theme")) for x in (news_ana.get("bullish_themes") or []) if x.get("theme")}
    if isinstance(sec_df, pd.DataFrame) and not sec_df.empty and "主线板块" in sec_df.columns:
        for rr in sec_df.to_dict(orient="records"):
            th_n = str(rr.get("主线板块") or "").strip()
            st_txt = str(rr.get("盘中锚定状态") or rr.get("锚定状态") or "")
            if not th_n:
                continue
            if any(k in st_txt for k in ("兑现", "达标", "领涨", "满足", "加强")):
                confirmed_themes.add(th_n)
            elif any(k in st_txt for k in ("背刺", "证伪", "补跌", "否决", "凉")):
                vetoed_themes.add(th_n)

    anchor_summary_s = (
        f"🎯 锚定兑现: {', '.join(sorted(confirmed_themes)) or '暂无'} ｜ "
        f"❌ 证伪回避: {', '.join(sorted(vetoed_themes)) or '无'} ｜ "
        f"📰 早报催化: {', '.join(sorted(news_themes)[:4]) or '无'}"
    )
    with st.expander(f"🎯 展开板块锚定配置 & 每日新闻早报（{anchor_summary_s}）", expanded=False):
        col_n, col_p = st.columns([1.0, 1.1])
        with col_n:
            st.markdown("**📰 1. 每日新闻早报（利好板块催化）**")
            avail_dates = news_raw.get("available_dates") or []
            nc1, nc2, nc3 = st.columns([1.2, 1.0, 1.1])
            sel_dt = nc1.selectbox("早报日期", options=avail_dates if avail_dates else [news_raw.get("date") or "最新"], index=0, key="m2_news_dt")
            use_ai_n = nc2.checkbox("🤖 AI提炼", value=True, key="m2_use_ai_n")
            if nc3.button("🔄 刷新早报", use_container_width=True, key="m2_ref_news"):
                with st.spinner("正在拉取早报并提炼利好板块..."):
                    nr = fetch_daily_news_brief(target_date=sel_dt if sel_dt in avail_dates else None, force_refresh=True)
                    st.session_state["sent_news_raw"] = nr
                    st.session_state["sent_news_ana"] = extract_news_bullish_themes(nr, use_ai=use_ai_n) if nr.get("ok") else {}
                    st.session_state.pop("sent_live_eval", None)
                    st.rerun()
            b_list = news_ana.get("bullish_themes") or []
            if b_list:
                bdf = pd.DataFrame([{"利好主线": x["theme"], "关键词": "/".join(x.get("catalysts") or [])[:24], "核心逻辑": x.get("reason", "")} for x in b_list])
                st.dataframe(bdf, use_container_width=True, hide_index=True, height=min(210, 42 + 34 * len(bdf)))
        with col_p:
            st.markdown("**📜 2. 大神盘前板块锚定 & 支撑/先锋原文**")
            raw_in = st.text_area(
                "粘贴明日盘前策略全文（自动拆解板块锚定条件 + 顶部第一层大盘支撑/情绪先锋）",
                value=str(plan.get("raw_text") or ""),
                height=145,
                key="m2_premarket_txt",
            )
            pc1, pc2 = st.columns([1.1, 1.2])
            use_ai_p = pc1.checkbox("🤖 AI结构化拆解", value=True, key="m2_use_ai_p")
            if pc2.button("💾 重新解析并更新锚定", type="primary", use_container_width=True, key="m2_parse_plan"):
                if len(raw_in.strip()) >= 20:
                    with st.spinner("正在拆解盘前板块锚定与大盘支撑位..."):
                        st.session_state["sent_premarket_plan"] = parse_premarket_strategy(raw_in, use_ai=use_ai_p, save=True)
                        st.session_state.pop("sent_live_eval", None)
                        st.rerun()
        if isinstance(sec_df, pd.DataFrame) and not sec_df.empty:
            st.markdown("**🔍 各板块盘前锚定实时兑现核验表**")
            st.dataframe(sec_df, use_container_width=True, hide_index=True, height=min(280, 44 + 34 * len(sec_df)))

    c1, c2, c3, c4, c5 = st.columns([1.5, 1.25, 1.25, 1.0, 1.0])
    run_m2 = c1.button("⚡ 按此刻盘面扫描主攻方向", type="primary", use_container_width=True, key="m2_run_btn")
    auto_m2 = c2.toggle(
        "🟢 1分钟自动选股",
        value=False,
        key="m2_auto_refresh",
        help="开启后每 60 秒按此刻盘面动态重算资金主攻方向 + 板块锚定核验 + 全主板异动聚集",
    )
    focus_anchor_only = c3.checkbox("🎯 仅盯锚定/早报板块", value=False, key="m2_focus_anchor")
    auto_push_ign = c4.checkbox("⚡ 点火自动入盯盘", value=False, key="m2_auto_push_ign")
    max_z_m2 = c5.slider("控高(Z)", min_value=1.0, max_value=2.4, value=1.8, step=0.1, key="m2_max_z")
    quote_src = "tencent" if "腾讯" in str(st.session_state.get("s3_quote_src", "腾讯")) else "tdx"

    def _render_m2_body(force_run: bool = False, is_auto: bool = False) -> None:
        now_ts = time.time()
        last_ts = float(st.session_state.get("m2_last_ts") or 0.0)
        need_run = force_run or (is_auto and ("m2_scan_res" not in st.session_state or (now_ts - last_ts) >= 55.0))
        if need_run:
            with st.spinner("正在同步核验板块锚定 + 扫描全主板瞬时异动聚集 + 探测此刻 Top 1~2 资金主攻方向..."):
                ev_new = evaluate_anchors_and_sentiment_live(plan=plan, news_analysis=news_ana, simulate_prev_close=False)
                st.session_state["sent_live_eval"] = ev_new
                c_set, v_set = set(), set()
                sdf_ev = ev_new.get("sector_eval_df", pd.DataFrame())
                if isinstance(sdf_ev, pd.DataFrame) and not sdf_ev.empty and "主线板块" in sdf_ev.columns:
                    for rr in sdf_ev.to_dict(orient="records"):
                        th_n = str(rr.get("主线板块") or "").strip()
                        st_txt = str(rr.get("盘中锚定状态") or rr.get("锚定状态") or "")
                        if any(k in st_txt for k in ("兑现", "达标", "领涨", "满足", "加强")):
                            c_set.add(th_n)
                        elif any(k in st_txt for k in ("背刺", "证伪", "补跌", "否决", "凉")):
                            v_set.add(th_n)
                anom_res = scan_mainboard_anomalies(
                    min_amt_yi=0.8,
                    min_speed_pct=1.2,
                    exclude_limit_up=True,
                    max_per_type=6,
                    auto_push_ignition=bool(auto_push_ign),
                )
                st.session_state["m2_anom_res"] = anom_res
                anom_theme_cnts: dict[str, int] = {}
                if anom_res.get("ok") and anom_res.get("df") is not None and not anom_res["df"].empty:
                    tm_df = build_standard_theme_map()
                    tm_map = dict(zip(tm_df["symbol"], tm_df["theme"]))
                    for sym_a in anom_res["df"]["symbol"].tolist():
                        th_a = tm_map.get(str(sym_a))
                        if th_a:
                            anom_theme_cnts[th_a] = anom_theme_cnts.get(th_a, 0) + 1
                s2_res = run_three_scenarios_scanner(
                    quote_source=quote_src,
                    max_per_scene=5,
                    max_stretch_z=float(max_z_m2),
                    focus_boosted_themes_only=bool(focus_anchor_only),
                    anchor_confirmed_themes=c_set,
                    anchor_vetoed_themes=v_set,
                    news_catalyst_themes=news_themes,
                    anomaly_theme_counts=anom_theme_cnts,
                )
                st.session_state["m2_scan_res"] = s2_res
                st.session_state["m2_last_ts"] = time.time()
                st.session_state["m2_last_str"] = _dt.now().strftime("%H:%M:%S")
                if s2_res.get("ok") and s2_res.get("clock"):
                    st.session_state["sector_clock_res"] = overlay_live_market_clock(s2_res["clock"])

        s2_res = st.session_state.get("m2_scan_res")
        anom_res = st.session_state.get("m2_anom_res") or {}
        last_str = st.session_state.get("m2_last_str") or "-"
        if not s2_res:
            st.info("点击 **「⚡ 按此刻盘面扫描主攻方向」** 或打开 **「🟢 1分钟自动选股」**，实时追踪此刻盘面资金主攻的 Top 1~2 方向与个股点火。")
            return
        if not s2_res.get("ok"):
            st.error(s2_res.get("error") or "模式二扫描失败")
            return

        if is_auto:
            st.caption(f"🟢 **1 分钟自动动态选股运行中** · 最近刷新 `{last_str}`")
        else:
            st.caption(f"📡 **盘面快照时间**：`{last_str}`（盘中随时点一次即按此刻资金方向重算）")

        atk_dirs = s2_res.get("attack_directions") or []
        vetoed = s2_res.get("vetoed_themes") or []
        if vetoed:
            st.warning(f"❌ **盘前锚定证伪·已自动剔除回避**：{'、'.join(vetoed)}")
        if atk_dirs:
            atk_str = " ｜ ".join(
                f"**{d['mode']} · {d['theme']}**（进攻分 `{d['score']}` / 封板 `{d['zt_cnt']}` / 均涨 `{d['avg_pct']:+.1f}%` / 站均价 `{d['vwap_ratio']:.0f}%` / 低点拉升 `+{d['rebound_avg']:.1f}%`"
                + (f" / 异动聚集 `{d['anom_hits']}`只" if d.get("anom_hits", 0) > 0 else "")
                + "）"
                for d in atk_dirs
            )
            st.success(f"🧭 **此刻盘面资金主攻方向（Top {len(atk_dirs)}）**：{atk_str}")
        else:
            st.info("⚪ **此刻盘面暂无高共识资金主攻方向**（宁缺毋滥，不硬凑股票，可空仓观察或看模式一日K优质池）。")

        df_all: pd.DataFrame = s2_res.get("df", pd.DataFrame())
        df_m2 = df_all[df_all["选股分层"].astype(str).str.contains("早盘热板", na=False)].head(5).reset_index(drop=True) if (df_all is not None and not df_all.empty) else pd.DataFrame()
        if df_m2.empty:
            st.caption("当前主攻方向内暂无同时满足「资金托着走 + 底座没烂 + 活跃股性/漂亮形态」的跟风标的。")
        else:
            compact_rows = []
            for r in df_m2.to_dict(orient="records"):
                buy_px = r["分时均价"] if r.get("分时均价", 0) > 0 else r["现价"]
                compact_rows.append({
                    "主线板块": r["主线板块"],
                    "名称(代码)": f"{r['name']} ({r['symbol'][:6]})",
                    "活跃基因": r.get("活跃基因", ""),
                    "现价 / 涨跌": f"{r['现价']:.2f} ({r['涨跌(%)']:+.2f}%)",
                    "U型量比 / Z": f"{r['预估量比']:.2f}x / Z={float(r.get('拉伸Z', 0.0)):.2f}",
                    "买 / 防守 / 一止盈": f"{buy_px:.2f} / {r['建议防守位']:.2f} / {r['第一止盈位']:.2f}",
                    "进攻理由": r.get("选股理由", ""),
                })
            cdf2 = pd.DataFrame(compact_rows)
            ev_m2 = st.dataframe(
                cdf2,
                use_container_width=True,
                hide_index=True,
                height=min(320, 48 + 38 * len(cdf2)),
                on_select="rerun",
                selection_mode="multi-row",
                column_config={"进攻理由": st.column_config.TextColumn("进攻理由", width="large")},
                key="m2_attack_df",
            )
            sel_m2 = (ev_m2.get("selection") or {}).get("rows") or []
            if sel_m2 and st.button(f"📲 推送已选 ({len(sel_m2)}只) 到唯一 AI 盯盘台", type="primary", key="m2_push_btn"):
                payload = []
                for i in sel_m2:
                    r = df_m2.iloc[i].to_dict()
                    payload.append({
                        "symbol": r["symbol"],
                        "name": r["name"],
                        "source_strategy": f"模式二·盘中进攻 | {r['主线板块']}",
                        "buy_price": r["分时均价"] if r.get("分时均价", 0) > 0 else r["现价"],
                        "defense_price": r["建议防守位"],
                        "target_price": r["第一止盈位"],
                        "watch_mode": "盘中实时盯盘",
                        "risk_summary": str(r.get("选股理由", ""))[:90],
                    })
                cnt = push_to_watch_radar(payload)
                st.session_state.pop("latest_watch_df", None)
                st.success(f"✅ 已推送 {cnt} 只盘中进攻标的至 Tab 2【🤖 唯一 AI 盯盘台】！")

            pick_r = df_m2.iloc[sel_m2[-1]].to_dict() if sel_m2 else df_m2.iloc[0].to_dict()
            with st.expander(f"📈 日K线 & 🤖 AI 诊断：{pick_r['name']} ({pick_r['symbol']})", expanded=bool(sel_m2)):
                a1, a2 = st.columns([3.2, 1.3])
                a1.caption(f"主攻方向：**{pick_r['主线板块']}** ｜ 现价 `{pick_r['现价']:.2f}` ({pick_r['涨跌(%)']:+.2f}%)")
                run_ai_m2 = a2.button(f"🤖 AI 分析 {pick_r['name']}", type="primary", use_container_width=True, key=f"m2_ai_btn_{pick_r['symbol']}")
                render_ai_diag_fn(
                    symbol=pick_r["symbol"],
                    name=pick_r["name"],
                    row_context=pick_r,
                    market_context=st.session_state.get("sector_clock_res") or clk,
                    key_prefix="m2",
                    trigger_now=run_ai_m2,
                )
                render_kline_fn(
                    symbol=pick_r["symbol"],
                    name=pick_r["name"],
                    buy_price=float(pick_r.get("分时均价") or pick_r.get("现价") or 0),
                    defense_price=float(pick_r.get("建议防守位") or 0),
                    target_price=float(pick_r.get("第一止盈位") or 0),
                    days=120,
                )

        # 同屏轻量辅区：🚨 全主板个股突击点火先遣（最多 6 只）
        st.divider()
        st.markdown("#### 🚨 全主板个股突击点火先遣（仅留首波火箭点火 & 深水V反 · 最多 6 只）")
        if anom_res.get("auto_pushed"):
            st.session_state.pop("latest_watch_df", None)
            st.success("⚡ 首波瞬时点火已自动送入 Tab 2【🤖 唯一 AI 盯盘台】等回踩二次确认：" + "、".join(anom_res["auto_pushed"]))
        adf: pd.DataFrame = anom_res.get("df", pd.DataFrame()) if anom_res.get("ok") else pd.DataFrame()
        if adf is not None and not adf.empty:
            focus_adf = adf[adf["异动类型"].isin(["⚡瞬时火箭点火", "🌊深水V反/反核"])].head(6).reset_index(drop=True)
            if focus_adf.empty:
                focus_adf = adf.head(6).reset_index(drop=True)
            a_cols = [c for c in ["异动类型", "symbol", "name", "所属板块", "20日板", "现价", "涨跌(%)", "回踩买点", "建议防守位", "异动摘要"] if c in focus_adf.columns]
            ev_an = st.dataframe(
                focus_adf[a_cols],
                use_container_width=True,
                hide_index=True,
                height=min(280, 46 + 36 * len(focus_adf)),
                on_select="rerun",
                selection_mode="multi-row",
                column_config={"异动摘要": st.column_config.TextColumn("异动摘要", width="large")},
                key="m2_anom_mini_df",
            )
            sel_an = (ev_an.get("selection") or {}).get("rows") or []
            if sel_an and st.button(f"📲 推送异动先遣 ({len(sel_an)}只) 到唯一 AI 盯盘台（等回踩二次确认）", key="m2_anom_push_btn"):
                payload_a = []
                for i in sel_an:
                    ra = focus_adf.iloc[i].to_dict()
                    payload_a.append({
                        "symbol": ra["symbol"],
                        "name": ra["name"],
                        "source_strategy": f"模式二·异动先遣 | {ra.get('异动类型', '')}",
                        "buy_price": float(ra.get("回踩买点") or ra.get("分时均价") or ra.get("现价") or 0),
                        "defense_price": float(ra.get("建议防守位") or 0),
                        "target_price": float(ra.get("第一止盈位") or 0),
                        "watch_mode": "盘中实时盯盘",
                        "risk_summary": str(ra.get("异动摘要") or "")[:90],
                    })
                cnt_a = push_to_watch_radar(payload_a)
                st.session_state.pop("latest_watch_df", None)
                st.success(f"✅ 已推送 {cnt_a} 只异动先遣股至 Tab 2【🤖 唯一 AI 盯盘台】！")
            pick_an = focus_adf.iloc[sel_an[-1]].to_dict() if sel_an else focus_adf.iloc[0].to_dict()
            with st.expander(f"📈 日K线 & 🤖 AI 诊断：{pick_an['name']} ({pick_an['symbol']})", expanded=bool(sel_an)):
                an_k1, an_k2, an_k3 = st.columns([2.2, 0.9, 1.3])
                an_k1.caption(f"异动：**{pick_an.get('异动类型', '')}** ｜ 板块 `{pick_an.get('所属板块', '-')}` ｜ 现价 `{float(pick_an.get('现价', 0) or 0):.2f}`")
                an_days = an_k2.selectbox("周期", options=[60, 90, 120, 250], index=2, format_func=lambda x: f"近 {x} 日", key="m2_an_kline_days")
                run_ai_an = an_k3.button(f"🤖 AI 分析 {pick_an['name']}", type="primary", use_container_width=True, key=f"m2_an_ai_{pick_an['symbol']}")
                render_ai_diag_fn(
                    symbol=pick_an["symbol"],
                    name=pick_an["name"],
                    row_context=pick_an,
                    market_context=st.session_state.get("sector_clock_res") or clk,
                    key_prefix="m2_an",
                    trigger_now=run_ai_an,
                )
                render_kline_fn(
                    symbol=pick_an["symbol"],
                    name=pick_an["name"],
                    buy_price=float(pick_an.get("回踩买点") or pick_an.get("分时均价") or pick_an.get("现价") or 0),
                    defense_price=float(pick_an.get("建议防守位") or 0),
                    target_price=float(pick_an.get("第一止盈位") or 0),
                    days=int(an_days),
                )
        else:
            st.caption("当前盘口暂无突击点火先遣标的（开启 1 分钟自动选股或连点两次扫描可激活前后帧涨速火箭捕捉）。")

    if auto_m2:
        if run_m2:
            st.session_state["m2_last_ts"] = 0.0

        @st.fragment(run_every=60)
        def _auto_m2_frag() -> None:
            _render_m2_body(force_run=False, is_auto=True)

        _auto_m2_frag()
    else:
        _render_m2_body(force_run=run_m2, is_auto=False)


def render_auction_top20_panel(
    render_kline_fn: Callable | None = None,
    render_ai_diag_fn: Callable | None = None,
) -> None:
    """盯盘页独立模块：🌅 沪深主板集合竞价涨幅 Top 20（资金量 × 板块聚合 × 量化策略综合打分）."""
    st.markdown("#### 🌅 沪深主板集合竞价涨幅 Top 20（资金量 × 板块聚合 × 策略打分）")
    st.caption(
        "💡 0 积分全主板 2,300+ 只实时扫描，按真实集合竞价（开盘）涨幅取前 20，自动录入资金量与所属主线板块聚合度，"
        "并结合本地近 60 日 K 线按我方策略体系（筹码35 + 股性25 + 资金20 + 板块聚合20 - 钓鱼/长阴/退潮扣分）逐只打分。"
    )

    a1, a2, a3, a4 = st.columns([1.45, 1.35, 1.15, 1.25])
    run_auc = a1.button("🌅 扫描竞价涨幅 Top 20", type="primary", use_container_width=True, key="auc20_run_btn")
    sort_by_opt = a2.radio(
        "排序方式",
        options=["按竞价涨幅", "按策略评分"],
        index=0,
        horizontal=True,
        label_visibility="collapsed",
        key="auc20_sort_opt",
    )
    excl_zt = a3.checkbox("🙈 过滤一字涨停", value=False, key="auc20_excl_zt")
    quote_src = "tencent" if "腾讯" in str(st.session_state.get("s3_quote_src", "腾讯")) else "tdx"

    prev_excl = st.session_state.get("auc20_last_excl")
    if run_auc or (prev_excl is not None and prev_excl != bool(excl_zt)):
        with st.spinner("正在 0 积分并发扫描全主板集合竞价涨幅 Top 20 并计算策略评分（约 3 秒）..."):
            st.session_state["auc20_res"] = scan_auction_top20_scored(
                top_n=20,
                quote_source=quote_src,
                exclude_limit_up=bool(excl_zt),
            )
            st.session_state["auc20_last_excl"] = bool(excl_zt)

    auc_res = st.session_state.get("auc20_res")
    if not auc_res:
        a4.caption("⏳ 点击左侧按钮扫描（09:25 竞价结束后效果最佳）")
        return
    if not auc_res.get("ok"):
        st.error(auc_res.get("error") or "集合竞价扫描失败")
        return

    a4.caption(f"📡 快照时间：`{auc_res.get('captured_at', '-')}`")
    sec_sum = auc_res.get("sector_summary") or []
    if sec_sum:
        hot_s = " ｜ ".join(
            f"**{s['主线板块']}** `{s['入榜家数']}只` (均开 `{s['竞价均涨(%)']:+.1f}%` / 资金 `{s['合计资金(亿)']:.1f}亿`)"
            for s in sec_sum[:5]
        )
        st.info(f"🔥 **竞价 Top 20 资金抢筹板块聚合**：{hot_s}")

    adf: pd.DataFrame = auc_res.get("df", pd.DataFrame())
    if adf is None or adf.empty:
        st.warning("当前暂无有效集合竞价涨幅数据（可能尚未进入 09:15 竞价或休市无报价）。")
        return

    view_a = adf.copy()
    if sort_by_opt == "按策略评分":
        view_a = view_a.sort_values(["策略评分", "竞价涨幅(%)"], ascending=[False, False]).reset_index(drop=True)
    else:
        view_a = view_a.reset_index(drop=True)

    show_cols = [
        c for c in [
            "竞价排名", "策略评分", "策略归类", "symbol", "name",
            "竞价涨幅(%)", "现价", "实时涨跌(%)", "资金量", "总市值(亿)",
            "主线板块", "板块聚合", "细分行业", "60日涨停", "风险提示", "选股理由",
        ]
        if c in view_a.columns
    ]
    ev_auc = st.dataframe(
        view_a[show_cols],
        use_container_width=True,
        hide_index=True,
        height=min(560, 46 + 36 * len(view_a)),
        on_select="rerun",
        selection_mode="multi-row",
        column_config={"选股理由": st.column_config.TextColumn("策略评分拆解", width="large")},
        key="auc20_main_df",
    )
    sel_a = (ev_auc.get("selection") or {}).get("rows") or []
    if sel_a:
        ac1, ac2, ac3 = st.columns([1.5, 1.6, 2.0])
        if ac1.button(f"📲 推入上方 AI 盯盘台 ({len(sel_a)}只)", type="primary", use_container_width=True, key="auc20_push_btn"):
            payload_auc = []
            for i in sel_a:
                rr = view_a.iloc[i].to_dict()
                payload_auc.append({
                    "symbol": rr["symbol"],
                    "name": rr["name"],
                    "source_strategy": f"🌅竞价Top20·{rr['策略归类']}({rr['策略评分']:.0f}分)",
                    "buy_price": float(rr.get("分时均价") or rr.get("现价") or 0),
                    "defense_price": float(rr.get("建议防守位") or 0),
                    "target_price": float(rr.get("第一止盈位") or 0),
                    "watch_mode": "盘中实时盯盘",
                    "risk_summary": str(rr.get("选股理由") or "")[:90],
                })
            cnt_u = push_to_watch_radar(payload_auc)
            st.session_state.pop("latest_watch_df", None)
            st.toast(f"✅ 已推送 {cnt_u} 只集合竞价 Top 20 标的至上方 AI 盯盘列表！")
            st.rerun()
        if ac2.button(f"⭐ 锁定笃定埋伏 ({len(sel_a)}只·免板块考核)", use_container_width=True, key="auc20_ambush_btn"):
            payload_am = []
            for i in sel_a:
                rr = view_a.iloc[i].to_dict()
                payload_am.append({
                    "symbol": rr["symbol"],
                    "name": rr["name"],
                    "source_strategy": f"⭐笃定埋伏(免板块考核) | 🌅竞价Top20({rr['策略评分']:.0f}分)",
                    "buy_price": float(rr.get("分时均价") or rr.get("现价") or 0),
                    "defense_price": float(rr.get("建议防守位") or 0),
                    "target_price": float(rr.get("第一止盈位") or 0),
                    "watch_mode": "盘中实时盯盘",
                    "risk_summary": f"⭐笃定埋伏免板块考核 · {str(rr.get('选股理由') or '')[:75]}",
                })
            cnt_am = push_to_watch_radar(payload_am)
            st.session_state.pop("latest_watch_df", None)
            st.toast(f"⭐ 已锁定 {cnt_am} 只竞价股为【笃定埋伏】送入上方盯盘列表！")
            st.rerun()
        ac3.caption("💡 点击任意行自动展开下方日K线与 AI 深度诊断。")

        if render_kline_fn is not None:
            pick_u = view_a.iloc[sel_a[-1]].to_dict()
            with st.expander(f"📈 日K线 & 🤖 AI 诊断：{pick_u['name']} ({pick_u['symbol']})", expanded=True):
                uk1, uk2, uk3 = st.columns([2.2, 0.9, 1.3])
                uk1.caption(f"竞价 `{pick_u['竞价涨幅(%)']:+.2f}%` ｜ 资金 `{pick_u['资金量']}` ｜ 策略分 **`{pick_u['策略评分']:.1f}`** ({pick_u['策略归类']})")
                u_days = uk2.selectbox("周期", options=[60, 90, 120, 250], index=2, format_func=lambda x: f"近 {x} 日", key="auc20_kline_days")
                if render_ai_diag_fn is not None:
                    run_ai_u = uk3.button(f"🤖 AI 分析 {pick_u['name']}", type="primary", use_container_width=True, key=f"auc20_ai_{pick_u['symbol']}")
                    render_ai_diag_fn(
                        symbol=pick_u["symbol"],
                        name=pick_u["name"],
                        row_context=pick_u,
                        market_context=st.session_state.get("sector_clock_res"),
                        key_prefix="auc20",
                        trigger_now=run_ai_u,
                    )
                render_kline_fn(
                    symbol=pick_u["symbol"],
                    name=pick_u["name"],
                    buy_price=float(pick_u.get("分时均价") or pick_u.get("现价") or 0),
                    defense_price=float(pick_u.get("建议防守位") or 0),
                    target_price=float(pick_u.get("第一止盈位") or 0),
                    days=int(u_days),
                )


def render_catalyst_pool_embedded() -> None:
    """收纳进 Tab 2 唯一盯盘台的「🌟 特殊利好重点监控分组」（不再单占选股页）."""
    st.markdown("#### 🌟 特殊利好重点监控分组（如网安/量子等政策催化专项跟踪）")
    cp1, cp2, cp3 = st.columns([1.8, 1.2, 2.2])
    cat_auto_refresh = cp1.toggle("🟢 开启 5 秒刷新利好组", value=False, key="cat_pool_auto_toggle")
    manual_cat_ref = cp2.button("🔄 刷新利好组", use_container_width=True, key="cat_pool_ref_btn")
    cp3.caption("💡 勾选后可一键转入上方主 AI 盯盘台，由 AI 统一管理买点与移动止盈止损。")

    def _body() -> None:
        cdf_live = fetch_catalyst_pool_live()
        if cdf_live.empty:
            st.info("特殊利好分组为空，可在下方手工添加。")
            return
        show_cols = [c for c in cdf_live.columns if not c.startswith("_")]
        ev_cat = st.dataframe(
            cdf_live[show_cols],
            use_container_width=True,
            hide_index=True,
            height=min(420, 46 + 36 * len(cdf_live)),
            on_select="rerun",
            selection_mode="multi-row",
            column_config={"重点监控要点": st.column_config.TextColumn("重点监控要点", width="large")},
            key="cat_pool_live_df",
        )
        cat_sel = (ev_cat.get("selection") or {}).get("rows") or []
        cb1, cb2, cb3 = st.columns([2.2, 1.3, 1.1])
        cb1.caption(f"共 **{len(cdf_live)}** 只特殊利好标的（刷新于 `{pd.Timestamp.now().strftime('%H:%M:%S')}`）")
        if cb2.button(f"🚀 转入主 AI 盯盘 ({len(cat_sel)}只)", type="primary", disabled=len(cat_sel) == 0, use_container_width=True, key="cat_to_radar_btn"):
            payload = []
            for idx_i in cat_sel:
                rr = cdf_live.iloc[idx_i]
                px = float(rr["现价"] or 0)
                payload.append({
                    "symbol": str(rr["_symbol"]),
                    "name": str(rr["_name"]),
                    "source_strategy": f"🌟特殊利好·{rr['利好主题']}",
                    "position_status": "空仓观察",
                    "watch_mode": "盘中实时盯盘",
                    "buy_price": px,
                    "defense_price": round(px * 0.952, 2) if px > 0 else 0.0,
                    "target_price": round(px * 1.07, 2) if px > 0 else 0.0,
                    "risk_summary": str(rr["重点监控要点"])[:80],
                })
            if payload:
                push_to_watch_radar(payload)
                st.session_state.pop("latest_watch_df", None)
                st.toast(f"✅ 已转入 {len(payload)} 只特殊利好标的至主 AI 盯盘台！")
                st.rerun()
        if cb3.button(f"🗑️ 移出 ({len(cat_sel)}只)", disabled=len(cat_sel) == 0, use_container_width=True, key="cat_del_sel_btn"):
            remove_from_catalyst_pool([str(cdf_live.iloc[i]["_symbol"]) for i in cat_sel])
            st.rerun()

    if cat_auto_refresh:
        @st.fragment(run_every=5)
        def _auto_cat() -> None:
            _body()

        _auto_cat()
    else:
        _ = manual_cat_ref
        _body()

    with st.expander("➕ 手工添加特殊利好标的", expanded=False):
        ca1, ca2, ca3, ca4, ca5 = st.columns([1.0, 1.1, 1.1, 1.8, 0.9])
        c_sym = ca1.text_input("代码/简称", placeholder="如 003040", key="cat_add_sym")
        c_cat = ca2.text_input("利好主题", value="网安/量子利好", key="cat_add_topic")
        c_tier = ca3.selectbox("梯队定位", ["1️⃣ 情绪先锋", "1️⃣ 连板风向", "2️⃣ 重点实战", "3️⃣ 压制待破", "⚠️ 观察风向"], index=2, key="cat_add_tier")
        c_note = ca4.text_input("监控要点", placeholder="如 分歧低吸 / 放量突破", key="cat_add_note")
        if ca5.button("加入", type="primary", use_container_width=True, key="cat_add_btn"):
            if c_sym.strip():
                add_to_catalyst_pool([{"symbol": c_sym.strip(), "catalyst": c_cat.strip(), "tier": c_tier, "note": c_note.strip()}])
                st.rerun()
