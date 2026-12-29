"""极简四层选股与盯盘组合组件（不推倒重来，将原有 4 Tab / 8 池收口为 第一层页顶 + 2 模式 + 唯一盯盘台）."""

from __future__ import annotations

from datetime import datetime as _dt
import time
from typing import Callable

import pandas as pd
import streamlit as st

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
from monitor.intraday_anomaly_radar import scan_mainboard_anomalies
from monitor.sector_clock import (
    build_standard_theme_map,
    compute_dynamic_sector_clock,
    overlay_live_market_clock,
    run_three_scenarios_scanner,
    run_unified_mode1_screener,
)
from monitor.watchlist_bus import push_to_watch_radar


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


def render_mode1_unified_panel(
    clk: dict,
    render_kline_fn: Callable,
    render_ai_diag_fn: Callable,
    scroll_anchor_fn: Callable,
) -> None:
    """模式一：日 K 优质股精选池（6合1统一排序 Top 8 + 盘中实时验真 + 独立🐉妖股弱转强早盘观察池）."""
    st.caption(
        "🌟 **模式一（日K选好股 · 盘中实时验真）**：合并原 `1A/1B/3B/活跃回踩/3A冰点/左侧双冰点` 为一张按 **实证V2 100分** 优序排列的精选表"
        "（量价三剑客 60% + 形态缩量承接 25% + 低位筹码赔率 15%）；盘中守线走强自动上浮、破位自动标红沉底；下方单独列出 **🐉妖股弱转强** 早盘竞价观察池。"
    )
    c1, c2, c3, c4, c5 = st.columns([1.45, 1.25, 1.1, 1.1, 1.1])
    run_m1 = c1.button("🚀 一键选股 / 盘中验真", type="primary", use_container_width=True, key="m1_run_btn")
    auto_m1 = c2.toggle(
        "🟢 1分钟自动验真",
        value=False,
        key="m1_auto_refresh",
        help="开启后每 60 秒按实时盘口刷新盘中验真状态与排序（破位自动沉底、守线自动上浮）",
    )
    hide_broken = c3.checkbox("🙈 隐藏盘中破位股", value=False, key="m1_hide_broken")
    top_n_m1 = c4.number_input("精选条数", min_value=6, max_value=12, value=8, step=2, key="m1_top_n")
    max_z_m1 = c5.slider("控高(Z)", min_value=1.0, max_value=2.2, value=1.5, step=0.1, key="m1_max_z")
    quote_src = "tencent" if "腾讯" in str(st.session_state.get("s3_quote_src", "腾讯")) else "tdx"

    def _render_m1_body(force_run: bool = False, is_auto: bool = False) -> None:
        now_ts = time.time()
        last_ts = float(st.session_state.get("m1_last_ts") or 0.0)
        need_run = force_run or (is_auto and ("m1_res" not in st.session_state or (now_ts - last_ts) >= 55.0))
        if need_run:
            with st.spinner("正在按日K V2实证模型筛选全主板优质股并拉取 0 积分盘口实时验真..."):
                res_new = run_unified_mode1_screener(
                    quote_source=quote_src,
                    top_n=int(top_n_m1),
                    max_stretch_z=float(max_z_m1),
                )
            st.session_state["m1_res"] = res_new
            st.session_state["m1_last_ts"] = time.time()
            st.session_state["m1_last_str"] = _dt.now().strftime("%H:%M:%S")
            if res_new.get("ok") and res_new.get("clock"):
                st.session_state["sector_clock_res"] = overlay_live_market_clock(res_new["clock"])

        m1_res = st.session_state.get("m1_res")
        last_str = st.session_state.get("m1_last_str") or "-"
        if not m1_res:
            st.info("点击 **「🚀 一键选股 / 盘中验真」** 生成日 K 优质股精选池（昨晚收盘点与今日盘中点底池一致，盘中自动按实时强弱修正排序）。")
            return
        if not m1_res.get("ok"):
            st.error(m1_res.get("error") or "模式一选股失败")
            return

        sess_tag = "🟢 盘中实时验真已生效" if m1_res.get("is_live_session") else "📋 盘后/盘前日K底池预案（开盘后自动验真）"
        tc = m1_res.get("tag_counts") or {}
        l4_themes = m1_res.get("left_4d_themes") or []
        l4_s = f" · 4维板块冰点：`{'/'.join(l4_themes)}`" if l4_themes else " · 今日暂无4维板块冰点"
        st.caption(
            f"📡 日K基准 `{m1_res.get('as_of_date', '-')}` · 刷新 `{last_str}` · {sess_tag}{l4_s} ｜ "
            f"🔥活跃回踩 `{tc.get('🔥活跃回踩', 0)}` · 📐多头蓄势 `{tc.get('📐多头蓄势', 0)}` · 💎板块冰点 `{tc.get('💎板块冰点', 0)}` · 🧊个股冰点 `{tc.get('🧊个股冰点', 0)}`"
            + (" · 🟢 1分钟自动验真运行中" if is_auto else "")
        )

        df_m1: pd.DataFrame = m1_res.get("df", pd.DataFrame())
        if df_m1.empty:
            st.warning("当前日K湖下暂无同时通过全部排雷盾的优质标的。")
        else:
            tag_filter = st.radio(
                "标签过滤",
                options=["📋 全部优序 Top", "🔥活跃回踩", "📐多头蓄势", "💎板块冰点", "🧊个股冰点"],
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
                        "盘中验真": r["盘中验真"],
                        "优序分": f"{r['综合分']:.1f} ({r['日K底分']:.0f}{delta_s})",
                        "名称(代码)": f"{r['name']} ({r['symbol'][:6]})",
                        "总市值": cap_s,
                        "主线板块": r["主线板块"],
                        "活跃底牌": r["活跃底牌"],
                        "现价 / 涨跌": f"{r['现价']:.2f} ({r['涨跌(%)']:+.2f}%)",
                        "买 / 防守 / 一止盈": f"{buy_px:.2f} / {r['建议防守位']:.2f} / {r['第一止盈位']:.2f}",
                        "四维拆解 & 出场纪律": r["选股理由"],
                    })
                cdf = pd.DataFrame(compact_rows)
                st.caption("💡 点击任意行自动展开下方本地日K线与一键 AI 深度诊断；勾选多只可一键推送至 Tab 2【🤖 唯一 AI 盯盘台】。")
                ev_m1 = st.dataframe(
                    cdf,
                    use_container_width=True,
                    hide_index=True,
                    height=min(480, 48 + 38 * len(cdf)),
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

                b1, b2 = st.columns([1.8, 3.2])
                if b1.button(f"📲 推送已选 ({len(sel_rows)}只) 到唯一 AI 盯盘台", type="primary", use_container_width=True, key="m1_push_btn"):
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
                        st.success(f"✅ 已推送 {cnt} 只模式一优质股至 Tab 2【🤖 唯一 AI 盯盘台】（+7%半仓落袋+保本移动止损）！")
                b2.caption("🛡️ 出场纪律：严格按顶部第一层仓位总闸执行（+7% 先止盈一半、余仓抬升保本、破移动止损才卖，不设 5 天机械必卖）。")

                st.markdown("<div id='m1-kline-anchor'></div>", unsafe_allow_html=True)
                with st.expander("📈 本地日 K 线 & 🤖 一键 AI 深度诊断（含买点 / 防守 / 第一止盈锚线）", expanded=True):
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

        # === 独立子区 1：🏛️ 大市值中军精选（≥300亿 · 不占弹性主榜排名，优中选优 Top 3） ===
        lc_df: pd.DataFrame = m1_res.get("large_cap_df", pd.DataFrame())
        st.divider()
        st.markdown("#### 🏛️ 大市值中军精选（≥300亿 · 不占主榜名额，从大市值中优中选优）")
        if lc_df is None or lc_df.empty:
            st.caption("当前日K底池中暂无满足条件的 ≥300亿 大市值中军标的。")
        else:
            lc_view = []
            for idx_lc, r in enumerate(lc_df.to_dict(orient="records"), start=1):
                buy_px = r["分时均价"] if r.get("分时均价", 0) > 0 else r["现价"]
                lc_view.append({
                    "中军": f"#{idx_lc}",
                    "类型": r["类型标签"],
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
                height=min(220, 48 + 38 * len(lc_view)),
                on_select="rerun",
                selection_mode="multi-row",
                key="m1_large_cap_df",
            )
            sel_lc = (ev_lc.get("selection") or {}).get("rows") or []
            if sel_lc and st.button(f"📲 推送已选大中军 ({len(sel_lc)}只) 到唯一 AI 盯盘台", key="m1_lc_push_btn"):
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

        # === 独立子区 2：🐉 妖股弱转强 · 早盘竞价 & 前5分钟果断买点引擎 ===
        st.divider()
        st.markdown("#### 🐉 妖股弱转强 · 09:25 竞价 & 开盘前 5 分钟果断买点池")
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
            "**只在次日 `09:25~09:35` 果断决断**：①小低开 `-3.5%~-0.5%` 站稳均价 ②高开 `+2.5%~+6.0%` 不破开盘 ③平/微高开前 5 分钟放量涨超开盘 `+1.2%` 且站稳均价 —— **达标直接触发 `🚨 立即买入`，走弱直接放弃，绝不拖到尾盘追！**"
        )
        d_alerts = m1_res.get("dragon_buy_alerts") or []
        if d_alerts:
            alert_lines = [
                f"**{a['name']} ({a['symbol'][:6]})** · {a['竞价核验状态']} · 现价 `{a['现价']:.2f}` / 防守 `{a['建议防守位']:.2f}` / 一止盈 `{a['第一止盈位']:.2f}`"
                for a in d_alerts
            ]
            st.error("🚨 **妖股弱转强触发早盘果断买入信号（09:25~09:35 窗口，博 T+1 溢价）**：\n\n" + "\n\n".join(alert_lines))
        ddf: pd.DataFrame = m1_res.get("dragon_df", pd.DataFrame())
        if ddf is None or ddf.empty:
            st.info("昨日暂无满足条件的放量分歧妖股观察标的。")
        else:
            d_cols = ["执行指令", "竞价核验状态", "symbol", "name", "主线板块", "近3日板/60日板", "昨日分歧阴线", "开盘(%)", "现价", "涨跌(%)", "建议防守位", "第一止盈位"]
            d_cols = [c for c in d_cols if c in ddf.columns]
            ev_dr = st.dataframe(
                ddf[d_cols],
                use_container_width=True,
                hide_index=True,
                height=min(300, 48 + 38 * len(ddf)),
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

    if auto_m1:
        if run_m1:
            st.session_state["m1_last_ts"] = 0.0

        @st.fragment(run_every=60)
        def _auto_m1_frag() -> None:
            _render_m1_body(force_run=False, is_auto=True)

        _auto_m1_frag()
    else:
        _render_m1_body(force_run=run_m1, is_auto=False)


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
